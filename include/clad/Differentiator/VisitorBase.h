//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang-based Automatic Differentiator
// version: $Id: ClangPlugin.cpp 7 2013-06-01 22:48:03Z v.g.vassilev@gmail.com $
// author:  Vassil Vassilev <vvasilev-at-cern.ch>
//------------------------------------------------------------------------------

#ifndef CLAD_VISITOR_BASE_H
#define CLAD_VISITOR_BASE_H

#include "Compatibility.h"
#include "DerivativeBuilder.h"
#include "clad/Differentiator/CladUtils.h"

#include "clang/AST/Decl.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtVisitor.h"
#include "clang/AST/Type.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/Lambda.h"
#include "clang/Basic/OperatorKinds.h"
#include "clang/Basic/Specifiers.h"
#include "clang/Basic/Version.h"
#include "clang/Sema/DeclSpec.h"
#include "clang/Sema/DelayedDiagnostic.h"
#include "clang/Sema/Ownership.h"
#include "clang/Sema/ParsedAttr.h"
#include "clang/Sema/Sema.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/PrettyStackTrace.h"

// For the LambdaBuilder
#if CLANG_VERSION_MAJOR > 16
#include "llvm/Support/SaveAndRestore.h"
#endif // CLANG_VERSION_MAJOR > 16

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stack>
#include <unordered_map>
#include <utility>

namespace clang {
class NestedNameSpecifier;
class LambdaExpr;
} // namespace clang

namespace llvm {
class raw_ostream;
} // namespace llvm

namespace clad {
  class MultiplexExternalRMVSource;
  /// A class that represents the result of Visit of ForwardModeVisitor.
  /// Stmt() allows to access the original (cloned) Stmt and Stmt_dx() allows
  /// to access its derivative (if exists, otherwise null). If Visit produces
  /// other (intermediate) statements, they are output to the current block.
  class StmtDiff {
  private:
    std::array<clang::Stmt*, 2> m_Data{};
    clang::Stmt* m_ValueForRevSweep;

    // Lazy representations. When a source is set (via LazyClone() in a
    // constructor argument), the matching slot is produced by cloning the
    // source on first read and then cached, so a representation no consumer
    // reads is never cloned (no orphaned "dead clone"), while two
    // representations off the same source still materialize distinct nodes (no
    // sharing). An unset source means the slot is eager -- the stored pointer
    // (possibly null) is the value -- the default for every non-lazy argument.
    const clang::Stmt* m_StmtSrc = nullptr;
    const clang::Stmt* m_StmtDxSrc = nullptr;
    const clang::Stmt* m_RevSweepSrc = nullptr;
    utils::StmtClone* m_Cloner = nullptr;
    // Deferred build for the forward value (data[1]) and the adjoint (data[0]):
    // produces the node on first read, so a representation no consumer reads
    // constructs nothing (unlike a Lazy clone, it holds no template node). The
    // adjoint slot uses it for a reverse-mode leaf's rebuilt m_Variables ref,
    // which a terminal product-rule leaf never reads.
    std::function<clang::Stmt*()> m_StmtBuild;
    std::function<clang::Stmt*()> m_StmtDxBuild;

    // Clone Src into Slot on first read; a no-op when Src is null (eager slot).
    clang::Stmt* materialize(clang::Stmt*& Slot, const clang::Stmt*& Src);

  public:
    /// A deferred clone marker: a representation cloned from Src on first read,
    /// created by VisitorBase::LazyClone(). No member initializers, so In
    /// (which embeds it) can be a `= {}` default argument while StmtDiff is
    /// still being defined.
    struct Lazy {
      utils::StmtClone* Cloner;
      const clang::Stmt* Src;
    };

    /// A constructor input for one representation: an already-built node (eager
    /// -- the node itself is the value), a Lazy deferred clone, or a deferred
    /// build (a thunk producing the node on first read, so a representation no
    /// consumer reads constructs nothing -- unlike Lazy it clones no template).
    /// Node and Deferred are set in the constructors rather than by default
    /// member initializers, so In can be used as a `= {}` default argument.
    struct In {
      clang::Stmt* Node;
      Lazy Deferred;
      std::function<clang::Stmt*()> Build;
      In(clang::Stmt* N = nullptr) : Node(N), Deferred{nullptr, nullptr} {}
      In(Lazy L) : Node(nullptr), Deferred(L) {}
      In(std::function<clang::Stmt*()> B)
          : Node(nullptr), Deferred{nullptr, nullptr}, Build(std::move(B)) {}
    };

    /// Implicit single-representation constructor. Keeps the Expr*/Stmt* ->
    /// StmtDiff conversion pervasive code relies on (return expr; sd = expr;),
    /// which needs one user-defined conversion -- reaching the general
    /// constructor below through In(Stmt*) would need two.
    StmtDiff(clang::Stmt* orig) : m_ValueForRevSweep(nullptr) {
      m_Data[1] = orig;
      m_Data[0] = nullptr;
    }

    /// General constructor: each representation is eager (a node, the default
    /// for every existing multi-argument call site) or lazy (LazyClone(src)).
    /// Reads e.g. StmtDiff(fwd, LazyClone(dx)) or StmtDiff(LazyClone(fwd), dx).
    StmtDiff(In orig = {}, In diff = {}, In valueForRevSweep = {})
        : m_ValueForRevSweep(valueForRevSweep.Node),
          m_StmtSrc(orig.Deferred.Src), m_StmtDxSrc(diff.Deferred.Src),
          m_RevSweepSrc(valueForRevSweep.Deferred.Src),
          // Every lazy slot shares the one cloner (VisitorBase::m_NodeCloner);
          // take the first non-null.
          m_Cloner([&] {
            if (orig.Deferred.Cloner)
              return orig.Deferred.Cloner;
            if (diff.Deferred.Cloner)
              return diff.Deferred.Cloner;
            return valueForRevSweep.Deferred.Cloner;
          }()),
          m_StmtBuild(std::move(orig.Build)),
          m_StmtDxBuild(std::move(diff.Build)) {
      m_Data[1] = orig.Node;
      m_Data[0] = diff.Node;
    }

    clang::Stmt* getStmt() {
      // Run the deferred build once, on the first read of the forward value.
      if (!m_Data[1] && m_StmtBuild) {
        m_Data[1] = m_StmtBuild();
        m_StmtBuild = nullptr;
      }
      return materialize(m_Data[1], m_StmtSrc);
    }
    clang::Stmt* getStmt_dx() {
      // Run the deferred build once, on the first read of the adjoint.
      if (!m_Data[0] && m_StmtDxBuild) {
        m_Data[0] = m_StmtDxBuild();
        m_StmtDxBuild = nullptr;
      }
      return materialize(m_Data[0], m_StmtDxSrc);
    }
    clang::Expr* getExpr() {
      return llvm::cast_or_null<clang::Expr>(getStmt());
    }
    clang::Expr* getExpr_dx() {
      return llvm::cast_or_null<clang::Expr>(getStmt_dx());
    }

    void updateStmt(clang::Stmt* S) {
      m_Data[1] = S;
      m_StmtSrc = nullptr;
      m_StmtBuild = nullptr;
    }
    void updateStmtDx(clang::Stmt* S) {
      m_Data[0] = S;
      m_StmtDxSrc = nullptr;
      m_StmtDxBuild = nullptr;
    }
    void updateRevSweep(clang::Stmt* S) {
      m_ValueForRevSweep = S;
      m_RevSweepSrc = nullptr;
    }
    // Stmt_dx goes first!
    std::array<clang::Stmt*, 2>& getBothStmts() {
      // A caller taking the array by reference parents both directions, so
      // materialize both.
      getStmt();
      getStmt_dx();
      return m_Data;
    }

    clang::Expr* getRevSweepAsExpr() {
      return llvm::cast_or_null<clang::Expr>(getRevSweepStmt());
    }

    clang::Stmt* getRevSweepStmt() {
      if (clang::Stmt* R = materialize(m_ValueForRevSweep, m_RevSweepSrc))
        return R;
      // If there is no specific value for the reverse sweep, use the forward
      // statement.
      return getStmt();
    }
  };

  template <typename T> class DeclDiff {
  private:
    std::array<T*, 2> m_data;

  public:
    DeclDiff(T* orig = nullptr, T* diff = nullptr) {
      m_data[1] = orig;
      m_data[0] = diff;
    }

    T* getDecl() { return m_data[1]; }
    T* getDecl_dx() { return m_data[0]; }
    // Decl_dx goes first!
    std::array<T*, 2>& getBothDecls() { return m_data; }
  };

  /// A base class for all common functionality for visitors
  /// \ingroup visitors
  class VisitorBase {
  protected:
    VisitorBase(DerivativeBuilder& builder, const DiffRequest& request)
        : m_Builder(builder), m_Sema(builder.m_Sema),
          m_CladPlugin(builder.m_CladPlugin), m_Context(builder.m_Context),
          m_DerivativeFnScope(nullptr), m_DerivativeInFlight(false),
          m_Derivative(nullptr), m_DiffReq(request) {}

    using Stmts = llvm::SmallVector<clang::Stmt*, 16>;

    DerivativeBuilder& m_Builder;
    clang::Sema& m_Sema;
    plugin::CladPlugin& m_CladPlugin;
    clang::ASTContext& m_Context;
    /// Current Scope at the point of visiting.
    /// Pointer to the topmost Scope in the created derivative function.
    clang::Scope* m_DerivativeFnScope;
    bool m_DerivativeInFlight;
    /// The Derivative function that is being generated.
    clang::FunctionDecl* m_Derivative;
    /// The differentiation request that is being currently processed.
    const DiffRequest& m_DiffReq;
    /// A cached adjoint reference, stored as its declaration plus how the
    /// reference wraps it, so every read rebuilds a fresh expression instead of
    /// caching one node that consumers must clone.
    struct AdjointInfo {
      clang::VarDecl* Decl = nullptr;
      enum WrapKind : std::uint8_t { Plain, Deref, ParenDeref } Wrap = Plain;
      /// For a pointer reallocated in place, the `size_t` variable tracking its
      /// current allocation size in bytes: set where the pointer is allocated,
      /// read where it is realloc'd to undo the resize in reverse. Null for
      /// every other variable.
      clang::VarDecl* AllocSize = nullptr;
    };
    /// Map used to keep track of variable declarations and match them
    /// with their derivatives.
    std::unordered_map<const clang::ValueDecl*, AdjointInfo> m_Variables;
    /// Map contains variable declarations replacements. If the original
    /// function contains a declaration which name collides with something
    /// already created inside derivative's body, the declaration is replaced
    /// with a new one.
    /// See the example inside ForwardModeVisitor::VisitDeclStmt.
    std::unordered_map<const clang::VarDecl*, clang::VarDecl*>
        m_DeclReplacements;
    /// The snapshot of a by-copy capture taken where its lambda is created,
    /// keyed by the capture's field in the closure type, which names both the
    /// lambda and the variable: one variable captured by two lambdas has two.
    llvm::DenseMap<const clang::FieldDecl*, clang::VarDecl*>
        m_LambdaCaptureSnapshots;
    /// A stack of all the blocks where the statements of the gradient function
    /// are stored (e.g., function body, if statement blocks).
    std::vector<Stmts> m_Blocks;
    /// Stores derivative expression of the implicit `this` pointer.
    ///
    /// In the forward mode, `this` pointer derivative expression is of pointer
    /// type. In the reverse mode, `this` pointer derivative expression is of
    /// object type.
    // FIXME: Fix this inconsistency, by making `this` pointer derivative
    // expression to be of object type in the reverse mode as well.
    clang::Expr* m_ThisExprDerivative = nullptr;

    /// Turns off access checks while a free derivative of a member is built.
    /// It reads the private members of the object, as the member function it
    /// differentiates does. Clang does the same when it parses an explicit
    /// instantiation (Parser::SuppressAccessChecks, [temp.spec.general]).
    class AccessChecksOff {
      clang::Sema& m_S;
      clang::sema::DelayedDiagnosticPool m_Pool;
      clang::Sema::ParsingDeclState m_State;
      bool m_Active;

    public:
      AccessChecksOff(clang::Sema& S, bool Active)
          : m_S(S), m_Pool(nullptr), m_Active(Active) {
        if (m_Active)
          m_State = m_S.PushParsingDeclaration(m_Pool);
      }
      ~AccessChecksOff() {
        // Popping without a declaration discards the checks collected.
        if (m_Active)
          m_S.PopParsingDeclaration(m_State, /*ParsingDecl=*/nullptr);
      }
    };

    /// The currently visited statement. Useful for crash pretty-printing.
    const clang::Stmt* m_CurVisitedStmt = nullptr;

    // Lambdas, from here to buildClonedLambda; defined in
    // VisitorBaseLambda.cpp.

    /// Resolves the captures of a lambda synthesized from a body that was
    /// built outside the closure scope, so Sema never saw the uses. collect()
    /// finds the body's free variables -- locals and parameters it references
    /// but does not itself declare. resolve() re-creates those references in
    /// the current scope, where BuildDeclRef under the `[&]` default registers
    /// the capture and marks the reference for codegen; it must run with the
    /// lambda scope active. Outside one, it makes them plain references.
    /// contains() exposes the set for a caller that must place the captured
    /// decls before the lambda.
    class LambdaCaptures {
      VisitorBase& m_V;
      llvm::SmallPtrSet<clang::VarDecl*, 8> m_Captures;

    public:
      explicit LambdaCaptures(VisitorBase& V) : m_V(V) {}
      void collect(llvm::ArrayRef<clang::Stmt*> Body);
      /// \p Prefix and \p Suffix are the forward sweep split where the
      /// closure begins. A captured decl in \p Suffix is read after the
      /// closure too, so it moves to the end of \p Prefix: whole, if
      /// its initializer reads no local and no parameter; otherwise split into
      /// a zero-initialized declaration (moved) plus an assignment left at the
      /// original spot, so the value is computed where the original control
      /// flow put it. Array decls, which have no whole-object assignment to
      /// split into, stay in \p Suffix.
      void orderCaptureDecls(llvm::SmallVectorImpl<clang::Stmt*>& Prefix,
                             llvm::SmallVectorImpl<clang::Stmt*>& Suffix);
      void resolve(llvm::ArrayRef<clang::Stmt*> Body);
      bool contains(clang::VarDecl* VD) const { return m_Captures.count(VD); }
      /// Adds \p VD as if the body had named it, so orderCaptureDecls moves
      /// it too.
      void add(clang::VarDecl* VD) { m_Captures.insert(VD); }
    };

#if CLANG_VERSION_MAJOR > 16
    /// Builds a new lambda closure with an explicit parameter list, following
    /// the order Sema relies on while parsing one -- deviating from it leaves
    /// Sema in a state that only crashes much later. Used by
    /// `buildClonedLambda` and `ReverseModeVisitor::buildDerivedLambda`.
    class LambdaBuilder {
      VisitorBase& m_V;
      // Sema keeps referring to the introducer and the declarator until
      // ActOnLambdaExpr, so they outlive start(). m_DS is built from
      // m_AttrFactory and m_D from m_DS, so declaration order matters.
      clang::AttributeFactory m_AttrFactory;
      const clang::DeclSpec m_DS;
      clang::Declarator m_D;
      clang::LambdaIntroducer m_Intro;
      llvm::SaveAndRestore<clang::DeclContext*> m_SaveContext;
      llvm::SaveAndRestore<clang::FunctionDecl*> m_SaveDerivative;
      llvm::SaveAndRestore<clang::Scope*> m_SaveFnScope;
      bool m_Started = false;
      bool m_Finished = false;

    public:
      using ParamBuilder =
          llvm::function_ref<void(llvm::SmallVectorImpl<clang::ParmVarDecl*>&)>;

      explicit LambdaBuilder(VisitorBase& V);
      LambdaBuilder(const LambdaBuilder&) = delete;
      LambdaBuilder& operator=(const LambdaBuilder&) = delete;
      LambdaBuilder(LambdaBuilder&&) = delete;
      LambdaBuilder& operator=(LambdaBuilder&&) = delete;
      /// Asserts that a started builder was also finished. The scopes and the
      /// declaration context start() opens are only closed by finish(), so an
      /// early return in between leaves Sema inside a half-built closure and
      /// only crashes much later.
      ~LambdaBuilder();
      /// Without this the new closure is capture-less.
      void cloneCaptures(const clang::LambdaExpr* LE);
      /// Captures by reference what the body names, as `[&]` does. A body
      /// built outside the closure names nothing until LambdaCaptures::resolve
      /// rebuilds its references inside.
      void captureByRef() {
        m_Intro.Default = clang::LCD_ByRef;
        m_Intro.DefaultLoc = utils::GetValidSLoc(m_V.m_Sema);
      }
      /// Opens the body scope; on return the caller may begin a block and emit
      /// into it. \p LE only supplies the declaration context to graft the
      /// closure onto, the derivative when null; \p BuildParams appends the
      /// call operator's parameters.
      void start(const clang::LambdaExpr* LE, clang::QualType CallOpType,
                 ParamBuilder BuildParams,
                 clang::QualType TrailingReturnType = {});
      /// Closes the scopes start() opened.
      clang::Expr* finish(clang::Stmt* Body);
    };
#endif // CLANG_VERSION_MAJOR > 16

    /// Build a lambda whose body is produced by `func`. Returns the
    /// LambdaExpr without invoking it, so the caller can bind it to a VarDecl
    /// and call it from multiple sites. `func` is invoked inside the lambda's
    /// scope and block; statements are expected to be added via
    /// addToCurrentBlock from func's invocation.
    ///
    /// The lambda uses the `[&]` capture-default; Sema resolves captures from
    /// the body's ODR-uses. A pre-built body whose DeclRefExprs were made
    /// outside this scope must have those references rebuilt in scope so Sema
    /// sees the uses (see LambdaCaptures::resolve).
    // FIXME: This will become problematic when we try to support C.
    template <typename F>
    static clang::Expr* buildLambda(VisitorBase& V, clang::Sema& S,
                                    const clang::Stmt* LocSrc, F&& func) {
      // FIXME: Here we use some of the things that are used from Parser, it
      // seems to be the easiest way to create lambda.
      clang::LambdaIntroducer Intro;
      Intro.Default = clang::LCD_ByRef;
      // FIXME: Using noLoc here results in assert failure. Any other valid
      // SourceLocation seems to work fine.
      Intro.Range.setBegin(LocSrc->getBeginLoc());
      Intro.Range.setEnd(LocSrc->getEndLoc());
      clang::AttributeFactory AttrFactory;
      const clang::DeclSpec DS(AttrFactory);
      clang::Declarator D(
          DS, CLAD_COMPAT_CLANG15_Declarator_DeclarationAttrs_ExtraParam
                  clang::DeclaratorContext::LambdaExpr);
#if CLANG_VERSION_MAJOR > 16
      V.beginScope(clang::Scope::LambdaScope | clang::Scope::DeclScope |

                   clang::Scope::FunctionDeclarationScope |
                   clang::Scope::FunctionPrototypeScope);
#endif // CLANG_VERSION_MAJOR
      S.PushLambdaScope();
#if CLANG_VERSION_MAJOR > 16
      S.ActOnLambdaExpressionAfterIntroducer(Intro, V.getCurrentScope());

      S.ActOnLambdaClosureParameters(V.getCurrentScope(), /*ParamInfo=*/{});
#endif // CLANG_VERSION_MAJOR

      V.beginScope(clang::Scope::BlockScope | clang::Scope::FnScope |
                   clang::Scope::DeclScope | clang::Scope::CompoundStmtScope);
      S.ActOnStartOfLambdaDefinition(Intro, D,
                   clad_compat::Sema_ActOnStartOfLambdaDefinition_ScopeOrDeclSpec(V.getCurrentScope(), DS));
#if CLANG_VERSION_MAJOR > 16
      V.endScope();
#endif // CLANG_VERSION_MAJOR

      V.beginBlock();
      std::forward<F>(func)();
      clang::CompoundStmt* body = V.endBlock();
      clang::Expr* lambda =
          S.ActOnLambdaExpr(
               noLoc,
               body /*,*/
                   CLAD_COMPAT_CLANG17_ActOnLambdaExpr_getCurrentScope_ExtraParam(
                       V))
              .get();
      V.endScope();
      return lambda;
    }

    /// A function used to wrap result of visiting E in a lambda. Returns a call
    /// to the built lambda. Func is a functor that will be invoked inside
    /// lambda scope and block. Statements inside lambda are expected to be
    /// added by addToCurrentBlock from func invocation.
    template <typename F>
    static clang::Expr* wrapInLambda(VisitorBase& V, clang::Sema& S,
                                     const clang::Stmt* LocSrc, F&& func) {
      clang::Expr* lambda = buildLambda(V, S, LocSrc, std::forward<F>(func));
      return S.ActOnCallExpr(V.getCurrentScope(), lambda, noLoc, {}, noLoc)
          .get();
    }

    /// Whether clad cannot differentiate the call \p CE, which passes the
    /// lambda \p LE (utils::GetCallbackLambda), as a loop over the calls it
    /// makes to the lambda; if so, says why.
    bool diagnoseUnsupportedCallback(const clang::CallExpr* CE,
                                     const clang::LambdaExpr* LE);
    /// \p CE, passing \p Closure in place of the lambda \p LE: a call to the
    /// same function template, with the template arguments \p CE wrote, and
    /// the type of the closure deduced again.
    clang::Expr* buildCallWithCallback(const clang::CallExpr* CE,
                                       const clang::LambdaExpr* LE,
                                       clang::Expr* Closure);
    /// The closure a call that passes \p LE is made with, `[&](params) {...}`,
    /// whose parameters are those of \p LE's call operator. \p BuildBody adds
    /// the body to the current block, given the closure's parameters; what
    /// the body uses of the derivative is captured again.
    clang::Expr* buildCallbackClosure(
        const clang::LambdaExpr* LE,
        llvm::function_ref<void(llvm::ArrayRef<clang::ParmVarDecl*>)>
            BuildBody);
    /// Resolve a captured variable to its clone in the enclosing derivative.
    clang::VarDecl* getEnclosingCaptureClone(const clang::VarDecl* capVD);
    /// The field of \p LE's closure type that holds the capture of \p capVD.
    static const clang::FieldDecl* getCaptureField(const clang::LambdaExpr* LE,
                                                   const clang::VarDecl* capVD);
    /// The derivative closure of the lambda \p VD holds, which the
    /// derivative tracks as the adjoint or tangent of \p VD's clone; null
    /// where none was built.
    clang::Expr* getLambdaDerivative(const clang::VarDecl* VD);
    std::pair<clang::Expr*, clang::Expr*>
    getCaptureValueAndAdjoint(const clang::LambdaExpr* LE,
                              const clang::VarDecl* capVD, bool isByCopy);
    /// Whether clad cannot differentiate \p LE; if so, says why.
    bool diagnoseUnsupportedLambda(const clang::LambdaExpr* LE);
    /// Build a primal copy of a lambda expression with a *fresh*
    /// closure type, rather than reusing the original closure (as a plain
    /// StmtClone does). Reusing the closure makes two clones share the
    /// operator() body, violating the one-parent-per-node invariant. Only
    /// captureless lambdas get a fresh closure; captured lambdas fall back to
    /// a plain clone. Inner lambda-init declarations are rebuilt recursively.
    clang::Expr* buildClonedLambda(const clang::LambdaExpr* LE);
    /// For a qualtype QT returns if it's type is Array or Pointer Type
    static bool isArrayOrPointerType(const clang::QualType QT) {
      return utils::isArrayOrPointerType(QT);
    }

    clang::CompoundStmt* MakeCompoundStmt(const Stmts& Stmts);

    /// Get the latest block of code (i.e. place for statements output).
    Stmts& getCurrentBlock() { return m_Blocks.back(); }
    /// Create new block.
    Stmts& beginBlock() {
      m_Blocks.push_back({});
      return m_Blocks.back();
    }
    /// Remove the block from the stack, wrap it in CompoundStmt and return it.
    clang::CompoundStmt* endBlock() {
      auto CS = MakeCompoundStmt(getCurrentBlock());
      m_Blocks.pop_back();
      return CS;
    }

    // Check if result of the expression is unused.
    bool isUnusedResult(const clang::Expr* E);
    /// Output a statement to the current block. If Stmt is null or is an unused
    /// expression, it is not output and false is returned.
    bool addToCurrentBlock(clang::Stmt* S);
    bool addToBlock(clang::Stmt* S, Stmts& block);

    /// Get a current scope.
    /// FIXME: Remove the pointer-ref
    // clang::Scope* getCurrentScope() { return m_Sema.getCurScope(); }
    clang::Scope*& getCurrentScope();
    void setCurrentScope(clang::Scope* S);
    /// Returns the innermost enclosing file context which can be either a
    /// namespace or the TU scope.
    clang::Scope* getEnclosingNamespaceOrTUScope();

    /// Enters a new scope.
    void beginScope(unsigned ScopeFlags);
    void endScope();

    /// RAII guard that opens a scope on construction and closes it on
    /// destruction, so a beginScope is always balanced by an endScope even
    /// when a statement handler returns early. Use it for statement scopes
    /// that nest within a single function; Derive()'s function-spanning scope
    /// stays explicit because it is captured into m_DerivativeFnScope and
    /// interleaves with Push/PopDeclContext.
    class [[nodiscard]] ScopeRAII {
      VisitorBase& m_Visitor;

    public:
      ScopeRAII(VisitorBase& Visitor, unsigned ScopeFlags)
          : m_Visitor(Visitor) {
        m_Visitor.beginScope(ScopeFlags);
      }
      ~ScopeRAII() { m_Visitor.endScope(); }
      ScopeRAII(const ScopeRAII&) = delete;
      ScopeRAII& operator=(const ScopeRAII&) = delete;
    };

    /// A shorthand to simplify syntax for creation of new expressions.
    /// This function uses m_Sema.BuildUnOp internally to build unary
    /// operations. Typical usage of this function looks like the following:
    /// \n \code
    /// auto postIncExpr = BuildOp(UO_PostInc, expr);
    /// auto assignExpr = BuildOp(BO_Assign, AsgnExpr, postIncExpr);
    /// addToCurrentBlock(assignExpr);
    /// \endcode
    /// \n The above will build the following expression:
    /// \n \code
    /// Asgn  = exp++;
    /// \endcode
    /// \param[in] OpCode The code for the unary operation to be built.
    /// \param[in] E The expression to build the unary operation with.
    /// \param[in] OpLoc The location to give the operator.
    /// \returns An expression of the newly built unary operation or null if the
    /// operand in null.
    clang::Expr* BuildOp(clang::UnaryOperatorKind OpCode, clang::Expr* E,
                         clang::SourceLocation OpLoc = noLoc);
    /// Rebuilds `&E`. Clang's implicit move assignment takes the address of an
    /// xvalue, which Sema refuses to build, so that one is created directly.
    clang::Expr* RebuildAddrOf(clang::Expr* E);
    /// A shorthand to simplify syntax for creation of new expressions.
    /// This function uses m_Sema.BuildBin internally to build binary
    /// operations. A typical usage of this function looks like the following:
    /// \n \code
    /// auto mulExpr = BuildOp(BO_Mul, LExpr, RExpr);
    /// auto assignExpr = BuildOp(BO_Assign, AsgnExpr, mulExpr);
    /// addToCurrentBlock(assignExpr);
    /// \endcode
    /// \n The above will build the following expression:
    /// \n \code
    /// Asgn  = L * R;
    /// \endcode
    /// \param[in] OpCode The code for the binary operation to be built.
    /// \param[in] L The LHS expression to build the binary operation with.
    /// \param[in] R The RHS expression to build the binary operation with.
    /// \param[in] OpLoc The location to give the operator.
    /// \returns An expression of the newly built binary operation or null if
    /// either LHS or RHS is null.
    clang::Expr* BuildOp(clang::BinaryOperatorKind OpCode, clang::Expr* L,
                         clang::Expr* R, clang::SourceLocation OpLoc = noLoc);

    /// A shorthand to simplify syntax for creation of CXXOperatorCallExpr.
    /// We need it because Clang doesn't have a common ActOn- function to
    /// generate operator calls based on the operator kind. \param[in] OOK The
    /// kind of the operator. \param[in] ArgExprs The arguments of the operator.
    /// \param[in] OpLoc The source location, if necessary.
    /// \returns An expression of the built operator.
    clang::Expr* BuildOperatorCall(clang::OverloadedOperatorKind OOK,
                                   llvm::MutableArrayRef<clang::Expr*> ArgExprs,
                                   clang::SourceLocation OpLoc = noLoc);

    /// A shorthand to generage a standard loop of form
    /// ```
    /// for (type loopCounter = 0; loopCounter < N; ++loopCounter)
    ///   body;
    /// ```
    clang::ForStmt* BuildStandardForLoop(clang::VarDecl* loopCounter, size_t N,
                                         clang::Stmt* body);
    /// Function to resolve Unary Minus. If the leftmost operand
    /// has a Unary Minus then adds parens before adding the unary minus.
    /// \param[in] E Expression fed to the recursive call.
    /// \param[in] OpLoc Location to add Unary Minus if needed.
    /// \returns Expression with correct Unary Operator placement.
    clang::Expr* ResolveUnaryMinus(clang::Expr* E, clang::SourceLocation OpLoc);
    clang::Expr* BuildParens(clang::Expr* E);
    /// An `if (Cond) Then else Else` with neither an init statement nor a
    /// condition variable.
    clang::IfStmt* BuildIf(clang::Expr* Cond, clang::Stmt* Then,
                           clang::Stmt* Else = nullptr);
    /// Sets Init as the initializer of the declaration VD and compute its
    /// initialization kind.
    ///\param[in] VD - variable declaration
    ///\param[in] Init - can be nullptr, then only initialization kind is
    /// computed.
    ///\param[in] DirectInit - tells whether the initialization is
    /// direct.
    void SetDeclInit(clang::VarDecl* VD, clang::Expr* Init = nullptr,
                     bool DirectInit = false);
    /// Builds variable declaration to be used inside the derivative
    /// body.
    /// \param[in] Type The type of variable declaration to build.
    /// \param[in] Identifier The identifier information for the variable
    /// declaration.
    /// \param[in] scope The scope to declare the variable in.
    /// \param[in] Init The initalization expression to assign to the variable
    ///  declaration.
    /// \param[in] DirectInit A check for if the initialization expression is a
    /// C style initalization.
    /// \param[in] TSI The type source information of the variable declaration.
    /// \param[in] SC The storage class of the variable declaration.
    /// \returns The newly built variable declaration.
    clang::VarDecl*
    BuildVarDecl(clang::QualType Type, clang::IdentifierInfo* Identifier,
                 clang::Scope* scope, clang::Expr* Init = nullptr,
                 bool DirectInit = false, clang::TypeSourceInfo* TSI = nullptr,
                 clang::StorageClass SC = clang::SC_None);
    /// Builds variable declaration to be used inside the derivative
    /// body.
    /// \param[in] Type The type of variable declaration to build.
    /// \param[in] Identifier The identifier information for the variable
    /// declaration.
    /// \param[in] Init The initalization expression to assign to the variable
    ///  declaration.
    /// \param[in] DirectInit A check for if the initialization expression is a
    /// C style initalization.
    /// \param[in] TSI The type source information of the variable declaration.
    /// \param[in] SC The storage class of the variable declaration.
    /// \returns The newly built variable declaration.
    clang::VarDecl* BuildVarDecl(clang::QualType Type,
                                 clang::IdentifierInfo* Identifier,
                                 clang::Expr* Init = nullptr,
                                 bool DirectInit = false,
                                 clang::TypeSourceInfo* TSI = nullptr,
                                 clang::StorageClass SC = clang::SC_None);
    /// Builds variable declaration to be used inside the derivative
    /// body.
    /// \param[in] Type The type of variable declaration to build.
    /// \param[in] prefix The name of the variable declaration to build.
    /// \param[in] Init The initalization expression to assign to the variable
    ///  declaration.
    /// \param[in] DirectInit A check for if the initialization expression is a
    /// C style initalization.
    /// \param[in] TSI The type source information of the variable declaration.
    /// \param[in] SC The storage class of the variable declaration.
    /// \returns The newly built variable declaration.
    clang::VarDecl* BuildVarDecl(clang::QualType Type,
                                 llvm::StringRef prefix = "_t",
                                 clang::Expr* Init = nullptr,
                                 bool DirectInit = false,
                                 clang::TypeSourceInfo* TSI = nullptr,
                                 clang::StorageClass SC = clang::SC_None);
    /// Builds variable declaration to be used inside the derivative
    /// body in the derivative function global scope.
    clang::VarDecl* BuildGlobalVarDecl(clang::QualType Type,
                                       llvm::StringRef prefix = "_t",
                                       clang::Expr* Init = nullptr,
                                       bool DirectInit = false,
                                       clang::TypeSourceInfo* TSI = nullptr,
                                       clang::StorageClass SC = clang::SC_None);
    /// Creates a namespace declaration and enters its context. All subsequent
    /// Stmts are built inside that namespace, until
    /// m_Sema.PopDeclContextIsUsed.
    clang::NamespaceDecl* BuildNamespaceDecl(clang::IdentifierInfo* II,
                                             bool isInline);
    /// Re-declares a using-directive or using-declaration of the primal in
    /// the derivative.
    clang::Decl* BuildUsing(const clang::Decl* D);
    /// Re-declares \p TND in the derivative and makes it findable there by
    /// name, so the statements that follow can go on naming the type as they
    /// did.
    clang::TypedefNameDecl*
    BuildTypedefNameDecl(const clang::TypedefNameDecl* TND);
    /// The name a variable's clone takes: its own, or, for the unnamed
    /// variable a structured binding decomposes, one to refer to it by.
    static std::string CloneName(const clang::VarDecl* VD);
    /// Diagnoses a structured binding clad does not differentiate yet, and
    /// then returns false.
    bool CheckStructuredBinding(const clang::DecompositionDecl* DD);
    /// A statement declaring each variable a structured binding of a
    /// tuple-like type introduces for its bindings.
    llvm::SmallVector<clang::DeclStmt*, 4>
    BuildHoldingVarStmts(const clang::DecompositionDecl* DD);

    /// Wraps a declaration in DeclStmt.
    /// \n Variable declaration cannot be added to code directly, instead we
    /// have to build a declaration staement.
    /// \param[in] D The declaration to build a declaration statement from.
    /// \returns The declaration statement expression corresponding to the input
    /// variable declaration.
    clang::DeclStmt* BuildDeclStmt(clang::Decl* D);
    /// Wraps a set of declarations in a DeclStmt.
    /// \n This function is useful to wrap multiple variable declarations in one
    /// single declaration statement.
    /// \param[in] DS The declarations to build a declaration statement from.
    /// \returns The declaration statement expression corresponding to the input
    /// variable declaration.
    clang::DeclStmt* BuildDeclStmt(llvm::MutableArrayRef<clang::Decl*> DS);

    /// Builds a DeclRefExpr to a given Decl.
    /// \n To emit variables into code, we need to use their corresponding
    /// declaration reference expressions. This function builds a declaration
    /// reference given a declaration.
    /// \param[in] D The declaration to build a DeclRefExpr for.
    /// \param[in] NNS The nested name specifier to qualify the reference with.
    /// \param[in] VK The value kind of the reference.
    /// \param[in] CallArgs The arguments of a call to \p D, which decide which
    /// of its template arguments the reference must name.
    /// \returns the DeclRefExpr for the given declaration.
    clang::DeclRefExpr* BuildDeclRef(
        clang::DeclaratorDecl* D,
        clad_compat::NestedNameSpecifierTy NNS = clad_compat::nullNNS(),
        clang::ExprValueKind VK = clang::VK_LValue,
        llvm::ArrayRef<clang::Expr*> CallArgs = {});

    /// Stores the result of an expression in a temporary variable (of the same
    /// type as is the result of the expression) and returns a reference to it.
    /// If force decl creation is true, this will allways create a temporary
    /// variable declaration. Otherwise, temporary variable is created only
    /// if E requires evaluation (e.g. there is no point to store literals or
    /// direct references in intermediate variables)
    clang::Expr* StoreAndRef(clang::Expr* E, Stmts& block,
                             llvm::StringRef prefix = "_t",
                             bool forceDeclCreation = false);
    /// A shorthand to store directly to the current block.
    clang::Expr* StoreAndRef(clang::Expr* E, llvm::StringRef prefix = "_t",
                             bool forceDeclCreation = false);
    /// An overload allowing to specify the type for the variable.
    clang::Expr* StoreAndRef(clang::Expr* E, clang::QualType Type, Stmts& block,
                             llvm::StringRef prefix = "_t",
                             bool forceDeclCreation = false);
    /// A flag for silencing warnings/errors output by diag function.
    /// Shorthand to issues a warning or error.
    template <std::size_t N>
    clang::Sema::SemaDiagnosticBuilder
    diag(clang::DiagnosticsEngine::Level level, clang::SourceLocation loc,
         const char (&format)[N]) {
      return m_Builder.diag(level, loc, format);
    }

    void diagUnsupported(const clang::Decl* D) {
      clang::SourceLocation L = D->getBeginLoc();
      diag(clang::DiagnosticsEngine::Warning, L,
           "declaration kind '%0' is not supported")
          << D->getDeclKindName() << L;
    }

    void diagUnsupported(const clang::Stmt* S) {
      clang::SourceLocation L = S->getBeginLoc();
      diag(clang::DiagnosticsEngine::Warning, L,
           "statement kind '%0' is not supported")
          << S->getStmtClassName() << L;
    }

    void diagUnsupportedIndirectCalls(const clang::CallExpr* CE) {
      assert(!CE->getDirectCallee() && "This is a direct callee");
      clang::SourceLocation L = CE->getBeginLoc();
      diag(clang::DiagnosticsEngine::Warning, L,
           "differentiation of indirect calls is not supported")
          << L;
    }

    /// Shorthand for warning on differentiation of unsupported operators
    void unsupportedOpWarn(clang::SourceLocation loc) {
      diag(clang::DiagnosticsEngine::Warning, loc,
           "attempted to differentiate unsupported operator; treated as "
           "non-differentiable");
    }

    /// Creates unique identifier of the form "_nameBase<number>" that is
    /// guaranteed not to collide with anything in the current scope.
    clang::IdentifierInfo* CreateUniqueIdentifier(llvm::StringRef nameBase);
    std::unordered_map<std::string, std::size_t> m_idCtr;

    /// Makes a statement clad copied into the derivative refer to what it
    /// should there; see ReferencesUpdater.
    /// \returns the copy; its root may have been replaced.
    clang::Stmt* updateReferencesOf(clang::Stmt* InSubtree);
    /// Points the references in \p S, copied from the body of the lambda whose
    /// call operator is \p CallOp, to the declarations that replace them.
    void updateLambdaReferencesOf(clang::Stmt* S,
                                  const clang::FunctionDecl* CallOp);
    class ReferencesUpdater;

    /// Get an expression used to zero-initialize given type.
    /// Returns 0 for scalar types, otherwise {}.
    clang::Expr* getZeroInit(clang::QualType T);

    /// `*nullptr` as an object of type \p T: a temporary initializer for a
    /// declaration whose type may have no default constructor, replaced before
    /// the value is read.
    clang::Expr* BuildNullDerefPlaceholder(clang::QualType T);

    /// The placeholder a moved pointer declaration of type \p PtrTy holds
    /// until the forward sweep assigns it. Null would do, except with early
    /// returns: the reverse sweep runs on every return path, so it reads and
    /// writes through pointers the taken path never assigned. Those accesses
    /// carry zero adjoints and cannot change the gradient, but they do have to
    /// be defined -- so point the declaration at a fresh dummy of the pointee
    /// type, declared into \p Block. Returns null when unneeded (no early
    /// returns, not a pointer, or a pointee clad cannot zero-initialize),
    /// leaving the placeholder to the caller.
    clang::Expr*
    BuildDereferenceablePlaceholder(clang::QualType PtrTy,
                                    llvm::SmallVectorImpl<clang::Stmt*>& Block);

    /// Split an array subscript expression into a pair of base expr and
    /// a vector of all indices.
    std::pair<const clang::Expr*, llvm::SmallVector<const clang::Expr*, 4>>
    SplitArraySubscript(const clang::Expr* ASE);

    /// Build `Base[I0][I1]...` through Sema's subscript action, so a class's
    /// operator[] is used as well as builtin subscripting. The brackets are
    /// not ones the user wrote unless their locations are given, and a
    /// subscript may instantiate operator[]'s return type, which needs a valid
    /// location: so they default to GenLoc(). Null if a subscript is
    /// ill-formed.
    clang::Expr* BuildArraySubscript(
        clang::Expr* Base, const llvm::SmallVectorImpl<clang::Expr*>& IS,
        clang::SourceLocation LLoc = {}, clang::SourceLocation RLoc = {});

    /// Build `Base[Idx]`, likewise.
    clang::Expr* BuildArraySubscript(clang::Expr* Base, clang::Expr* Idx,
                                     clang::SourceLocation LLoc = {},
                                     clang::SourceLocation RLoc = {}) {
      llvm::SmallVector<clang::Expr*, 1> IS = {Idx};
      return BuildArraySubscript(Base, IS, LLoc, RLoc);
    }
    /// Find declaration of clad::tape templated type.
    clang::TemplateDecl* GetCladTapeDecl();
    /// Look up a required clad function template with the given name.
    clang::LookupResult LookupCladTapeMethod(llvm::StringRef name);
    /// Perform lookup into clad namespace for push/pop/back. Returns
    /// LookupResult, which is will be resolved later (which is handy since they
    /// are templates).
    clang::LookupResult GetCladTapePush();
    clang::LookupResult GetCladTapePop();
    clang::LookupResult GetCladTapeBack();
    /// Instantiate clad::tape\<T\> type.
    clang::QualType GetCladTapeOfType(clang::QualType T);

    /// Helper to build a function call expression.
    ///
    /// \param[in] funcName The name of the function to build the expression
    /// for.
    /// \param[in] nmspace The name of the namespace for the function,
    /// currently does not support nested namespaces.
    /// \param[in] callArgs A vector of \c clang::Expr of all the parameters
    /// to the function call.
    ///
    /// \return The function call expression that can be used to emit into
    /// code.
    clang::Expr* GetFunctionCall(const std::string& funcName,
                                 const std::string& nmspace,
                                 llvm::SmallVectorImpl<clang::Expr*>& callArgs);

    /// Builds a call to \p Callee, giving its parentheses locations of their
    /// own.
    ///
    /// A generated call has no parentheses anyone wrote, so the caller of
    /// Sema::ActOnCallExpr has to say where they are. Deciding that here
    /// rather than at each site is what makes one generated call tell apart
    /// from another. Returns null if Sema rejects the call.
    clang::Expr* BuildCallExpr(clang::Expr* Callee,
                               llvm::MutableArrayRef<clang::Expr*> Args);

    /// Builds a braced initializer over \p Elements, giving its braces
    /// locations of their own. Same reason as BuildCallExpr.
    clang::Expr* BuildInitList(llvm::MutableArrayRef<clang::Expr*> Elements);

    clang::Expr* GetCladTapePushDRE();

    clang::Stmt* GetCladZeroInit(llvm::MutableArrayRef<clang::Expr*> args);

    /// Build `clad::zero_like(value)` if a viable overload is available.
    /// Returns null when the customization point is not implemented for the
    /// value's type.
    clang::Expr* GetCladZeroLike(clang::Expr* value);

    /// Build a default zero adjoint of type T. Prefer zero_like for records
    /// with a matching primal type; otherwise preserve type-based zero init.
    /// StoreValue, if provided, stores side-effecting values used by zero_like
    /// and returns an accessible lvalue. It preserves glvalues' cv-qualifiers
    /// and removes top-level const when storing prvalues. Without it, a
    /// side-effecting Value gets the type-based zero instead.
    /// The returned expression owns a clone of Value.
    /// Scalar zeros remain literals so constant folding can recognize them.
    clang::Expr* BuildZeroAdjoint(
        clang::Expr* Value, clang::QualType T,
        llvm::function_ref<clang::Expr*(clang::Expr*)> StoreValue = nullptr);

    /// Assigns the Init expression to VD after performing the necessary
    /// implicit conversion. This is required as clang doesn't add implicit
    /// conversions while assigning values to variables which are initialized
    /// after it is already declared.
    void PerformImplicitConversionAndAssign(clang::VarDecl* VD,
                                            clang::Expr* Init) {
      // Implicitly convert Init into the type of VD
      clang::ActionResult<clang::Expr*> ICAR = m_Sema.PerformImplicitConversion(
          Init, VD->getType(), CLAD_COMPAT_CLANG20_SemaAACasting);
      assert(!ICAR.isInvalid() && "Invalid implicit conversion!");
      // Assign the resulting expression to the variable declaration
      SetDeclInit(VD, ICAR.get());
    }

    /// Build a call to member function through Base expr and using the function
    /// name.
    ///
    /// \param[in] Base expr to the object which is used to call the member
    ///  function
    /// \param[in] MemberFunctionName the name of the member function
    /// \param[in] ArgExprs the arguments to be used when calling the member
    ///  function
    /// \param[in] Loc the location to give the call.
    /// \returns Built member function call expression
    ///  Base.MemberFunction(ArgExprs) or Base->MemberFunction(ArgExprs)
    clang::Expr*
    BuildCallExprToMemFn(clang::Expr* Base, llvm::StringRef MemberFunctionName,
                         llvm::MutableArrayRef<clang::Expr*> ArgExprs,
                         clang::SourceLocation Loc = noLoc);
    clang::Expr*
    BuildCallExprToMemFn(clang::Expr* Base,
                         clang::UnqualifiedId* MemberFunction,
                         llvm::MutableArrayRef<clang::Expr*> ArgExprs,
                         clang::SourceLocation Loc = noLoc);

    // FIXME: This overload is only used because it builds calls to methods
    // that are not yet added to the class, and therefore, we cannot perform
    // a lookup.
    /// Build a call to member function through this pointer.
    ///
    /// \param[in] FD callee member function
    /// \param[in] argExprs function arguments expressions
    /// \param[in] useRefQualifiedThisObj If true, then the `this` object is
    /// perfectly forwarded while calling member functions.
    /// \param[in] Loc the location to give the call.
    /// \returns Built member function call expression
    clang::Expr* BuildCallExprToMemFn(
        clang::CXXMethodDecl* FD, llvm::MutableArrayRef<clang::Expr*> argExprs,
        bool useRefQualifiedThisObj = false, clang::SourceLocation Loc = noLoc);

    /// Build a call to a free function or member function through
    /// this pointer depending on whether the `FD` argument corresponds to a
    /// free function or a member function.
    ///
    /// \param[in] FD callee function
    /// \param[in] argExprs function arguments expressions
    /// \param[in] useRefQualifiedThisObj If true, then the `this` object is
    /// perfectly forwarded while calling member functions.
    /// \param[in] CUDAExecConfig the kernel launch configuration, for a call
    /// to a __global__ function.
    /// \returns Built call expression
    clang::Expr*
    BuildCallExprToFunction(const clang::FunctionDecl* FD,
                            llvm::MutableArrayRef<clang::Expr*> argExprs,
                            clang::Expr* CUDAExecConfig = nullptr,
                            bool useRefQualifiedThisObj = false);

    /// A location for a node about to be built, distinct from every other one
    /// handed out.
    clang::SourceLocation GenLoc();

    /// Build a return statement. The `return` keyword is not one the user
    /// wrote, so the location comes from here rather than from the caller.
    clang::Stmt* BuildReturnStmt(clang::Expr* E);

    /// Build `T(E)`. The parentheses are not ones the user wrote, so their
    /// locations come from here rather than from the caller.
    clang::Expr* BuildFunctionalCast(clang::TypeSourceInfo* TSI,
                                     clang::QualType T, clang::Expr* E);

    /// Build `(T)E`, likewise.
    clang::Expr* BuildCStyleCast(clang::TypeSourceInfo* TSI, clang::Expr* E);

    /// Build a call to templated free function inside the clad namespace.
    ///
    /// \param[in] name name of the function
    /// \param[in] argExprs function arguments expressions
    /// \param[in] templateArgs template arguments
    /// \returns Built call expression
    clang::Expr* BuildCallExprToCladFunction(
        llvm::StringRef name, llvm::MutableArrayRef<clang::Expr*> argExprs,
        llvm::ArrayRef<clang::TemplateArgument> templateArgs);

    /// Builds the placement arguments of the derivative of \p CNE from its
    /// differentiated placement arguments \p argDiffs. The derivative of
    /// `new (p, ...) T(...)` is placed in the derivative of the storage it
    /// reuses, `new (_d_p, ...) T(...)`; placement arguments that are not
    /// storage, such as std::nothrow, are passed unchanged. Returns no
    /// arguments, so that the derivative is allocated instead, when the
    /// storage has no derivative to hold it.
    llvm::SmallVector<clang::Expr*, 1>
    BuildDerivedPlacementArgs(const clang::CXXNewExpr* CNE,
                              llvm::MutableArrayRef<StmtDiff> argDiffs);

    /// Checks if the type is of clad::array\<T\> or clad::array_ref\<T\> type
    bool isCladArrayType(clang::QualType QT);

    /// Creates the expression %clad::matrix\<T\>::%identity(Args) for the given
    /// type and args.
    clang::Expr*
    BuildIdentityMatrixExpr(clang::QualType T,
                            llvm::MutableArrayRef<clang::Expr*> Args);
    /// Creates the expression Base.size() for the given Base expr. The Base
    /// expr must be of clad::array_ref\<T\> type
    clang::Expr* BuildArrayRefSizeExpr(clang::Expr* Base);
    /// Creates the expression Base.slice(Args) for the given Base expr and Args
    /// array. The Base expr must be of clad::array_ref\<T\> type
    clang::Expr*
    BuildArrayRefSliceExpr(clang::Expr* Base,
                           llvm::MutableArrayRef<clang::Expr*> Args);
    clang::ParmVarDecl* CloneParmVarDecl(const clang::ParmVarDecl* PVD,
                                         clang::IdentifierInfo* II,
                                         bool pushOnScopeChains = false,
                                         bool cloneDefaultArg = true,
                                         clang::SourceLocation Loc = noLoc);
    /// Builds a call to the numerical_diff function \p Name, whose first
    /// argument is the function to differentiate. That function's type is
    /// also written as the first template argument: it was deduced from a
    /// reference to one overload or specialization, and the name alone does
    /// not say which.
    clang::Expr*
    BuildNumericalDiffCall(const std::string& Name,
                           llvm::SmallVectorImpl<clang::Expr*>& NumDiffArgs,
                           clang::Expr* CUDAExecConfig);
    /// The callee the numerical-diff fallback passes to differentiate a call
    /// to \p FD made through \p Callee: Callee itself, or a reference to the
    /// library function a builtin stands for (see utils::GetNumDiffTarget).
    /// Null when numerical differentiation is not viable for FD.
    clang::Expr* GetNumDiffCallee(const clang::FunctionDecl* FD,
                                  clang::Expr* Callee,
                                  const clang::CallExpr* CE);
    /// Warns at \p CE where it calls the term clad wrote to approximate a call
    /// it could not differentiate: a derivative of the code it is in takes no
    /// part from it, which would take derivatives of that call again. Once
    /// for each call it approximated, in each derivative.
    void warnIfNumDiffDerivative(const clang::CallExpr* CE);
    /// Where warnIfNumDiffDerivative has warned.
    llvm::DenseSet<clang::SourceLocation> m_NumDiffDerivativeWarned;
    /// A function to get the single argument "forward_central_difference"
    /// call expression for the given arguments.
    ///
    /// \param[in] targetFuncCall The function to get the derivative for.
    /// \param[in] targetArg The argument to get the derivative with respect to.
    /// \param[in] targetPos The relative position of 'targetArg'.
    /// \param[in] numArgs The total number of 'args'.
    /// \param[in] args All the arguments to the target function.
    /// \param[in] CUDAExecConfig The kernel launch configuration, if any.
    /// \param[in] targetTangent The tangent of 'targetArg', if the call is to
    /// give the partial derivative times it rather than the partial alone. A
    /// vector of tangents still gets the partial alone, zero where each of
    /// them is, for the caller to multiply.
    ///
    /// \returns The derivative function call.
    clang::Expr* GetSingleArgCentralDiffCall(
        clang::Expr* targetFuncCall, clang::Expr* targetArg, unsigned targetPos,
        unsigned numArgs, llvm::SmallVectorImpl<clang::Expr*>& args,
        clang::Expr* CUDAExecConfig = nullptr,
        clang::Expr* targetTangent = nullptr);

    clang::QualType DetermineCladArrayValueType(clang::QualType T);
    /// Find the derived function if present in the DerivedFnCollector.
    ///
    /// \param[in] request The request to find the derived function.
    ///
    /// \returns The derived function if found, nullptr otherwise.
    clang::FunctionDecl* FindDerivedFunction(DiffRequest& request);

  public:
    /// Rebuild a sequence of nested namespaces ending with DC and return
    /// how many were opened. Each opens a Scope that the caller (via
    /// ClonedFunction's RAII handle) must balance with the same count
    /// passed to popEnclosingNamespaceScopes -- otherwise the Scope
    /// objects leak when SaveAndRestore restores the outer Scope*.
    unsigned RebuildEnclosingNamespaces(clang::DeclContext* DC);

    /// Pop N namespace Scopes (and their matching DeclContext pushes).
    /// Used only by ClonedFunction's destructor.
    void popEnclosingNamespaceScopes(unsigned N);
    /// Clones a statement
    clang::Stmt* Clone(const clang::Stmt* S);
    /// A shorthand to simplify cloning of expressions.
    clang::Expr* Clone(const clang::Expr* E);
    /// Structural copy that does NOT run updateReferencesOf. `Clone` re-points
    /// references (name lookup, constant folding, type fix-ups), which is
    /// correct when copying original-function code into the derivative but
    /// corrupts already-generated derivative expressions (e.g. folds `(x + y)`
    /// into a garbage literal). Use this to split a reused generated node into
    /// a distinct-but-identical copy.
    clang::Expr* CloneNode(const clang::Expr* E);
    /// Statement overload of the structural copy above.
    clang::Stmt* CloneNode(const clang::Stmt* S);
    /// Structural copies of each of \p Es, in order.
    llvm::SmallVector<clang::Expr*, 16>
    CloneNodes(llvm::ArrayRef<clang::Expr*> Es);
    /// Return a fresh clone of the cached `_d_this` adjoint reference, so each
    /// consumer owns its copy and never parents the one cached node twice.
    clang::Expr* cloneThisExprDerivative() {
      return CloneNode(m_ThisExprDerivative);
    }
    /// Rebuild the adjoint reference described by \p A: a fresh reference to
    /// A.Decl, dereferenced/parenthesized per A.Wrap. \p Ref's qualifier is
    /// reused when the adjoint decl lives in another context (e.g. a lambda).
    clang::Expr* buildAdjoint(const AdjointInfo& A,
                              const clang::DeclRefExpr* Ref = nullptr);
    /// Decompose an already-built adjoint expression (a DeclRefExpr or `*ref`)
    /// into the AdjointInfo m_Variables stores. Used where the expression is
    /// also needed elsewhere; otherwise construct AdjointInfo directly.
    static AdjointInfo adjointInfoFrom(clang::Expr* E);
    /// A deferred CloneNode(\p N): the clone is produced only if the StmtDiff
    /// representation it is stored in is actually read, so a representation no
    /// consumer needs allocates no orphaned clone. Drop-in for CloneNode(N) in
    /// a StmtDiff argument position.
    StmtDiff::Lazy LazyClone(const clang::Stmt* N) {
      return {m_Builder.m_NodeCloner.get(), N};
    }
    /// A StmtDiff forward-value input that runs \p B on first read and nothing
    /// if the value is never read -- for a representation that is freshly
    /// constructed (e.g. BuildDeclRef of a remapped decl) rather than cloned,
    /// so LazyClone's template node is not orphaned.
    StmtDiff::In LazyBuild(std::function<clang::Stmt*()> B) {
      return StmtDiff::In(std::move(B));
    }
    /// Cloning types is necessary since VariableArrayType
    /// store a pointer to their size expression.
    clang::QualType CloneType(clang::QualType T);

    /// Initiates the differentiation process.
    /// Returns the derivative and its overload, if any.
    virtual DerivativeAndOverload Derive() = 0;

    /// Builds the QualType of the derivative to be generated.
    ///
    clang::QualType GetDerivativeType();
    /// Defines the derivative at global scope when its class declares it, as
    /// the definition of that member.
    void defineDeclaredMemberOutOfLine();
    /// Adds the `self` parameter at the front of \p params when the
    /// derivative takes one.
    void PrependSelfParam(llvm::SmallVectorImpl<clang::ParmVarDecl*>& params);
    /// The `self` parameter of a free derivative of a member, or null for
    /// any other derivative.
    clang::ParmVarDecl* getSelf() const;
    /// Builds a use of `self` to replace `this`. Like `this`, it is a pointer
    /// value rather than a variable.
    clang::Expr* BuildSelfRef();
    /// The number of template tags the derivative takes first; see
    /// utils::GetTemplateTagTypes.
    unsigned getNumTemplateTags();
    /// Builds the template tags of the derivative, unnamed, at the front of
    /// \p params.
    void PrependTemplateTagParams(
        llvm::SmallVectorImpl<clang::ParmVarDecl*>& params);
    /// Inserts at \p Pos of \p Args the tags a call to a derivative of
    /// \p Callee passes.
    void InsertTemplateTagArgs(const clang::FunctionDecl* Callee,
                               llvm::SmallVectorImpl<clang::Expr*>& Args,
                               unsigned Pos);

    /// Which flavour of overload CreateDerivativeOverload should build.
    ///
    /// The derivative parameters of an overload all share one type, because
    /// the exact derivative type cannot be spelled at compile time without the
    /// plugin's help. Vector forward mode spells that type
    /// clad::array_ref<void>; every other mode spells it void*.
    ///
    /// This is an explicit argument rather than a set of virtual hooks because
    /// the visitor hierarchy does not follow the mode split:
    /// JacobianModeVisitor derives from VectorForwardModeVisitor but builds a
    /// default overload, so it would silently inherit vector mode's flavour.
    enum class OverloadKind { Default, VectorMode };

    /// Builds an overload for the derivative function that has derived params
    /// for all the arguments of the requested function and it calls the
    /// original derivative function internally. Used in gradient, jacobian and
    /// vector forward modes.
    clang::FunctionDecl*
    CreateDerivativeOverload(clang::FunctionDecl* derivative = nullptr,
                             OverloadKind kind = OverloadKind::Default);

    /// Computes effective derivative operands. It should be used when operands
    /// might be of pointer types.
    ///
    /// In the trivial case, both operands are of non-pointer types, and the
    /// effective derivative operands are `LDiff.getExpr_dx()` and
    /// `RDiff.getExpr_dx()` respectively.
    ///
    /// Integers used in pointer arithmetic should be considered
    /// non-differentiable entities. For example:
    ///
    /// ```
    /// p + i;
    /// ```
    ///
    /// Derived statement should be:
    ///
    /// ```
    /// _d_p + i;
    /// ```
    ///
    /// instead of:
    ///
    /// ```
    /// _d_p + _d_i;
    /// ```
    ///
    /// Therefore, effective derived expression of `i` is `i` instead of `_d_i`.
    ///
    /// This functions sets `derivedL` and `derivedR` arguments to effective
    /// derived expressions.
    void ComputeEffectiveDOperands(StmtDiff& LDiff, StmtDiff& RDiff,
                                   clang::Expr*& derivedL,
                                   clang::Expr*& derivedR);

    virtual ~VisitorBase() = 0;
  };

  /// A class that generates prettier stack traces when we crash on generating
  /// a derivative.
  class PrettyStackTraceDerivative : public llvm::PrettyStackTraceEntry {
    const DiffRequest& m_DiffReq;
    using Blocks = std::vector<llvm::SmallVector<clang::Stmt*, 16>>;
    const Blocks& m_Blocks;
    const clang::Sema& m_Sema;
    const clang::Stmt** m_Stmt = nullptr;

  public:
    PrettyStackTraceDerivative(const DiffRequest& DiffReq, const Blocks& B,
                               const clang::Sema& Sema, const clang::Stmt** S)
        : m_DiffReq(DiffReq), m_Blocks(B), m_Sema(Sema), m_Stmt(S) {}
    void print(llvm::raw_ostream& OS) const override;
  };

} // end namespace clad

#endif // CLAD_VISITOR_BASE_H
