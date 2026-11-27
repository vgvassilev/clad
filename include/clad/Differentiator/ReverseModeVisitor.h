//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang-based Automatic Differentiator
// version: $Id: ClangPlugin.cpp 7 2013-06-01 22:48:03Z v.g.vassilev@gmail.com $
// author:  Vassil Vassilev <vvasilev-at-cern.ch>
//------------------------------------------------------------------------------

#ifndef CLAD_REVERSE_MODE_VISITOR_H
#define CLAD_REVERSE_MODE_VISITOR_H

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DerivativeBuilder.h"
#include "clad/Differentiator/DiffPlanner.h"
#include "clad/Differentiator/ParseDiffArgsTypes.h"
#include "clad/Differentiator/ReverseModeVisitorDirectionKinds.h"
#include "clad/Differentiator/VisitorBase.h"

#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/OpenMPClause.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/StmtOpenMP.h"
#include "clang/AST/StmtVisitor.h"
#include "clang/AST/Type.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/Specifiers.h"
#include "clang/Basic/Version.h"
#include "clang/Sema/Sema.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h" // IWYU pragma: keep -- function_ref on LLVM<14
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

#include <array>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <stack>
#include <unordered_map>
#include <utility>

#ifndef NDEBUG
#include <exception> // for std::terminate
#endif

namespace llvm {
template <typename T> class SmallVectorImpl;
}

namespace clad {
  class ErrorEstimationHandler;
  class ExternalRMVSource;
  class MultiplexExternalRMVSource;

  /// A visitor for processing the function code in reverse mode.
  /// Used to compute derivatives by clad::gradient.
  /// \ingroup visitors
  class ReverseModeVisitor
      : public clang::ConstStmtVisitor<ReverseModeVisitor, StmtDiff>,
        public clang::ConstOMPClauseVisitor<ReverseModeVisitor,
                                            std::array<clang::OMPClause*, 3>>,
        public VisitorBase {
  protected:
    // FIXME: We should remove friend-dependency of the plugin classes here.
    // For this we will need to separate out AST related functions in
    // a separate namespace, as well as add getters/setters function of
    // several private/protected members of the visitor classes.
    friend class ErrorEstimationHandler;
    friend class TBRCheckHandler;
    /// The statement DifferentiateSingleStmt is differentiating, for the
    /// external sources that act on it.
    const clang::Stmt* m_CurrentSingleStmt = nullptr;
    // External sources are owned by the visitor and tied to the current
    // derivative generation run. Keep them in a unique_ptr to avoid manual
    // delete paths and stale ownership.
    std::unique_ptr<MultiplexExternalRMVSource> m_ExternalSource;
    llvm::SmallVector<const clang::ParmVarDecl*, 16> m_NonIndepParams;
    /// In addition to a sequence of forward-accumulated Stmts (m_Blocks), in
    /// the reverse mode we also accumulate Stmts for the reverse pass which
    /// will be executed on return.
    std::vector<Stmts> m_Reverse;
    /// Markers emitted at early-return sites in the forward block, patched
    /// at finalization with a return from the forward-sweep closure.
    llvm::SmallPtrSet<clang::Stmt*, 4> m_EarlyReturnMarkers;
    /// The early returns that the reverse sweep cannot tell were taken from
    /// the condition of an enclosing `if`, numbered in the order they appear,
    /// and the blocks whose statements come after one of them. The forward
    /// sweep stores the number of such a return in m_ReturnedAt when it takes
    /// it; the reverse sweep skips what came after.
    llvm::DenseMap<const clang::ReturnStmt*, int> m_ReturnIds;
    llvm::SmallPtrSet<const clang::CompoundStmt*, 4> m_ReturnGuardedBlocks;
    clang::VarDecl* m_ReturnedAt = nullptr;
    /// The globals the reverse sweep puts back around the calls it replays.
    llvm::SetVector<const clang::VarDecl*> m_ReplayedGlobals;
    /// Storing expressions to delete/free memory in the reverse pass.
    Stmts m_DeallocExprs;
    /// A dfdx seed: eager expression, or a deferred builder materialized on
    /// the first dfdx() pull (so a seed no operand consumes is never built).
    struct DfdxSeed {
      clang::Expr* Eager = nullptr;
      std::function<clang::Expr*()> Build;
      clang::Expr* Cache = nullptr;
    };
    /// Stack is used to pass the arguments (dfdx) to further nodes
    /// in the Visit method.
    std::stack<DfdxSeed> m_Stack;
    /// The receiver whose returned adjoint is replaced by the caller's
    /// temporary. Its default adjoint need not be materialized.
    const clang::Expr* m_UnusedAdjointExpr = nullptr;
    /// A sequence of DeclStmts containing "tape" variable declarations
    /// that will be put immediately in the beginning of derivative function
    /// block.
    Stmts m_Globals;
    // Store the Tape-push operation that will be inserted at the end of the
    // OpenMP forward pass
    Stmts m_OMPBlocks;
    // Store the Tape-pop operations that will be inserted at the beginning of
    // the OpenMP reverse pass.
    Stmts m_OMPReverseBlocks;
    /// The loop the statement being visited sits in, or null outside any
    /// loop. Defined in lib/Differentiator/LoopScope.h.
    struct LoopScope;
    LoopScope* m_CurrentLoop = nullptr;
    /// Whether the reverse pass computes the initial value of \p VD again
    /// when it enters an iteration, instead of storing it on a tape. The
    /// analysis decides (see DiffRequest::isRecomputableInLoop); this switches
    /// on the slots of the loops whose index the initializer reads.
    bool canRecomputeInLoop(const clang::VarDecl* VD);
    /// Whether a store in the statement being visited happens once per
    /// iteration of a loop, and so has to go on a tape. False in a loop that
    /// recomputes instead of taping.
    [[nodiscard]] bool isInsideLoop() const;
    /// A flag indicating if the Stmt we are currently visiting is inside an
    /// OpenMP parallel region.
    bool isInsideOMPBlock = false;
    /// Output variable of vector-valued function
    std::string outputArrayStr;
    std::vector<Stmts> m_LoopBlock;
    /// This expression checks if the forward pass loop was terminted due to
    /// break. It is used to determine whether to run the loop cond
    /// differentiation. One additional time.
    clang::Expr* m_CurrentBreakFlagExpr;
    /// For each enclosing loop, innermost last, its adjoint iterator if it is
    /// a range-for and null otherwise. Leaving an iteration by break or return
    /// advances the iterator as finishing it would, so that the reverse sweep
    /// steps it back once for every iteration the forward sweep entered.
    llvm::SmallVector<clang::Expr*, 4> m_LoopAdjointIterators;

    clang::Expr* m_RestoreTracker = nullptr;
    /// A never-restored tracker handed to nested reverse_forw calls that only
    /// mutate this reverse_forw's own locals; see VisitCallExpr.
    clang::Expr* m_UnusedRestoreTracker = nullptr;

    unsigned outputArrayCursor = 0;
    unsigned numParams = 0;
    unsigned m_PlaceholderCount = 0;
    llvm::SmallVector<clang::Expr*, 1> m_Pullback;
    const char* funcPostfix() const {
      if (m_DiffReq.Mode == DiffMode::jacobian)
        return "_jac";
      if (m_DiffReq.use_enzyme)
        return "_grad_enzyme";
      return "_grad";
    }

    // Function to Differentiate with Clad as Backend
    void DifferentiateWithClad();

    // Function to Differentiate with Enzyme as Backend
    void DifferentiateWithEnzyme();

    /// Walk the current forward block and replace every Stmt in
    /// m_EarlyReturnMarkers with a fresh Stmt built by `MakeReplacement`.
    /// Each marker gets its own node — sharing one replacement across sites
    /// would give it multiple parents and break the single-parent AST
    /// invariant. Called once at function-body finalization, after the
    /// forward sweep is fully assembled and before the body is handed to Sema.
    void
    patchEarlyReturnMarkers(llvm::function_ref<clang::Stmt*()> MakeReplacement);
    /// Numbers the early returns of \p Body that a later statement of their
    /// block does not see in the condition of an enclosing `if`, and declares
    /// m_ReturnedAt if there are any.
    void numberUngatedReturns(const clang::Stmt* Body);
    /// Puts \p Reverse, the adjoint seed of the early return \p RS, into the
    /// reverse sweep and returns the marker that patchEarlyReturnMarkers turns
    /// into a return from the forward-sweep closure.
    clang::Stmt* markEarlyReturn(const clang::ReturnStmt* RS,
                                 clang::Stmt* Reverse);

  public:
    using direction = rmv::direction;
    virtual clang::Expr* dfdx() {
      if (m_Stack.empty())
        return nullptr;
      if (m_Stack.top().Eager)
        return m_Stack.top().Eager;
      if (m_Stack.top().Build && !m_Stack.top().Cache) {
        auto Build = m_Stack.top().Build;
        clang::Expr* M = Build();
        m_Stack.top().Cache = M;
      }
      return m_Stack.top().Cache;
    }
    /// Whether a dfdx seed is present, without materializing a deferred one.
    bool hasDfdx() {
      if (m_Stack.empty())
        return false;
      return m_Stack.top().Eager || static_cast<bool>(m_Stack.top().Build);
    }
    /// Distributes one adjoint seed to several consumers: the first to claim it
    /// takes the node itself, the rest get clones, so the seed is parented
    /// exactly once and never shared. Local to a split point (a binary
    /// operator, a conditional) -- the operands there consume it lazily and in
    /// an order fixed only at run time, so a shared flag replaces a global
    /// consumed-set.
    class SeedClaim {
      ReverseModeVisitor& m_RMV;
      clang::Expr* m_Seed;
      bool m_Taken = false;

    public:
      SeedClaim(ReverseModeVisitor& RMV, clang::Expr* Seed)
          : m_RMV(RMV), m_Seed(Seed) {}
      /// The seed node on the first claim, a clone on every later one.
      clang::Expr* claim() {
        if (m_Taken)
          return m_RMV.CloneNode(m_Seed);
        m_Taken = true;
        if (m_Seed->HasSideEffects(m_RMV.m_Context))
          m_Seed = m_RMV.StoreAndRef(m_Seed, direction::reverse);
        return m_Seed;
      }
      explicit operator bool() const { return m_Seed != nullptr; }
    };
    /// Visit \p stmt with the eager adjoint seed \p dfdS on top of the stack.
    StmtDiff Visit(const clang::Stmt* stmt, clang::Expr* dfdS = nullptr) {
      m_CurVisitedStmt = stmt;
#ifndef NDEBUG
      // Enable testing of the pretty printing of the state when clad crashes.
      if (const char* Env = std::getenv("CLAD_FORCE_CRASH"))
        std::terminate();
#endif // NDEBUG
      // A seed threaded unchanged through single-child visitors need not be
      // re-pushed each hop; reuse the top frame when it holds this exact eager
      // seed. A deferred (Build) top is never reused -- it may yield a distinct
      // node.
      bool skip = !m_Stack.empty() && !m_Stack.top().Build &&
                  m_Stack.top().Eager == dfdS;
      if (!skip)
        m_Stack.push(DfdxSeed{dfdS, {}, nullptr});
      auto result =
          clang::ConstStmtVisitor<ReverseModeVisitor, StmtDiff>::Visit(stmt);
      if (!skip)
        m_Stack.pop();
      return result;
    }
    /// Visit \p stmt with a deferred seed: \p Build runs, and the seed
    /// materializes, only if a leaf of \p stmt pulls dfdx() -- so a seed no
    /// operand consumes is never built (see DfdxSeed).
    StmtDiff Visit(const clang::Stmt* stmt,
                   std::function<clang::Expr*()> Build) {
      m_CurVisitedStmt = stmt;
      m_Stack.push(DfdxSeed{nullptr, std::move(Build), nullptr});
      auto result =
          clang::ConstStmtVisitor<ReverseModeVisitor, StmtDiff>::Visit(stmt);
      m_Stack.pop();
      return result;
    }

    std::array<clang::OMPClause*, 3> Visit(const clang::OMPClause* C) {
      return clang::ConstOMPClauseVisitor<
          ReverseModeVisitor, std::array<clang::OMPClause*, 3>>::Visit(C);
    }

    /// Get the latest block of code (i.e. place for statements output).
    Stmts& getCurrentBlock(direction d = direction::forward) {
      if (d == direction::forward)
        return m_Blocks.back();
      else
        return m_Reverse.back();
    }
    /// Create new block.
    Stmts& beginBlock(direction d = direction::forward) {
      if (d == direction::forward)
        m_Blocks.emplace_back();
      else
        m_Reverse.emplace_back();
      return getCurrentBlock(d);
    }
    /// Remove the block from the stack, wrap it in CompoundStmt and return it.
    clang::CompoundStmt* endBlock(direction d = direction::forward) {
      if (d == direction::forward) {
        auto* CS = MakeCompoundStmt(getCurrentBlock(direction::forward));
        m_Blocks.pop_back();
        return CS;
      } else {
        auto* CS = MakeCompoundStmt(getCurrentBlock(direction::reverse));
        std::reverse(CS->body_begin(), CS->body_end());
        m_Reverse.pop_back();
        return CS;
      }
    }

    Stmts EndBlockWithoutCreatingCS(direction d = direction::forward) {
      auto blk = getCurrentBlock(d);
      if (d == direction::forward)
        m_Blocks.pop_back();
      else
        m_Reverse.pop_back();
      return blk;
    }
    /// Output a statement to the current block. If Stmt is null or is an unused
    /// expression, it is not output and false is returned.
    bool addToCurrentBlock(clang::Stmt* S, direction d = direction::forward) {
      return addToBlock(S, getCurrentBlock(d));
    }
    /// Output the statements of \p S one by one to the current block when it
    /// is a compound statement, else \p S itself.
    void addToCurrentBlockFlattened(clang::Stmt* S,
                                    direction d = direction::forward) {
      if (auto* CS = llvm::dyn_cast_or_null<clang::CompoundStmt>(S))
        for (clang::Stmt* Sub : CS->body())
          addToCurrentBlock(Sub, d);
      else
        addToCurrentBlock(S, d);
    }

    /// Adds a given statement to the global block.
    ///
    /// \param[in] S The statement to add to the block.
    ///
    /// \returns True if the statement was added to the block, false otherwise.
    bool AddToGlobalBlock(clang::Stmt* S) { return addToBlock(S, m_Globals); }

    /// Updates size references in VariableArrayType and replaces
    /// std::initializer_list with clad::array.
    clang::QualType CloneType(clang::QualType T);

    /// If E is a CXXSTDInializerListExpr, returns its size expr.
    /// Otherwise, returns nullptr;
    clang::Expr* getStdInitListSizeExpr(const clang::Expr* E);

    /// Stores the result of an expression in a temporary variable (of the same
    /// type as is the result of the expression) and returns a reference to it.
    /// If force decl creation is true, this will allways create a temporary
    /// variable declaration. Otherwise, temporary variable is created only
    /// if E requires evaluation (e.g. there is no point to store literals or
    /// direct references in intermediate variables)
    clang::Expr* StoreAndRef(clang::Expr* E, direction d = direction::forward,
                             llvm::StringRef prefix = "_t",
                             bool forceDeclCreation = false) {
      assert(E && "cannot infer type from null expression");
      return StoreAndRef(E, utils::getNonConstType(E->getType(), m_Sema), d,
                         prefix, forceDeclCreation);
    }

    /// An overload allowing to specify the type for the variable.
    clang::Expr* StoreAndRef(clang::Expr* E, clang::QualType Type,
                             direction d = direction::forward,
                             llvm::StringRef prefix = "_t",
                             bool forceDeclCreation = false) {
      // Name reverse temporaries as "_r" instead of "_t".
      if ((d == direction::reverse) && (prefix == "_t"))
        prefix = "_r";
      return VisitorBase::StoreAndRef(E, Type, getCurrentBlock(d), prefix,
                                      forceDeclCreation);
    }

    /// For an expr E, decides if it is useful to store it in a global temporary
    /// variable and replace E's further usage by a reference to that variable
    /// to avoid recomputiation.
    bool UsefulToStoreGlobal(clang::Expr* E);

    /// Builds a variable declaration and stores it in the function
    /// global scope.
    ///
    /// \param[in] Type The type of variable declaration to build.
    ///
    /// \param[in] prefix The prefix (if any) to the declration name.
    ///
    /// \param[in] init The variable declaration initializer.
    ///
    /// \param[in] SC The storage class of the variable declaration.
    ///
    /// \returns A variable declaration that is already added to the
    /// global scope.
    clang::VarDecl* GlobalStoreImpl(clang::QualType Type,
                                    llvm::StringRef prefix,
                                    clang::Expr* init = nullptr,
                                    clang::StorageClass SC = clang::SC_None);
    /// Creates a (global in the function scope) variable declaration, puts
    /// it into m_Globals block (to be inserted into the beginning of fn's
    /// body). Returns reference R to the created declaration. If E is not null,
    /// puts an additional assignment statement (R = E) in the forward block.
    /// Alternatively, if isInsideLoop is true, stores E in a stack S. Puts a
    /// push statement (clad::push(S, E)) in the forward block and a pop
    /// statement
    /// ((clad::pop(S))) in the reverse block. Returns a reference to the top
    /// of the stack (clad::back(S)).
    clang::Expr* GlobalStoreAndRef(clang::Expr* E, clang::QualType Type,
                                   llvm::StringRef prefix = "_t",
                                   bool force = false, bool zeroInit = false);
    clang::Expr* GlobalStoreAndRef(clang::Expr* E,
                                   llvm::StringRef prefix = "_t",
                                   bool force = false, bool zeroInit = false);
    /// With \p restoreAgain, the restore leaves the record in place, and the
    /// statements added to \p restoreAgain restore E from it once more and
    /// then drop it.
    virtual StmtDiff StoreAndRestore(
        clang::Expr* E, llvm::StringRef prefix = "_t", bool moveToTape = false,
        llvm::SmallVectorImpl<clang::Stmt*>* restoreAgain = nullptr);

    /// Build element-wise move between 2 arrays, e.g.
    /// `std::move(std::begin(from), std::end(from), std::begin(to));`
    clang::Expr* BuildArrayAssignment(clang::Expr* output, clang::Expr* input,
                                      direction d);
    /// Builds derivative increments, e.g. ``E += dfdx()``;
    clang::Expr* BuildDiffIncrement(clang::Expr* E);

    //// A type returned by DelayedGlobalStoreAndRef
    /// .Result is a reference to the created (yet uninitialized) global
    /// variable. When the expression is finally visited and rebuilt, .Finalize
    /// must be called with new rebuilt expression, to initialize the global
    /// variable. Alternatively, expression may be not worth storing in a global
    /// varialbe and is  easy to clone (e.g. it is a constant literal). Then
    /// .Result is cloned E, .isConstant is true and .Finalize does nothing.
    struct DelayedStoreResult {
      ReverseModeVisitor& V;
      StmtDiff Result;
      clang::VarDecl* Declaration;
      bool isConstant;
      bool isInsideLoop;
      bool isFnScope;
      bool needsUpdate;
      clang::Expr* Placeholder;
      DelayedStoreResult(ReverseModeVisitor& pV, StmtDiff pResult,
                         clang::VarDecl* pDeclaration, bool pIsInsideLoop,
                         bool pIsFnScope, bool pNeedsUpdate = false,
                         clang::Expr* pPlaceholder = nullptr)
          : V(pV), Result(pResult), Declaration(pDeclaration),
            isInsideLoop(pIsInsideLoop), isFnScope(pIsFnScope),
            needsUpdate(pNeedsUpdate), Placeholder(pPlaceholder) {}
      void Finalize(clang::Expr* New);
    };

    /// Sometimes (e.g. when visiting multiplication/division operator), we
    /// need to allocate global variable for an expression (e.g. for RHS) before
    /// we visit that expression for efficiency reasons, since we may use that
    /// global variable for visiting another expression (e.g. LHS) instead of
    /// cloning LHS. The global variable will be assigned with the actual
    /// expression only later, after the expression is visited and rebuilt.
    /// This is what DelayedGlobalStoreAndRef does. E is expected to be the
    /// original (uncloned) expression. Where nothing will read the stored
    /// value (\p isNeeded is false), E is not stored.
    virtual DelayedStoreResult
    DelayedGlobalStoreAndRef(clang::Expr* E, llvm::StringRef prefix = "_t",
                             bool forceStore = false, bool isNeeded = true);
    /// Stores the left operand \p L of a product or quotient for the reverse
    /// sweep when \p isNeeded and it is not cheaper to recompute, replacing
    /// \p L with the stored value. Returns the block of reverse statements
    /// the store makes, the pop, which the caller emits after the reverse of
    /// the right operand has read the stored value: GlobalStoreAndRef expects
    /// the reverse sweep reversed, which VisitBinaryOperator does not do.
    clang::Stmt* StoreLHSForReverse(StmtDiff& L, bool isNeeded);

    struct CladTapeResult {
      ReverseModeVisitor& V;
      clang::Expr* Push;
      clang::Expr* Pop;
      clang::Expr* Ref;
      /// For a store kept in an array slot rather than on a tape, the index
      /// of each dimension, outermost loop first. Empty for a tape.
      llvm::SmallVector<clang::Expr*, 2> Indices;
      /// The stored value as either sweep reads it back: `clad::back(Ref)` on
      /// a tape, the slot itself in an array. Built on demand; every call
      /// clones, so no two uses share a node.
      clang::Expr* Last();
    };

    /// Make a clad::tape to store variables.
    /// If E is supposed to be stored in a tape, will create a global
    /// declaration of tape of corresponding type and return a result struct
    /// with reference to the tape and constructed calls to push/pop methods.
    ///
    /// \param[in] E The expression to build the tape for.
    ///
    /// \param[in] prefix The prefix value for the name of the tape.
    ///
    /// \param[in] type The element type of the tape; deduced from \p E when
    /// left empty.
    ///
    /// \param[in] AllowSlots Whether the store may take an array slot
    /// instead, when every loop around it has a literal trip count (see
    /// loopsForSlots). A caller that builds its own pushes from \p Ref
    /// passes false.
    ///
    /// \returns A struct containg necessary call expressions for the built
    /// tape
    CladTapeResult MakeCladTapeFor(clang::Expr* E,
                                   llvm::StringRef prefix = "_t",
                                   clang::QualType type = {},
                                   bool AllowSlots = true);
    /// Whether a store of \p Type made here may live in an array slot, and
    /// if so the loops that index it, outermost first: each counted by the
    /// analysis with a literal, and the array a few locals' worth of frame.
    bool loopsForSlots(clang::QualType Type,
                       llvm::SmallVectorImpl<LoopScope*>& Loops) const;
    /// `Array[I0][I1]...` for the indices of a slot store, every node fresh.
    clang::Expr* BuildSlot(clang::Expr* Array,
                           llvm::ArrayRef<clang::Expr*> Indices);

    /// A function to get the multi-argument "central_difference"
    /// call expression for the given arguments.
    /// The call is automatically inserted in PreCallStmts.
    ///
    /// \param[in] targetFuncCall The function to get the derivative for.
    /// \param[in] retType The return type of the target call expression.
    /// \param[in] dfdx The dfdx corresponding to this call expression.
    /// \param[in] numArgs The total number of 'args'.
    /// \param[in] PreCallStmts The built statements to add to block
    /// before the call to the derived function.
    /// \param[in] args All the arguments to the target function.
    /// \param[in] outputArgs The output gradient arguments.
    /// \param[in] CUDAExecConfig The kernel launch configuration, if any.
    void GetMultiArgCentralDiffCall(
        clang::Expr* targetFuncCall, clang::QualType retType, unsigned numArgs,
        clang::Expr* dfdx, llvm::SmallVectorImpl<clang::Stmt*>& PreCallStmts,
        llvm::SmallVectorImpl<clang::Expr*>& args,
        llvm::SmallVectorImpl<clang::Expr*>& outputArgs,
        clang::Expr* CUDAExecConfig = nullptr);

  public:
    ReverseModeVisitor(DerivativeBuilder& builder, const DiffRequest& request);
    ~ReverseModeVisitor() override;

    ///\brief Produces the gradient of a given function.
    ///
    ///\returns The gradient of the function, potentially created enclosing
    /// context and if generated, its overload.
    ///
    /// We name the gradient of f as 'f_grad'.
    /// If the gradient of the same function is requested several times
    /// with different parameters, but same parameter types, every such request
    /// will create f_grad function with the same signature, which will be
    /// ambiguous. E.g.
    ///   double f(double x, double y, double z) { ... }
    ///   clad::gradient(f, "x, y");
    ///   clad::gradient(f, "x, z");
    /// will create 2 definitions for f_grad with the same signature.
    ///
    /// Improved naming scheme is required. Hence, we append the indices to of
    /// the requested parameters to 'f_grad', i.e. in the previous example "x,
    /// y" will give 'f_grad_0_1' and "x, z" will give 'f_grad_0_2'.
    DerivativeAndOverload Derive() override;
    StmtDiff VisitArraySubscriptExpr(const clang::ArraySubscriptExpr* ASE);
    StmtDiff VisitBinaryOperator(const clang::BinaryOperator* BinOp);
    StmtDiff VisitCallExpr(const clang::CallExpr* CE);
    virtual StmtDiff VisitCompoundStmt(const clang::CompoundStmt* CS);
    StmtDiff VisitConditionalOperator(const clang::ConditionalOperator* CO);
    StmtDiff VisitCompoundLiteralExpr(const clang::CompoundLiteralExpr* CLE);
    StmtDiff VisitCXXBoolLiteralExpr(const clang::CXXBoolLiteralExpr* BL);
    StmtDiff VisitCXXBindTemporaryExpr(const clang::CXXBindTemporaryExpr* BTE);
    StmtDiff VisitCharacterLiteral(const clang::CharacterLiteral* CL);
    StmtDiff VisitStringLiteral(const clang::StringLiteral* SL);
    StmtDiff VisitConstantExpr(const clang::ConstantExpr* CE);
    StmtDiff VisitCXXDefaultArgExpr(const clang::CXXDefaultArgExpr* DE);
    virtual StmtDiff VisitDeclRefExpr(const clang::DeclRefExpr* DRE);
    StmtDiff VisitDeclStmt(const clang::DeclStmt* DS);
    /// A call that passes the lambda \p LE to a function template, which can
    /// only change differentiable values through it (utils::GetCallbackLambda).
    /// The forward sweep calls the function with a closure that runs the
    /// forward sweep of the lambda's body and records each call's arguments;
    /// the reverse sweep runs the reverse of the body once per recorded call,
    /// last first, as for a loop.
    StmtDiff DifferentiateCallbackCall(const clang::CallExpr* CE,
                                       const clang::LambdaExpr* LE);
    /// The declarations of \p DS, which are not a structured binding.
    StmtDiff DifferentiateDeclStmt(const clang::DeclStmt* DS);
    StmtDiff VisitFloatingLiteral(const clang::FloatingLiteral* FL);
    StmtDiff VisitCXXForRangeStmt(const clang::CXXForRangeStmt* FRS);
    StmtDiff VisitForStmt(const clang::ForStmt* FS);
    StmtDiff VisitIfStmt(const clang::IfStmt* If);
    StmtDiff VisitImplicitCastExpr(const clang::ImplicitCastExpr* ICE);
    StmtDiff VisitGNUNullExpr(const clang::GNUNullExpr* E);
    StmtDiff VisitPredefinedExpr(const clang::PredefinedExpr* E);
    StmtDiff VisitSourceLocExpr(const clang::SourceLocExpr* SLE);

#if CLANG_VERSION_MAJOR > 16
    StmtDiff VisitLambdaExpr(const clang::LambdaExpr* LE);
#endif // CLANG_VERSION_MAJOR
    StmtDiff
    VisitCXXFunctionalCastExpr(const clang::CXXFunctionalCastExpr* FCE);
    StmtDiff VisitCStyleCastExpr(const clang::CStyleCastExpr* CSCE);
    StmtDiff VisitCXXNamedCastExpr(const clang::CXXNamedCastExpr* NCE);
    StmtDiff
    VisitImplicitValueInitExpr(const clang::ImplicitValueInitExpr* IVIE);
    StmtDiff VisitPseudoObjectExpr(const clang::PseudoObjectExpr* POE);
    StmtDiff VisitInitListExpr(const clang::InitListExpr* ILE);
    StmtDiff VisitIntegerLiteral(const clang::IntegerLiteral* IL);
    StmtDiff VisitMemberExpr(const clang::MemberExpr* ME);
    StmtDiff VisitParenExpr(const clang::ParenExpr* PE);
    StmtDiff VisitArrayInitLoopExpr(const clang::ArrayInitLoopExpr* AILE);
    StmtDiff VisitArrayInitIndexExpr(const clang::ArrayInitIndexExpr* AIIE);
    StmtDiff VisitOpaqueValueExpr(const clang::OpaqueValueExpr* OVE);
    virtual StmtDiff VisitReturnStmt(const clang::ReturnStmt* RS);
    StmtDiff VisitStmt(const clang::Stmt* S);
    StmtDiff VisitAttributedStmt(const clang::AttributedStmt* S);
    virtual StmtDiff VisitUnaryOperator(const clang::UnaryOperator* UnOp);
    StmtDiff
    VisitUnaryExprOrTypeTraitExpr(const clang::UnaryExprOrTypeTraitExpr* UE);
    StmtDiff VisitTypeTraitExpr(const clang::TypeTraitExpr* TTE);
    StmtDiff VisitExprWithCleanups(const clang::ExprWithCleanups* EWC);
    /// Decl is not Stmt, so it cannot be visited directly.
    StmtDiff VisitWhileStmt(const clang::WhileStmt* WS);
    StmtDiff VisitDoStmt(const clang::DoStmt* DS);
    StmtDiff VisitContinueStmt(const clang::ContinueStmt* CS);
    StmtDiff VisitBreakStmt(const clang::BreakStmt* BS);
    StmtDiff
    VisitCXXStdInitializerListExpr(const clang::CXXStdInitializerListExpr* ILE);
    StmtDiff
    VisitCXXTemporaryObjectExpr(const clang::CXXTemporaryObjectExpr* TOE);
    StmtDiff VisitCXXThisExpr(const clang::CXXThisExpr* CTE);
    StmtDiff VisitCXXNewExpr(const clang::CXXNewExpr* CNE);
    StmtDiff VisitCXXDeleteExpr(const clang::CXXDeleteExpr* CDE);
    StmtDiff VisitCXXConstructExpr(const clang::CXXConstructExpr* CE);
    StmtDiff
    VisitMaterializeTemporaryExpr(const clang::MaterializeTemporaryExpr* MTE);
    StmtDiff VisitCXXTryStmt(const clang::CXXTryStmt* TS);
    StmtDiff VisitCXXDefaultInitExpr(const clang::CXXDefaultInitExpr* DIE);
    StmtDiff VisitSwitchStmt(const clang::SwitchStmt* SS);
    StmtDiff VisitCaseStmt(const clang::CaseStmt* CS);
    StmtDiff VisitDefaultStmt(const clang::DefaultStmt* DS);
    virtual DeclDiff<clang::VarDecl>
    DifferentiateVarDecl(const clang::VarDecl* VD, bool keepLocal = false);
    StmtDiff DifferentiateCtorInit(clang::CXXCtorInitializer* CI,
                                   clang::Expr* thisExpr);
    StmtDiff VisitSubstNonTypeTemplateParmExpr(
        const clang::SubstNonTypeTemplateParmExpr* NTTP);
    StmtDiff
    VisitCXXNullPtrLiteralExpr(const clang::CXXNullPtrLiteralExpr* NPE);
    StmtDiff VisitNullStmt(const clang::NullStmt* NS) {
      return StmtDiff{Clone(NS), Clone(NS)};
    }
    clang::OMPClause* BuildOMPPrivateClause(
        llvm::ArrayRef<clang::Expr*> VarList, clang::SourceLocation StartLoc,
        clang::SourceLocation LParenLoc, clang::SourceLocation EndLoc);

    std::array<clang::OMPClause*, 3>
    VisitOMPPrivateClause(const clang::OMPPrivateClause* C);
    std::array<clang::OMPClause*, 3>
    VisitOMPFirstprivateClause(const clang::OMPFirstprivateClause* C);
    std::array<clang::OMPClause*, 3>
    VisitOMPSharedClause(const clang::OMPSharedClause* C);
    std::array<clang::OMPClause*, 3>
    VisitOMPReductionClause(const clang::OMPReductionClause* C);
    StmtDiff
    VisitOMPExecutableDirective(const clang::OMPExecutableDirective* D);
    StmtDiff
    VisitOMPParallelForDirective(const clang::OMPParallelForDirective* D);
    StmtDiff VisitOMPCriticalDirective(const clang::OMPCriticalDirective* D);
    StmtDiff VisitOMPParallelDirective(const clang::OMPParallelDirective* D);

    /// Helper function that builds `T* _this = malloc(sifeof(T));`
    /// and `free(_this)`.
    ///
    /// \param[in] thisTy `this` type.
    ///
    /// \param[in] isDerivedThis if true, will build `_d_this`.
    ///
    /// \returns {_this, free(_this)}
    StmtDiff BuildThisExpr(clang::QualType thisTy, bool isDerivedThis = false);

    /// Helper function that checks whether the function to be derived
    /// is meant to be executed only by the GPU
    bool shouldUseCudaAtomicOps(const clang::Expr* E);

    /// Add call to cuda::atomicAdd for the given LHS and RHS expressions.
    ///
    /// \param[in] LHS The left-hand side expression.
    ///
    /// \param[in] RHS The right-hand side expression.
    ///
    /// \returns The atomicAdd call expression.
    clang::Expr* BuildCallToCudaAtomicAdd(clang::Expr* LHS, clang::Expr* RHS);

    /// Check whether this is an assignment to a malloc or a realloc call for a
    /// derivative variable and build a call to memset to follow the memory
    /// allocation in order to properly intialize the memory to zero. \param[in]
    /// LHS The left-hand side expression of the assignment. \param[in] RHS The
    /// right-hand side expression of the assignment.
    /// @returns The call to memset if the condition is met, otherwise nullptr.
    clang::Expr* CheckAndBuildCallToMemset(clang::Expr* LHS, clang::Expr* RHS);

    /// The byte-size operand of a malloc/calloc/realloc call, in the primal's
    /// terms: malloc(n) -> n, calloc(k, s) -> k*s, realloc(p, n) -> n. Returns
    /// null if `allocExpr` is not one of those. Used to track allocation sizes
    /// so a realloc can be undone in the reverse sweep.
    clang::Expr* buildAllocByteSize(clang::Expr* allocExpr);

    static DeclDiff<clang::StaticAssertDecl>
    DifferentiateStaticAssertDecl(const clang::StaticAssertDecl* SAD);

    /// A helper method to differentiate a single Stmt in the reverse mode.
    /// Internally, calls Visit(S, expr). Its result is wrapped into a
    /// CompoundStmt (if several statements are created) and proper Stmt
    /// order is maintained.
    ///
    /// \param[in] S The statement to differentiate.
    ///
    /// \param[in] dfdS The expression to propogate to Visit
    ///
    /// \returns The orignal (cloned) and differentiated forms of S
    StmtDiff DifferentiateSingleStmt(const clang::Stmt* S,
                                     clang::Expr* dfdS = nullptr);
    /// A helper method used to keep substatements created by Visit(E, expr) in
    /// separate forward/reverse blocks instead of putting them into current
    /// blocks. First result is a StmtDiff of forward/reverse blocks with
    /// additionally created Stmts, second is a direct result of call to Visit.
    std::pair<StmtDiff, StmtDiff>
    DifferentiateSingleExpr(const clang::Expr* E, clang::Expr* dfdE = nullptr);
    /// As above, but with a deferred seed materialized only if a leaf of \p E
    /// consumes it -- lets a conditional's two arms lazily claim a shared seed.
    std::pair<StmtDiff, StmtDiff>
    DifferentiateSingleExpr(const clang::Expr* E,
                            std::function<clang::Expr*()> dfdE);
    /// The body of both DifferentiateSingleExpr overloads, for either kind of
    /// seed Visit takes.
    template <typename Seed>
    std::pair<StmtDiff, StmtDiff>
    DifferentiateSingleExprImpl(const clang::Expr* E, Seed dfdE);
    /// A helper methods to differentiate an argument of a CallExpr or a
    /// CXXConstructExpr.
    ///
    /// \param[in] arg The argument to be differentiated
    ///
    /// \param[in] param The corresponding parameter
    ///
    /// \param[in] PreCallStmts The block of stmts to be inserted right before
    /// the pullback call
    ///
    /// \param[in] isNonDiff true if the corresponding call is
    /// non-differentiable
    ///
    /// \param[in] isCUDAKernel true if the call being differentiated is a
    /// kernel launch
    ///
    /// \param[out] PostCallStmts If not null, the caller restores the
    /// argument's writes itself: the restore before the pullback call keeps
    /// the record, and the statements that restore the argument once more and
    /// then drop the record are added here, to follow the pullback call.
    ///
    /// \returns A triplet of differentiated arguments, i.e. ``{<original arg>,
    /// <arg for pullback>, <reverse_forw arg>}``. In practice, it will look
    /// somewhat like ``{x, &_r0, _d_x}``.
    StmtDiff DifferentiateCallArg(
        const clang::Expr* arg, const clang::ParmVarDecl* param,
        llvm::SmallVectorImpl<clang::Stmt*>& PreCallStmts, bool isNonDiff,
        bool isCUDAKernel = false,
        llvm::SmallVectorImpl<clang::Stmt*>* PostCallStmts = nullptr);

    /// Allows to easily create and manage a counter for counting the number of
    /// executed iterations of a loop.
    ///
    /// It is required to save the number of executed iterations to use the
    /// same number of iterations in the reverse pass.
    /// If we are currently inside a loop, then a clad tape object is created
    /// to be used as the counter; otherwise, a temporary global variable (in
    /// function scope) is created to be used as the counter.
    ///
    /// When the caller can prove the iteration count from the loop's own
    /// bounds (see DiffRequest::getLoopFacts), it passes that count here and
    /// the forward sweep stops counting altogether: no reset, no per-iteration
    /// increment, and -- for a nested loop -- no tape. The reverse loop then
    /// assigns the count to a plain function-scope variable on entry.
    class LoopCounter {
      clang::Expr *m_Ref = nullptr;
      clang::Expr *m_Pop = nullptr;
      clang::Expr *m_Push = nullptr;
      ReverseModeVisitor& m_RMV;
      clang::VarDecl* m_numRevIterations = nullptr;
      clang::Expr* m_TripCount = nullptr;

    public:
      LoopCounter(ReverseModeVisitor& RMV, clang::Expr* tripCount = nullptr,
                  clang::QualType countType = {});

      /// Returns true if the reverse sweep computes the iteration count from
      /// the loop bounds instead of reading a count the forward sweep kept.
      [[nodiscard]] bool isRecomputed() const { return m_TripCount; }

      /// Returns `counter = <trip count>`, the init of the reverse loop.
      /// Only valid when isRecomputed().
      [[nodiscard]] clang::Expr* getCounterInit() const {
        return m_RMV.BuildOp(clang::BinaryOperatorKind::BO_Assign, cloneRef(),
                             m_TripCount);
      }
      /// Returns `clad::push(_t, 0UL)` expression if clad tape is used
      /// for counter; otherwise, returns nullptr.
      clang::Expr* getPush() const { return m_Push; }

      /// Returns `clad::pop(_t)` expression if clad tape is used for
      /// for counter; otherwise, returns nullptr.
      clang::Expr* getPop() const { return m_Pop; }

      /// Returns reference to the last object of the clad tape if clad tape
      /// is used as the counter; otherwise returns reference to the counter
      /// variable. The reference is cloned on every read so the forward
      /// increment, reverse decrement and loop condition each own their
      /// counter DeclRefExpr node instead of sharing it.
      [[nodiscard]] clang::Expr* cloneRef() const {
        return m_RMV.CloneNode(m_Ref);
      }

      /// Returns counter post-increment expression (`counter++`), or nullptr
      /// when the count is recomputed and the forward sweep must not count.
      clang::Expr* getCounterIncrement() {
        if (isRecomputed())
          return nullptr;
        return m_RMV.BuildOp(clang::UnaryOperatorKind::UO_PostInc, cloneRef());
      }

      /// Returns counter post-decrement expression (`counter--`)
      clang::Expr* getCounterDecrement() {
        return m_RMV.BuildOp(clang::UnaryOperatorKind::UO_PostDec, cloneRef());
      }

      /// Returns `ConditionResult` object for the counter.
      clang::Sema::ConditionResult getCounterConditionResult() {
        return m_RMV.m_Sema.ActOnCondition(m_RMV.getCurrentScope(), noLoc,
                                           cloneRef(),
                                           clang::Sema::ConditionKind::Boolean);
      }

      /// Sets the number of reverse iterations to be executed.
      void setNumRevIterations(clang::VarDecl* numRevIterations) {
        m_numRevIterations = numRevIterations;
      }

      /// Returns the number of reverse iterations to be executed.
      clang::VarDecl* getNumRevIterations() const { return m_numRevIterations; }
    };

    /// Helper function to differentiate a loop body.
    ///
    ///\param[in] body body of the loop
    ///\param[in] loopCounter associated `LoopCounter` object of the loop.
    ///\param[in] condVarDifff derived statements of the condition
    /// variable, if any.
    ///\param[in] forLoopIncDiff derived statements of the `for` loop
    /// increment statement, if any.
    ///\param[in] isForLoop should be true if we are differentiating a `for`
    /// loop body; otherwise false.
    ///\param[in] loopLoc the location of the loop being differentiated.
    ///\returns {forward pass statements, reverse pass statements} for the loop
    /// body.
    StmtDiff DifferentiateLoopBody(
        const clang::Stmt* body, LoopCounter& loopCounter,
        clang::Stmt* condVarDifff = nullptr,
        clang::Stmt* forLoopIncDiff = nullptr, bool isForLoop = false,
        clang::SourceLocation loopLoc = clang::SourceLocation());

    StmtDiff DifferentiateCanonicalLoop(const clang::ForStmt* S);

    /// Handles `break`/`continue` inside a differentiated loop. It owns a
    /// control-flow tape recording which one fired in which iteration, so the
    /// reverse loop body -- wrapped in a switch over that tape -- replays
    /// exactly the statements the forward iteration executed. The members below
    /// serve this tape.
    ///
    /// One handler is pushed per enclosing loop or switch, so the top of the
    /// stack is the innermost construct a `break` binds to. A switch sets
    /// m_IsInvokedBySwitchStmt and leaves the tape unused -- its reverse is
    /// rebuilt from the stored condition instead (VisitSwitchStmt).
    ///
    /// Loop usage:
    ///
    /// ```cpp
    /// auto activeBreakContStmtHandler = PushBreakContStmtHandler();
    /// activeBreakContHandler->BeginCFSwitchStmtScope();
    /// ....
    /// Differentiate loop body, and save results in StmtDiff BodyDiff
    /// ...
    /// activeBreakContHandler->EndCFSwitchStmtScope();
    /// activeBreakContHandler->UpdateForwAndRevBlocks(bodyDiff);
    /// PopBreakContStmtHandler();
    /// ```
    class BreakContStmtHandler {
      /// Keeps track of all the created switch cases. It is required
      /// because we need to register all the switch cases later with the
      /// switch statement that will be used to manage the control flow in
      /// the reverse block.
      llvm::SmallVector<clang::SwitchCase*, 4> m_SwitchCases;

      /// `m_ControlFlowTape` tape keeps track of which `break`/`continue`
      /// statement was hit in which iteration.
      /// \note `m_ControlFlowTape` is only initialized if the body contains
      /// `continue` or `break` statement.
      std::unique_ptr<CladTapeResult> m_ControlFlowTape;

      /// Each `break` and `continue` statement is assigned a unique number,
      /// starting from 1, that is used as the case label corresponding to that `break`/`continue`
      /// statement. `m_CaseCounter` stores the value that was used for last
      /// `break`/`continue` statement.
      std::size_t m_CaseCounter = 0;

      ReverseModeVisitor& m_RMV;

      /// Builds and returns a literal expression of type `std::size_t` with
      /// `value` as value.
      clang::Expr* CreateSizeTLiteralExpr(std::size_t value);

      /// Initialise the `m_ControlFlowTape`.
      /// \note `m_ControlFlowTape` is not initialised in the constructor
      /// because it is only initialised if it is required. It is only required
      /// if body contains `break` or `continue` statement.
      void InitializeCFTape();

      /// Builds and returns `clad::push(tapeRef, value)` expression.
      clang::Expr* CreateCFTapePushExpr(std::size_t value);

    public:
      /// True when the innermost breakable construct is a source-level switch,
      /// whose `break`s are handled in VisitSwitchStmt rather than by the
      /// control-flow tape. Lets VisitBreakStmt pick the right handling.
      bool m_IsInvokedBySwitchStmt = false;

      /// The body of the loop this handles, or null for a switch.
      const clang::Stmt* m_LoopBody = nullptr;

      BreakContStmtHandler(ReverseModeVisitor& RMV, bool forSwitchStmt = false)
          : m_RMV(RMV), m_IsInvokedBySwitchStmt(forSwitchStmt) {}

      /// Begins control flow switch statement scope.
      /// Control flow switch statement is used to refer to the
      /// switch statement that manages the control flow of the reverse
      /// block.
      void BeginCFSwitchStmtScope() const;

      /// Ends control flow switch statement scope.
      void EndCFSwitchStmtScope() const;

      /// Builds and returns a switch case statement that corresponds
      /// to a `break` or `continue` statement and is registered in the
      /// control flow switch statement.
      clang::CaseStmt* GetNextCFCaseStmt();

      /// Builds and returns `clad::push(TapeRef, m_CurrentCounter)`
      /// expression, where `TapeRef` and `m_CurrentCounter` are replaced
      /// by their actual values respectively.
      clang::Stmt* CreateCFTapePushExprToCurrentCase();

      /// Builds and return `clad::back(TapeRef) != m_CaseCounter`
      /// expression, where `TapeRef` and `m_CaseCounter` are replaced
      /// by their actual values respectively
      clang::Expr* CreateCFTapeBackExprForCurrentCase();

      /// Does final modifications on forward and reverse blocks
      /// so that `break` and `continue` statements are handled
      /// accurately.
      void UpdateForwAndRevBlocks(StmtDiff& bodyDiff);
    };
    // Keeps track of active control flow switch statements.
    llvm::SmallVector<BreakContStmtHandler, 4> m_BreakContStmtHandlers;

    BreakContStmtHandler* GetActiveBreakContStmtHandler() {
      return &m_BreakContStmtHandlers.back();
    }
    BreakContStmtHandler* PushBreakContStmtHandler(bool forSwitchStmt = false) {
      m_BreakContStmtHandlers.emplace_back(*this, forSwitchStmt);
      return &m_BreakContStmtHandlers.back();
    }
    void PopBreakContStmtHandler() {
      m_BreakContStmtHandlers.pop_back();
    }

    /// Registers an external RMV source.
    ///
    /// Multiple external RMV source can be registered by calling this function
    /// multiple times.
    ///\param[in] source An external RMV source
    void AddExternalSource(ExternalRMVSource& source);

    clang::QualType GetLambdaDerivativeType(const clang::LambdaExpr* LE) {
      clang::FunctionDecl* FD = LE->getCallOperator();
      llvm::SmallVector<const clang::ValueDecl*, 4> diffParams{};
      for (const auto* param : FD->parameters())
        diffParams.push_back(param);

      clang::QualType baseTy =
          utils::GetDerivativeType(m_Sema, FD, DiffMode::pullback, diffParams,
                                   /*forCustomDerv=*/false,
                                   /*shouldUseRestoreTracker=*/false);
      if (LE->capture_size() == 0)
        return baseTy;
      clang::ASTContext& C = m_Sema.getASTContext();
      const auto* FPT = baseTy->castAs<clang::FunctionProtoType>();
      llvm::SmallVector<clang::QualType, 8> paramTypes(
          FPT->param_types().begin(), FPT->param_types().end());
      for (const clang::LambdaCapture& Capture : LE->captures()) {
        const auto* capVD =
            llvm::cast<clang::VarDecl>(Capture.getCapturedVar());
        clang::QualType valTy = utils::getNonConstType(
            capVD->getType().getNonReferenceType(), m_Sema);
        paramTypes.push_back(valTy);
        paramTypes.push_back(C.getPointerType(valTy));
      }
      return C.getFunctionType(FPT->getReturnType(), paramTypes,
                               FPT->getExtProtoInfo());
    }
    /// Builds the pullback lambda for LE
    clang::Expr* buildDerivedLambda(const clang::LambdaExpr* LE);
    /// Builds and returns the sequence of derived function parameters.
    void BuildParams(llvm::SmallVectorImpl<clang::ParmVarDecl*>& params,
                     const clang::LambdaExpr* LE = nullptr);

    void MarkDeclThreadPrivate(clang::VarDecl* decl);

    /// Stores data required for differentiating a switch statement.
    struct SwitchStmtInfo {
      /// The forward-pass case/default labels, in source order.
      llvm::SmallVector<clang::SwitchCase*, 16> cases;
      /// The stored switch condition (`_cond`), reused both as the reverse
      /// switch discriminator and by every case guard.
      clang::Expr* switchStmtCond = nullptr;
      clang::IfStmt* defaultIfBreakExpr = nullptr;
      /// Index into `cases` of the first label of the fall-through group not
      /// yet closed by a `break`.
      std::size_t groupStart = 0;
      /// The reverse switch's entry labels, built from the original case values
      /// rather than a control-flow tape counter.
      llvm::SmallVector<clang::SwitchCase*, 16> reverseEntryCases;
    };

    /// Maintains a stack of `SwitchStmtInfo`.
    llvm::SmallVector<SwitchStmtInfo, 4> m_SwitchStmtsData;

    SwitchStmtInfo* GetActiveSwitchStmtInfo() {
      return &m_SwitchStmtsData.back();
    }

    SwitchStmtInfo* PushSwitchStmtInfo() {
      m_SwitchStmtsData.emplace_back();
      return &m_SwitchStmtsData.back();
    }

    void PopSwitchStmtInfo() { m_SwitchStmtsData.pop_back(); }

    /// Closes the currently open fall-through group `cases[groupStart..)`:
    /// builds its reverse-switch entry from the group's original case labels,
    /// registers them in `reverseEntryCases`, advances `groupStart`, and
    /// returns the label chain to prepend before the group's adjoint replay.
    clang::Stmt* CloseReverseSwitchCaseGroup(SwitchStmtInfo& SSData);

    /// Differentiates \p Sub, the statement a case label of the original
    /// labels, and labels its forward code with \p SC. The label takes the
    /// first of the statements that code is made of and the rest follow it,
    /// so a value stored before the statement is stored before it runs.
    void DifferentiateSwitchCaseBody(clang::SwitchCase* SC,
                                     const clang::Stmt* Sub);

  private:
    // When differentiating ArrayInitLoopExpr, we need to replace
    // ArrayInitIndexExpr with real indices. We need to both add and pop them in
    // the right order, so we use std::queue. For example, for `arr[i][j]`, we
    // add `i` first, then `j`, and then pop them in the same order to generate
    // the subscript expr.
    std::queue<clang::VarDecl*> m_ArrayInitLoopIdx;

    // FIXME: This variable is used to track
    // whether we're currently visiting an init of a var decl.
    // This is only necessary because we don't create constructors
    // explicitly, instead we create a ParenListExpr and expect clang to
    // build the constructor. However, this only works as var decl inits. In
    // other cases, we have to use InitListExpr and change the constructor
    // style. Remove this once we generate constructors explicitly.
    bool m_TrackVarDeclConstructor = false;

    /// The two expressions a counted loop's reverse sweep needs. What the
    /// loop *is* -- its index, its bounds, whether they hold still -- belongs
    /// to the request, not here; this is only what had to be built from it.
    struct CountedLoopCode {
      /// The iterations the loop performs, as an expression the reverse sweep
      /// can evaluate on entry. Null when that could not be proven, in which
      /// case the forward sweep has to count them.
      clang::Expr* TripCount = nullptr;
      /// The type TripCount and the counter that holds it are declared with.
      clang::QualType CountType;
      /// What the induction variable holds once the loop has exited.
      clang::Expr* IndVarEnd = nullptr;
    };

    /// Recognises the counted loop -- an integer variable stepped by one from
    /// a stable initial value while it stays below a stable bound, with no
    /// early exit -- and nothing else.
    CountedLoopCode BuildCountedLoop(const LoopFacts& F);

    /// The loop index whose value the forward sweep need not save before
    /// overwriting it. A member because the statement that would save it is
    /// differentiated several calls down, with no parameter of its own to
    /// carry this; set only while that one statement is being visited.
    const clang::VarDecl* m_UnsavedLoopIndex = nullptr;

    /// Passes as zero the arguments of a pullback, in \p Reverse, for
    /// parameters its TBR summary says it does not read, and pushes a
    /// ValueAndPushforward whose pushforward \p Reverse then does not read
    /// without it, in \p Forward.
    void narrowRecords(clang::Stmt* Forward, clang::Stmt* Reverse);
    /// Puts \p E as argument \p I of \p CE, initializing the parameter.
    void replaceArg(clang::CallExpr* CE, unsigned I, clang::Expr* E);
  };
} // end namespace clad

#endif // CLAD_REVERSE_MODE_VISITOR_H
