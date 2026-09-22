// This file contains utility functions which do not belong anywhere else

#ifndef CLAD_UTILS_CLADUTILS_H
#define CLAD_UTILS_CLADUTILS_H

#include "DiffMode.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclarationName.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/Type.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Sema/Ownership.h"
#include "clang/Sema/Sema.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>

namespace clang {
  class ASTContext;
  class FunctionDecl;
  class StringLiteral;
}

namespace clad {
/// A message clad emits; see Diagnostics.h, which the sites that name one
/// include. Named here so that every reader of this header does not have to
/// read the list.
enum class CladDiag : std::uint16_t;
namespace utils {
/// If `FD` is an overloaded operator, returns a name, unique for
/// each operator, that can be used to create valid C++ identifiers.
/// Otherwise if `FD` is an ordinary function, returns the name of the
/// function `FD`.
std::string ComputeEffectiveFnName(const clang::FunctionDecl* FD);

// Unwraps S to a single statement if it's a compound statement only
// containing 1 statement.
clang::Stmt* unwrapIfSingleStmt(clang::Stmt* S);

/// Creates and returns a compound statement having statements as follows:
/// {`S`, all the statement of `initial` in sequence}
clang::CompoundStmt* PrependAndCreateCompoundStmt(clang::ASTContext& C,
                                                  clang::Stmt* initial,
                                                  clang::Stmt* S);

/// Creates and returns a compound statement having statements as follows:
/// {all the statements of `initial` in sequence, `S`}
clang::CompoundStmt* AppendAndCreateCompoundStmt(clang::ASTContext& C,
                                                 clang::Stmt* initial,
                                                 clang::Stmt* S);

/// Emits the message Analyses.td describes under this name, at its own
/// severity. The placeholders are filled in by the caller, as with the
/// literal form below.
clang::Sema::SemaDiagnosticBuilder diag(clang::Sema& S, CladDiag D,
                                        clang::SourceLocation Loc);

template <std::size_t N>
clang::Sema::SemaDiagnosticBuilder diag(
    clang::Sema& S, clang::DiagnosticsEngine::Level Level,
    clang::SourceLocation Loc,
    // Bound to the literal itself, which is what lets the checks below read
    // its length and its last character at compile time.
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-c-arrays,modernize-avoid-c-arrays)
    const char (&Format)[N]) {
  static_assert(N > 1, "Diagnostic format string must not be empty");
  assert(!std::isupper(Format[0]) && "Diagnostics start with lower case!");
  assert((std::isalpha(Format[N - 2]) || Format[N - 2] == ')' ||
          Format[N - 2] == '\'' || std::isdigit(Format[N - 2])) &&
         "Diagnostics end with no punctuation!");
  unsigned DiagID = S.Diags.getCustomDiagID(Level, Format);
  clang::Sema::SemaDiagnosticBuilder B = S.Diag(Loc, DiagID);
  return B;
}

    /// Creates nested name specifier associated with declaration context
    /// argument `DC`.
    ///
    /// For example, given a structure defined as,
    /// namespace A {
    /// namespace B {
    ///   struct SomeStruct {};
    /// }
    /// }
    ///
    /// Passing `SomeStruct` as declaration context will create
    /// nested name specifier of the form `A::B::struct SomeClass::`, with a
    /// leading pair of colons, or
    /// `A::B::struct SomeClass::` depending on if `addGlobalNS` is true or
    /// false in the `CXXScopeSpec` argument `CSS`.
    ///
    /// \note Currently only namespace and class/struct nested name specifiers
    /// are supported.
    ///
    /// \param[in] semaRef the Sema to build the specifier with.
    /// \param[in] DC
    /// \param[out] CSS
    /// \param[in] addGlobalNS if true, then the global namespace specifier will
    /// be added as well.
    void BuildNNS(clang::Sema& semaRef, clang::DeclContext* DC,
                  clang::CXXScopeSpec& CSS, bool addGlobalNS = false);

    /// The context to look up the custom derivative of a call in: that of the
    /// declaration the call found, or, for a block-scope using-declaration,
    /// that of the declaration it names.
    const clang::DeclContext*
    GetCustomDerivativeLookupContext(const clang::Decl* Found);
    /// Finds declaration context associated with the DC1::DC2, but doesn't
    /// replicate the common part of the declaration contexts.
    /// For example, consider DC1 corresponds to the following declaration
    /// context:
    ///
    /// ```
    /// namespace custom_derivatives {}
    /// ```
    ///
    /// and DC2 corresponds to the following declaration context:
    /// ```
    /// namespace custom_derivatives {
    ///   namespace A {
    ///     namespace B {}
    ///   }
    /// }
    /// ```
    /// then the function returns declartion context that correponds to
    /// `custom_derivatives::A::B::`
    ///
    /// \param semaRef
    /// \param[in] DC1
    /// \param[in] DC2
    /// \returns found declaration context corresponding to `DC1::DC2`, if no
    /// such declaration context is found, then returns `nullptr`.
    clang::DeclContext* FindDeclContext(clang::Sema& semaRef,
                                        clang::DeclContext* DC1,
                                        const clang::DeclContext* DC2);

    /// Finds the qualified name `name` in the declaration context `DC`.
    ///
    /// \param[in] name
    /// \param[in] S
    /// \param[in] DC
    /// \returns lookup result.
    clang::LookupResult LookupQualifiedName(llvm::StringRef name,
                                            clang::Sema& S,
                                            clang::DeclContext* DC = nullptr);

    /// Resolve a function lookup expression or a direct function reference.
    /// Return null when no usable overload exists for the arguments.
    clang::FunctionDecl*
    ResolveOverload(clang::Sema& S, clang::Expr* lookup,
                    llvm::MutableArrayRef<clang::Expr*> args);

    /// Finds namespace `namespc` under the declaration context `DC` or the
    /// translation unit declaration if `DC` is null.
    ///
    /// \param S
    /// \param namespc
    /// \param shouldExist If true, then asserts that the specified namespace
    /// is found.
    /// \param DC
    clang::NamespaceDecl* LookupNSD(clang::Sema& S, llvm::StringRef namespc,
                                    bool shouldExist,
                                    clang::DeclContext* DC = nullptr);

    /// Creates a `StringLiteral` node to represent string literal
    /// "`str`".
    ///
    ///\param C reference to `ASTContext` object.
    ///\param[in] str string literal to create.
    clang::StringLiteral* CreateStringLiteral(clang::ASTContext& C,
                                              llvm::StringRef str);

    /// Returns true if `QT` is Array or Pointer Type, otherwise returns false.
    bool isArrayOrPointerType(clang::QualType QT);

    /// Returns true if A and B are the same parameter, otherwise returns false.
    bool IsSameParam(const clang::ValueDecl* A, const clang::ValueDecl* B);

    /// \returns whether a hessian of \p FD can be assembled from
    /// hessian-vector products rather than derived once per direction.
    ///
    /// The vector-product wrapper hands the pushforward its tangents and the
    /// pullback its adjoints by position, so it needs the generated shape of
    /// one tangent per parameter and nothing else in between. An instance
    /// method also carries `this` and its adjoint, which the hessian matrix
    /// has no place for. Both the planner and the hessian visitor ask this,
    /// so that the derivatives the planner schedules are the ones the visitor
    /// goes looking for.
    bool canUseHessianVectorProducts(const clang::FunctionDecl* FD);

    /// Returns true if `T` is auto or auto* type, otherwise returns false.
    bool IsAutoOrAutoPtrType(clang::QualType T);

    clang::DeclarationNameInfo BuildDeclarationNameInfo(clang::Sema& S,
                                                        llvm::StringRef name);

    /// Checks if a set of overloads has one that matches the required type.
    ///
    ///\param[in] S reference to `Sema`
    ///\param[in] FnTy required type
    ///\param[in] Overloads set of overloads
    ///\param[in] FailedCandidates set for accumulating failed overload
    /// candidates
    clang::Expr*
    MatchOverloadType(clang::Sema& S, clang::QualType FnTy,
                      clang::LookupResult& Overloads,
                      clang::TemplateSpecCandidateSet& FailedCandidates);

    /// Produces note-diagnostics about type mismatches between user-provided
    /// functions and the required signature.
    ///
    ///\param[in] S reference to `Sema`
    ///\param[in] FnTy required type
    ///\param[in] Overloads set of overloads
    void DiagnoseSignatureMismatch(clang::Sema& S, clang::QualType FnTy,
                                   const clang::LookupResult& Overloads);

    /// Returns true if the function has only real non-reference parameters and
    /// returns a real number. A variadic function counts unless the call \p CE
    /// passes something past its parameters: numerical_diff, like a
    /// pushforward, calls it through them, and would drop the rest. A null CE
    /// asks about the function, for its declared parameters.
    bool IsRealFunction(const clang::FunctionDecl* FD,
                        const clang::CallExpr* CE);

    /// The function the numerical-diff fallback passes as a pointer to
    /// differentiate \p FD: FD itself, or, for a builtin whose address cannot
    /// be taken, the library function it stands for (`exp` for
    /// `__builtin_exp`). Null when there is none, or FD is not a real
    /// function for the call \p CE (see IsRealFunction).
    const clang::FunctionDecl* GetNumDiffTarget(clang::Sema& S,
                                                const clang::FunctionDecl* FD,
                                                const clang::CallExpr* CE);

    /// Returns true if `arg` is an argument passed by reference or is of
    /// pointer/array type.
    ///
    /// \note Please note that this function returns false for temporary
    /// expressions.
    bool IsReferenceOrPointerArg(const clang::Expr* arg);

    /// Returns true if `T1` and `T2` have same cononical type; otherwise
    /// returns false.
    bool isSameCanonicalType(clang::QualType T1, clang::QualType T2);

    /// Builds `base->member` expression or `base.member` expression depending
    /// on if the `base` is of pointer type or not.
    clang::MemberExpr* BuildMemberExpr(clang::Sema& semaRef, clang::Scope* S,
                                       clang::Expr* base,
                                       llvm::StringRef memberName);

    /// Returns a valid `SourceLocation` to be used in places where clang
    /// requires a valid `SourceLocation`.
    clang::SourceLocation GetValidSLoc(clang::Sema& semaRef);

    /// Given an expression `E`, this function builds and returns the expression
    /// `(E)`.
    clang::ParenExpr* BuildParenExpr(clang::Sema& semaRef, clang::Expr* E);

    /// Returns `base` wrapped in a `ParenExpr` if it needs parentheses to be
    /// printed as the base of a member access, e.g. `(*p).x`; otherwise
    /// returns `base`.
    clang::Expr* ParenthesizeMemberBase(clang::Sema& semaRef,
                                        clang::Expr* base);

    /// Returns `IdentifierInfo` that represents the value in the `identifier`
    /// parameter.
    clang::IdentifierInfo* GetIdentifierInfo(clang::Sema& semaRef,
                                             llvm::StringRef identifier);

    /// Builds parameter variable declaration.
    ///
    /// This function is just a convenient routine that internally calls
    /// `clang::ParmVarDecl::Create`.
    ///
    /// \note `TSI` parameter only needs to be provided if the type should be
    /// represented exactly how it was represented in the source code.
    clang::ParmVarDecl*
    BuildParmVarDecl(clang::Sema& semaRef, clang::DeclContext* DC,
                     clang::IdentifierInfo* II, clang::QualType T,
                     clang::StorageClass SC = clang::StorageClass::SC_None,
                     clang::Expr* defArg = nullptr,
                     clang::TypeSourceInfo* TSI = nullptr,
                     clang::SourceLocation Loc = clang::SourceLocation());

    /// Attaches \p params to \p FD and tells each one where it sits.
    ///
    /// A hand-built ParmVarDecl keeps scope index 0 until told otherwise, and
    /// setParams does not tell it. Codegen assigns arguments by position and
    /// never reads the index, but constant evaluation keys a parameter's
    /// storage on it -- see CallRef::getOrigParam in clang's ExprConstant.cpp,
    /// which maps a parameter through OrigCallee->getParamDecl(index). Leave
    /// them all at 0 and they share the first parameter's slot, so the
    /// derivative is right at run time and reads every argument as the first
    /// one at compile time. See #2181.
    void SetParams(clang::FunctionDecl* FD,
                   llvm::ArrayRef<clang::ParmVarDecl*> params);

    /// If `T` represents an array or a pointer type then returns the
    /// corresponding array element or the pointee type. If `T` is a reference
    /// type then return the corresponding non-reference type. Otherwise, if `T`
    /// is neither an array nor a pointer type, then simply returns `T`.
    clang::QualType GetValueType(clang::QualType T);

    /// Returns the same type as GetValueType but without const qualifier.
    clang::QualType GetNonConstValueType(clang::QualType T);

    /// The unsigned integer type that holds every value of the integer type
    /// `T`, after integral promotion: `T` itself, as written, when unsigned --
    /// size_t stays size_t -- and its unsigned counterpart otherwise.
    /// References and qualifiers are dropped.
    clang::QualType getUnsignedType(clang::QualType T,
                                    const clang::ASTContext& C);

    /// The spelling of `T` closest to how it was written that code in `Where`
    /// can name: `T` itself, or the first of its single-step desugarings that
    /// is nameable there, or `T` unchanged when none is. The parts of a
    /// pointer or function type are spelled the same way. Not the
    /// canonical type: a public typedef of a private class is nameable while
    /// the class it names is not.
    clang::QualType getSpellableType(clang::QualType T,
                                     const clang::DeclContext* Where,
                                     const clang::ASTContext& C);

    clang::QualType getNonConstType(clang::QualType T, clang::Sema& S);

    /// The lambda \p VD is initialized with, through the cleanups and
    /// conversions around it -- a lambda capturing an object with a
    /// non-trivial destructor is wrapped -- or null.
    const clang::LambdaExpr* getLambdaInit(const clang::VarDecl* VD);

    /// A reference to what \p R found, qualified by \p SS and followed by
    /// \p TemplateArgs when given. Null when Sema rejects it.
    clang::Expr* BuildDeclarationNameExpr(
        clang::Sema& S, const clang::CXXScopeSpec& SS, clang::LookupResult& R,
        bool ADL = false,
        const clang::TemplateArgumentListInfo* TemplateArgs = nullptr);

    /// Returns true if `FD` is a class static method; otherwise returns
    /// false.
    bool IsStaticMethod(const clang::FunctionDecl* FD);

    bool IsCladValueAndPushforwardType(clang::QualType T);

    /// If `T` is a `clad::pullback_state\<Payload\>` specialization, returns
    /// its `Payload` argument; otherwise returns a null `QualType`. Used to
    /// thread the payload a custom `reverse_forw` returns into its matching
    /// `pullback`, and to diagnose a mismatched pullback signature.
    clang::QualType GetPullbackStatePayload(clang::QualType T);

    /// Returns a valid `SourceRange` to be used in places where clang
    /// requires a valid `SourceRange`.
    clang::SourceRange GetValidSRange(clang::Sema& semaRef);

    /// Builds and returns `new` expression.
    ///
    /// This function is just a convenient routine that internally calls
    /// `clang::Sema::BuildCXXNew`.
    clang::CXXNewExpr* BuildCXXNewExpr(clang::Sema& semaRef,
                                       clang::QualType qType,
                                       clang::Expr* arraySize,
                                       clang::Expr* initializer,
                                       clang::TypeSourceInfo* TSI = nullptr,
                                       clang::MultiExprArg ArgExprs = {});

    /// Builds a static cast to RValue expression for the expression `E`.
    ///
    /// If type of `E` is `T`. Then this function effectively creates:
    // ```
    // static_cast<T&&>(E)
    // ```
    clang::Expr* BuildStaticCastToRValue(clang::Sema& semaRef, clang::Expr* E);
    /// The member \p Name of \p Base, a clad::ValueAndPushforward or
    /// clad::ValueAndAdjoint: an xvalue when declared as an rvalue reference,
    /// as the call that returned it was.
    clang::Expr* BuildResultMember(clang::Sema& S, clang::Scope* Sc,
                                   clang::Expr* Base, llvm::StringRef Name);

    /// Returns true if expression `E` is PRValue or XValue.
    bool IsRValue(const clang::Expr* E);

    /// Append statements from `S` to `block`.
    ///
    /// If `S` is a compound statement, then each individual statement is
    /// is appended to `block`.
    /// If `S` is any other statement, then it is appended to `block`.
    /// If `S` is `null`, then nothing happens.
    void AppendIndividualStmts(llvm::SmallVectorImpl<clang::Stmt*>& block,
                               clang::Stmt* S);
    /// Builds a nested member expression that consist of base expression
    /// specified by `base` argument and data members specified in `fields`
    /// argument in the original sequence.
    ///
    /// For example, if `base` represents `b` -- an expression of a record type,
    /// and `fields` is the sequence {'mem1', 'mem2', 'mem3'}, then the function
    /// builds and returns the following expression:
    /// ```
    /// b.mem1.mem2.mem3
    /// ```
    clang::MemberExpr*
    BuildMemberExpr(clang::Sema& semaRef, clang::Scope* S, clang::Expr* base,
                    llvm::ArrayRef<llvm::StringRef> fields);

    /// Returns true if member expression path specified by `fields` is correct;
    /// otherwise returns false.
    ///
    /// For example, if `base` represents `b` -- an expression of a record type,
    /// and `fields` is the sequence {'mem1', 'mem2', 'mem3'}, then the function
    /// returns true if `b.mem1.mem2.mem3` is a valid data member reference
    /// expression, otherwise returns false.
    ///
    /// \note This function returns true if `fields` is an empty sequence.
    bool IsValidMemExprPath(clang::Sema& semaRef, clang::RecordDecl* RD,
                     llvm::ArrayRef<llvm::StringRef> fields);

    /// Perform lookup for data member with name `name`. If lookup finds a
    /// declaration, then return the field declaration; otherwise returns
    /// `nullptr`.
    clang::FieldDecl* LookupDataMember(clang::Sema& semaRef,
                                       clang::RecordDecl* RD,
                                       llvm::StringRef name);

    /// Computes the type of a data member of the record specified by `RD`
    /// and nested fields specified in `fields` argument.
    /// For example, if `RD` represents `std::pair<std::pair<std::complex,
    /// double>, std::pair<double, double>`, and `fields` is the sequence
    /// {'first', 'first'}, then the corresponding data member is
    // of type `std::complex`.
    clang::QualType
    ComputeMemExprPathType(clang::Sema& semaRef, clang::RecordDecl* RD,
                           llvm::ArrayRef<llvm::StringRef> fields);

    /// Instantiate clad::class\<TemplateArgs\> type
    ///
    /// \param[in] S the Sema to build the type with.
    /// \param[in] CladClassDecl the decl of the class that is going to be used
    /// in the creation of the type.
    /// \param[in] TemplateArgs an array of template arguments.
    /// \returns The created type clad::class\<TemplateArgs\>
    clang::QualType
    InstantiateTemplate(clang::Sema& S, clang::TemplateDecl* CladClassDecl,
                        llvm::ArrayRef<clang::QualType> TemplateArgs);
    clang::QualType InstantiateTemplate(clang::Sema& S,
                                        clang::TemplateDecl* CladClassDecl,
                                        clang::TemplateArgumentListInfo& TLI);
    /// Builds the QualType of the derivative to be generated.
    ///
    /// \param[in] S the Sema to build the type with.
    /// \param[in] FD the function whose derivative is being typed.
    /// \param[in] mode the differentiation mode the derivative is for.
    /// \param[in] diffParams the parameters being differentiated with respect
    /// to.
    /// \param[in] forCustomDerv If true, turns member functions into regular
    /// functions by moving the base to the parameters.
    /// \param[in] shouldUseRestoreTracker whether the derivative takes a
    /// trailing restore tracker.
    /// \param[in] isForErrorEstimation whether the derivative also carries the
    /// floating-point error estimate.
    clang::QualType GetDerivativeType(
        clang::Sema& S, const clang::FunctionDecl* FD, DiffMode mode,
        llvm::ArrayRef<const clang::ValueDecl*> diffParams,
        bool forCustomDerv = false, bool shouldUseRestoreTracker = false,
        bool isForErrorEstimation = false);
    /// Find declaration of clad::class templated type
    ///
    /// \param[in] S the Sema to look the name up in.
    /// \param[in] ClassName name of the class to be found
    /// \returns The declaration of the class with the name ClassName
    clang::TemplateDecl*
    LookupTemplateDeclInCladNamespace(clang::Sema& S,
                                      llvm::StringRef ClassName);

    /// Remove only likelihood hints. Semantic statement attributes remain.
    const clang::Stmt* SkipLikelihoodHints(const clang::Stmt* S);

    /// Appends to \p Parts the statements \p S stands for: `L, R;` is `L; R;`,
    /// since L is evaluated whole before R and neither value is used. Any other
    /// statement is appended as it is.
    void SplitCommaStmt(const clang::Stmt* S,
                        llvm::SmallVectorImpl<const clang::Stmt*>& Parts);

    bool hasNonDifferentiableAttribute(const clang::Decl* D);

    bool hasNonDifferentiableAttribute(const clang::Expr* E);

    /// Returns true if \p RD is marked non-differentiable (opaque) by a
    /// clad::custom_derivatives::nondifferentiable(clad::Tag\<T\>) declaration:
    /// clad must not clone its member bodies to synthesize a derivative. The
    /// built-in standard-library markers live in STLBuiltins.h; users extend
    /// the set by declaring their own.
    bool isNonDifferentiableType(clang::Sema& S,
                                 const clang::CXXRecordDecl* RD);

    /// Whether a type explicitly opts out of saving its pre-call value when
    /// passed through a mutable reference. The marker may be on the type or
    /// its clad::Tag specialization.
    bool hasNoPrimalTapeAttribute(clang::Sema& S,
                                  const clang::CXXRecordDecl* RD);

    /// Returns true if the type \p CE fundamentally operates on -- the object
    /// of a member call, or the first argument of a free operator (`os << x`)
    /// -- is non-differentiable (Tag-aware, so it honors clad::Tag\<T\>
    /// markers). Deliberately narrower than
    /// hasNonDifferentiableAttribute(Expr): it looks only at the operated-on
    /// type, so a differentiable call that merely passes a marked value is
    /// unaffected. Callers use it to skip the call outright (an early return)
    /// rather than to set the weaker nonDiff flag, which in reverse mode would
    /// still schedule a pullback and descend into the type's machinery.
    bool callOperatesOnNonDifferentiableType(clang::Sema& S,
                                             const clang::CallExpr* CE);

    /// Collects every DeclRefExpr, MemberExpr, ArraySubscriptExpr in an
    /// assignment operator or a ternary if operator. This is useful to when we
    /// need to decide what needs to be stored on tape in reverse mode.
    void GetInnermostReturnExpr(const clang::Expr* E,
                                llvm::SmallVectorImpl<clang::Expr*>& Exprs);

    void
    getRecordDeclFields(const clang::RecordDecl* RD,
                        llvm::SmallVectorImpl<const clang::FieldDecl*>& fields);

    clang::Expr* getZeroInit(clang::QualType T, clang::Sema& S);

    bool ContainsFunctionCalls(const clang::Stmt* E);

    /// Find namespace clad declaration.
    clang::NamespaceDecl* GetCladNamespace(clang::Sema& S);

    /// Look up an entity in the clad namespace. The result may be empty.
    clang::LookupResult tryLookupCladMethod(clang::Sema& S,
                                            llvm::StringRef name);
    /// Create clad::array\<T\> type.
    clang::QualType GetCladArrayOfType(clang::Sema& S, clang::QualType T);
    /// Create clad::matrix\<T\> type.
    clang::QualType GetCladMatrixOfType(clang::Sema& S, clang::QualType T);
    /// Create clad::array_ref\<T\> type.
    clang::QualType GetCladArrayRefOfType(clang::Sema& S, clang::QualType T);
    /// Returns type clad::Tag\<T\>
    clang::QualType GetCladTagOfType(clang::Sema& S, clang::QualType T);
    /// Builds a value-initialized temporary of type `T`, i.e. `T()`.
    clang::Expr* BuildDefaultConstructExpr(clang::Sema& S, clang::QualType T);

    /// Returns type clad::Tag\<T\>()
    clang::Expr* GetCladTagExpr(clang::Sema& S, clang::QualType T);

    /// Whether a derivative of \p Mode is one clad calls from another
    /// derivative, and so takes the template tags of its function.
    bool TakesTemplateTags(DiffMode Mode);
    /// The `self` parameter of \p Derivative, the derivative of the member
    /// function \p Primal, or null. A derivative of a member that is a free
    /// function takes the object first, as `self`, instead of using `this`.
    clang::ParmVarDecl* GetSelfParam(clang::FunctionDecl* Derivative,
                                     const clang::FunctionDecl* Primal);
    /// The tags a called derivative of \p FD takes first, one for each
    /// template argument of FD that a call does not deduce: clad::Tag\<T\>
    /// for a type, std::integral_constant\<T, V\> for a value, as
    /// std::in_place_type_t and std::in_place_index_t carry them. The
    /// derivatives of pick\<0\> and pick\<1\> are not templates; the tags
    /// tell them apart. An argument that is its parameter's default, such as
    /// an enable_if parameter, is not part of the call and takes no tag.
    /// \returns false if an argument has no tag yet: a template template
    /// argument.
    bool GetTemplateTagTypes(clang::Sema& S, const clang::FunctionDecl* FD,
                             llvm::SmallVectorImpl<clang::QualType>& Tags);
    /// The template arguments a call to the specialization \p FD names it with:
    /// all up to the last one that is neither defaulted nor deduced, as in
    /// clad::one_hot_vector<double>(...). A deducible argument counts as
    /// deduced only if \p CallArgs, read back as source, deduce it without
    /// conflict: `maxOf<double>(1, x)` names its argument.
    llvm::ArrayRef<clang::TemplateArgument>
    GetWrittenTemplateArgs(clang::Sema& S, const clang::FunctionDecl* FD,
                           llvm::ArrayRef<clang::Expr*> CallArgs = {});
    /// Adds \p Args to \p TALI, the elements of a pack one by one.
    void AddTemplateArgs(clang::Sema& S,
                         llvm::ArrayRef<clang::TemplateArgument> Args,
                         clang::TemplateArgumentListInfo& TALI);

    clang::QualType GetParameterDerivativeType(clang::Sema& S, DiffMode Mode,
                                               clang::QualType Type);

    clang::QualType GetRestoreTrackerType(clang::Sema& S);

    void SetSwitchCaseSubStmt(clang::SwitchCase* SC, clang::Stmt* subStmt);

    bool IsZeroOrNullValue(const clang::Expr* E);

    /// Like IsZeroOrNullValue(E), but also folds \p E as a constant
    /// expression, so that a reference to a `const` variable initialized to
    /// zero -- the shape a tangent takes once it has been bound to a
    /// declaration -- is recognized as zero too.
    bool IsZeroOrNullValue(const clang::Expr* E, const clang::ASTContext& C);

    bool IsMemoryDeallocationFunction(const clang::FunctionDecl* FD);

    /// Returns true if QT is a non-const reference type.
    bool isNonConstReferenceType(clang::QualType QT);

    /// Collects the parameters \p FD writes a result through: non-const lvalue
    /// references to a real type. A function returning void has nowhere else
    /// to put a result, so in forward mode these are what the derivative has
    /// to hand back. Pointers are deliberately not counted -- how many
    /// elements one addresses is not something the signature says.
    void CollectOutputParams(
        const clang::FunctionDecl* FD,
        llvm::SmallVectorImpl<const clang::ParmVarDecl*>& outputParams);

    /// Whether a forward derivative of \p FD may hand back the tangent of an
    /// output parameter rather than returning void.
    ///
    /// The answer has to be the same here and in
    /// ExtractDerivedFnTraitsForwMode, which decides the derivative's type
    /// from the header side; where the two disagree CladFunction::execute
    /// calls through a type whose return it has wrong, and reads a register
    /// nothing wrote. That rules out instance member functions, whose
    /// derivative the traits describe through a member pointer type with no
    /// room for a changed return type. A static member function is addressed
    /// as a plain function pointer, takes the free-function path in the
    /// traits, and so belongs here.
    bool CanReturnOutputTangent(const clang::FunctionDecl* FD);

    bool isCopyable(const clang::CXXRecordDecl* RD);
    /// Whether a copy of an object of type \p T holds everything a function
    /// can change through a reference to it: \p T reaches no other memory.
    bool reachesNoOtherMemory(const clang::ASTContext& C, clang::QualType T);
    /// Whether \p RD declares a const operator[] that returns a reference.
    /// The standard containers follow this convention: such an operator[]
    /// returns an element and does not modify the container. std::map, whose
    /// operator[] inserts, has no const operator[].
    bool hasElementAccessor(const clang::CXXRecordDecl* RD);
    /// Whether \p MD only returns a reference to an element of a member array
    /// of its object, or to a member of it, chosen by integral arguments. It
    /// reads no other memory and writes nothing but its own parameters and
    /// locals, like `T& operator()(int i, int j) { return m_a[i + j * N]; }`.
    /// A call to it refers to the same element every time it is evaluated.
    bool isPureElementAccessor(const clang::CXXMethodDecl* MD);
    /// Whether \p RD is classified as a contiguous container: whether
    /// clad::contiguous_container_check<RD>::value is true. Instantiating it
    /// checks a type classified so against what clad relies on.
    bool isClassifiedContiguous(clang::Sema& S, const clang::CXXRecordDecl* RD);
    /// Whether \p E is `v[i]` on a class with an element accessor, or a call
    /// to a pure element accessor such as `m(i, j)` or `m.at(i)`, where the
    /// object and the indices have no side effects. Such an expression refers
    /// to the same element every time it is evaluated, like an array subscript.
    bool isPureElementAccess(const clang::Expr* E, const clang::ASTContext& C);
    /// The object the method call \p CE is made on, with its other arguments
    /// in \p Args: `m` and `i` in both `m.at(i)` and `m[i]`. Null if \p CE
    /// does not call a method.
    const clang::Expr*
    splitMethodCall(const clang::CallExpr* CE,
                    llvm::ArrayRef<const clang::Expr*>& Args);

    /// True if RD is ``std::thread`` (not ``std::jthread``).
    bool isStdThreadLike(const clang::CXXRecordDecl* RD);

    /// True if QT (ignoring refs/cv) is ``std::reference_wrapper``.
    bool isStdReferenceWrapper(clang::QualType QT);

    /// Resolves the callable expression passed as the first argument of a
    /// ``std::thread`` constructor to a FunctionDecl (free function or the
    /// unique ``operator()`` of a class/functor). Returns nullptr when the
    /// callable cannot be resolved uniquely.
    const clang::FunctionDecl* resolveThreadCallable(clang::Sema& SemaRef,
                                                     const clang::Expr* E);

    bool exprDependsOnVarDecl(const clang::Expr* E, const clang::VarDecl* VD);

    bool isLinearConstructor(const clang::CXXConstructorDecl* CD,
                             const clang::ASTContext& C);

    /// Whether \p CE destroys an object without running any code: a pseudo
    /// destructor call on a scalar, or a call to a trivial destructor.
    bool isNoOpDestructorCall(const clang::CallExpr* CE);

    /// Whether \p CE takes the address of its argument, as `&` does but
    /// without calling an overloaded `operator&`: std::addressof or
    /// __builtin_addressof.
    bool isAddressOfCall(const clang::CallExpr* CE);

    /// Returns true if the reverse-forward propagator for constructor \p CD is
    /// structurally elidable -- clad need not synthesize one because the plain
    /// construction plus the normal member-wise adjoint handling already covers
    /// it. This holds for a trivial copy/move constructor (a shallow share of
    /// pointer/handle members), an aggregate, and a memberwise zero-or-copy
    /// initializer. A non-trivial constructor can additionally opt in with the
    /// CLAD_ELIDABLE_REVERSE_FORW attribute on its custom reverse_forw (see
    /// hasElidableReverseForwAttribute) -- both paths are combined where the
    /// propagator is consumed.
    bool constructorReverseForwIsElidable(const clang::CXXConstructorDecl* CD,
                                          const clang::ASTContext& C);

    /// Returns true if T allows to edit any memory.
    bool isMemoryType(clang::QualType T);
    /// Whether `T{}` compiles, as Sema decides it.
    bool isValueInitializable(clang::Sema& S, clang::QualType T);
    /// Returns true if a function returning T must return its adjoint too.
    bool returnsAdjoint(clang::QualType T);

    /// Resolve clad::zero_like(value), returning null without diagnostics
    /// when no usable overload returns the primal type by value.
    clang::FunctionDecl* LookupCladZeroLike(clang::Sema& S, clang::Expr* value);

    /// \returns true if differentiating a call to \p FDecl needs a
    /// `reverse_forw` (``returnsAdjoint`` return, ``reference_wrapper``, or a
    /// const-ref accessor that still needs a non-const adjoint channel).
    bool needsReverseForw(const clang::FunctionDecl* FDecl);

    bool hasMemoryTypeParams(const clang::FunctionDecl* FD);

    /// Whether FD writes into a record argument that owns memory, whose adjoint
    /// only its reverse_forw can shape.
    bool allocatesIntoRecordParam(const clang::FunctionDecl* FD);

    bool shouldUseRestoreTracker(const clang::FunctionDecl* FD);
    /// Returns true when E designates storage with automatic storage
    /// duration in the current function, reached through subscripts,
    /// members, dereferences or accessor calls. Such storage dies with the
    /// function, so a caller must not try to restore it. What a reference
    /// member or a std::reference_wrapper refers to is not judged owned,
    /// unless followLocalWrappers applies.
    /// \param E the expression to judge.
    /// \param asPointerValue E is a pointer rvalue passed to a callee, so
    /// the pointee is judged rather than the pointer variable's own slot.
    /// \param followLocalReferences judge a local reference by what it is
    /// bound to: right for lifetime, not for aliasing.
    /// \param followLocalWrappers judge what a local std::reference_wrapper
    /// refers to by the object it was constructed from. Only valid when the
    /// function never rebinds a wrapper; see mayRebindReferenceWrapper.
    bool designatesLocallyOwnedStorage(const clang::Expr* E,
                                       bool asPointerValue = false,
                                       bool followLocalReferences = false,
                                       bool followLocalWrappers = false);

    /// Whether \p body may rebind a std::reference_wrapper variable. True if
    /// there is no body to check.
    bool mayRebindReferenceWrapper(const clang::Stmt* body);

    bool IsDifferentiableType(clang::QualType T);

    /// Whether the parameter \p Idx of the constructor \p Ctor does nothing
    /// but set integer members, compare, and go on to constructors that do no
    /// more with it. Its value then never reaches a real, and a tangent object
    /// may be built with it.
    bool OnlyCountsWith(const clang::CXXConstructorDecl* Ctor, unsigned Idx);
    /// If \p CE calls a void function template, passing it a lambda and
    /// otherwise only values that hold no floating-point number, that lambda.
    /// The call can only change a differentiable value through the lambda, so
    /// it is differentiated as a loop over the calls it makes to it.
    const clang::LambdaExpr* GetCallbackLambda(const clang::CallExpr* CE);
    /// The lambda the argument \p Arg passes, if any: as written, or copied
    /// from the temporary before C++17.
    const clang::LambdaExpr* GetLambdaArg(const clang::Expr* Arg);
    /// Whether \p S branches, loops or jumps, other than through `?:`, `&&`
    /// and `||`, or calls a lambda that it passes, as a function template is
    /// passed one (GetCallbackLambda).
    bool HasControlFlow(const clang::Stmt* S);
    /// Whether \p T holds no floating-point number: an integer or an
    /// enumeration, or an array or a class made only of those.
    bool HoldsNoFloatingPoint(clang::QualType T);
    /// If \p CE is a memcpy or memmove whose destination or source, before
    /// its conversion to `void*`, holds floating-point data, that type.
    clang::QualType GetByteCopiedFloatingType(const clang::CallExpr* CE);

    /// If \p CE is a memcpy or memmove from an array of a real floating type
    /// to an array of the same type, a call to clad::byte_copy that copies
    /// the same elements. Null otherwise.
    clang::CallExpr* BuildTypedByteCopy(clang::Sema& S,
                                        const clang::CallExpr* CE);

    bool hasElidableReverseForwAttribute(const clang::Decl* D);

    /// Returns true if FD can be differentiated as a pushforward
    /// And be used in the reverse mode.
    bool canUsePushforwardInRevMode(const clang::FunctionDecl* FD,
                                    const clang::CallExpr* CE);

    ///\returns a fully qualified type that is as close as coders would write.
    /// An alias declared inside a function is written as the type it stands
    /// for, since only that function sees it. Aliases of \p Within stay: the
    /// derivative of \p Within declares them again.
    clang::QualType
    makeTypeReadable(clang::Sema& S, clang::QualType Ty,
                     const clang::DeclContext* Within = nullptr);
    /// The return type of \p FD as a derivative's signature writes it. A
    /// deduced return type may name an alias only the body of \p FD sees.
    clang::QualType GetSignatureReturnType(clang::Sema& S,
                                           const clang::FunctionDecl* FD);

    /// We need to replace std::initializer_list with clad::array in the reverse
    /// mode because the former is temporary by design and it's not possible to
    /// create modifiable adjoints.
    clang::QualType replaceStdInitListWithCladArray(clang::Sema& S,
                                                    clang::QualType origTy);
    /// Currently is only used for CUDA in the reverse mode. Determines whether
    /// an expression, most likely an index, is injective, meaning no two
    /// threads have the same value.
    bool isInjective(const clang::Expr* E, clang::AnalysisDeclContext* ADC);
    /// Checks if the return value of the given CallExpr is unused.
    bool hasUnusedReturnValue(clang::ASTContext& C, const clang::CallExpr* CE);
    /// Whether the derivative \p FD is marked CLAD_NOOP_DERIVATIVE.
    bool hasNoopDerivativeAttribute(const clang::FunctionDecl* FD);
    /// Whether the derivative \p FD does nothing: it is marked
    /// CLAD_NOOP_DERIVATIVE or its body is empty.
    bool isNoopDerivative(const clang::FunctionDecl* FD);
    /// For an expr E, decides if we should recompute it or store it.
    /// This is the central point for checkpointing.
    bool ShouldRecompute(const clang::Expr* E, const clang::ASTContext& C);
    /// For an expr E, decides if it is useful to store it in a temporary
    /// variable and replace E's further usage by a reference to that variable
    /// to avoid recomputation.
    bool UsefulToStore(const clang::Expr* E);
    /// Re-declares \p TND in \p DC, keeping the type as it was written rather
    /// than what it resolves to. An alias is where portable code picks a
    /// precision, a width or an index type, so resolving it would pin the copy
    /// to the answer one platform gave.
    clang::TypedefNameDecl*
    BuildTypedefNameDecl(clang::ASTContext& C, clang::DeclContext* DC,
                         clang::SourceLocation StartLoc,
                         clang::SourceLocation IdLoc,
                         const clang::TypedefNameDecl* TND);
    /// Builds a reference to one of Enzyme's activity markers, the globals it
    /// matches by name to decide which arguments are differentiated.
    /// They are declared in EnzymeBuiltins.h, which Differentiator.h
    /// includes.
    clang::Expr* BuildEnzymeActivityMarkerRef(clang::Sema& semaRef,
                                              llvm::StringRef name);
    /// Returns true if the expression represents a CUDA built-in variable
    /// like threadIdx, blockIdx, blockDim, or gridDim.
    bool isCUDABuiltinVariable(const clang::Expr* E,
                               const clang::ASTContext& Context);

    /// Adds to \p Written every variable \p S may write. "Write" is meant
    /// broadly, as anything that can change a value: an assignment, an
    /// increment, a taken address, or a bind to a non-const reference.
    /// Over-approximates on purpose -- callers ask whether a variable is
    /// provably left alone, and a name that only might be written is no use
    /// to them.
    void collectWrittenVars(clang::Stmt* S,
                            std::set<const clang::VarDecl*>& Written);

    /// Whether \p S names a variable \p Match accepts, anywhere in it: in the
    /// body of a lambda it contains too, and in implicit code.
    bool namesVar(const clang::Stmt* S,
                  llvm::function_ref<bool(const clang::VarDecl*)> Match);
    /// Whether \p S names \p VD.
    inline bool namesVar(const clang::Stmt* S, const clang::VarDecl* VD) {
      return namesVar(S, [VD](const clang::VarDecl* V) { return V == VD; });
    }
    } // namespace utils
    } // namespace clad

#endif
