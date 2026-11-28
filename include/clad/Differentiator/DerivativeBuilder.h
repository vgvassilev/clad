//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang-based Automatic Differentiator
// version: $Id: ClangPlugin.cpp 7 2013-06-01 22:48:03Z v.g.vassilev@gmail.com $
// author:  Vassil Vassilev <vvasilev-at-cern.ch>
//------------------------------------------------------------------------------

#ifndef CLAD_DERIVATIVE_BUILDER_H
#define CLAD_DERIVATIVE_BUILDER_H

#include "Compatibility.h"

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/DerivedFnCollector.h"
#include "clad/Differentiator/DerivedFnInfo.h"
#include "clad/Differentiator/DiffPlanner.h"
#include "clad/Differentiator/DiffScheduler.h"

#include "clang/AST/Decl.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/StmtVisitor.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Lex/Preprocessor.h"
#include "clang/Sema/Sema.h"

#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLFunctionalExtras.h"

#include <array>
#include <memory>
#include <stack>
#include <unordered_map>
#include <utility>
#include <vector>

namespace clang {
  class ASTContext;
  class CXXOperatorCallExpr;
  class DeclRefExpr;
  class FunctionDecl;
  class MemberExpr;
  class NamespaceDecl;
  class Scope;
  class Sema;
  class Stmt;
} // namespace clang

namespace clad {
  namespace utils {
    class StmtClone;
  }
  namespace plugin {
    class CladPlugin;
    clang::FunctionDecl* ProcessDiffRequest(CladPlugin& P,
                                            DiffRequest& request);
  } // namespace plugin

} // namespace clad

namespace clad {
class ErrorEstimationHandler;

class GeneratedCode;

class VisitorBase;

/// RAII handle for a cloned derivative function. cloneFunction opens one
/// clang::Scope and pushes one DeclContext per enclosing namespace of the
/// original function; ClonedFunction owns those and pops them on
/// destruction. The contained FunctionDecl* is independently AST-owned,
/// so callers may keep using it after the handle goes away.
///
/// The handle is neither copyable nor movable: cloneFunction returns it by
/// value, but under C++17 guaranteed copy elision the prvalue constructs the
/// caller's object directly (ClonedFunction r = cloneFunction(...)), so no
/// move is ever performed and none needs to exist.
class ClonedFunction {
  VisitorBase* m_Owner = nullptr;
  unsigned m_NamespaceCount = 0;

public:
  clang::FunctionDecl* fd = nullptr;

  ClonedFunction(VisitorBase& VB, unsigned NamespaceCount,
                 clang::FunctionDecl* FD)
      : m_Owner(&VB), m_NamespaceCount(NamespaceCount), fd(FD) {}

  ClonedFunction(const ClonedFunction&) = delete;
  ClonedFunction& operator=(const ClonedFunction&) = delete;
  ClonedFunction(ClonedFunction&&) = delete;
  ClonedFunction& operator=(ClonedFunction&&) = delete;
  ~ClonedFunction();
};

/// Stores derivative and the corresponding overload. If no overload exist
/// then `second` data member should be `nullptr`.
struct DerivativeAndOverload {
  clang::Decl* derivative = nullptr;
  clang::FunctionDecl* overload = nullptr;
  DerivativeAndOverload(clang::Decl* p_derivative = nullptr,
                        clang::FunctionDecl* p_overload = nullptr)
      : derivative(p_derivative), overload(p_overload) {}
};

  static clang::SourceLocation noLoc{};
  class VisitorBase;
  /// The main builder class which then uses either ForwardModeVisitor or
  /// ReverseModeVisitor based on the required mode.
  /// \ingroup pipeline
  class DerivativeBuilder {
  private:
    friend class VisitorBase;
    friend class BaseForwardModeVisitor;
    friend class PushForwardModeVisitor;
    friend class VectorForwardModeVisitor;
    friend class VectorPushForwardModeVisitor;
    friend class ReverseModeVisitor;
    friend class HessianModeVisitor;
    friend class JacobianModeVisitor;
    friend class ReverseModeForwPassVisitor;
    friend class AccessCheckVisitor;
    clang::Sema& m_Sema;
    /// Distinct locations for the nodes clad builds; see GeneratedCode.
    std::unique_ptr<GeneratedCode> m_GeneratedCode;
    plugin::CladPlugin& m_CladPlugin;
    clang::ASTContext& m_Context;
    DiffScheduler& m_Scheduler;
    std::unique_ptr<utils::StmtClone> m_NodeCloner;
    clang::NamespaceDecl* m_BuiltinDerivativesNSD;
    clang::NamespaceDecl* m_NumericalDiffNSD;
    /// A flag to keep track of whether error diagnostics are requested by user
    /// for numerical differentiation.
    bool m_PrintNumericalDiffErrorDiag = false;
    /// The derivatives whose building reached a fallback decision.
    llvm::DenseSet<const clang::FunctionDecl*> m_FallbackDependent;
    /// Whether the derivative Derive is building has reached one.
    bool m_ReachedFallback = false;
    ClonedFunction cloneFunction(const clang::FunctionDecl* FD,
                                 clad::VisitorBase& VB, clang::DeclContext* DC,
                                 clang::SourceLocation& noLoc,
                                 clang::DeclarationNameInfo name,
                                 clang::QualType functionType);
    /// Looks for a suitable overload for a given function.
    ///
    /// \param[in] Name The identification information of the function
    /// overload to be found.
    /// \param[in] CallArgs The call args to be used to resolve to the
    /// correct overload.
    /// \param[in] S The scope to look the overload up in.
    /// \param[in] callSite - The call expression which triggers the custom
    ///            derivative call.
    /// \param[in] forCustomDerv A flag to keep track of which
    /// namespace we should look in for the overloads.
    /// \param[in] namespaceShouldExist A flag to enforce assertion failure
    /// if the overload function namespace was not found. If false and
    /// the function containing namespace was not found, nullptr is returned.
    /// \param[in] CUDAExecConfig The kernel launch configuration, if any.
    /// \param[in] TemplateArgs Template arguments written explicitly on the
    /// callee, if any.
    ///
    /// \returns The call expression if a suitable function overload was found,
    /// null otherwise.
    clang::Expr* BuildCallToCustomDerivativeOrNumericalDiff(
        const std::string& Name, llvm::SmallVectorImpl<clang::Expr*>& CallArgs,
        clang::Scope* S, const clang::Expr* callSite, bool forCustomDerv = true,
        bool namespaceShouldExist = true, clang::Expr* CUDAExecConfig = nullptr,
        const clang::TemplateArgumentListInfo* TemplateArgs = nullptr);
    bool noOverloadExists(clang::Expr* UnresolvedLookup,
                          llvm::MutableArrayRef<clang::Expr*> ARargs);
    /// Shorthand to issues a warning or error.
    template <std::size_t N>
    clang::Sema::SemaDiagnosticBuilder
    diag(clang::DiagnosticsEngine::Level Level, clang::SourceLocation Loc,
         const char (&Format)[N]) {
      return utils::diag(m_Sema, Level, Loc, Format);
    }

    /// Lookup the result of finding a custom derivative or numerical
    /// differentiation function.
    ///
    /// \param[in] Name The name of the function to look up.
    /// \param[in] originalFnDC The original function's DeclContext.
    /// \param[in] SS The CXXScopeSpec to extend with the namespace of the
    /// function.
    /// \param[in] forCustomDerv A flag to keep track of which
    /// namespace we should look in for the overloads.
    /// \param[in] namespaceShouldExist A flag to enforce assertion failure
    /// if the overload function namespace was not found. If false and
    /// the function containing namespace was not found, nullptr is returned.
    ///
    /// \returns The lookup result of the custom derivative or numerical
    /// differentiation function.
    clang::LookupResult LookupCustomDerivativeOrNumericalDiff(
        const std::string& Name, const clang::DeclContext* originalFnDC,
        clang::CXXScopeSpec& SS, bool forCustomDerv = true,
        bool namespaceShouldExist = true);

  public:
    DerivativeBuilder(clang::Sema& S, plugin::CladPlugin& P,
                      DiffScheduler& Scheduler);
    ~DerivativeBuilder();
    /// A location for a node about to be built. Distinct per node, so that a
    /// line note can later say where that node really ended up.
    clang::SourceLocation GenLoc();
    /// Where those locations point, for a caller with generated code to print
    /// into it.
    GeneratedCode& getGeneratedCode();
    /// Fuction to set the error diagnostic printing value for numerical
    /// differentiation.
    ///
    /// \param[in] value The new value to be set.
    void setNumDiffErrDiag(bool value) {
      m_PrintNumericalDiffErrorDiag = value;
    }
    /// Function to return if clad should emit error information for numerical
    /// differentiation.
    ///
    /// \returns The flag  that controls printing of error information for
    /// numerical differentiation.
    bool shouldPrintNumDiffErrs() { return m_PrintNumericalDiffErrorDiag; }
    ///\brief Produces the derivative of a given function
    /// according to a given plan.
    ///
    ///\param[in] request - what to differentiate, and how.
    ///
    ///\returns The differentiated function and potentially created enclosing
    /// context.
    ///
    DerivativeAndOverload Derive(const DiffRequest& request);
    /// Under -fclad-porting-hints, when \p request will differentiate the
    /// definition of a function defined outside the main source file (a library
    /// boundary) with no custom derivative, emit a remark naming the expected
    /// custom-derivative signature and the non-differentiable marker.
    void EmitPortingHint(const DiffRequest& request);
    /// Reports every construct an analysis looked for in \p request's primal
    /// and did not find, at the primal -- which is where the answer would
    /// have to change.
    void emitAnalysisMissRemarks(const DiffRequest& request);
    /// Reports the misses emitAnalysisMissRemarks left for later, in bodies
    /// clad generated, each at the line \p LocOf finds for its statement in
    /// the printed code. Call it once that code is printed.
    void emitDeferredMissRemarks(
        llvm::function_ref<clang::SourceLocation(const clang::FunctionDecl*,
                                                 const clang::Stmt*)>
            LocOf);

  private:
    /// A miss in a body clad generated, in the function \p Fn.
    struct DeferredMiss {
      const clang::FunctionDecl* Fn;
      const clang::Stmt* S;
      unsigned Why;
      /// Whether it is something analysis Why kept for no reason it can
      /// name, rather than a miss.
      bool Unexplained = false;
    };
    std::vector<DeferredMiss> m_DeferredMisses;
    /// Reports the miss \p Why at \p At, a token of the primal.
    void emitMissRemark(unsigned Why, clang::SourceLocation At);
    /// Reports what the analyses kept for \p R for no reason they can name,
    /// under -fcheck-analysis-reasons.
    void emitUnexplained(const DiffRequest& R);

  public:
    /// Find the derived function if present in the DerivedFnCollector.
    ///
    /// \param[in] request The request to find the derived function.
    ///
    /// \returns The derived function if found, nullptr otherwise.
    clang::FunctionDecl* FindDerivedFunction(const DiffRequest& request);
    /// Diagnoses \p request where it differs from the derivative \p DFI
    /// found for it only in a fallback, which clad cannot generate apart.
    void diagnoseFallbackConflict(const DiffRequest& request,
                                  const DerivedFnInfo& DFI);
    /// Records that the derivative being built reached a call clad could only
    /// fall back on: only such a derivative differs with the fallback. Derive
    /// files it under the request's derivative, so a call reached inside a
    /// lambda counts for the function the lambda is in.
    void noteFallbackDecision() { m_ReachedFallback = true; }
    /// Emits diagnostic messages on differentiation (or lack thereof) for
    /// an function without a definition.
    ///
    /// \param[in] FD - The function declaration.
    /// \param[in] srcLoc Any associated source location information.
    /// \param[in] numDiffViable whether numerical differentiation could stand
    /// in for the missing definition.
    /// \param[in] numDiffEnabled whether the request falls back to it.
    void diagnoseUndefinedFunction(const clang::FunctionDecl* FD,
                                   clang::SourceLocation srcLoc,
                                   bool numDiffViable, bool numDiffEnabled);
  };

} // end namespace clad

#endif // CLAD_DERIVATIVE_BUILDER_H
