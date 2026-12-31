#ifndef CLAD_DIFFERENTIATOR_ACTIVITYANALYZER_H
#define CLAD_DIFFERENTIATOR_ACTIVITYANALYZER_H

#include "AnalysisBase.h"

#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Analysis/CFG.h"

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DiffPlanner.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <utility>

namespace clad {

/// Class that implemets Varied part of the Activity analysis.
/// By performing static data-flow analysis, so called Varied variables
/// are determined, meaning variables that depend on input parameters
/// in a differentiable way. That result enables us to remove redundant
/// statements in the reverse mode, improving generated codes efficiency.
/// \ingroup analyses
class VariedAnalyzer : public clang::RecursiveASTVisitor<VariedAnalyzer>,
                       public AnalysisBase {
  bool m_Varied = false;
  bool m_Marking = false;

  DiffRequest& m_DiffReq;
  std::set<const clang::Stmt*>& m_ResSet;
  void markExpr(const clang::Stmt* S) { m_ResSet.insert(S); }
  void setVaried(const clang::Expr* E, bool isVaried = true);
  /// Records \p VD as varied, and with it every declaration \p VD may alias.
  /// A write reaching a pointer or reference varies what it refers to, not
  /// only the pointer itself, so the pointee needs an adjoint just as much.
  /// The alias targets are the ones TraverseDeclStmt recorded in the REF_TYPE
  /// dependency set, followed transitively for a pointer bound to a pointer.
  void addVariedDeclWithAliases(const clang::VarDecl* VD);
  /// The arrays and pointers a record that holds pointers was initialized
  /// from, whose elements writing through its fields writes.
  std::map<const clang::VarDecl*, std::set<const clang::VarDecl*>>
      m_ReachedThrough;
  void AnalyzeCFGBlock(const clang::CFGBlock& block);
  void TraverseAllStmtInsideBlock(const clang::CFGBlock& block);
  /// Makes \p VD varied from here on in the function being analyzed.
  void markVaried(const clang::VarDecl* VD);

public:
  /// Constructor
  VariedAnalyzer(clang::AnalysisDeclContext* AnalysisDC, DiffRequest& request,
                 std::set<const clang::Stmt*>& resset)
      : AnalysisBase(AnalysisDC), m_DiffReq(request), m_ResSet(resset) {}

  /// Destructor
  ~VariedAnalyzer() = default;

  /// Delete copy/move operators and constructors.
  VariedAnalyzer(const VariedAnalyzer&) = delete;
  VariedAnalyzer& operator=(const VariedAnalyzer&) = delete;
  VariedAnalyzer(const VariedAnalyzer&&) = delete;
  VariedAnalyzer& operator=(const VariedAnalyzer&&) = delete;

  /// Runs Varied analysis on the function this analyser was built for.
  void Analyze();
  bool TraverseCXXDefaultArgExpr(clang::CXXDefaultArgExpr* E);
  bool TraverseCXXDefaultInitExpr(clang::CXXDefaultInitExpr* E);
  bool TraverseBinaryOperator(clang::BinaryOperator* BinOp);
  bool TraverseCallExpr(clang::CallExpr* CE);
  bool TraverseCUDAKernelCallExpr(clang::CUDAKernelCallExpr* KCE);
  bool TraverseConditionalOperator(clang::ConditionalOperator* CO);
  bool TraverseDeclRefExpr(clang::DeclRefExpr* DRE);
  bool TraverseDeclStmt(clang::DeclStmt* DS);
  bool TraverseUnaryOperator(clang::UnaryOperator* UnOp);
  bool TraverseCompoundAssignOperator(clang::CompoundAssignOperator* CAO);
  bool TraverseInitListExpr(clang::InitListExpr* ILE);
  bool TraverseCXXOperatorCallExpr(clang::CXXOperatorCallExpr* CE);
  bool TraverseMemberExpr(clang::MemberExpr* ME);
  bool TraverseCXXMemberCallExpr(clang::CXXMemberCallExpr* CE);
  bool TraverseCXXThisExpr(clang::CXXThisExpr* TE);
  bool TraverseCXXConstructExpr(clang::CXXConstructExpr* CE);
  bool TraverseLambdaExpr(clang::LambdaExpr* LE);
};
} // namespace clad
#endif // CLAD_DIFFERENTIATOR_ACTIVITYANALYZER_H
