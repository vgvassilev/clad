#ifndef CLAD_DIFFERENTIATOR_TBRANALYZER_H
#define CLAD_DIFFERENTIATOR_TBRANALYZER_H

#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Analysis/CFG.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h" // IWYU pragma: keep -- function_ref on LLVM<14
#include "llvm/ADT/SmallPtrSet.h"

#include "AnalysisBase.h"
#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DiffPlanner.h"

#include <map>
#include <set>
#include <unordered_map>

namespace clad {

/// Gradient computation requres reversal of the control flow of the original
/// program becomes necessary. To guarantee correctness, certain values that are
/// computed and overwritten in the original program must be made available in
/// the adjoint program. They can be determined by performing a static data flow
/// analysis, the so-called To-Be-Recorded (TBR) analysis. Overestimation of
/// this set must be kept minimal to get efficient adjoint codes.
///
/// This class implements this to-be-recorded analysis.
/// \ingroup analyses
class TBRAnalyzer : public clang::RecursiveASTVisitor<TBRAnalyzer>,
                    public AnalysisBase {
  /// Used to find DeclRefExpr's that will be used in the backwards pass.
  /// In order to be marked as required, a variables has to appear in a place
  /// where it would have a differential influence and will appear non-linearly
  /// (e.g. for 'x = 2 * y;', y will not appear in the backwards pass). Hence,
  /// markingMode and nonLinearMode.
  enum Mode { kMarkingMode = 1, kNonLinearMode = 2 };
  /// Tells if the variable at a given location is required to store. Basically,
  /// is the result of analysis.
  std::set<const clang::Stmt*>& m_TBRLocs;
  ParamInfo* m_ModifiedParams;
  /// The request being analysed, set for the duration of Analyze. A call
  /// clad cannot look inside is reported on it.
  const DiffRequest* m_Request = nullptr;
  ParamInfo* m_UsedParams;

  /// Stores modes in a stack (used to retrieve the old mode after entering
  /// a new one).
  std::vector<int> m_ModeStack;

  /// Stores the number of performed passes for a given CFG block index.
  std::vector<short> m_BlockPassCounter;

  /// Whether the function calls itself, found by the last pass.
  bool m_CallsItself = false;

  /// Variables declared in a checkpointed body, with the innermost such loop.
  llvm::DenseMap<const clang::VarDecl*, const clang::Stmt*>
      m_CheckpointedLocals;

  /// The pointers the left side of an assignment steps, as in `*p++ = x`. The
  /// reverse sweep reads the element through them once it has stepped them
  /// back, so each of their values is needed. Their VarData cannot say so: it
  /// stands for what they point to.
  llvm::SmallPtrSet<const clang::ValueDecl*, 4> m_SteppedPointers;

  //// Setters
  /// Records the pointers \p L, the left side of an assignment, steps.
  void markSteppedPointers(clang::Expr* L);
  /// Marks S if it is required to store.
  /// E could be DeclRefExpr, ArraySubscriptExpr, MemberExpr, or DeclStmt.
  void markLocation(const clang::Stmt* S);
  /// Records every pointer or reference parameter as modified.
  void markAllMemoryParamsModified();
  /// Records that the function writes PVD, unless its caller cannot see the
  /// write. A null PVD stands for the object or a target not known.
  void markParamModified(const clang::ParmVarDecl* PVD);
  /// Sets E's corresponding VarData (or all its child nodes) to
  /// required/not required. For isReq==true, checks if the current mode is
  /// markingMode and nonLinearMode. E could be DeclRefExpr,
  /// ArraySubscriptExpr or MemberExpr.
  void setIsRequired(const clang::Expr* E, bool isReq = true);
  /// Runs \p Traverse as a branch of the current block, which may or may not
  /// be taken. \returns what the branch changed, kept apart from the block
  /// for the caller to merge.
  std::unique_ptr<VarsData> traverseBranch(llvm::function_ref<void()> Traverse);
  /// The statement as written that \p S is, or that the CFG split it from.
  const clang::Stmt* asWritten(const clang::Stmt* S) const;
  /// The innermost checkpointed loop with \p S in its body, or null.
  const clang::Stmt* getCheckpointedLoop(const clang::Stmt* S) const;
  /// Marks as required every value \p S reads in the body of \p Loop, but
  /// for the variables declared in that body, which it records from \p S.
  void markReads(const clang::Stmt* S, const clang::Stmt* Loop);

  //// Modes Setters
  /// Sets the mode manually
  void setMode(int mode) { m_ModeStack.push_back(mode); }
  /// Sets nonLinearMode but leaves markingMode just as it was.
  void startNonLinearMode() {
    m_ModeStack.push_back(m_ModeStack.back() | Mode::kNonLinearMode);
  }
  /// Sets markingMode but leaves nonLinearMode just as it was.
  void startMarkingMode() {
    m_ModeStack.push_back(Mode::kMarkingMode | m_ModeStack.back());
  }
  /// Removes the last mode in the stack (retrieves the previous one).
  void resetMode() { m_ModeStack.pop_back(); }

public:
  /// Constructor
  TBRAnalyzer(clang::AnalysisDeclContext* AnalysisDC,
              std::set<const clang::Stmt*>& Locs,
              ParamInfo* ModifiedParams = nullptr,
              ParamInfo* UsedParams = nullptr)
      : AnalysisBase(AnalysisDC), m_TBRLocs(Locs),
        m_ModifiedParams(ModifiedParams), m_UsedParams(UsedParams) {
    m_ModeStack.push_back(0);
  }

  /// Destructor
  ~TBRAnalyzer() = default;

  /// Delete copy/move operators and constructors.
  TBRAnalyzer(const TBRAnalyzer&) = delete;
  TBRAnalyzer& operator=(const TBRAnalyzer&) = delete;
  TBRAnalyzer(const TBRAnalyzer&&) = delete;
  TBRAnalyzer& operator=(const TBRAnalyzer&&) = delete;

  /// Visitors
  void Analyze(const DiffRequest& request);
  /// One pass of the analysis over the body of the function of \p request.
  void AnalyzeOnce(const DiffRequest& request);

  void VisitCFGBlock(const clang::CFGBlock& block);

  bool TraverseArraySubscriptExpr(clang::ArraySubscriptExpr* ASE);
  bool TraverseBinaryOperator(clang::BinaryOperator* BinOp);
  bool TraverseCallExpr(clang::CallExpr* CE);
  bool TraverseConditionalOperator(clang::ConditionalOperator* CO);
  bool TraverseCompoundAssignOperator(clang::CompoundAssignOperator* BinOp);
  bool TraverseCXXConstructExpr(clang::CXXConstructExpr* CE);
  bool TraverseCXXThisExpr(clang::CXXThisExpr* TE);
  bool TraverseCXXMemberCallExpr(clang::CXXMemberCallExpr* CE);
  bool TraverseCXXOperatorCallExpr(clang::CXXOperatorCallExpr* CE);
  bool TraverseDeclRefExpr(clang::DeclRefExpr* DRE);
  bool TraverseDeclStmt(clang::DeclStmt* DS);
  bool TraverseInitListExpr(clang::InitListExpr* ILE);
  bool TraverseMemberExpr(clang::MemberExpr* ME);
  bool TraverseReturnStmt(clang::ReturnStmt* RS);
  bool TraverseUnaryOperator(clang::UnaryOperator* UnOp);
};

} // end namespace clad
#endif // CLAD_DIFFERENTIATOR_TBRANALYZER_H
