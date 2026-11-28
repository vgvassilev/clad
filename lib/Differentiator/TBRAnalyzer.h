#ifndef CLAD_DIFFERENTIATOR_TBRANALYZER_H
#define CLAD_DIFFERENTIATOR_TBRANALYZER_H

#include "clang/AST/ExprCXX.h"
#include "clang/AST/ParentMap.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Analysis/CFG.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h" // IWYU pragma: keep -- function_ref on LLVM<14

#include "AccessAnalysis.h"
#include "AnalysisBase.h"
#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DiffPlanner.h"

#include <map>
#include <memory>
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
  /// What each function, this one and its callees, may write of its
  /// parameters as its caller sees them, from the access layer. A callee
  /// with no entry may write all of them.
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
  /// The access summary of the function, whose def-use graph answers the
  /// store questions.
  const AccessSummary* m_Summary = nullptr;
  /// The layer's targets of \p E, or false where the layer has none.
  static bool readThroughReference(const clang::Expr* E);
  bool layerTargets(const clang::Expr* E,
                    llvm::SmallVectorImpl<LvalueTarget>& Out) const;
  /// What the walk marks as needed by the reverse sweep, with the expression
  /// it is marked at (null for all of the function), and the statements it
  /// asks whether to store before, with the call for an argument or object a
  /// callee writes: answered on the def-use graph once the walk is done.
  struct GraphMark {
    const clang::Stmt* At;
    llvm::SmallVector<LvalueTarget, 2> Ts;
    /// Where the mark was made, kept for the report when At is cleared.
    const clang::Stmt* Origin = nullptr;
    /// Whether the mark only assumes the reverse sweep reads what it names,
    /// for an argument of a call with no summary, and the miss why.
    bool Assumed = false;
    AnalysisMiss AssumedWhy{};
  };
  /// Set while the arguments of a call with no summary are walked.
  bool m_MarkAssumed = false;
  AnalysisMiss m_AssumedWhy{};
  struct GraphQuestion {
    const clang::Stmt* S;
    const clang::CallExpr* Call;
  };
  std::vector<GraphMark> m_GraphMarks;
  /// The parents of the function's statements, built when first asked.
  std::unique_ptr<clang::ParentMap> m_Parents;
  bool inReturnValue(const clang::Expr* E);
  void noteConditionReads();
  bool writesIn(const clang::Expr* E);
  std::vector<GraphQuestion> m_GraphQuestions;
  void markNeeded(const clang::Stmt* At, llvm::ArrayRef<LvalueTarget> Ts);
  void askGraph(const clang::Stmt* S, const clang::CallExpr* Call = nullptr) {
    m_GraphQuestions.push_back({S, Call});
  }
  void decideOnGraph();
  void noteUsedParams(const clang::Expr* E);

  //// Setters
  /// Marks S if it is required to store.
  /// E could be DeclRefExpr, ArraySubscriptExpr, MemberExpr, or DeclStmt.
  const clang::Stmt* asWritten(const clang::Stmt* S) const;
  void markLocation(const clang::Stmt* S);
  /// A write (\p isReq false) of what \p E names, which an exact write
  /// clears, or a read of it, which marks it where the current mode makes the
  /// reverse sweep read it.
  void setIsRequired(const clang::Expr* E, bool isReq = true);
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
  /// How many operands the walk is inside whose stored copy the reverse
  /// sweep reads. The pullback makes the copy from what the operand reads,
  /// so those reads are reads of the pullback, linear or not.
  unsigned m_InStoredCopy = 0;
  /// Traverses the operand \p S of a product or a quotient, without the
  /// non-linear bit if \p Stored, as the reverse sweep then reads a copy of
  /// it; \p CopyRead says the copy is read, which makes what S reads read.
  void traverseStored(clang::Stmt* S, bool Stored, bool CopyRead) {
    if (CopyRead)
      ++m_InStoredCopy;
    traverseIn(S, Stored, m_ModeStack.back() & ~Mode::kNonLinearMode);
    if (CopyRead)
      --m_InStoredCopy;
  }
  /// Traverses \p S, in \p Mode if \p Switch.
  void traverseIn(clang::Stmt* S, bool Switch, int Mode) {
    if (Switch)
      setMode(Mode);
    TraverseStmt(S);
    if (Switch)
      resetMode();
  }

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
  bool TraverseImplicitCastExpr(clang::ImplicitCastExpr* ICE);
  bool TraverseReturnStmt(clang::ReturnStmt* RS);
  bool TraverseUnaryOperator(clang::UnaryOperator* UnOp);
};

} // end namespace clad
#endif // CLAD_DIFFERENTIATOR_TBRANALYZER_H
