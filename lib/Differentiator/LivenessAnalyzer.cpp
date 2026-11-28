//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang Automatic Differentiator
//----------------------------------------------------------------------------//

#include "LivenessAnalyzer.h"

#include "AccessAnalysis.h"
#include "Analyses.h"
#include "clad/Differentiator/DiffMode.h"
#include "clad/Differentiator/DiffPlanner.h"

#include "clang/AST/Decl.h"
#include "clang/AST/Expr.h"
#include "clang/AST/Stmt.h"
#include "clang/Basic/LLVM.h"
#include "llvm/ADT/DenseMap.h"

#include <set>

using namespace clang;

namespace clad {
void findUnreadCalls(const DiffRequest& R, std::set<const Stmt*>& Unread) {
  const FunctionDecl* Fn = R.Function->getDefinition();
  AccessAnalysis& A = AccessAnalysis::forContext(Fn->getASTContext());
  const AccessSummary& S = A.get(Fn);
  llvm::DenseMap<const CallExpr*, const CallSite*> Sites;
  for (const CallSite& CS : S.Calls)
    Sites.try_emplace(CS.Call, &CS);
  bool Pullback = R.Mode == DiffMode::pullback;
  // What the forward sweep runs for nothing and liveness cannot leave out:
  // a statement that is not a call. Filed for the remark, and for the check
  // that what liveness keeps has a reason.
  if (R.RemarkLivenessAnalysis || R.CheckAnalysisReasons) {
    llvm::SmallVector<const Stmt*, 4> Stmts;
    A.unreadStatements(Fn, Stmts);
    for (const Stmt* St : Stmts)
      if (!isa<DeclStmt>(St))
        R.recordMiss(AnalysisMiss::NotACall, St->getBeginLoc(), St);
  }
  // A function body is a compound statement ([dcl.fct.def.general]).
  for (const Stmt* St : cast<CompoundStmt>(Fn->getBody())->body()) {
    const auto* SE = dyn_cast<Expr>(St);
    const auto* CE = SE ? dyn_cast<CallExpr>(SE->IgnoreImplicit()) : nullptr;
    // Only a call whose pullback needs nothing from its forward sweep can be
    // left out of it.
    if (!CE || !R.ReplayableCalls.count(CE))
      continue;
    const CallSite* CS = Sites.lookup(CE);
    // A call the access layer has no site for is kept for no reason it can
    // name.
    if (!CS) {
      R.recordUnexplained(AnalysisId::Liveness, CE->getBeginLoc(), CE);
      continue;
    }
    AnalysisMiss Why = AnalysisMiss::None;
    // Neither a gradient nor a pullback computes the value it returns.
    if (A.callIsDead(*CS, Pullback, &Why, /*ReturnUnread=*/true))
      Unread.insert(St);
    else if (Why != AnalysisMiss::None)
      R.recordMiss(Why, CE->getBeginLoc());
  }
}
} // namespace clad
