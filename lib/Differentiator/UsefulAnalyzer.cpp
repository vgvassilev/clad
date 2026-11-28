#include "UsefulAnalyzer.h"

#include "AccessAnalysis.h"
#include "Analyses.h"

#include "clad/Differentiator/DiffPlanner.h"

#include "clang/AST/Decl.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"

#include <map>
#include <set>

using namespace clang;

namespace clad {

/// Whether something can be written through a variable of type \p T: a
/// reference or pointer to non-const.
static bool writesThrough(QualType T) {
  return (T->isReferenceType() || T->isPointerType()) &&
         !T->getPointeeType().isConstQualified();
}

void UsefulAnalyzer::Analyze(const FunctionDecl* FD) {
  const FunctionDecl* Def = FD->getDefinition();
  if (!Def || !Def->hasBody())
    return;
  std::set<const VarDecl*> Useful = AccessAnalysis::usefulVars(
      AccessAnalysis::forContext(Def->getASTContext()).get(Def));
  // What the graph shows reaches an output: the rest of what is useful is
  // taken to be, for a reason the walk files.
  const std::set<const VarDecl*> Shown = Useful;
  std::map<const VarDecl*, AnalysisMiss> Taken;
  // What a function writes into a parameter passed by non-const reference or
  // pointer, its caller reads: such a parameter is an output, as the return
  // value is. A local reference or pointer may stand for it, as
  // `double& r = out` does.
  for (const ParmVarDecl* PVD : FD->parameters())
    if (writesThrough(PVD->getType()))
      Useful.insert(PVD);
  class Visit : public RecursiveASTVisitor<Visit> {
  public:
    std::set<const VarDecl*>* Useful = nullptr;
    std::map<const VarDecl*, AnalysisMiss>* Taken = nullptr;
    bool VisitVarDecl(VarDecl* VD) {
      if (!isa<ParmVarDecl>(VD) && VD->hasLocalStorage() &&
          writesThrough(VD->getType()) && Useful->insert(VD).second)
        Taken->try_emplace(VD, AnalysisMiss::UsefulLocalAlias);
      return true;
    }
    // Forward mode differentiates a range-for's range, iterators and loop
    // variable together: useful one, useful all. The loop's variables are
    // visited first.
    bool TraverseCXXForRangeStmt(CXXForRangeStmt* RF) {
      bool Ok = RecursiveASTVisitor<Visit>::TraverseCXXForRangeStmt(RF);
      const VarDecl* Vars[] = {
          RF->getLoopVariable(),
          RF->getRangeStmt()
              ? dyn_cast_or_null<VarDecl>(RF->getRangeStmt()->getSingleDecl())
              : nullptr,
          RF->getBeginStmt()
              ? dyn_cast_or_null<VarDecl>(RF->getBeginStmt()->getSingleDecl())
              : nullptr,
          RF->getEndStmt()
              ? dyn_cast_or_null<VarDecl>(RF->getEndStmt()->getSingleDecl())
              : nullptr};
      if (llvm::any_of(
              Vars, [&](const VarDecl* VD) { return VD && Useful->count(VD); }))
        for (const VarDecl* VD : Vars)
          if (VD && Useful->insert(VD).second)
            Taken->try_emplace(VD, AnalysisMiss::UsefulRangeFor);
      return Ok;
    }
  } V;
  V.Useful = &Useful;
  V.Taken = &Taken;
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  V.TraverseStmt(const_cast<Stmt*>(Def->getBody()));
  if (m_Request)
    for (const auto& [VD, Why] : Taken)
      if (!Shown.count(VD))
        m_Request->recordMiss(Why, VD->getBeginLoc());
  m_UsefulDecls.insert(Useful.begin(), Useful.end());
}

} // namespace clad
