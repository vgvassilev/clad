#include "AnalysisBase.h"

#include "clang/AST/Decl.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Analysis/CFG.h"
#include "clang/Basic/LLVM.h"

#include "llvm/Support/Casting.h"

#include <set>

using namespace clang;

namespace clad {

void AnalysisBase::getDependencySet(const clang::Expr* E,
                                    std::set<const clang::VarDecl*>& vars) {
  class DeclFinder : public RecursiveASTVisitor<DeclFinder> {
  public:
    std::set<const clang::VarDecl*>& vars;
    DeclFinder(std::set<const clang::VarDecl*>& pvars) : vars(pvars) {}
    // A Traverse* override returning false aborts the entire traversal, not
    // just this subtree (see clang/AST/RecursiveASTVisitor.h); returning true
    // without calling the base skips only this node's children.
    bool TraverseDeclRefExpr(DeclRefExpr* DRE) {
      if (auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
        vars.insert(VD);
      return true;
    }
    bool TraverseArraySubscriptExpr(ArraySubscriptExpr* ASE) {
      // The index is deliberately not visited: only the base contributes a
      // storage dependency.
      TraverseStmt(ASE->getBase());
      return true;
    }
    bool TraverseCXXThisExpr(CXXThisExpr* TE) {
      vars.insert(nullptr);
      return true;
    }
  };
  DeclFinder finder(vars);
  finder.TraverseStmt(const_cast<Expr*>(E));
}

CFGBlock* AnalysisBase::getCFGBlockByID(AnalysisDeclContext* ADC, unsigned ID) {
  return *(ADC->getCFG()->begin() + ID);
}

} // namespace clad
