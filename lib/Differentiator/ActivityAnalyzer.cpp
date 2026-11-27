#include "ActivityAnalyzer.h"
#include "AccessAnalysis.h"

#include "clad/Differentiator/CladUtils.h"

#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/Type.h"
#include "clang/Basic/LLVM.h"

#include "llvm/Support/Casting.h"

#include <algorithm>
#include <functional>
#include <set>
#include <vector>

using namespace clang;

namespace clad {

void VariedAnalyzer::Analyze() {
  // What the request holds before: the inputs it is seeded with, and what
  // its callers found varied.
  const std::set<const VarDecl*> BaseDecls = m_DiffReq.getVariedDecls();
  const std::set<const Stmt*> BaseStmts = m_ResSet;
  const FunctionDecl* FD = m_DiffReq.Function;
  const FunctionDecl* Def = FD ? FD->getDefinition() : nullptr;
  if (!Def || !Def->hasBody())
    return;
  ASTContext& C = Def->getASTContext();
  const AccessSummary& S = AccessAnalysis::forContext(C).get(Def);

  // The inputs that vary: the parameters seeded, by position, since the
  // request may name another declaration of the function, and the object
  // of a method other than a constructor.
  std::set<const VarDecl*> Seeds;
  for (unsigned I = 0, N = Def->getNumParams(); I != N; ++I)
    if (BaseDecls.count(Def->getParamDecl(I)) ||
        BaseDecls.count(FD->getParamDecl(I)))
      Seeds.insert(Def->getParamDecl(I));
  const auto* MD = dyn_cast<CXXMethodDecl>(Def);
  bool ThisSeeded = MD && MD->isInstance() && !isa<CXXConstructorDecl>(Def);
  auto seeded = [&](const Loc& L) {
    if (L.K == Loc::Unknown)
      return !Seeds.empty() || ThisSeeded;
    if (!L.VD)
      return ThisSeeded && L.K != Loc::Var;
    return Seeds.count(L.VD) != 0 && L.K != Loc::Heap;
  };
  std::vector<bool> V = AccessAnalysis::variedEvents(S, seeded);

  // What varies: the locations of varied events, the variables they are,
  // and the expressions they are attributed to.
  std::set<Loc> VariedLocs;
  std::set<const VarDecl*> Decls;
  std::set<const Stmt*> Exprs;
  for (unsigned I = 0, N = S.Events.size(); I != N; ++I) {
    if (!V[I])
      continue;
    const AccessEvent& E = S.Events[I];
    VariedLocs.insert(E.L);
    if (E.L.VD)
      Decls.insert(E.L.VD);
    if (E.At)
      Exprs.insert(E.At);
  }
  // The inputs are varied as they are, before any access.
  for (const VarDecl* P : Seeds) {
    VariedLocs.insert(Loc{Loc::Var, P});
    VariedLocs.insert(Loc{Loc::Pointee, P});
  }
  if (ThisSeeded)
    VariedLocs.insert(Loc{Loc::Pointee, nullptr});
  // A variable that may point to varied memory is varied: its adjoint points
  // to that memory's. Until nothing more is found, for a pointer to it.
  AccessAnalysis::closeOverPointers(S, VariedLocs, Decls);
  auto namesVaried = [&](const Expr* E) {
    auto It = S.Lvalues.find(E);
    if (It == S.Lvalues.end())
      It = S.Lvalues.find(E->IgnoreParens());
    if (It == S.Lvalues.end())
      return false;
    for (const LvalueTarget& T : It->second)
      if (T.L.K == Loc::Unknown ? !VariedLocs.empty() : VariedLocs.count(T.L))
        return true;
    return false;
  };

  // A local reference or pointer varies with what an access through it
  // reaches; an argument, with what is read in it or named by it.
  class Walk : public RecursiveASTVisitor<Walk> {
  public:
    std::function<void(const Expr*)> OnExpr;
    std::function<void(const CallExpr*)> OnCall;
    std::function<void(const CXXConstructExpr*)> OnConstruct;
    bool shouldVisitImplicitCode() const { return true; }
    bool VisitExpr(Expr* E) {
      OnExpr(E);
      if (const auto* CE = dyn_cast<CallExpr>(E))
        OnCall(CE);
      if (const auto* CE = dyn_cast<CXXConstructExpr>(E))
        OnConstruct(CE);
      return true;
    }
  } W;
  auto collectVars = [](const Expr* E, std::set<const VarDecl*>& Out) {
    class Names : public RecursiveASTVisitor<Names> {
    public:
      std::set<const VarDecl*>* Out = nullptr;
      bool VisitDeclRefExpr(DeclRefExpr* DRE) {
        if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
          Out->insert(VD);
        return true;
      }
    } N;
    N.Out = &Out;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    N.TraverseStmt(const_cast<Expr*>(E));
  };
  W.OnExpr = [&](const Expr* E) {
    if (!namesVaried(E))
      return;
    Exprs.insert(E);
    std::set<const VarDecl*> Named;
    collectVars(E, Named);
    // What can hold a pointer or be bound to the varied memory: anything
    // but a number, an index say.
    for (const VarDecl* VD : Named)
      if (!VD->getType()->isArithmeticType() &&
          !VD->getType()->isEnumeralType())
        Decls.insert(VD);
  };
  struct CallVerdict {
    const CallExpr* CE;
    bool Varied;
  };
  std::vector<CallVerdict> Calls;
  std::set<const Stmt*> Args;
  std::set<const VarDecl*> CalleeParams;
  // An argument in which something varies.
  auto variesIn = [&](const Expr* Arg) {
    class Inside : public RecursiveASTVisitor<Inside> {
    public:
      const std::set<const Stmt*>* Exprs = nullptr;
      const std::set<const VarDecl*>* Decls = nullptr;
      bool Found = false;
      bool shouldVisitImplicitCode() const { return true; }
      bool VisitStmt(Stmt* St) {
        Found = Found || Exprs->count(St);
        if (const auto* DRE = dyn_cast<DeclRefExpr>(St))
          if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
            Found = Found || Decls->count(VD);
        return !Found;
      }
    } In;
    In.Exprs = &Exprs;
    In.Decls = &Decls;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    In.TraverseStmt(const_cast<Expr*>(Arg));
    return In.Found;
  };
  W.OnCall = [&](const CallExpr* CE) {
    const FunctionDecl* Callee = CE->getDirectCallee();
    // A member operator's object is argument 0 and has no parameter.
    unsigned Shift =
        isa<CXXOperatorCallExpr>(CE) && isa_and_nonnull<CXXMethodDecl>(Callee)
            ? 1
            : 0;
    bool Any = false;
    for (unsigned I = Shift, N = CE->getNumArgs(); I != N; ++I) {
      const Expr* Arg = CE->getArg(I);
      const ParmVarDecl* P = Callee && I - Shift < Callee->getNumParams()
                                 ? Callee->getParamDecl(I - Shift)
                                 : nullptr;
      bool Varied = !P;
      bool Forced = false;
      if (P) {
        QualType T = P->getType();
        QualType Inner = T;
        while (Inner->isPointerType())
          Inner = Inner->getPointeeType();
        // What the callee may write through is varied, as the walk has it.
        Varied =
            (utils::isArrayOrPointerType(T) && !Inner.isConstQualified()) ||
            (T->isReferenceType() &&
             !T.getNonReferenceType().isConstQualified());
        Forced = Varied;
      }
      if (!Varied)
        Varied = variesIn(Arg);
      if (!Varied)
        continue;
      // Handed to what may write through it: what it names varies.
      if (Forced)
        collectVars(Arg, Decls);
      Any = true;
      Args.insert(Arg);
      if (P)
        CalleeParams.insert(P);
    }
    // A member call needs its object's adjoint, which the restore tracker
    // of the call works with; a member operator, when an argument varies.
    const Expr* Obj = nullptr;
    if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE))
      Obj = MCE->getImplicitObjectArgument();
    else if (Shift && Any)
      Obj = CE->getArg(0);
    if (Obj) {
      Exprs.insert(Obj);
      collectVars(Obj, Decls);
    }
    if (CE->getStmtClass() == Stmt::CallExprClass && Callee &&
        CE->getNumArgs() == Callee->getNumParams())
      Calls.push_back({CE, Any});
  };
  // A constructor's argument for a pointer, an array or an lvalue reference
  // is varied, as the walk has it, and any other in which something varies;
  // its parameter is then varied, for the constructor's pullback.
  W.OnConstruct = [&](const CXXConstructExpr* CE) {
    const CXXConstructorDecl* CD = CE->getConstructor();
    if (!CD)
      return;
    for (unsigned I = 0, N = std::min(CE->getNumArgs(), CD->getNumParams());
         I != N; ++I) {
      const Expr* Arg = CE->getArg(I);
      QualType T = CD->getParamDecl(I)->getType();
      bool Forced =
          utils::isArrayOrPointerType(T) || T->isLValueReferenceType();
      if (!Forced && !variesIn(Arg))
        continue;
      // What it names is handed to the constructor, which may write it.
      if (Forced)
        collectVars(Arg, Decls);
      Args.insert(Arg);
      CalleeParams.insert(CD->getParamDecl(I));
    }
  };
  // Twice: what a reference or pointer found varied in the first pass makes
  // the arguments that name it varied in the second.
  for (int Pass = 0; Pass < 2; ++Pass) {
    Calls.clear();
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    W.TraverseStmt(const_cast<Stmt*>(Def->getBody()));
  }
  std::set<const VarDecl*> GraphDecls = BaseDecls;
  GraphDecls.insert(Seeds.begin(), Seeds.end());
  GraphDecls.insert(Decls.begin(), Decls.end());
  GraphDecls.insert(CalleeParams.begin(), CalleeParams.end());
  std::set<const Stmt*> GraphStmts = BaseStmts;
  GraphStmts.insert(Exprs.begin(), Exprs.end());
  GraphStmts.insert(Args.begin(), Args.end());

  m_DiffReq.getVariedDecls() = GraphDecls;
  m_ResSet = GraphStmts;
  m_DiffReq.clearCallActivity();
  for (const CallVerdict& CV : Calls)
    m_DiffReq.recordCallActivity(CV.CE, CV.Varied);
}
} // namespace clad
