#include "ActivityAnalyzer.h"
#include "AccessAnalysis.h"
#include "Analyses.h"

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
#include <map>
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
  // Whether \p E names varied memory, and whether only as memory not known.
  auto namesVaried = [&](const Expr* E, bool& OnlyUnplaced) {
    OnlyUnplaced = false;
    auto It = S.Lvalues.find(E);
    if (It == S.Lvalues.end())
      It = S.Lvalues.find(E->IgnoreParens());
    if (It == S.Lvalues.end())
      return false;
    bool Unplaced = false;
    for (const LvalueTarget& T : It->second) {
      if (T.L.K != Loc::Unknown && VariedLocs.count(T.L))
        return true;
      Unplaced = Unplaced || (T.L.K == Loc::Unknown && !VariedLocs.empty());
    }
    OnlyUnplaced = Unplaced;
    return Unplaced;
  };
  // A variable taken to vary only where the walk cannot follow, why, and
  // where; and those found to vary by following, which need no reason.
  struct Taken {
    AnalysisMiss Why;
    const Expr* At;
  };
  std::map<const VarDecl*, Taken> Conservative;
  std::set<const VarDecl*> Followed;
  // The expressions taken to vary that way, which the second pass finds in
  // Exprs as if followed.
  std::set<const Stmt*> TakenExprs;
  auto take = [&](const std::set<const VarDecl*>& Vars, AnalysisMiss Why,
                  const Expr* At) {
    for (const VarDecl* VD : Vars) {
      Decls.insert(VD);
      if (Why == AnalysisMiss::None)
        Followed.insert(VD);
      else
        Conservative.try_emplace(VD, Taken{Why, At});
    }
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
    bool OnlyUnplaced = false;
    if (!namesVaried(E, OnlyUnplaced))
      return;
    Exprs.insert(E);
    if (OnlyUnplaced)
      TakenExprs.insert(E);
    std::set<const VarDecl*> Named;
    collectVars(E, Named);
    // What can hold a pointer or be bound to the varied memory: anything
    // but a number, an index say.
    std::set<const VarDecl*> Held;
    for (const VarDecl* VD : Named)
      if (!VD->getType()->isArithmeticType() &&
          !VD->getType()->isEnumeralType())
        Held.insert(VD);
    take(Held, OnlyUnplaced ? AnalysisMiss::VariedUnplaced : AnalysisMiss::None,
         E);
  };
  struct CallVerdict {
    const CallExpr* CE;
    bool Varied;
  };
  std::vector<CallVerdict> Calls;
  std::set<const Stmt*> Args;
  std::set<const VarDecl*> CalleeParams;
  // An argument in which something varies, of \p Vars or of Exprs.
  auto variesInOf = [&](const Expr* Arg, const std::set<const VarDecl*>& Vars,
                        const std::set<const Stmt*>& In) {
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
    } Inside;
    Inside.Exprs = &In;
    Inside.Decls = &Vars;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    Inside.TraverseStmt(const_cast<Expr*>(Arg));
    return Inside.Found;
  };
  auto variesIn = [&](const Expr* Arg) {
    return variesInOf(Arg, Decls, Exprs);
  };
  // Whether something varies in \p Arg by what the walk followed, not by
  // what it only took to vary: the second pass sees those in Decls too.
  auto variesFollowed = [&](const Expr* Arg) {
    std::set<const VarDecl*> Known;
    for (const VarDecl* VD : Decls)
      if (!Conservative.count(VD) || Followed.count(VD))
        Known.insert(VD);
    std::set<const Stmt*> KnownExprs;
    for (const Stmt* E : Exprs)
      if (!TakenExprs.count(E))
        KnownExprs.insert(E);
    return variesInOf(Arg, Known, KnownExprs);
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
      bool VariesIn = variesIn(Arg);
      if (!Varied)
        Varied = VariesIn;
      if (!Varied)
        continue;
      // An argument with no parameter to look at, of a variadic call or one
      // through a pointer, is taken to vary.
      if (!P && !variesFollowed(Arg))
        m_DiffReq.recordMiss(AnalysisMiss::VariedNoParameter,
                             Arg->getBeginLoc());
      // Handed to what may write through it: what it names varies, taken so
      // unless something in it varies already.
      if (Forced) {
        std::set<const VarDecl*> Named;
        collectVars(Arg, Named);
        take(Named,
             variesFollowed(Arg) ? AnalysisMiss::None
                                 : AnalysisMiss::VariedWrittenByCallee,
             Arg);
      }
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
      bool ObjFollowed = variesFollowed(Obj);
      Exprs.insert(Obj);
      if (!ObjFollowed)
        TakenExprs.insert(Obj);
      std::set<const VarDecl*> Named;
      collectVars(Obj, Named);
      take(Named,
           ObjFollowed ? AnalysisMiss::None : AnalysisMiss::VariedMemberObject,
           Obj);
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
      bool VariesIn = variesIn(Arg);
      if (!Forced && !VariesIn)
        continue;
      // What it names is handed to the constructor, which may write it.
      if (Forced) {
        std::set<const VarDecl*> Named;
        collectVars(Arg, Named);
        take(Named,
             variesFollowed(Arg) ? AnalysisMiss::None
                                 : AnalysisMiss::VariedConstructorArgument,
             Arg);
      }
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

  // What was taken to vary only for a reason the walk names, and found to
  // vary no other way: the remark says why it keeps the adjoint.
  for (const auto& [VD, T] : Conservative)
    if (!Followed.count(VD) && !Seeds.count(VD) && !BaseDecls.count(VD) &&
        VD->getDeclContext()->getRedeclContext() == Def)
      m_DiffReq.recordMiss(T.Why, T.At->getBeginLoc());
  m_DiffReq.getVariedDecls() = GraphDecls;
  m_ResSet = GraphStmts;
  m_DiffReq.clearCallActivity();
  for (const CallVerdict& CV : Calls)
    m_DiffReq.recordCallActivity(CV.CE, CV.Varied);
}
} // namespace clad
