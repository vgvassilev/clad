#include "clad/Differentiator/AccessCheckVisitor.h"

#include "AccessAnalysis.h"
#include "Analyses.h"
#include "ConstantFolder.h"

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DerivativeBuilder.h"
#include "clad/Differentiator/DiffMode.h"
#include "clad/Differentiator/DiffPlanner.h"
#include "clad/Differentiator/StmtClone.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/Basic/Diagnostic.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Scope.h"
#include "clang/Sema/Sema.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/SaveAndRestore.h"

#include <map>
#include <optional>
#include <string>
#include <vector>

using namespace clang;

namespace clad {

namespace {
/// The variables a body declares, parameters of lambdas aside, in the order
/// a walk meets them. The same order in a body and its clone pairs them up.
class VarCollector : public RecursiveASTVisitor<VarCollector> {
public:
  std::vector<VarDecl*> Vars;
  bool VisitVarDecl(VarDecl* VD) {
    if (!isa<ParmVarDecl>(VD))
      Vars.push_back(VD);
    return true;
  }
};

/// Points each reference to a variable of the original at the clone's, by
/// the map alone: a lookup by name could find another declaration.
class Remapper : public RecursiveASTVisitor<Remapper> {
  const llvm::DenseMap<const VarDecl*, VarDecl*>& m_Map;

public:
  explicit Remapper(const llvm::DenseMap<const VarDecl*, VarDecl*>& Map)
      : m_Map(Map) {}
  bool VisitDeclRefExpr(DeclRefExpr* DRE) {
    if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
      auto It = m_Map.find(VD);
      if (It != m_Map.end()) {
        DRE->setDecl(It->second);
        It->second->setReferenced();
        It->second->setIsUsed();
      }
    }
    return true;
  }
};

/// Whether a body has a construct the clone does not handle yet.
class Unsupported : public RecursiveASTVisitor<Unsupported> {
public:
  bool Found = false;
  bool VisitLambdaExpr(LambdaExpr*) {
    Found = true;
    return false;
  }
  bool VisitCXXTryStmt(CXXTryStmt*) {
    Found = true;
    return false;
  }
  // StmtClone has no case for it.
  bool VisitCXXForRangeStmt(CXXForRangeStmt*) {
    Found = true;
    return false;
  }
};
} // namespace

/// Whether a load or store of \p E can be reported: an object in memory the
/// runtime can take the address of.
static bool canHook(const Expr* E) {
  if (!E || !E->isGLValue() || E->refersToBitField() ||
      E->refersToVectorElement() || E->refersToMatrixElement())
    return false;
  QualType T = E->getType();
  return T->isObjectType() && !T->isIncompleteType() && !T->isDependentType();
}

Expr* AccessCheckVisitor::intLit(long long V) {
  if (V < 0)
    return BuildOp(UO_Minus, intLit(-V));
  return ConstantFolder::synthesizeLiteral(m_Context.LongLongTy, m_Context,
                                           static_cast<uint64_t>(V));
}

Expr* AccessCheckVisitor::sizeLit(QualType T) {
  return ConstantFolder::synthesizeLiteral(
      m_Context.UnsignedLongTy, m_Context,
      static_cast<uint64_t>(m_Context.getTypeSizeInChars(T).getQuantity()));
}

Expr* AccessCheckVisitor::elemSizeLit(QualType T) {
  if (const auto* AT = m_Context.getAsConstantArrayType(T))
    return sizeLit(AT->getElementType());
  return sizeLit(T);
}

static NamespaceDecl* runtimeNamespace(Sema& S) {
  NamespaceDecl* Clad = utils::GetCladNamespace(S);
  return utils::LookupNSD(S, "access_check", /*shouldExist=*/false, Clad);
}

Expr* AccessCheckVisitor::hook(llvm::StringRef Name,
                               llvm::MutableArrayRef<Expr*> Args) {
  NamespaceDecl* Clad = utils::GetCladNamespace(m_Sema);
  NamespaceDecl* NS = runtimeNamespace(m_Sema);
  CXXScopeSpec SS;
  SS.Extend(m_Context, Clad, noLoc, noLoc);
  SS.Extend(m_Context, NS, noLoc, noLoc);
  DeclarationNameInfo DNI(&m_Context.Idents.get(Name), noLoc);
  LookupResult R(m_Sema, DNI, Sema::LookupOrdinaryName);
  m_Sema.LookupQualifiedName(R, NS);
  if (R.empty())
    return nullptr;
  Expr* Callee = utils::BuildDeclarationNameExpr(m_Sema, SS, R);
  return BuildCallExpr(Callee, Args);
}

QualType AccessCheckVisitor::runtimeType(llvm::StringRef Name) {
  NamespaceDecl* NS = runtimeNamespace(m_Sema);
  LookupResult R(m_Sema, &m_Context.Idents.get(Name), noLoc,
                 Sema::LookupOrdinaryName);
  m_Sema.LookupQualifiedName(R, NS);
  const auto* RD = cast<CXXRecordDecl>(R.getFoundDecl());
  return clad_compat::getRecordType(m_Context, RD);
}

bool isCheckableCallee(const FunctionDecl* FD, const SourceManager& SM) {
  if (!FD || isa<CXXMethodDecl>(FD) || FD->isVariadic())
    return false;
  const FunctionDecl* Def = FD->getDefinition();
  return Def && isa_and_nonnull<CompoundStmt>(Def->getBody()) &&
         !SM.isInSystemHeader(Def->getLocation());
}

FunctionDecl* AccessCheckVisitor::checkedCallee(const FunctionDecl* FD) {
  if (FD && FD->getCanonicalDecl() == m_DiffReq.Function->getCanonicalDecl())
    return m_Derivative;
  if (!isCheckableCallee(FD, m_Sema.getSourceManager()))
    return nullptr;
  // The planner planned it, before this clone.
  DiffRequest R;
  R.Function = FD;
  R.Mode = DiffMode::access_check;
  R.BaseFunctionName = utils::ComputeEffectiveFnName(FD);
  R.VerboseDiags = false;
  return FindDerivedFunction(R);
}

void AccessCheckVisitor::emitFrame(
    const FunctionDecl* Def,
    const llvm::DenseMap<const VarDecl*, VarDecl*>& Map) {
  const AccessSummary& S = AccessAnalysis::forContext(m_Context).get(Def);
  // The locations the runtime can find: variables and the pointees of
  // pointer and reference parameters. What is reached through stored
  // pointers, the elements of containers and unknown memory have no address
  // of their own here.
  m_Sum = &S;
  std::map<Loc, unsigned> Ids;
  auto consider = [&](const Loc& L) {
    if (L.Elems || !L.VD || (L.K != Loc::Var && L.K != Loc::Pointee))
      return;
    if (L.K == Loc::Var && L.VD->getType()->isReferenceType())
      return;
    if (L.K == Loc::Pointee && !isa<ParmVarDecl>(L.VD))
      return;
    Ids.try_emplace(L, Ids.size());
  };
  for (const RegionMap* M : {&S.Read, &S.Write, &S.In})
    for (const auto& E : *M)
      consider(E.first);

  for (const auto& [L, Id] : Ids)
    m_Ids[{L.K, L.VD, L.Elems}] = Id;
  unsigned NumParams = Def->getNumParams();
  llvm::SmallVector<Expr*, 3> FrameArgs = {
      utils::CreateStringLiteral(m_Context, Def->getQualifiedNameAsString()),
      ConstantFolder::synthesizeLiteral(m_Context.UnsignedIntTy, m_Context,
                                        Ids.size()),
      ConstantFolder::synthesizeLiteral(m_Context.UnsignedIntTy, m_Context,
                                        NumParams)};
  m_Frame = BuildVarDecl(runtimeType("Frame"), "_clad_frame",
                         BuildInitList(FrameArgs), /*DirectInit=*/true);
  addToCurrentBlock(BuildDeclStmt(m_Frame));

  auto call = [&](llvm::StringRef Name, llvm::SmallVector<Expr*, 8> Args) {
    Args.insert(Args.begin(), BuildDeclRef(m_Frame));
    if (Expr* C = hook(Name, Args))
      addToCurrentBlock(C);
  };
  auto mapped = [&](const VarDecl* VD) -> VarDecl* {
    auto It = Map.find(VD);
    return It == Map.end() ? nullptr : It->second;
  };

  // The values of the integer parameters a region may be bounded by.
  for (unsigned I = 0; I != NumParams; ++I) {
    const ParmVarDecl* P = Def->getParamDecl(I);
    if (P->getType()->isIntegralOrEnumerationType())
      if (VarDecl* NP = mapped(P))
        call("param", {intLit(I), BuildDeclRef(NP)});
  }

  for (const auto& [L, Id] : Ids) {
    std::string Name =
        (L.K == Loc::Pointee ? "*" : "") + L.VD->getNameAsString();
    // Why the analysis could not bound what the function writes through a
    // pointer parameter, for the gaps a run shows.
    if (L.K == Loc::Pointee)
      if (const auto* P = dyn_cast<ParmVarDecl>(L.VD)) {
        auto X = S.Extents.find(P);
        if (X != S.Extents.end() && !X->second.isProven() &&
            X->second.Why != AnalysisMiss::None) {
          std::string Why =
              std::string("written extent unknown: ") + detailOf(X->second.Why);
          PresumedLoc PL =
              m_Sema.getSourceManager().getPresumedLoc(X->second.At);
          if (PL.isValid())
            Why += " at line " + std::to_string(PL.getLine());
          call("why", {intLit(Id), utils::CreateStringLiteral(m_Context, Why)});
        }
      }
    call("locName", {intLit(Id), utils::CreateStringLiteral(m_Context, Name)});
    VarDecl* NV = mapped(L.VD);
    if (L.K == Loc::Var) {
      if (L.VD->hasGlobalStorage() && !L.VD->isStaticLocal()) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        auto* G = const_cast<VarDecl*>(L.VD);
        call("base", {intLit(Id), BuildOp(UO_AddrOf, BuildDeclRef(G)),
                      sizeLit(G->getType()), elemSizeLit(G->getType())});
      } else if (isa<ParmVarDecl>(L.VD) && NV) {
        call("base", {intLit(Id), BuildOp(UO_AddrOf, BuildDeclRef(NV)),
                      sizeLit(NV->getType()), elemSizeLit(NV->getType())});
      } else if (NV) {
        m_LocalIds[NV] = Id;
      }
      continue;
    }
    if (!NV)
      continue;
    QualType T = NV->getType();
    QualType PT = T->getPointeeType();
    if (PT.isNull() || PT->isVoidType() || PT->isIncompleteType() ||
        PT->isFunctionType())
      continue;
    if (T->isPointerType())
      call("base",
           {intLit(Id), BuildDeclRef(NV), intLit(/*V=*/0), elemSizeLit(PT)});
    else
      call("base", {intLit(Id), BuildOp(UO_AddrOf, BuildDeclRef(NV)),
                    sizeLit(PT), elemSizeLit(PT)});
  }

  // The rules: what each location may have read, written and read first.
  auto paramIndex = [&](const ValueDecl* Sym) -> int {
    const auto* P = dyn_cast_or_null<ParmVarDecl>(Sym);
    return P && P->getDeclContext() == Def
               ? static_cast<int>(P->getFunctionScopeIndex())
               : -1;
  };
  auto rules = [&](const RegionMap& M, char Set) {
    for (const auto& [L, R] : M) {
      auto It = Ids.find(L);
      if (It == Ids.end() || R.Empty)
        continue;
      int LoP = paramIndex(R.Lo.Sym);
      int HiP = paramIndex(R.Hi.Sym);
      // A bound over anything but a parameter is not known at run time: the
      // rule allows the whole location.
      bool Whole = R.Whole || (R.Lo.Sym && LoP < 0) || (R.Hi.Sym && HiP < 0);
      call("rule",
           {intLit(It->second), intLit(Set), intLit(Whole ? 1 : 0), intLit(LoP),
            intLit(R.Lo.Off), intLit(HiP), intLit(R.Hi.Off)});
    }
  };
  rules(S.Read, 'R');
  rules(S.Write, 'W');
  rules(S.In, 'I');

  // The def-use graph: a site per expression writes are attributed to, and
  // per expression reads are, the sites they may see.
  SourceManager& SM = m_Sema.getSourceManager();
  auto where = [&](const Stmt* St) {
    PresumedLoc PL = SM.getPresumedLoc(St->getBeginLoc());
    std::string W = PL.isValid() ? std::to_string(PL.getLine()) + ":" +
                                       std::to_string(PL.getColumn())
                                 : std::string("?");
    return utils::CreateStringLiteral(m_Context, W);
  };
  m_DefSites.clear();
  m_UseIds.clear();
  for (const AccessEvent& Ev : S.Events)
    if (Ev.Write && Ev.At && !m_DefSites.count(Ev.At)) {
      int Site = static_cast<int>(m_DefSites.size());
      m_DefSites[Ev.At] = Site;
      call("du_site", {intLit(Site), where(Ev.At)});
    }
  struct UseInfo {
    std::set<int> Defs;
    bool Call = false;
    bool Entry = false;
  };
  std::map<const Stmt*, UseInfo> Uses;
  for (const AccessEvent& Ev : S.Events) {
    if (Ev.Write || !Ev.At)
      continue;
    UseInfo& U = Uses[Ev.At];
    U.Entry = U.Entry || Ev.FromEntry;
    for (unsigned D : Ev.Defs) {
      const Stmt* At = S.Events[D].At;
      if (!At)
        continue;
      U.Defs.insert(m_DefSites[At]);
      U.Call = U.Call || isa<CallExpr>(At) || isa<CXXConstructExpr>(At);
      // A container's elements written by its declaration are written in
      // its constructor, which the check does not see: a read of them may
      // find no write recorded, as of a value from before the call.
      U.Entry = U.Entry || (S.Events[D].L.Elems && isa<DeclStmt>(At));
    }
  }
  for (const auto& [At, U] : Uses) {
    int Id = static_cast<int>(m_UseIds.size());
    m_UseIds[At] = Id;
    call("du_use", {intLit(Id), intLit(U.Entry ? 1 : 0), intLit(U.Call ? 1 : 0),
                    where(At)});
    for (int D : U.Defs)
      call("du_allow", {intLit(Id), intLit(D)});
  }
}

Expr* AccessCheckVisitor::hookDefUse(llvm::StringRef Hook, Expr* E, Expr* W) {
  auto O = m_Orig.find(E);
  if (!W || O == m_Orig.end() || !m_Sum)
    return W;
  auto U = m_UseIds.find(O->second);
  auto D = m_DefSites.find(O->second);
  int Use = U == m_UseIds.end() ? -1 : U->second;
  int Site = D == m_DefSites.end() ? -2 : D->second;
  llvm::SmallVector<Expr*, 4> Args = {BuildDeclRef(m_Frame), W};
  if (Hook == "rd") {
    if (Use < 0)
      return W;
    Args.push_back(intLit(Use));
    return hook("du_rd", Args);
  }
  if (Hook == "wr") {
    Args.push_back(intLit(Site));
    return hook("du_wr", Args);
  }
  if (Use < 0)
    return W;
  Args.push_back(intLit(Use));
  Args.push_back(intLit(Site));
  return hook("du_rw", Args);
}

void AccessCheckVisitor::pairNodes(const Stmt* O, Stmt* C) {
  if (!O || !C || O->getStmtClass() != C->getStmtClass())
    return;
  m_Orig[C] = O;
  auto OC = O->children();
  auto CC = C->children();
  if (std::distance(OC.begin(), OC.end()) !=
      std::distance(CC.begin(), CC.end()))
    return;
  auto CI = CC.begin();
  for (const Stmt* OS : OC)
    pairNodes(OS, *CI++);
}

Expr* AccessCheckVisitor::hookAccess(llvm::StringRef Hook, Expr* E) {
  llvm::SmallVector<Expr*, 1> Plain = {E};
  auto O = m_Orig.find(E);
  if (O == m_Orig.end() || !m_Sum)
    return hook(Hook, Plain);
  auto It = m_Sum->Lvalues.find(cast<Expr>(O->second));
  if (It == m_Sum->Lvalues.end() || It->second.size() != 1)
    return hookDefUse(Hook, E, hook(Hook, Plain));
  const LvalueTarget& T = It->second.front();
  auto Id = m_Ids.find({T.L.K, T.L.VD, T.L.Elems});
  if (Id == m_Ids.end() || T.R.Empty)
    return hookDefUse(Hook, E, hook(Hook, Plain));
  // A bound in terms of a loop index or a parameter is that variable of the
  // clone plus the offset, evaluated where the access is.
  bool Whole = T.R.Whole;
  auto bound = [&](const Bound& B) -> Expr* {
    if (!B.Sym)
      return intLit(B.Off);
    const auto* VD = dyn_cast<VarDecl>(B.Sym);
    auto V = VD ? m_Vars.find(VD) : m_Vars.end();
    if (V == m_Vars.end()) {
      Whole = true;
      return intLit(0);
    }
    return BuildOp(BO_Add, BuildDeclRef(V->second), intLit(B.Off));
  };
  Expr* Lo = Whole ? intLit(0) : bound(T.R.Lo);
  Expr* Hi = Whole ? intLit(0) : bound(T.R.Hi);
  llvm::SmallVector<Expr*, 6> Args = {
      BuildDeclRef(m_Frame), E,  intLit(Id->second),
      intLit(Whole ? 1 : 0), Lo, Hi};
  if (Expr* Call = hook((Hook + "1").str(), Args))
    return hookDefUse(Hook, E, Call);
  return hookDefUse(Hook, E, hook(Hook, Plain));
}

Stmt* AccessCheckVisitor::guardFor(VarDecl* VD) {
  auto It = m_LocalIds.find(VD);
  if (It == m_LocalIds.end() || !VD->hasLocalStorage() ||
      VD->getType()->isReferenceType() || VD->getType()->isIncompleteType())
    return nullptr;
  llvm::SmallVector<Expr*, 5> Args = {BuildDeclRef(m_Frame), intLit(It->second),
                                      BuildOp(UO_AddrOf, BuildDeclRef(VD)),
                                      sizeLit(VD->getType()),
                                      elemSizeLit(VD->getType())};
  VarDecl* G = BuildVarDecl(runtimeType("Local"), "_clad_local",
                            BuildInitList(Args), /*DirectInit=*/true);
  return BuildDeclStmt(G);
}

Stmt* AccessCheckVisitor::instrument(Stmt* S) {
  if (!S)
    return S;
  // Nothing in these is evaluated, or it is evaluated as a constant.
  if (isa<UnaryExprOrTypeTraitExpr>(S) || isa<ConstantExpr>(S) ||
      isa<CXXTypeidExpr>(S) || isa<CXXNoexceptExpr>(S))
    return S;
  if (auto* CS = dyn_cast<CompoundStmt>(S)) {
    Stmts Out;
    for (Stmt* C : CS->body()) {
      auto O = m_Orig.find(C);
      Stmt* N = instrument(C);
      Out.push_back(N);
      if (auto* DS = dyn_cast_or_null<DeclStmt>(N))
        for (Decl* D : DS->decls())
          if (auto* VD = dyn_cast<VarDecl>(D)) {
            if (Stmt* G = guardFor(VD))
              Out.push_back(G);
            auto Site = O == m_Orig.end() ? m_DefSites.end()
                                          : m_DefSites.find(O->second);
            if (Site != m_DefSites.end() && m_Frame &&
                !VD->getType()->isReferenceType() &&
                !VD->getType()->isIncompleteType()) {
              llvm::SmallVector<Expr*, 3> Args = {BuildDeclRef(m_Frame),
                                                  BuildDeclRef(VD),
                                                  intLit(Site->second)};
              if (Expr* Def = hook("du_decl", Args))
                Out.push_back(Def);
            }
          }
    }
    return MakeCompoundStmt(Out);
  }
  // A for loop's declaration runs once, before it: `{ int i = 0; for (; ...)
  // }`, so that its initialization is recorded as any other declaration's.
  if (auto* FS = dyn_cast<ForStmt>(S))
    if (isa_and_nonnull<DeclStmt>(FS->getInit())) {
      Stmt* Init = FS->getInit();
      FS->setInit(nullptr);
      if (auto O = m_Orig.find(FS); O != m_Orig.end())
        pairNodes(cast<ForStmt>(O->second)->getInit(), Init);
      Stmts Lifted = {Init, FS};
      return instrument(MakeCompoundStmt(Lifted));
    }
  for (Stmt*& C : S->children())
    C = instrument(C);

  if (auto* ICE = dyn_cast<ImplicitCastExpr>(S)) {
    if (ICE->getCastKind() == CK_LValueToRValue && canHook(ICE->getSubExpr())) {
      if (Expr* W = hookAccess("rd", ICE->getSubExpr()))
        ICE->setSubExpr(W);
    }
    return S;
  }
  if (auto* BO = dyn_cast<BinaryOperator>(S)) {
    if (BO->isAssignmentOp() && canHook(BO->getLHS())) {
      if (Expr* W = hookAccess(BO->getOpcode() == BO_Assign ? "wr" : "rw",
                               BO->getLHS()))
        BO->setLHS(W);
    }
    return S;
  }
  if (auto* UO = dyn_cast<UnaryOperator>(S)) {
    if (UO->isIncrementDecrementOp() && canHook(UO->getSubExpr())) {
      if (Expr* W = hookAccess("rw", UO->getSubExpr()))
        UO->setSubExpr(W);
    }
    return S;
  }
  // A block from new: its extent bounds the pointees that point into it.
  if (auto* NE = dyn_cast<CXXNewExpr>(S)) {
    if (NE->getNumPlacementArgs() ||
        NE->getAllocatedType()->isDependentType() ||
        NE->getAllocatedType()->isIncompleteType())
      return S;
    Expr* Bytes = sizeLit(NE->getAllocatedType());
    if (NE->isArray()) {
      auto Count = NE->getArraySize();
      if (!Count || !*Count || (*Count)->HasSideEffects(m_Context))
        return S;
      Expr* N = utils::StmtClone(m_Sema, m_Context).Clone(*Count);
      Bytes = BuildOp(BO_Mul, Bytes, N);
    }
    llvm::SmallVector<Expr*, 2> Args = {NE, Bytes};
    if (Expr* W = hook("heap", Args))
      return W;
    return S;
  }
  if (auto* CE = dyn_cast<CallExpr>(S)) {
    if (isa<CXXMemberCallExpr>(CE) || isa<CXXOperatorCallExpr>(CE))
      return S;
    if (FunctionDecl* Clone = checkedCallee(CE->getDirectCallee()))
      if (auto* DRE = dyn_cast<DeclRefExpr>(CE->getCallee()->IgnoreImpCasts()))
        DRE->setDecl(Clone);
    return S;
  }
  return S;
}

DerivativeAndOverload AccessCheckVisitor::Derive() {
  const FunctionDecl* FD = m_DiffReq.Function;
  const FunctionDecl* Def = FD->getDefinition();
  Unsupported U;
  if (Def && Def->getBody())
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    U.TraverseStmt(const_cast<Stmt*>(Def->getBody()));
  if (!Def || !isa_and_nonnull<CompoundStmt>(Def->getBody()) ||
      isa<CXXMethodDecl>(FD) || U.Found) {
    if (m_DiffReq.VerboseDiags)
      utils::diag(m_Sema, DiagnosticsEngine::Error, FD->getLocation(),
                  "clad::check_access needs a free function with a body and "
                  "without lambdas, try blocks or range-based for loops; '%0' "
                  "is not one")
          << FD->getNameAsString();
    return {};
  }

  // The runtime is opt-in: a program that checks includes it.
  if (!runtimeNamespace(m_Sema)) {
    if (m_DiffReq.VerboseDiags)
      utils::diag(m_Sema, DiagnosticsEngine::Error, FD->getLocation(),
                  "clad::check_access needs its runtime; include "
                  "'clad/Differentiator/AccessCheck.h'");
    return {};
  }

  std::string Name = utils::ComputeEffectiveFnName(FD) + "_access_check";
  DeclarationNameInfo DNI = utils::BuildDeclarationNameInfo(m_Sema, Name);
  llvm::SaveAndRestore<DeclContext*> SaveContext(m_Sema.CurContext);
  llvm::SaveAndRestore<Scope*> SaveScope(getCurrentScope(),
                                         getEnclosingNamespaceOrTUScope());
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  auto* DC = const_cast<DeclContext*>(FD->getDeclContext());
  m_Sema.CurContext = DC;
  SourceLocation Loc{FD->getLocation()};
  ClonedFunction Cloned = m_Builder.cloneFunction(FD, *this, m_Sema.CurContext,
                                                  Loc, DNI, FD->getType());
  m_Derivative = Cloned.fd;

  beginScope(Scope::FunctionPrototypeScope | Scope::FunctionDeclarationScope |
             Scope::DeclScope);
  m_Sema.PushFunctionScope();
  m_Sema.PushDeclContext(getCurrentScope(), m_Derivative);

  llvm::DenseMap<const VarDecl*, VarDecl*> Map;
  llvm::SmallVector<ParmVarDecl*, 8> Params;
  for (unsigned I = 0, E = FD->getNumParams(); I != E; ++I) {
    const ParmVarDecl* P = FD->getParamDecl(I);
    ParmVarDecl* NP =
        utils::BuildParmVarDecl(m_Sema, m_Derivative, P->getIdentifier(),
                                P->getType(), P->getStorageClass());
    if (NP->getIdentifier())
      m_Sema.PushOnScopeChains(NP, getCurrentScope(), /*AddToContext=*/false);
    Params.push_back(NP);
    Map[P] = NP;
    Map[Def->getParamDecl(I)] = NP;
  }
  utils::SetParams(m_Derivative, Params);
  m_Derivative->setBody(nullptr);

  if (!m_DiffReq.DeclarationOnly) {
    beginScope(Scope::FnScope | Scope::DeclScope);
    m_DerivativeFnScope = getCurrentScope();
    beginBlock();

    utils::StmtClone Cloner(m_Sema, m_Context);
    Stmt* Body = Cloner.Clone(Def->getBody());
    VarCollector Orig;
    VarCollector Copy;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    Orig.TraverseStmt(const_cast<Stmt*>(Def->getBody()));
    Copy.TraverseStmt(Body);
    assert(Orig.Vars.size() == Copy.Vars.size() && "clone declares others");
    for (std::size_t I = 0, E = Orig.Vars.size(); I != E; ++I) {
      Map[Orig.Vars[I]] = Copy.Vars[I];
      Copy.Vars[I]->setDeclContext(m_Derivative);
      Copy.Vars[I]->setLexicalDeclContext(m_Derivative);
    }
    Remapper(Map).TraverseStmt(Body);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    pairNodes(Def->getBody(), Body);
    for (const auto& [From, To] : Map)
      m_Vars[From] = To;

    emitFrame(Def, Map);
    Body = instrument(Body);
    for (Stmt* S : cast<CompoundStmt>(Body)->body())
      addToCurrentBlock(S);

    Stmt* FnBody = endBlock();
    m_Derivative->setBody(FnBody);
    endScope();
  }
  m_Sema.PopFunctionScopeInfo();
  m_Sema.PopDeclContext();
  endScope();
  return DerivativeAndOverload{m_Derivative, nullptr};
}

} // namespace clad
