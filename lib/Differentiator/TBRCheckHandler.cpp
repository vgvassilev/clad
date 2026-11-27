#include "TBRCheckHandler.h"

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/DiffPlanner.h"
#include "clad/Differentiator/ReverseModeVisitor.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/Expr.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/PrettyPrinter.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Sema/Sema.h"

#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <functional>
#include <string>
#include <utility>

using namespace clang;

namespace clad {

namespace {
/// The loads in a reverse block of an lvalue made of primal variables alone.
class PrimalLoads : public RecursiveASTVisitor<PrimalLoads> {
  using Base = RecursiveASTVisitor<PrimalLoads>;
  const llvm::SmallPtrSetImpl<const VarDecl*>& m_Primal;
  const llvm::SmallPtrSetImpl<const VarDecl*>& m_Skip;
  /// For each pullback the reverse calls, by name, the arguments it is
  /// passed for parameters TBR found it does not read: passing them reads
  /// nothing the pullback uses.
  const llvm::StringMap<llvm::SmallVector<unsigned, 2>>& m_Unread;

  /// Whether every variable \p E names is primal and none is declared by
  /// the statement itself, and \p E calls nothing.
  bool onlyPrimal(const Stmt* E) const {
    if (isa<CallExpr>(E) || isa<CXXConstructExpr>(E))
      return false;
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
      return VD && m_Primal.contains(VD) && !m_Skip.contains(VD);
    }
    for (const Stmt* C : E->children())
      if (C && !onlyPrimal(C))
        return false;
    return true;
  }

  /// The derivative's parameters, which have their values from its entry.
  const llvm::SmallPtrSetImpl<const VarDecl*>& m_Params;

  /// The guards the walk is under, each a condition and whether the branch
  /// runs when it holds: a branch of `c ? a : b`, the right side of `&&` or
  /// `||`, a branch of an if. The reverse sweep reads what is there only
  /// when they hold.
  llvm::SmallVector<std::pair<const Expr*, bool>, 2> m_Guards;
  /// How many of them the check cannot evaluate where the statement starts:
  /// one that names a variable it does not have there, calls or writes, and
  /// the body of a loop, whose condition holds per iteration.
  unsigned m_Unknown = 0;

  /// Whether \p E can be evaluated at the start of the statement as in its
  /// reverse: it names only primal variables and the derivative's
  /// parameters, and calls and writes nothing.
  bool evaluable(const Expr* E) const {
    return !E->HasSideEffects(m_C) && namesOnlyKnown(E);
  }
  bool namesOnlyKnown(const Stmt* E) const {
    if (isa<CallExpr>(E) || isa<CXXConstructExpr>(E))
      return false;
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
      return VD && !m_Skip.contains(VD) &&
             (m_Primal.contains(VD) || m_Params.contains(VD));
    }
    return llvm::all_of(E->children(),
                        [&](const Stmt* C) { return !C || namesOnlyKnown(C); });
  }
  const ASTContext& m_C;

  /// Whether \p E goes through memory: an element, `*p` or `p->f`.
  static bool dereferences(const Stmt* E) {
    if (isa<ArraySubscriptExpr>(E))
      return true;
    if (const auto* UO = dyn_cast<UnaryOperator>(E);
        UO && UO->getOpcode() == UO_Deref)
      return true;
    if (const auto* ME = dyn_cast<MemberExpr>(E); ME && ME->isArrow())
      return true;
    return llvm::any_of(E->children(),
                        [](const Stmt* C) { return C && dereferences(C); });
  }

  /// Walks \p S under the guard \p Cond == \p Holds, or a guard it cannot
  /// evaluate where \p Cond is null.
  bool guarded(Stmt* S, const Expr* Cond, bool Holds) {
    if (!S)
      return true;
    bool Known = Cond && evaluable(Cond);
    if (Known)
      m_Guards.emplace_back(Cond, Holds);
    else
      ++m_Unknown;
    bool Go = TraverseStmt(S);
    if (Known)
      m_Guards.pop_back();
    else
      --m_Unknown;
    return Go;
  }

  /// Walks the parts of the loop \p S with \p Walk, the walk of the base
  /// visitor, under a guard it cannot evaluate: its condition holds per
  /// iteration. Not through TraverseStmt, which comes back here for S.
  template <class LoopT, class WalkT> bool unknownGuard(LoopT* S, WalkT Walk) {
    ++m_Unknown;
    bool Go = Walk(S);
    --m_Unknown;
    return Go;
  }

public:
  /// A read the reverse sweep makes, and the guards it makes it under.
  struct Load {
    const Expr* E;
    llvm::SmallVector<std::pair<const Expr*, bool>, 2> Guards;
  };
  llvm::SmallVector<Load, 4> Loads;

  PrimalLoads(const llvm::SmallPtrSetImpl<const VarDecl*>& Primal,
              const llvm::SmallPtrSetImpl<const VarDecl*>& Skip,
              const llvm::StringMap<llvm::SmallVector<unsigned, 2>>& Unread,
              const llvm::SmallPtrSetImpl<const VarDecl*>& Params,
              const ASTContext& C)
      : m_Primal(Primal), m_Skip(Skip), m_Unread(Unread), m_Params(Params),
        m_C(C) {}

  bool TraverseCallExpr(CallExpr* CE) {
    const FunctionDecl* FD = CE->getDirectCallee();
    auto It = FD && FD->getIdentifier() ? m_Unread.find(FD->getName())
                                        : m_Unread.end();
    if (It == m_Unread.end())
      return RecursiveASTVisitor::TraverseCallExpr(CE);
    if (!TraverseStmt(CE->getCallee()))
      return false;
    for (unsigned I = 0, N = CE->getNumArgs(); I != N; ++I)
      if (!llvm::is_contained(It->second, I) && !TraverseStmt(CE->getArg(I)))
        return false;
    return true;
  }
  bool TraverseCXXMemberCallExpr(CXXMemberCallExpr* CE) {
    return TraverseCallExpr(CE);
  }

  bool TraverseConditionalOperator(ConditionalOperator* CO) {
    return TraverseStmt(CO->getCond()) &&
           guarded(CO->getTrueExpr(), CO->getCond(), /*Holds=*/true) &&
           guarded(CO->getFalseExpr(), CO->getCond(), /*Holds=*/false);
  }
  bool TraverseBinaryOperator(BinaryOperator* BO) {
    if (!BO->isLogicalOp())
      return RecursiveASTVisitor::TraverseBinaryOperator(BO);
    return TraverseStmt(BO->getLHS()) &&
           guarded(BO->getRHS(), BO->getLHS(), BO->getOpcode() == BO_LAnd);
  }
  bool TraverseIfStmt(IfStmt* IS) {
    // A condition variable is declared by the if: no value before it.
    const Expr* Cond = IS->getInit() || IS->getConditionVariableDeclStmt()
                           ? nullptr
                           : IS->getCond();
    return TraverseStmt(IS->getInit()) &&
           TraverseStmt(IS->getConditionVariableDeclStmt()) &&
           TraverseStmt(IS->getCond()) &&
           guarded(IS->getThen(), Cond, /*Holds=*/true) &&
           guarded(IS->getElse(), Cond, /*Holds=*/false);
  }
  bool TraverseForStmt(ForStmt* FS) {
    return unknownGuard(
        FS, [this](ForStmt* L) { return Base::TraverseForStmt(L); });
  }
  bool TraverseWhileStmt(WhileStmt* WS) {
    return unknownGuard(
        WS, [this](WhileStmt* L) { return Base::TraverseWhileStmt(L); });
  }
  bool TraverseDoStmt(DoStmt* DS) {
    return unknownGuard(DS,
                        [this](DoStmt* L) { return Base::TraverseDoStmt(L); });
  }

  bool VisitImplicitCastExpr(ImplicitCastExpr* ICE) {
    if (ICE->getCastKind() != CK_LValueToRValue)
      return true;
    const Expr* E = ICE->getSubExpr();
    QualType T = E->getType();
    // A scalar compares by its bytes; a record's padding would not.
    if (!T->isScalarType() || T->isMemberPointerType() ||
        E->refersToBitField() || !onlyPrimal(E))
      return true;
    // A variable is safe to read anywhere. A read through memory under a
    // guard, `_d_x ? _d_x[i] : 0.`, the check makes only where the guard
    // holds, as the reverse sweep does: through a null pointer otherwise.
    // Under a guard it cannot evaluate it does not make it.
    bool Deref = dereferences(E);
    if (Deref && m_Unknown)
      return true;
    Loads.push_back({E, {}});
    if (Deref)
      Loads.back().Guards = m_Guards;
    return true;
  }
};
} // namespace

void TBRCheckHandler::ActOnStartOfDifferentiateSingleStmt() {
  if (m_RMV)
    m_ForwardStart.push_back(m_RMV->getCurrentBlock(direction::forward).size());
}

void TBRCheckHandler::ActBeforeFinalizingDifferentiateSingleStmt(
    const direction& d) {
  if (!m_RMV || d != direction::reverse || m_ForwardStart.empty())
    return;
  std::size_t Start = m_ForwardStart.back();
  m_ForwardStart.pop_back();
  const Stmt* S = m_RMV->m_CurrentSingleStmt;
  // A compound statement's own reverse is its children's, which are checked
  // where each is differentiated.
  if (!S || !(isa<Expr>(S) || isa<DeclStmt>(S) || isa<ReturnStmt>(S)))
    return;
  // A constexpr derivative may run at compile time, where the runtime cannot.
  if (m_RMV->m_Derivative->isConstexpr())
    return;
  ASTContext& C = m_RMV->m_Context;
  // The runtime is opt-in: a program built with -fcheck-tbr includes it.
  if (!utils::LookupNSD(m_RMV->m_Sema, "tbr_check", /*shouldExist=*/false,
                        utils::GetCladNamespace(m_RMV->m_Sema)))
    return;

  // Primal variables: the derivative's parameters that are the function's,
  // and the clones of its locals.
  llvm::SmallPtrSet<const VarDecl*, 16> Primal;
  llvm::StringSet<> ParamNames;
  for (const ParmVarDecl* P : m_RMV->m_DiffReq.Function->parameters())
    ParamNames.insert(P->getName());
  for (const ParmVarDecl* P : m_RMV->m_Derivative->parameters())
    if (!P->getName().empty() && ParamNames.contains(P->getName()))
      Primal.insert(P);
  for (const auto& R : m_RMV->m_DeclReplacements)
    Primal.insert(R.second);
  // Variables the statement declares have no value before it runs.
  llvm::SmallPtrSet<const VarDecl*, 4> Skip;
  if (const auto* DS = dyn_cast<DeclStmt>(S))
    for (const Decl* D : DS->decls())
      if (const auto* VD = dyn_cast<VarDecl>(D)) {
        auto It = m_RMV->m_DeclReplacements.find(VD);
        if (It != m_RMV->m_DeclReplacements.end())
          Skip.insert(It->second);
      }

  // The pullbacks of the calls the statement makes, and the parameters TBR
  // found each does not read, from the summaries it used.
  llvm::StringMap<llvm::SmallVector<unsigned, 2>> Unread;
  const ParamInfo& Used = m_RMV->m_DiffReq.getUsedParams();
  std::function<void(const Stmt*)> calls = [&](const Stmt* St) {
    if (!St)
      return;
    if (const auto* CE = dyn_cast<CallExpr>(St))
      if (const FunctionDecl* FD = CE->getDirectCallee()) {
        auto It = Used.find(FD);
        if (It != Used.end() && FD->getIdentifier()) {
          llvm::SmallVector<unsigned, 2>& Args =
              Unread.try_emplace((FD->getName() + "_pullback").str())
                  .first->second;
          for (unsigned I = 0, N = FD->getNumParams(); I != N; ++I)
            if (!It->second.count(FD->getParamDecl(I)))
              Args.push_back(I);
        }
      }
    for (const Stmt* C : St->children())
      calls(C);
  };
  calls(S);

  llvm::SmallPtrSet<const VarDecl*, 8> Params;
  for (const ParmVarDecl* P : m_RMV->m_Derivative->parameters())
    Params.insert(P);

  auto& Rev = m_RMV->getCurrentBlock(direction::reverse);
  PrimalLoads L(Primal, Skip, Unread, Params, C);
  for (Stmt* R : Rev)
    L.TraverseStmt(R);
  if (L.Loads.empty())
    return;

  // One record per value and guard, however often the reverse reads it.
  llvm::SmallVector<const PrimalLoads::Load*, 4> Unique;
  llvm::SmallVector<llvm::FoldingSetNodeID, 4> Seen;
  for (const PrimalLoads::Load& Ld : L.Loads) {
    llvm::FoldingSetNodeID ID;
    Ld.E->Profile(ID, C, /*Canonical=*/true);
    for (const auto& G : Ld.Guards) {
      G.first->Profile(ID, C, /*Canonical=*/true);
      ID.AddBoolean(G.second);
    }
    if (llvm::is_contained(Seen, ID))
      continue;
    Seen.push_back(ID);
    Unique.push_back(&Ld);
  }

  // `G ? &E : nullptr`, for a read under the guards G.
  Sema& SemaRef = m_RMV->m_Sema;
  auto addressIfHeld = [&](const PrimalLoads::Load& Ld) -> Expr* {
    Expr* Cond = nullptr;
    for (const auto& G : Ld.Guards) {
      Expr* One = m_RMV->Clone(G.first);
      if (!G.second)
        One =
            SemaRef.BuildUnaryOp(nullptr, SourceLocation(), UO_LNot, One).get();
      Cond =
          Cond ? SemaRef
                     .BuildBinOp(nullptr, SourceLocation(), BO_LAnd, Cond, One)
                     .get()
               : One;
    }
    Expr* Addr = SemaRef
                     .BuildUnaryOp(nullptr, SourceLocation(), UO_AddrOf,
                                   m_RMV->Clone(Ld.E))
                     .get();
    Expr* Null = utils::getZeroInit(Addr->getType(), SemaRef);
    return SemaRef
        .ActOnConditionalOp(SourceLocation(), SourceLocation(), Cond, Addr,
                            Null)
        .get();
  };

  PresumedLoc PL =
      m_RMV->m_Sema.getSourceManager().getPresumedLoc(S->getBeginLoc());
  auto& Fwd = m_RMV->getCurrentBlock(direction::forward);
  std::size_t At = std::min(Start, Fwd.size());
  for (const PrimalLoads::Load* Ld : Unique) {
    bool Guarded = !Ld->Guards.empty();
    llvm::SmallVector<Expr*, 1> Snap = {Guarded ? addressIfHeld(*Ld)
                                                : m_RMV->Clone(Ld->E)};
    Fwd.insert(Fwd.begin() + At++,
               m_RMV->GetFunctionCall(Guarded ? "tbr_snap_if" : "tbr_snap",
                                      "clad", Snap));
  }
  // Appended to the reverse of S, so they come after its restores, and in
  // the opposite order to the records: each pops the value last pushed.
  for (auto It = Unique.rbegin(); It != Unique.rend(); ++It) {
    const PrimalLoads::Load& Ld = **It;
    bool Guarded = !Ld.Guards.empty();
    std::string What;
    llvm::raw_string_ostream OS(What);
    Ld.E->printPretty(OS, nullptr, C.getPrintingPolicy());
    if (PL.isValid())
      OS << " (line " << PL.getLine() << ")";
    llvm::SmallVector<Expr*, 2> Args = {
        Guarded ? addressIfHeld(Ld) : m_RMV->Clone(Ld.E),
        utils::CreateStringLiteral(C, OS.str())};
    Rev.push_back(m_RMV->GetFunctionCall(
        Guarded ? "tbr_compare_if" : "tbr_compare", "clad", Args));
  }
}

} // namespace clad
