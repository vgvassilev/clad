#include "TBRAnalyzer.h"

#include "Analyses.h"

#include <algorithm>
#include <cassert>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <set>

#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/ParentMap.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Analysis/CFG.h"
#include "clang/Basic/LLVM.h"
#include "clang/Basic/Lambda.h"
#include "clang/Basic/OperatorKinds.h"

#include "AccessAnalysis.h"
#include "AnalysisBase.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DiffPlanner.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/raw_ostream.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"

#include "clad/Differentiator/CladUtils.h"
#undef DEBUG_TYPE
#define DEBUG_TYPE "clad-tbr"

using namespace clang;

namespace clad {

/// The statement as written for \p S: the CFG splits `double a = .., b =
/// ..;` into one synthetic DeclStmt per declarator, and that is what the
/// analysis walks.
const Stmt* TBRAnalyzer::asWritten(const Stmt* S) const {
  if (const auto* DS = dyn_cast<DeclStmt>(S))
    for (const auto& SynthAndSource : m_AnalysisDC->getCFG()->synthetic_stmts())
      if (SynthAndSource.first == DS)
        return SynthAndSource.second;
  return S;
}

void TBRAnalyzer::markLocation(const clang::Stmt* S) {
  // The reverse-mode visitor asks about the statement as written.
  m_TBRLocs.insert(asWritten(S));
}

/// The entry of \p Map for \p E as written, without its parentheses, or
/// without its implicit casts as well, in that order.
template <class M> static auto findStripped(const M& Map, const Expr* E) {
  for (const Expr* K : {E, E->IgnoreParens(), E->IgnoreParenImpCasts()}) {
    auto It = Map.find(K);
    if (It != Map.end())
      return It;
  }
  return Map.end();
}

bool TBRAnalyzer::layerTargets(const Expr* E,
                               llvm::SmallVectorImpl<LvalueTarget>& Out) const {
  if (!m_Summary || !E)
    return false;
  if (isa<CXXThisExpr>(E->IgnoreParenImpCasts())) {
    Out.push_back(
        LvalueTarget::of(Loc{Loc::Pointee, nullptr}, Region::whole(), false));
    return true;
  }
  auto LV = findStripped(m_Summary->Lvalues, E);
  if (LV != m_Summary->Lvalues.end()) {
    Out.append(LV->second.begin(), LV->second.end());
    return true;
  }
  // A variable the layer did not walk, as a lambda's capture: the variable.
  if (const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts()))
    if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
      if (!VD->getType()->isReferenceType() &&
          findStripped(m_Summary->ArgTargets, E) ==
              m_Summary->ArgTargets.end()) {
        Out.push_back(
            LvalueTarget::of(Loc{Loc::Var, VD}, Region::whole(), true));
        return true;
      }
  // A pointer handed to a callee: what it points into.
  auto AT = findStripped(m_Summary->ArgTargets, E);
  if (AT != m_Summary->ArgTargets.end()) {
    Out.append(AT->second.begin(), AT->second.end());
    return true;
  }
  return false;
}

void TBRAnalyzer::markNeeded(const Stmt* At, llvm::ArrayRef<LvalueTarget> Ts) {
  m_GraphMarks.push_back(
      {At, {Ts.begin(), Ts.end()}, At, m_MarkAssumed, m_AssumedWhy});
}

/// Answers the store questions the walk asked, on the def-use graph: a
/// value is stored before a write when a read the reverse sweep needs comes
/// between the write before it and it.
void TBRAnalyzer::decideOnGraph() {
  if (!m_Summary)
    return;
  const AccessSummary& S = *m_Summary;
  auto same = [](const Stmt* A, const Stmt* B) {
    if (A == B)
      return true;
    const auto* EA = dyn_cast_or_null<Expr>(A);
    const auto* EB = dyn_cast_or_null<Expr>(B);
    return EA && EB && EA->IgnoreParenImpCasts() == EB->IgnoreParenImpCasts();
  };
  // Whether an access of \p L is of what marks \p Ts name. A mark of memory
  // not known names everything; an access of memory not known is not of a
  // mark that names something, as the walk has it.
  auto hits = [](const Loc& L, llvm::ArrayRef<LvalueTarget> Ts) {
    for (const LvalueTarget& T : Ts)
      if (T.L == L || T.L.K == Loc::Unknown)
        return true;
    return false;
  };
  // Whether a mark hits \p L by naming it, not only as memory not known. A
  // read or write of memory not known is named by nothing.
  auto names = [](const Loc& L, llvm::ArrayRef<LvalueTarget> Ts) {
    return L.K != Loc::Unknown &&
           llvm::any_of(Ts, [&](const LvalueTarget& T) { return T.L == L; });
  };
  // Whether \p L is among \p Ts or what the pointers held there point to,
  // to a fixpoint: a callee reaches through an argument or the object what
  // its pointers point to, as `q.scale(x)` writes the y q holds a pointer to.
  auto reaches = [&](llvm::ArrayRef<LvalueTarget> Ts, const Loc& L) {
    // A write to memory not known may be to any of it.
    if (L.K == Loc::Unknown)
      return true;
    std::set<Loc> Seen;
    llvm::SmallVector<Loc, 4> Work;
    for (const LvalueTarget& T : Ts)
      Work.push_back(T.L);
    while (!Work.empty()) {
      Loc C = Work.pop_back_val();
      if (C.K == Loc::Unknown || C == L)
        return true;
      if (!Seen.insert(C).second)
        continue;
      if (C.K == Loc::Var && C.VD) {
        auto It = S.PointsTo.find(C.VD);
        if (It != S.PointsTo.end())
          Work.append(It->second.begin(), It->second.end());
      }
    }
    return false;
  };
  // A mark at an expression covers the accesses of the expressions around
  // it up to its statement: the object marked in `buf.at(0)` is read by the
  // call, which the graph records the read on.
  ParentMap PM(const_cast<Stmt*>(m_Function->getBody()));
  auto within = [&](const Stmt* Inner, const Stmt* Outer) {
    for (const Stmt* P = Inner; P; P = PM.getParent(P)) {
      if (same(P, Outer))
        return true;
      if (!isa<Expr>(P))
        return false;
    }
    return false;
  };
  // And inside it: a pointer base marked at `p[0]` is loaded by the `p` in
  // it.
  auto covers = [&](const Stmt* At, const Stmt* E) {
    return E && (within(At, E) || within(E, At));
  };
  // A mark in a lambda's body is for a capture, which the graph sees read
  // where the lambda is called: it counts for the whole function. A mark for
  // the whole function, as the object a method's pullback reads as it was,
  // needs the value from before the call.
  auto inLoop = [&](const Stmt* At) {
    for (const Stmt* P = PM.getParent(At); P; P = PM.getParent(P))
      if (isa<ForStmt>(P) || isa<WhileStmt>(P) || isa<DoStmt>(P) ||
          isa<CXXForRangeStmt>(P))
        return true;
    return false;
  };
  auto inLambda = [&](const Stmt* At) {
    for (const Stmt* P = At; P; P = PM.getParent(P))
      if (isa<LambdaExpr>(P))
        return true;
    return false;
  };
  std::vector<GraphMark> Wide;
  for (GraphMark& M : m_GraphMarks)
    if (M.At && inLambda(M.At))
      M.At = nullptr;
  for (const GraphMark& M : m_GraphMarks)
    if (!M.At)
      Wide.push_back(M);
  // The reads the reverse sweep needs, and the writes whose values they read.
  // A read only a mark of memory not known needs is blamed on that mark.
  unsigned N = S.Events.size();
  std::vector<bool> NeededRead(N, false);
  std::vector<const GraphMark*> Blame(N, nullptr);
  for (unsigned I = 0; I != N; ++I) {
    const AccessEvent& E = S.Events[I];
    if (E.Write || E.Dead)
      continue;
    const GraphMark* Unknown = nullptr;
    for (const GraphMark& M : m_GraphMarks) {
      if ((M.At && !covers(M.At, E.At)) || !hits(E.L, M.Ts))
        continue;
      if (names(E.L, M.Ts) && !M.Assumed) {
        NeededRead[I] = true;
        Unknown = nullptr;
        break;
      }
      if (!Unknown)
        Unknown = &M;
    }
    if (Unknown) {
      NeededRead[I] = true;
      Blame[I] = Unknown;
    }
  }

  // A loop condition's read of what the reverse sweep needs elsewhere is
  // needed: the reverse runs the loop back from the values it sees as the
  // loop exits, an index say.
  // A location only blamed reads need carries their blame to the condition.
  std::map<Loc, const GraphMark*> NeededLocs;
  for (unsigned I = 0; I != N; ++I)
    if (NeededRead[I]) {
      auto [It, New] = NeededLocs.try_emplace(S.Events[I].L, Blame[I]);
      if (!New && !Blame[I])
        It->second = nullptr;
    }
  for (unsigned I = 0; I != N; ++I)
    if (S.Events[I].LoopCond && !S.Events[I].Write && !NeededRead[I]) {
      auto It = NeededLocs.find(S.Events[I].L);
      if (It == NeededLocs.end())
        continue;
      NeededRead[I] = true;
      Blame[I] = It->second;
    }
  // A write needs a store when a needed read of what it overwrites comes
  // between the write before it and it, or a mark for the whole function
  // names it.
  // Where every read or mark that needs it does so only as memory not
  // known, \p Why says which mark.
  auto needsStore = [&](const AccessEvent& W, const GraphMark*& Why) {
    Why = nullptr;
    bool Named = false;
    for (unsigned Rd : W.ReadsBefore)
      if (NeededRead[Rd]) {
        if (!Blame[Rd])
          Named = true;
        else if (!Why)
          Why = Blame[Rd];
      }
    for (const GraphMark& M : Wide)
      if (hits(W.L, M.Ts)) {
        if (names(W.L, M.Ts) && !M.Assumed)
          Named = true;
        else if (!Why)
          Why = &M;
      }
    if (Named)
      Why = nullptr;
    return Named || Why;
  };
  // Says where a value is kept for memory not known.
  auto report = [&](const Stmt* At, AnalysisMiss M) {
    if (At && m_Request)
      m_Request->recordMiss(M, At->getBeginLoc(), At);
  };
  // Names why the value \p QS writes is kept, when only the mark \p Why
  // needs it: memory not known, or an argument of a call with no summary,
  // whose miss is filed at the call. A store the walk cannot trace to
  // either has no reason.
  auto explain = [&](const Stmt* QS, const GraphMark* Why) {
    if (!m_Request)
      return;
    if (Why && Why->Assumed) {
      if (Why->AssumedWhy == AnalysisMiss::None)
        m_Request->recordUnexplained(AnalysisId::TBR, QS->getBeginLoc(), QS);
      return;
    }
    const Stmt* At = Why && Why->Origin ? Why->Origin : QS;
    report(At, isa_and_nonnull<CallExpr>(Why ? Why->Origin : nullptr)
                   ? AnalysisMiss::CallReadNotPlaced
                   : AnalysisMiss::ReadNotPlaced);
  };
  std::set<const Stmt*> Store;
  for (const GraphQuestion& Q : m_GraphQuestions) {
    // A reference declared writes no location: reads through it are of what
    // it is bound to, which the graph has the writes of. One bound to a
    // temporary extends it, and declared again in a loop writes it again:
    // keep it when the reverse sweep reads through the reference.
    if (const auto* DS = dyn_cast<DeclStmt>(Q.S))
      if (const auto* VD = DS->isSingleDecl()
                               ? dyn_cast<VarDecl>(DS->getSingleDecl())
                               : nullptr)
        if (VD->getType()->isReferenceType()) {
          const Expr* Init = VD->getInit();
          if (const auto* EWC = dyn_cast_or_null<ExprWithCleanups>(Init))
            Init = EWC->getSubExpr();
          if (!Init || !isa<MaterializeTemporaryExpr>(Init->IgnoreParens()) ||
              !inLoop(DS))
            continue;
          for (unsigned I = 0; I != N; ++I)
            if (NeededRead[I])
              if (const auto* E = dyn_cast_or_null<Expr>(S.Events[I].At))
                if (const auto* DRE =
                        dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts()))
                  if (DRE->getDecl() == VD) {
                    Store.insert(asWritten(Q.S));
                    if (Blame[I])
                      explain(Q.S, Blame[I]);
                    break;
                  }
          continue;
        }
    // The writes the question is about: the statement's own, or, for an
    // argument, the callee's of the memory the argument reaches.
    const Stmt* QS = asWritten(Q.S);
    for (const AccessEvent& W : S.Events) {
      if (!W.Write || W.Dead)
        continue;
      // A callee writes at the call; the object of a member call, passed by
      // reference, is written where it is named.
      if (!same(W.At, QS) && (!Q.Call || W.At != Q.Call))
        continue;
      // Whether the call may write W only as memory not known.
      bool UnknownWrite = false;
      if (Q.Call) {
        auto AT = findStripped(S.ArgTargets, cast<Expr>(Q.S));
        llvm::SmallVector<LvalueTarget, 2> Ts;
        if (AT != S.ArgTargets.end())
          Ts.append(AT->second.begin(), AT->second.end());
        else if (!layerTargets(cast<Expr>(Q.S), Ts))
          continue;
        if (!reaches(Ts, W.L))
          continue;
        llvm::SmallVector<LvalueTarget, 2> Known;
        for (const LvalueTarget& T : Ts)
          if (T.L.K != Loc::Unknown)
            Known.push_back(T);
        UnknownWrite = W.L.K != Loc::Unknown && !reaches(Known, W.L);
      }
      const GraphMark* Why = nullptr;
      if (needsStore(W, Why)) {
        Store.insert(QS);
        if (UnknownWrite)
          report(Q.S, AnalysisMiss::CallWriteNotPlaced);
        else if (Why)
          // A mark for the whole function has no place of its own: the
          // value kept stands for it.
          explain(Q.S, Why);
        break;
      }
    }
  }
  m_TBRLocs.insert(Store.begin(), Store.end());
}

/// The pointer variables \p E reaches memory through: `p` in `p[i]`, `*p`
/// and `p->x`, at any depth. The reverse sweep loads them again to address
/// what E names, to read it or to put a stored value back.
static void pointerBases(const Expr* E,
                         llvm::SmallVectorImpl<const VarDecl*>& Out) {
  E = E->IgnoreParenImpCasts();
  const Expr* Base = nullptr;
  if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E))
    Base = ASE->getBase();
  else if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
    if (UO->getOpcode() == UO_Deref)
      Base = UO->getSubExpr();
  } else if (const auto* ME = dyn_cast<MemberExpr>(E))
    Base = ME->getBase();
  if (!Base)
    return;
  const Expr* B = Base->IgnoreParenImpCasts();
  if (const auto* DRE = dyn_cast<DeclRefExpr>(B))
    if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
      if (VD->getType()->isPointerType())
        Out.push_back(VD);
  pointerBases(B, Out);
}

void TBRAnalyzer::setIsRequired(const clang::Expr* E, bool isReq) {
  // A read in the mode that makes the reverse sweep need it marks it.
  if (m_Summary && isReq &&
      m_ModeStack.back() == (Mode::kMarkingMode | Mode::kNonLinearMode)) {
    llvm::SmallVector<LvalueTarget, 2> Ts;
    if (layerTargets(E, Ts))
      markNeeded(E, Ts);
    // The pointers an access whose value the reverse sweep reads goes
    // through are loaded again there, to address it. A linear read is undone
    // through the adjoint pointer alone.
    if (isReq &&
        m_ModeStack.back() == (Mode::kMarkingMode | Mode::kNonLinearMode)) {
      llvm::SmallVector<const VarDecl*, 2> Bases;
      pointerBases(E, Bases);
      for (const VarDecl* VD : Bases)
        markNeeded(
            E, {LvalueTarget::of(Loc{Loc::Var, VD}, Region::whole(), true)});
    }
  }
  if (m_UsedParams && isReq && (m_ModeStack.back() & Mode::kMarkingMode))
    noteUsedParams(E);
}

/// Records the parameters, and the object, whose values reach a branch
/// condition, through the locals computed from them: the pullback evaluates
/// each condition again as it replays the function, to take the same path,
/// and reads what it is computed from. `bool c = a < b; return c ? x : y;`
/// reads a and b. On the def-use graph: from the reads in each condition,
/// through the writes each may see and the reads that fed those writes.
void TBRAnalyzer::noteConditionReads() {
  if (!m_UsedParams || !m_Summary)
    return;
  const AccessSummary& S = *m_Summary;
  // The conditions of the function.
  llvm::SmallPtrSet<const Stmt*, 8> Conds;
  std::function<void(const Stmt*)> collect = [&](const Stmt* St) {
    if (!St)
      return;
    const Stmt* C = nullptr;
    if (const auto* IS = dyn_cast<IfStmt>(St))
      C = IS->getCond();
    else if (const auto* WS = dyn_cast<WhileStmt>(St))
      C = WS->getCond();
    else if (const auto* FS = dyn_cast<ForStmt>(St))
      C = FS->getCond();
    else if (const auto* DS = dyn_cast<DoStmt>(St))
      C = DS->getCond();
    else if (const auto* SS = dyn_cast<SwitchStmt>(St))
      C = SS->getCond();
    else if (const auto* CO = dyn_cast<AbstractConditionalOperator>(St))
      C = CO->getCond();
    else if (const auto* BO = dyn_cast<BinaryOperator>(St);
             BO && BO->isLogicalOp())
      C = BO->getLHS();
    if (C)
      Conds.insert(C);
    for (const Stmt* Child : St->children())
      collect(Child);
  };
  collect(m_Function->getBody());
  if (Conds.empty())
    return;
  if (!m_Parents)
    m_Parents = std::make_unique<ParentMap>(
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        const_cast<Stmt*>(m_Function->getBody()));
  auto inCondition = [&](const Stmt* At) {
    for (const Stmt* P = At; P; P = m_Parents->getParent(P)) {
      if (Conds.contains(P))
        return true;
      if (!isa<Expr>(P))
        return false;
    }
    return false;
  };
  ParamSet& Used = (*m_UsedParams)[m_Function];
  std::vector<bool> Seen(S.Events.size(), false);
  llvm::SmallVector<unsigned, 16> Work;
  for (unsigned I = 0, N = S.Events.size(); I != N; ++I) {
    const AccessEvent& E = S.Events[I];
    if (!E.Write && E.At && inCondition(E.At))
      Work.push_back(I);
  }
  while (!Work.empty()) {
    unsigned I = Work.pop_back_val();
    if (Seen.at(I))
      continue;
    Seen.at(I) = true;
    const AccessEvent& E = S.Events.at(I);
    if (!E.Write) {
      // A parameter's value, what it points to, or the object.
      if (E.L.K == Loc::Pointee && !E.L.VD) {
        Used.insert(nullptr);
      } else if (const auto* P = dyn_cast_or_null<ParmVarDecl>(E.L.VD)) {
        Used.insert(P);
      } else if (E.L.K == Loc::Unknown) {
        // Memory the layer does not name: the parameter the read names, or
        // else any of them.
        const auto* AtE = dyn_cast<Expr>(E.At);
        const auto* Named =
            AtE ? dyn_cast<DeclRefExpr>(AtE->IgnoreParenImpCasts()) : nullptr;
        if (const auto* P =
                Named ? dyn_cast<ParmVarDecl>(Named->getDecl()) : nullptr)
          Used.insert(P);
        else
          for (const ParmVarDecl* Q : m_Function->parameters())
            Used.insert(Q);
      }
      for (unsigned D : E.Defs)
        Work.push_back(D);
      continue;
    }
    // The reads that may give the write its value.
    unsigned End = E.FeedEnd ? E.FeedEnd : I;
    for (unsigned R = E.FeedBegin; R < End; ++R)
      if (!S.Events.at(R).Write)
        Work.push_back(R);
  }
}

/// Whether evaluating \p E may change something, as the access layer sees
/// it: a write in it, or a call in it into what the layer cannot see.
bool TBRAnalyzer::writesIn(const Expr* E) {
  if (!m_Summary)
    return true;
  auto inside = [&](const Stmt* At) {
    for (const Stmt* P = At; P; P = m_Parents->getParent(P)) {
      if (P == E)
        return true;
      if (!isa<Expr>(P))
        return false;
    }
    return false;
  };
  for (const AccessEvent& Ev : m_Summary->Events)
    if (Ev.Write && Ev.At && inside(Ev.At))
      return true;
  for (const CallSite& CS : m_Summary->Calls) {
    if (!inside(CS.Call))
      continue;
    const FunctionDecl* Def = CS.Callee ? CS.Callee->getDefinition() : nullptr;
    if (!Def || !Def->hasBody())
      return true;
    const AccessSummary& Sum =
        AccessAnalysis::forContext(Def->getASTContext()).get(Def);
    if (Sum.CallsIndirectly || Sum.CallsBodiless || Sum.WritesUnknown ||
        !Sum.GlobalWrites.empty())
      return true;
  }
  return false;
}

/// Whether \p E is part of the value a return statement returns, through
/// nothing but expressions, and computing that value changes nothing: the
/// pullback then does not compute it again.
bool TBRAnalyzer::inReturnValue(const Expr* E) {
  if (!m_Parents)
    m_Parents = std::make_unique<ParentMap>(
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        const_cast<Stmt*>(m_Function->getBody()));
  for (const Stmt* P = m_Parents->getParent(E); P;
       P = m_Parents->getParent(P)) {
    if (const auto* RS = dyn_cast<ReturnStmt>(P))
      return RS->getRetValue() && !writesIn(RS->getRetValue());
    if (!isa<Expr>(P))
      return false;
  }
  return false;
}

/// Records the parameters, and the object (null), whose memory the reverse
/// sweep reads through \p E: the callers keep what they pass for them. Where
/// the layer does not know what E names, the variables E names.
void TBRAnalyzer::noteUsedParams(const Expr* E) {
  ParamSet& Used = (*m_UsedParams)[m_Function];
  llvm::SmallVector<LvalueTarget, 2> Ts;
  bool Known = layerTargets(E, Ts);
  // The pullback does not compute the value it returns again: a
  // floating-point variable read whole in a value returned by value, where
  // nothing multiplies by it, as d_a in `return a < b ? d_a : d_b`, the
  // pullback does not read, nor the reference it is bound by. An index, or
  // anything in a returned reference or pointer, addresses memory the
  // pullback reaches again: `return *(start + n)` reads n.
  const auto* Whole = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
  QualType RetTy = m_Function->getReturnType();
  if (Whole && isa<VarDecl>(Whole->getDecl()) &&
      Whole->getType()->isRealFloatingType() && !RetTy->isReferenceType() &&
      !RetTy->isPointerType() && !(m_ModeStack.back() & Mode::kNonLinearMode) &&
      !m_InStoredCopy && inReturnValue(E))
    return;
  for (const LvalueTarget& T : Ts) {
    if (T.L.K == Loc::Unknown) {
      Known = false;
      continue;
    }
    if (!T.L.VD) {
      if (T.L.K != Loc::Var && T.L.K != Loc::Heap)
        Used.insert(nullptr);
      continue;
    }
    if (const auto* P = dyn_cast<ParmVarDecl>(T.L.VD))
      Used.insert(P);
  }
  llvm::SmallVector<const VarDecl*, 2> Bases;
  pointerBases(E, Bases);
  for (const VarDecl* VD : Bases)
    if (const auto* P = dyn_cast<ParmVarDecl>(VD))
      Used.insert(P);
  if (Known)
    return;
  std::set<const VarDecl*> Vars;
  getDependencySet(E, Vars);
  for (const VarDecl* VD : Vars)
    if (!VD || isa<ParmVarDecl>(VD))
      Used.insert(cast_or_null<ParmVarDecl>(VD));
}

void TBRAnalyzer::Analyze(const DiffRequest& request) {
  const FunctionDecl* FD = request.Function;
  // A function that calls itself reads, at that call, what it writes and
  // reads of its parameters while that is still being found: run again
  // until it grows no more. It only grows, so it settles.
  while (true) {
    ParamSet used;
    if (m_UsedParams)
      used = (*m_UsedParams)[FD];
    AnalyzeOnce(request);
    if (!m_CallsItself || !m_UsedParams || (*m_UsedParams)[FD] == used)
      return;
  }
}

void TBRAnalyzer::AnalyzeOnce(const DiffRequest& request) {
  m_Request = &request;
  m_CallsItself = false;
  m_CheckpointedLocals.clear();
  m_BlockPassCounter.assign(request.m_AnalysisDC->getCFG()->size(), 0);

  // Set current block ID to the ID of entry the block.
  CFGBlock& entry = request.m_AnalysisDC->getCFG()->getEntry();
  m_CurBlockID = entry.getBlockID();
  m_GraphMarks.clear();
  m_GraphQuestions.clear();
  m_Summary = nullptr;
  if (const FunctionDecl* Def = request.Function->getDefinition())
    if (Def->hasBody())
      m_Summary = &AccessAnalysis::forContext(Def->getASTContext()).get(Def);

  const FunctionDecl* FD = request.Function;
  m_Function = FD;
  // FIXME: Perform TBR consistently and always pass this info.
  if (m_UsedParams)
    (*m_UsedParams)[FD];
  // A method's pullback reads the object as it was: everything in it is
  // needed. A constructor's pullback does not take the object.
  const auto* MD = dyn_cast<CXXMethodDecl>(FD);
  if (MD && !MD->isStatic() && !isa<CXXConstructorDecl>(FD))
    markNeeded(nullptr, {LvalueTarget::of(Loc{Loc::Pointee, nullptr},
                                          Region::whole(), false)});
  // A parameter the function puts back what it writes in, its caller does
  // not put back after the pullback (CallSite::PutBack): the pullback has
  // to, undoing every write there, so each is stored. Undoing only some
  // would leave the value one of the others wrote.
  if (m_Summary)
    for (const ParmVarDecl* P : AccessAnalysis::forContext(FD->getASTContext())
                                    .restoredParamsOf(FD->getDefinition()))
      for (bool Elems : {false, true})
        markNeeded(nullptr, {LvalueTarget::of(Loc{Loc::Pointee, P, Elems},
                                              Region::whole(), false)});
  // Add the entry block to the queue.
  m_CFGQueue.insert(m_CurBlockID);

  // Visit CFG blocks in the queue until it's empty.
  while (!m_CFGQueue.empty()) {
    auto IDIter = std::prev(m_CFGQueue.end());
    m_CurBlockID = *IDIter;
    m_CFGQueue.erase(IDIter);

    CFGBlock& nextBlock = *getCFGBlockByID(request.m_AnalysisDC, m_CurBlockID);
    VisitCFGBlock(nextBlock);
  }
  noteConditionReads();
  decideOnGraph();
#ifndef NDEBUG
  for (int id = m_CurBlockID; id >= 0; --id) {
    LLVM_DEBUG(llvm::dbgs() << "\n-----BLOCK" << id << "-----\n\n");
    for (auto succ : getCFGBlockByID(request.m_AnalysisDC, id)->succs())
      if (succ)
        LLVM_DEBUG(llvm::dbgs() << "successor: " << succ->getBlockID() << "\n");
  }

  clang::SourceManager& SM = m_AnalysisDC->getASTContext().getSourceManager();
  for (const Stmt* S : m_TBRLocs) {
    // Statements clad synthesized have no location to print. TBR runs on
    // generated functions too, e.g. on a hessian's inner reverse pass.
    PresumedLoc PL = SM.getPresumedLoc(S->getBeginLoc());
    if (PL.isInvalid())
      continue;
    LLVM_DEBUG(llvm::dbgs() << PL.getLine() << ":" << PL.getColumn() << "\n");
  }
#endif // NDEBUG
}

void TBRAnalyzer::VisitCFGBlock(const CFGBlock& block) {
  LLVM_DEBUG(llvm::dbgs() << "Entering block " << block.getBlockID() << "\n");
  // Visiting loop blocks just once is not enough since the end of one loop
  // iteration may have an effect on the next one. However, two iterations is
  // always enough. Allow a third visit without going to successors to correctly
  // analyse loop conditions.
  bool notLastPass = ++m_BlockPassCounter[block.getBlockID()] <= 2;

  // Visit all the statements inside the block.
  for (const clang::CFGElement& Element : block) {
    if (Element.getKind() == clang::CFGElement::Statement) {
      const clang::Stmt* S = Element.castAs<clang::CFGStmt>().getStmt();
      // The reverse sweep runs the body of a checkpointed loop again, so it
      // reads all that the body reads, not only what an adjoint needs.
      if (const Stmt* Loop = getCheckpointedLoop(S))
        markReads(S, Loop);
      TraverseStmt(const_cast<clang::Stmt*>(S));
    }
  }

  // Traverse successor CFG blocks.
  for (const auto succ : block.succs()) {
    // Sometimes clang CFG does not create blocks for parts of code that
    // are never executed (e.g. 'if (0) {...'). Add this check for safety.
    if (!succ)
      continue;
    // If this is the third (last) pass of block, it means block represents a
    // loop condition and the loop body has already been visited 2 times.  This
    // means we should not visit the loop body anymore.
    if (notLastPass) {
      // Add the successor to the queue.
      m_CFGQueue.insert(succ->getBlockID());

      // This part is necessary for loops. For other cases, this is not supposed
      // to do anything.
      if (succ->getBlockID() < block.getBlockID()) {
        // If there is another loop condition present inside a loop,
        // We have to set it's loop pass counter to 0 (it might be 3
        // from the previous outer loop pass).
        m_BlockPassCounter[succ->getBlockID()] = 0;
      }
    }
  }
  LLVM_DEBUG(llvm::dbgs() << "Leaving block " << block.getBlockID() << "\n");
}

bool TBRAnalyzer::TraverseDeclRefExpr(DeclRefExpr* DRE) {
  if (utils::isCUDABuiltinVariable(DRE, m_AnalysisDC->getASTContext()))
    return false;
  setIsRequired(DRE);
  return false;
}

bool TBRAnalyzer::TraverseDeclStmt(DeclStmt* DS) {
  for (auto* D : DS->decls()) {
    if (auto* VD = dyn_cast<VarDecl>(D)) {
      // Declared again, in a loop, the variable loses the previous
      // iteration's value.
      askGraph(DS);
      if (clang::Expr* init = VD->getInit()) {
        setMode(Mode::kMarkingMode);
        TraverseStmt(init);
        resetMode();
      }
    }
  }
  return false;
}

bool TBRAnalyzer::TraverseConditionalOperator(clang::ConditionalOperator* CO) {
  setMode(/*mode=*/0);
  TraverseStmt(CO->getCond());
  resetMode();

  TraverseStmt(CO->getTrueExpr());
  TraverseStmt(CO->getFalseExpr());
  return false;
}

/// The body of \p S, if S is a loop the plugin attaches a checkpoint to.
static const Stmt* getLoopBody(const Stmt* S) {
  if (const auto* FS = dyn_cast<ForStmt>(S))
    return FS->getBody();
  if (const auto* WS = dyn_cast<WhileStmt>(S))
    return WS->getBody();
  if (const auto* DS = dyn_cast<DoStmt>(S))
    return DS->getBody();
  return nullptr;
}

const Stmt* TBRAnalyzer::getCheckpointedLoop(const Stmt* S) const {
  if (m_Request->m_CladLoopCheckpoints.empty())
    return nullptr;
  ParentMap& PM = m_AnalysisDC->getParentMap();
  for (const Stmt* P = PM.getParent(S); P; S = P, P = PM.getParent(P)) {
    // Only the body runs again. A declaration the CFG split has the parent of
    // the whole.
    const Stmt* Body = getLoopBody(P);
    if (Body && (Body == S || Body == asWritten(S)) &&
        m_Request->isCheckpointedLoop(P->getBeginLoc()))
      return P;
  }
  return nullptr;
}

void TBRAnalyzer::markReads(const Stmt* S, const Stmt* Loop) {
  if (const auto* DS = dyn_cast<DeclStmt>(S))
    for (const Decl* D : DS->decls())
      if (const auto* VD = dyn_cast<VarDecl>(D))
        m_CheckpointedLocals[VD] = Loop;
  // A read converts an lvalue to an rvalue; an assignment's target does not.
  class ReadFinder : public RecursiveASTVisitor<ReadFinder> {
    TBRAnalyzer& m_Analyzer;
    const Stmt* m_Loop;
    /// Reads of a pointer the function never writes, taken only to reach what
    /// it points to. The pointer is the same in the reverse sweep, and what it
    /// points to is read where an element is.
    llvm::SmallPtrSet<const Expr*, 4> m_Addresses;

    void addressOnly(const Expr* E) {
      const auto* ICE = dyn_cast<ImplicitCastExpr>(E->IgnoreParens());
      if (!ICE || ICE->getCastKind() != CK_LValueToRValue)
        return;
      const auto* DRE =
          dyn_cast<DeclRefExpr>(ICE->getSubExpr()->IgnoreParens());
      const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
      if (VD && VD->getType()->isPointerType() &&
          !m_Analyzer.m_Request->writesVariable(VD))
        m_Addresses.insert(ICE);
    }

  public:
    ReadFinder(TBRAnalyzer& Analyzer, const Stmt* Loop)
        : m_Analyzer(Analyzer), m_Loop(Loop) {}
    bool VisitArraySubscriptExpr(ArraySubscriptExpr* ASE) {
      addressOnly(ASE->getBase());
      return true;
    }
    bool VisitMemberExpr(MemberExpr* ME) {
      if (ME->isArrow())
        addressOnly(ME->getBase());
      return true;
    }
    bool VisitUnaryOperator(UnaryOperator* UO) {
      if (UO->getOpcode() == UO_Deref)
        addressOnly(UO->getSubExpr());
      return true;
    }
    bool VisitImplicitCastExpr(ImplicitCastExpr* ICE) {
      if (ICE->getCastKind() != CK_LValueToRValue || m_Addresses.contains(ICE))
        return true;
      const Expr* E = ICE->getSubExpr();
      // An iteration sets a variable its body declares before reading it:
      // the variable itself, a field of it, or an element of it.
      const Expr* Root = E->IgnoreParenImpCasts();
      while (true)
        if (const auto* ME = dyn_cast<MemberExpr>(Root); ME && !ME->isArrow())
          Root = ME->getBase()->IgnoreParenImpCasts();
        else if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(Root);
                 ASE && ASE->getBase()
                            ->IgnoreParenImpCasts()
                            ->getType()
                            ->isArrayType())
          Root = ASE->getBase()->IgnoreParenImpCasts();
        else
          break;
      const auto* DRE = dyn_cast<DeclRefExpr>(Root);
      const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
      if (VD && m_Analyzer.m_CheckpointedLocals.lookup(VD) == m_Loop)
        return true;
      m_Analyzer.setIsRequired(E);
      return true;
    }
  } Finder(*this, Loop);
  setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  Finder.TraverseStmt(const_cast<Stmt*>(S));
  resetMode();
}

bool TBRAnalyzer::TraverseBinaryOperator(BinaryOperator* BinOp) {
  const auto opCode = BinOp->getOpcode();
  Expr* L = BinOp->getLHS();
  Expr* R = BinOp->getRHS();
  // Addition is not able to create any differential influence by itself so
  // markingMode should be left as it is. Similarly, addition does not affect
  // linearity so kNonLinearMode shouldn't be changed as well. The same applies
  // to subtraction.
  if (opCode == BO_Add || opCode == BO_Sub) {
    TraverseStmt(L);
    TraverseStmt(R);
  } else if (opCode == BO_Mul) {
    // Multiplication results in a linear expression if and only if one of the
    // factors is constant.
    Expr::EvalResult dummy;
    bool nonLinear =
        !R->EvaluateAsConstantExpr(dummy, m_AnalysisDC->getASTContext()) &&
        !L->EvaluateAsConstantExpr(dummy, m_AnalysisDC->getASTContext());
    bool LHSIsStored =
        !utils::ShouldRecompute(L, m_AnalysisDC->getASTContext()) &&
        !readThroughReference(L);
    bool RHSIsStored =
        !utils::ShouldRecompute(R, m_AnalysisDC->getASTContext()) &&
        !readThroughReference(R);
    // Where the reverse sweep reads a stored copy of a factor, the copy is
    // made from it: what the factor reads is read.
    bool LHSCopyRead = nonLinear && LHSIsStored;
    bool RHSCopyRead = nonLinear && RHSIsStored;
    // A factor is read only by the adjoint of the other one, which a factor
    // that does not vary does not have -- unless what the product sits in
    // reads its value as well, as a call reads its arguments again for its
    // pullback.
    if (!(m_ModeStack.back() & Mode::kNonLinearMode)) {
      LHSIsStored = LHSIsStored || m_Request->carriesNoDerivative(R);
      RHSIsStored = RHSIsStored || m_Request->carriesNoDerivative(L);
    }
    if (nonLinear)
      startNonLinearMode();

    // The reverse sweep reads a stored operand's copy, so the operation needs
    // none of its operands. It still differentiates through the operand,
    // though, and the operand's own non-linear subexpressions read theirs:
    // keep marking on and drop only the non-linear bit. The same holds for a
    // stored numerator or denominator below.
    traverseStored(L, LHSIsStored, LHSCopyRead);
    traverseStored(R, RHSIsStored, RHSCopyRead);

    if (nonLinear)
      resetMode();
  } else if (opCode == BO_Div) {
    // Division normally only results in a linear expression when the
    // denominator is constant.
    Expr::EvalResult dummy;
    bool nonLinear =
        !R->EvaluateAsConstantExpr(dummy, m_AnalysisDC->getASTContext());
    if (nonLinear)
      startNonLinearMode();
    bool LHSIsStored =
        !utils::ShouldRecompute(L, m_AnalysisDC->getASTContext()) &&
        !readThroughReference(L);
    traverseStored(L, LHSIsStored, nonLinear && LHSIsStored);
    bool RHSIsStored = utils::UsefulToStore(R) && !readThroughReference(R);
    traverseStored(R, RHSIsStored, nonLinear && RHSIsStored);
    if (nonLinear)
      resetMode();
  } else if (BinOp->isAssignmentOp()) {
    if (opCode == BO_Assign || opCode == BO_AddAssign ||
        opCode == BO_SubAssign) {
      bool isPointerOp = BinOp->getType()->isPointerType();
      // Since we only care about non-linear usages of variables, there is
      // no difference between operators =, -=, += in terms of TBR analysis.
      TraverseStmt(L);

      if (!isPointerOp)
        startMarkingMode();
      TraverseStmt(R);
      if (!isPointerOp)
        resetMode();
    } else if (opCode == BO_MulAssign || opCode == BO_DivAssign) {
      // *= (/=) normally only performs a linear operation if and only if
      // the RHS is constant. If RHS is not constant, 'x *= y' ('x /= y')
      // represents the same operation as 'x = x * y' ('x = x / y') and,
      // therefore, LHS has to be visited in kMarkingMode|kNonLinearMode.
      Expr::EvalResult dummy;
      bool RisNotConst =
          !R->EvaluateAsConstantExpr(dummy, m_AnalysisDC->getASTContext());
      if (RisNotConst)
        setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
      TraverseStmt(L);
      if (RisNotConst)
        resetMode();

      setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
      TraverseStmt(R);
      resetMode();
    }
    askGraph(L);
    // Set them to not required to store because the values were changed.
    // (if some value was not changed, this could only happen if it was
    // already not required to store).
    setIsRequired(L, /*isReq=*/false);
    // If we're in the non-linear marking mode, mark the LHS
    // (assignments act as references to the LHS).
    setIsRequired(L);
  } else if (opCode == BO_Comma) {
    setMode(/*mode=*/0);
    TraverseStmt(L);
    resetMode();

    TraverseStmt(R);
  }
  // else {
  // FIXME: add logic/bitwise/comparison operators
  // }
  return false;
}

bool TBRAnalyzer::TraverseCompoundAssignOperator(
    clang::CompoundAssignOperator* BinOp) {
  TBRAnalyzer::TraverseBinaryOperator(BinOp);
  return false;
}

bool TBRAnalyzer::TraverseUnaryOperator(clang::UnaryOperator* UnOp) {
  const auto opCode = UnOp->getOpcode();
  Expr* E = UnOp->getSubExpr();
  // `&x` reads nothing of x, only what addresses it, as the index in `&a[i]`:
  // a read through the pointer is marked where it dereferences it.
  traverseIn(E, opCode == UO_AddrOf, /*Mode=*/0);
  // A dereference read where the reverse sweep needs it marks the value it
  // reads, not the pointer.
  if (opCode == UO_Deref &&
      m_ModeStack.back() == (Mode::kMarkingMode | Mode::kNonLinearMode)) {
    llvm::SmallVector<LvalueTarget, 2> Ts;
    if (layerTargets(UnOp, Ts))
      markNeeded(UnOp, Ts);
  }
  if (opCode == UO_PostInc || opCode == UO_PostDec || opCode == UO_PreInc ||
      opCode == UO_PreDec) {
    askGraph(E);
  }
  // FIXME: Ideally, `__real` and `__imag` operators should be treated as member
  // expressions. However, it is not clear where the FieldDecls of real and
  // imaginary parts should be deduced from (their names might be
  // compiler-specific).  So for now we visit the whole subexpression.
  return false;
}

bool TBRAnalyzer::TraverseCallExpr(clang::CallExpr* CE) {
  // Pseudo and trivial destructors don't contribute to TBR information.
  if (utils::isNoOpDestructorCall(CE))
    return false;
  // FIXME: Currently TBR analysis just stops here and assumes that all the
  // variables passed by value/reference are used/used and changed. Analysis
  // could proceed to the function to analyse data flow inside it.
  FunctionDecl* FD = CE->getDirectCallee();
  // An indirect call (e.g. through a function pointer, as reached inside
  // Kokkos's mdspan View) has no direct callee, so the parameter walk below
  // would dereference a null FD. Conservatively mark every argument used.
  if (!FD) {
    setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
    for (clang::Expr* arg : CE->arguments())
      TraverseStmt(arg);
    resetMode();
    return false;
  }
  if (FD->getCanonicalDecl() == m_Function->getCanonicalDecl())
    m_CallsItself = true;
  // A lambda reads what it captures by reference when it is called, not where
  // it is created: mark those variables used here, as if passed by reference.
  if (const auto* OCE = dyn_cast<CXXOperatorCallExpr>(CE)) {
    const auto* DRE =
        dyn_cast<DeclRefExpr>(OCE->getArg(0)->IgnoreParenImpCasts());
    const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
    if (const LambdaExpr* LE = utils::getLambdaInit(VD)) {
      setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
      for (auto [Cap, Init] : llvm::zip(LE->captures(), LE->capture_inits()))
        if (Cap.getCaptureKind() == LCK_ByRef)
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          TraverseStmt(const_cast<Expr*>(Init));
      resetMode();
    }
  }
  // Use information about parameters assuming the analysis was performed.
  // What the callee reads comes from its own TBR run, what it writes from
  // the access layer: either may be there without the other.
  bool shouldAnalyzeParams = m_UsedParams && m_UsedParams->count(FD);
  bool knowsModified = m_ModifiedParams && m_ModifiedParams->count(FD);
  // Without a summary every argument has to be assumed read, and every one
  // the callee could write, written. Only a callee with no body here is worth
  // reporting: one with a body and no summary had nothing to summarise.
  // A call with no argument has none to keep, and one that does not return,
  // as __assert_fail, has no reverse sweep to keep them for.
  if (!shouldAnalyzeParams && !FD->getDefinition() && CE->getNumArgs() &&
      !FD->isNoReturn())
    m_Request->recordMiss(AnalysisMiss::CalleeHasNoBody, CE->getBeginLoc());
  bool hasHiddenParam = (CE->getNumArgs() != FD->getNumParams());
  // Without a summary its arguments are only assumed read: the marks they
  // make carry why, for the store they cause to name it.
  bool Assume =
      !shouldAnalyzeParams && !utils::hasNonDifferentiableAttribute(CE);
  AnalysisMiss AssumeWhy = AnalysisMiss::None;
  if (Assume && m_Request) {
    if (!FD->getDefinition())
      AssumeWhy = AnalysisMiss::CalleeHasNoBody;
    else if (auto It = m_Request->NoSummaryWhy.find(FD);
             It != m_Request->NoSummaryWhy.end())
      AssumeWhy = It->second;
  }
  llvm::SaveAndRestore<bool> SavedAssume(m_MarkAssumed, m_MarkAssumed);
  llvm::SaveAndRestore<AnalysisMiss> SavedAssumeWhy(m_AssumedWhy, m_AssumedWhy);
  if (Assume) {
    m_MarkAssumed = true;
    m_AssumedWhy = AssumeWhy;
  }
  std::size_t maxParamIdx = FD->getNumParams() - 1;
  setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
  bool nonDiff = utils::hasNonDifferentiableAttribute(CE);
  // Whether the callee's pullback does without the parameter \p P, or the
  // object for null, and whether the callee may write it.
  auto unused = [&](const ParmVarDecl* P) {
    if (nonDiff)
      return true;
    if (!shouldAnalyzeParams)
      return false;
    const ParamSet& Used = (*m_UsedParams)[FD];
    return Used.find(P) == Used.end();
  };
  auto modified = [&](const ParmVarDecl* P) {
    if (!knowsModified)
      return true;
    const ParamSet& Modified = (*m_ModifiedParams)[FD];
    return Modified.find(P) != Modified.end();
  };
  for (std::size_t i = hasHiddenParam, e = CE->getNumArgs(); i != e; ++i) {
    clang::Expr* arg = CE->getArg(i);
    const ParmVarDecl* par = nullptr;
    std::size_t paramIdx = std::min(i - hasHiddenParam, maxParamIdx);
    par = FD->getParamDecl(paramIdx);
    bool passByRef = false;
    if (par)
      passByRef = utils::isMemoryType(par->getType());
    bool paramUnused = unused(par);
    // A pullback that does without the parameter still gives it an adjoint,
    // which flows back through the argument: what a product in it multiplies
    // by is read, the argument itself is not. A non-differentiable call
    // gives none.
    traverseIn(arg, paramUnused, nonDiff ? 0 : Mode::kMarkingMode);
    // A callee that uses the parameter reads, in its pullback, what the
    // argument points to, through a pointer or a reference to const too.
    // Where the layer does not say what that is, it may be anything.
    bool pointsToMemory =
        par && (par->getType()->isPointerType() ||
                par->getType()->isReferenceType() || passByRef);
    // A literal, or the temporary a reference is bound to, is memory nothing
    // writes: there is nothing to keep for it.
    const Expr* bare = arg->IgnoreParenImpCasts();
    if (isa<StringLiteral>(bare) || isa<PredefinedExpr>(bare) ||
        isa<SourceLocExpr>(bare) ||
        isa<MaterializeTemporaryExpr>(arg->IgnoreParens()))
      pointsToMemory = false;
    if (!paramUnused && pointsToMemory && m_Summary) {
      auto It = m_Summary->ArgTargets.find(arg);
      if (It == m_Summary->ArgTargets.end())
        It = m_Summary->ArgTargets.find(arg->IgnoreParenImpCasts());
      llvm::SmallVector<LvalueTarget, 2> Ts;
      if (It != m_Summary->ArgTargets.end())
        Ts.append(It->second.begin(), It->second.end());
      else
        layerTargets(arg, Ts);
      if (Ts.empty())
        Ts.push_back(LvalueTarget::of(Loc{}, Region::whole(), /*Exact=*/false));
      // The layer records the callee's reads where they land: in the
      // elements of a container the argument names, or in what pointers
      // held in it point to.
      llvm::SmallVector<LvalueTarget, 4> Reached;
      for (const LvalueTarget& T : Ts) {
        const Loc& L = T.L;
        if (L.K == Loc::Unknown || !L.VD)
          continue;
        if (!L.Elems)
          Reached.push_back(LvalueTarget::of(Loc{L.K, L.VD, /*Elems=*/true},
                                             Region::whole(),
                                             /*Exact=*/false));
        Reached.push_back(LvalueTarget::of(Loc{Loc::Reach, L.VD},
                                           Region::whole(), /*Exact=*/false));
      }
      Ts.append(Reached.begin(), Reached.end());
      markNeeded(CE, Ts);
    }
    if (passByRef) {
      // An argument taken by value is only read by the call: a write after
      // it keeps what the pullback reads.
      bool byValue = par && !par->getType()->isPointerType() &&
                     !par->getType()->isReferenceType();
      if (modified(par) && !byValue)
        askGraph(arg, CE);
    }
  }

  auto* MD = dyn_cast<CXXMethodDecl>(FD);
  Expr* base = nullptr;
  if (MD && MD->isInstance() && !MD->isConst()) {
    if (auto* MCE = dyn_cast<CXXMemberCallExpr>(CE))
      base = MCE->getImplicitObjectArgument();
    else if (auto* OCE = dyn_cast<CXXOperatorCallExpr>(CE))
      base = OCE->getArg(0);
    base = base->IgnoreParenCasts();
  }

  if (base) {
    traverseIn(base, unused(nullptr), /*Mode=*/0);
    if (modified(nullptr))
      askGraph(base, CE);
  }

  resetMode();
  return false;
}

/// Whether the reverse sweep reads \p E, an operand, through the reference
/// it evaluates to rather than from a stored copy: an element a subscript
/// returns a reference to, `v[i]` of a container or of a class with such an
/// operator[]. The visitor keeps the reference, so the element itself has to
/// hold its value.
bool TBRAnalyzer::readThroughReference(const Expr* E) {
  const auto* OCE = dyn_cast<CXXOperatorCallExpr>(E->IgnoreParenImpCasts());
  if (!OCE || OCE->getOperator() != OO_Subscript)
    return false;
  const auto* MD = dyn_cast_or_null<CXXMethodDecl>(OCE->getDirectCallee());
  return MD && MD->getReturnType()->isLValueReferenceType();
}

bool TBRAnalyzer::TraverseCXXMemberCallExpr(clang::CXXMemberCallExpr* CE) {
  TBRAnalyzer::TraverseCallExpr(CE);
  return false;
}

bool TBRAnalyzer::TraverseCXXOperatorCallExpr(clang::CXXOperatorCallExpr* CE) {
  // An operator's result, an element a subscript returns a reference to or
  // what an iterator's operator* does, is marked as other reads are: where
  // the reverse sweep multiplies by it. A factor that is such an element is
  // read through the reference, not stored (readThroughReference).
  // `v[i]` through an element accessor whose derivative accesses the element
  // directly is an element access, like `a[i]`: it reads nothing of v.
  if (m_Request && m_Request->ElementAccesses.count(CE)) {
    traverseIn(CE->getArg(0), /*Switch=*/true, /*Mode=*/0);
    setIsRequired(CE);
    traverseIn(CE->getArg(1), /*Switch=*/true,
               Mode::kMarkingMode | Mode::kNonLinearMode);
    return false;
  }
  if (m_ModeStack.back() == (Mode::kMarkingMode | Mode::kNonLinearMode)) {
    llvm::SmallVector<LvalueTarget, 2> Ts;
    if (m_Summary && m_Summary->Lvalues.count(CE) && layerTargets(CE, Ts))
      markNeeded(CE, Ts);
  }
  TBRAnalyzer::TraverseCallExpr(CE);
  return false;
}

bool TBRAnalyzer::TraverseImplicitCastExpr(clang::ImplicitCastExpr* ICE) {
  // An array decayed to a pointer is addressed, as by `&a[0]`, not read.
  traverseIn(ICE->getSubExpr(),
             ICE->getCastKind() == clang::CK_ArrayToPointerDecay, /*Mode=*/0);
  return false;
}

bool TBRAnalyzer::TraverseReturnStmt(clang::ReturnStmt* RS) {
  setMode(Mode::kMarkingMode);
  TraverseStmt(RS->getRetValue());
  resetMode();
  return false;
}

bool TBRAnalyzer::TraverseCXXConstructExpr(clang::CXXConstructExpr* CE) {
  // FIXME: Currently TBR analysis just stops here and assumes that all the
  // variables passed by value/reference are used/used and changed. Analysis
  // could proceed to the constructor to analyse data flow inside it.
  // FIXME: add support for default values
  FunctionDecl* FD = CE->getConstructor();
  setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
  for (std::size_t i = 0, e = CE->getNumArgs(); i != e; ++i) {
    auto* arg = CE->getArg(i);
    QualType paramTy = FD->getParamDecl(i)->getType();
    // A constructor cannot write through a const reference.
    bool passByRef = utils::isNonConstReferenceType(paramTy);
    setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
    TraverseStmt(arg);
    resetMode();
    const auto* B = arg->IgnoreParenImpCasts();
    // FIXME: this supports only DeclRefExpr
    if (passByRef) {
      // Mark the args as required for ref-type arguments.
      if (isa<DeclRefExpr>(B) || isa<MemberExpr>(B)) {
        if (m_Request)
          m_Request->recordMiss(AnalysisMiss::ConstructorTakesReference,
                                arg->getBeginLoc(), arg);
        m_TBRLocs.insert(arg);
        setIsRequired(arg, /*isReq=*/false);
      }
    }
  }
  resetMode();
  return false;
}

bool TBRAnalyzer::TraverseMemberExpr(clang::MemberExpr* ME) {
  // As for a subscript, the base itself is not read, but what it is built of
  // can be: the reverse sweep needs `i` in `arr[i].x`.
  setMode(/*mode=*/0);
  TraverseStmt(ME->getBase());
  resetMode();
  setIsRequired(ME);
  return false;
}

bool TBRAnalyzer::TraverseCXXThisExpr(clang::CXXThisExpr* TE) {
  setIsRequired(TE);
  return false;
}

bool TBRAnalyzer::TraverseArraySubscriptExpr(clang::ArraySubscriptExpr* ASE) {
  setMode(/*mode=*/0);
  TraverseStmt(ASE->getBase());
  resetMode();
  setIsRequired(ASE);
  setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
  TraverseStmt(ASE->getIdx());
  resetMode();
  return false;
}

bool TBRAnalyzer::TraverseInitListExpr(clang::InitListExpr* ILE) {
  setMode(Mode::kMarkingMode);
  for (auto* init : ILE->inits())
    TraverseStmt(init);
  resetMode();
  return false;
}
// NOLINTEND(cppcoreguidelines-pro-type-union-access)
} // end namespace clad
