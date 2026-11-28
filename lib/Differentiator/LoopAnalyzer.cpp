#include "LoopAnalyzer.h"

#include "AccessAnalysis.h"

#include "Analyses.h"
#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DiffMode.h"
#include "clad/Differentiator/DiffPlanner.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Basic/LLVM.h"
#include "clang/Basic/SourceLocation.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <functional>
#include <set>
#include <unordered_map>

using namespace clang;

namespace clad {

/// Recognises the counted-loop construct in \p FS's header, or says which way
/// it missed.
///
/// This reads the header and nothing else. Whether a caller may act on what
/// it finds depends on the body and on the rest of the function, so every
/// caller adds the conditions it needs.
static Proven<LoopFacts> recogniseCountedForLoop(const ForStmt* FS);

/// The statement by which \p S can leave the loop it belongs to before that
/// loop's condition says so, or null.
///
/// A nested loop's own `break` counts too. Telling whose it is costs more
/// than it saves, and answering yes too often only costs coverage.
static const Stmt* findEarlyExit(const Stmt* S);

/// The `i++` or `++i` in \p E that steps \p VD by exactly one, or null. The
/// increment may carry unrelated work alongside, as `for (...; ...; ++i, ++p)`
/// does.
static const UnaryOperator* stepOf(const Expr* E, const VarDecl* VD) {
  if (!E)
    return nullptr;
  E = E->IgnoreParenImpCasts();
  if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
    if (UO->getOpcode() != UO_PostInc && UO->getOpcode() != UO_PreInc)
      return nullptr;
    const auto* DRE =
        dyn_cast<DeclRefExpr>(UO->getSubExpr()->IgnoreParenImpCasts());
    return DRE && DRE->getDecl() == VD ? UO : nullptr;
  }
  if (const auto* BO = dyn_cast<BinaryOperator>(E))
    if (BO->getOpcode() == BO_Comma) {
      if (const UnaryOperator* UO = stepOf(BO->getLHS(), VD))
        return UO;
      return stepOf(BO->getRHS(), VD);
    }
  return nullptr;
}

/// Whether \p A and \p B are the same expression, structurally.
static bool sameExpr(const Expr* A, const Expr* B, ASTContext& C) {
  llvm::FoldingSetNodeID IDA;
  llvm::FoldingSetNodeID IDB;
  A->IgnoreParenImpCasts()->Profile(IDA, C, /*Canonical=*/true);
  B->IgnoreParenImpCasts()->Profile(IDB, C, /*Canonical=*/true);
  return IDA == IDB;
}

namespace {
/// How a body uses each array or pointer variable: whether it is ever written
/// or declared there, whether every mention is the base of a subscript, and
/// whether those subscripts all take the same index.
class SubscriptUses : public RecursiveASTVisitor<SubscriptUses> {
public:
  struct Uses {
    const Expr* Index = nullptr; // the one index, while they all agree
    /// The first subscript met. A report points at it, so that the reader
    /// can see which read it is about.
    const Expr* First = nullptr;
    bool Uniform = true;
    bool Written = false;
    unsigned Refs = 0;       // every mention of the variable
    unsigned Subscripts = 0; // mentions that are the base of a subscript
  };
  llvm::DenseMap<const VarDecl*, Uses> Bases;
  llvm::SmallPtrSet<const VarDecl*, 8> DeclaredHere;

  explicit SubscriptUses(ASTContext& C) : m_Context(C) {}

  bool VisitDeclRefExpr(DeclRefExpr* DRE) {
    if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
      Bases[VD].Refs++;
    return true;
  }
  /// A captured statement -- an OpenMP region's body -- names every variable
  /// it captures a second time, in the capture list. Those are not uses that
  /// could reach the variable's adjoint, so only the body is walked.
  bool TraverseCapturedStmt(CapturedStmt* CS) {
    return TraverseStmt(CS->getCapturedStmt());
  }
  /// A variable the body declares is a fresh object on every iteration, and
  /// the reverse sweep resets its adjoint each time round; nothing may be
  /// carried past that.
  bool VisitVarDecl(VarDecl* VD) {
    DeclaredHere.insert(VD);
    return true;
  }
  bool VisitArraySubscriptExpr(ArraySubscriptExpr* ASE) {
    // Only a subscript of a variable is recorded. `m[i][j]` reaches `m`
    // through its own inner subscript, which this sees on its own.
    const auto* DRE =
        dyn_cast<DeclRefExpr>(ASE->getBase()->IgnoreParenImpCasts());
    const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
    if (VD) {
      Uses& U = Bases[VD];
      U.Subscripts++;
      if (!U.First)
        U.First = ASE;
      if (!U.Index)
        U.Index = ASE->getIdx();
      else if (!sameExpr(U.Index, ASE->getIdx(), m_Context))
        U.Uniform = false;
    }
    return true;
  }
  bool VisitBinaryOperator(BinaryOperator* BO) {
    if (BO->isAssignmentOp())
      markWritten(BO->getLHS());
    return true;
  }
  bool VisitUnaryOperator(UnaryOperator* UO) {
    if (UO->isIncrementDecrementOp() || UO->getOpcode() == UO_AddrOf)
      markWritten(UO->getSubExpr());
    return true;
  }

private:
  ASTContext& m_Context;
  void markWritten(const Expr* E) {
    E = E->IgnoreParenImpCasts();
    while (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E))
      E = ASE->getBase()->IgnoreParenImpCasts();
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E))
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
        Bases[VD].Written = true;
  }
};
} // namespace

/// The adjoints of \p FS that are reductions. An array qualifies when
///   - it lives across the loop and the body never writes it,
///   - the body mentions it only as the base of one subscript, and
///   - that subscript names the same element on every iteration.
///
/// The last rules out an index that reads the induction variable, and one
/// that reads anything the body writes.
static void collectAdjointReductions(
    const DiffRequest& R, ForStmt* FS, const VarDecl* IndVar,
    const std::set<const VarDecl*>& Written,
    const llvm::SmallPtrSetImpl<const VarDecl*>& OnlyIndexed, ASTContext& C,
    llvm::SmallVectorImpl<LoopFacts::AdjointReduction>& Out) {
  SubscriptUses Uses(C);
  Uses.TraverseStmt(FS->getBody());
  for (const auto& KV : Uses.Bases) {
    const VarDecl* Base = KV.first;
    const SubscriptUses::Uses& U = KV.second;
    // An index the loop moves is an ordinary read, not a near miss, and so
    // is one that does something when read. Neither is reported.
    if (!U.Index || U.Index->HasSideEffects(C) ||
        utils::exprDependsOnVarDecl(U.Index, IndVar))
      continue;
    auto missed = [&](AnalysisMiss M) {
      R.recordMiss(M, U.First->getBeginLoc());
    };
    // What one subscript reaches: `double` for `double*` and `double[4]`,
    // but `double[4]` for `double[3][4]`.
    QualType Ty = Base->getType().getNonReferenceType();
    const auto* Arr = C.getAsArrayType(Ty);
    QualType Elem = Arr ? Arr->getElementType() : Ty->getPointeeType();
    // Everything below reads as a broadcast and is one read away from being
    // reduced, so each answers why it is not.
    if (Elem.isNull() || !Elem->isRealType())
      missed(AnalysisMiss::ElementIsNotANumber);
    else if (!U.Uniform)
      missed(AnalysisMiss::SubscriptsDiffer);
    else if (U.Written || Written.count(Base))
      missed(AnalysisMiss::ArrayIsWritten);
    else if (Uses.DeclaredHere.contains(Base))
      missed(AnalysisMiss::ArrayIsLocal);
    // OnlyIndexed is the function-wide half of "mentioned in no other way":
    // a pointer copied from Base before the loop would alias it inside.
    else if (!OnlyIndexed.contains(Base))
      missed(AnalysisMiss::ArrayEscapes);
    else if (llvm::any_of(Written, [&](const VarDecl* W) {
               return utils::exprDependsOnVarDecl(U.Index, W);
             }))
      missed(AnalysisMiss::IndexIsWritten);
    else
      Out.push_back({Base, U.Index});
  }
}

/// LoopFacts::CarriedRead of a loop with body \p Body and index \p IndVar.
///
/// Exempt are the index, which the loop steps and the reverse sweep restores;
/// a variable only added to or subtracted from, since the adjoint of `s += e`
/// never reads s; and one declared in the body. An assignment below the body's
/// top level does not count as assigning, since a path may skip it.
static const DeclRefExpr* carriedRead(const FunctionDecl* FD, Stmt* Body,
                                      const VarDecl* IndVar) {
  std::set<const VarDecl*> Written = AccessAnalysis::writtenVarsIn(FD, Body);
  class Uses : public RecursiveASTVisitor<Uses> {
  public:
    llvm::SmallVector<const DeclRefExpr*, 32> Refs;
    llvm::SmallPtrSet<const Expr*, 16> Targets; // written, not read
    llvm::SmallPtrSet<const Expr*, 16> Linear;  // `+=`, `-=`, `++`, `--`
    llvm::SmallPtrSet<const VarDecl*, 8> Local;
    bool VisitDeclRefExpr(DeclRefExpr* DRE) {
      Refs.push_back(DRE);
      return true;
    }
    bool VisitBinaryOperator(BinaryOperator* BO) {
      if (BO->getOpcode() == BO_Assign)
        Targets.insert(BO->getLHS()->IgnoreParenImpCasts());
      else if (BO->getOpcode() == BO_AddAssign ||
               BO->getOpcode() == BO_SubAssign)
        Linear.insert(BO->getLHS()->IgnoreParenImpCasts());
      return true;
    }
    bool VisitUnaryOperator(UnaryOperator* UO) {
      if (UO->isIncrementDecrementOp())
        Linear.insert(UO->getSubExpr()->IgnoreParenImpCasts());
      return true;
    }
    bool VisitVarDecl(VarDecl* VD) {
      Local.insert(VD);
      return true;
    }
  } U;
  U.TraverseStmt(Body);
  auto Var = [](const DeclRefExpr* DRE) {
    return dyn_cast<VarDecl>(DRE->getDecl());
  };
  llvm::SmallPtrSet<const VarDecl*, 8> OnlyLinear;
  for (const VarDecl* VD : Written)
    if (llvm::all_of(U.Refs, [&](const DeclRefExpr* R) {
          return Var(R) != VD || U.Linear.count(R);
        }))
      OnlyLinear.insert(VD);
  // The top-level statements in order, an assignment defining its target
  // once its right-hand side has been read.
  llvm::SmallVector<Stmt*, 16> Top;
  if (auto* CS = dyn_cast<CompoundStmt>(Body))
    Top.append(CS->body_begin(), CS->body_end());
  else
    Top.push_back(Body);
  llvm::SmallPtrSet<const VarDecl*, 8> Defined;
  auto Carried = [&](const DeclRefExpr* R) {
    const VarDecl* VD = Var(R);
    return VD && VD != IndVar && Written.count(VD) && !U.Local.count(VD) &&
           !Defined.count(VD) && !OnlyLinear.count(VD) && !U.Targets.count(R);
  };
  for (Stmt* S : Top) {
    const VarDecl* Defines = nullptr;
    if (const auto* BO = dyn_cast<BinaryOperator>(S))
      if (BO->getOpcode() == BO_Assign)
        if (const auto* DRE =
                dyn_cast<DeclRefExpr>(BO->getLHS()->IgnoreParenImpCasts()))
          Defines = Var(DRE);
    // The references inside S, in source order.
    class Refs : public RecursiveASTVisitor<Refs> {
    public:
      llvm::SmallVector<const DeclRefExpr*, 16> In;
      bool VisitDeclRefExpr(DeclRefExpr* DRE) {
        In.push_back(DRE);
        return true;
      }
    } R;
    R.TraverseStmt(S);
    for (const DeclRefExpr* DRE : R.In)
      if (Carried(DRE))
        return DRE;
    if (Defines)
      Defined.insert(Defines);
  }
  return nullptr;
}

namespace {
/// Fills in what each `for` in a body is, in one walk.
///
/// The chain of loops a statement sits in is what makes a nested loop's
/// bounds readable: `for (j = i + 1; ...)` is stable only because the
/// reverse sweep steps `i` back before entering the reverse of anything
/// inside `i`'s loop. A walk has that chain; a visit of one loop does not,
/// which is why this is decided here rather than where the trip count is
/// built.
class CountedLoopCollector : public RecursiveASTVisitor<CountedLoopCollector> {
  const DiffRequest& m_Request;
  ASTContext& m_Context;
  std::unordered_map<const Stmt*, LoopFacts>& m_Out;
  llvm::SmallVector<const VarDecl*, 4> m_EnclosingIndVars;
  /// Whether anything asks what a loop carries. Only `#pragma clad checkpoint
  /// loop` does, and proving it costs a walk of every loop body, so a request
  /// without the pragma does not pay for it.
  bool m_AnyCheckpoint;
  /// The variables this function mentions only as the base of a subscript, so
  /// nothing inside it can alias them.
  llvm::SmallPtrSet<const VarDecl*, 8> m_OnlyIndexed;

  /// Whether \p E reads in the reverse sweep as it did in the forward one:
  /// it combines arithmetically only constants, variables the primal never
  /// writes, and the induction variables of the loops around it.
  bool isStable(const Expr* E) const {
    E = E->IgnoreParenImpCasts();
    // A constant is stable however it is spelled -- a literal, a constexpr
    // variable, an enumerator or a template argument all bound a loop, and
    // the last three are the usual way a dimension is written.
    if (E->getIntegerConstantExpr(m_Context))
      return true;
    if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
      UnaryOperatorKind op = UO->getOpcode();
      return (op == UO_Plus || op == UO_Minus) && isStable(UO->getSubExpr());
    }
    if (const auto* BO = dyn_cast<BinaryOperator>(E)) {
      BinaryOperatorKind op = BO->getOpcode();
      if (op != BO_Add && op != BO_Sub && op != BO_Mul)
        return false;
      return isStable(BO->getLHS()) && isStable(BO->getRHS());
    }
    const auto* DRE = dyn_cast<DeclRefExpr>(E);
    if (!DRE)
      return false;
    const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
    // Integer only: the count this bounds is arithmetic, and a floating
    // bound would make it depend on rounding.
    if (!VD || !VD->getType()->isIntegerType() ||
        VD->getType().isVolatileQualified())
      return false;
    // An enclosing loop's induction variable is written -- by its own
    // increment -- yet still reads correctly here, because the reverse sweep
    // steps it back before entering the reverse of this loop.
    if (llvm::is_contained(m_EnclosingIndVars, VD))
      return true;
    return !m_Request.writesVariable(VD);
  }

public:
  CountedLoopCollector(const DiffRequest& R, ASTContext& C, Stmt* Body,
                       std::unordered_map<const Stmt*, LoopFacts>& Out)
      : m_Request(R), m_Context(C), m_Out(Out),
        m_AnyCheckpoint(!R.m_CladLoopCheckpoints.empty()) {
    SubscriptUses Uses(C);
    Uses.TraverseStmt(Body);
    for (const auto& KV : Uses.Bases)
      if (KV.second.Refs == KV.second.Subscripts)
        m_OnlyIndexed.insert(KV.first);
  }

  /// What \p FS is, or -- in \p F, which is returned either way -- the one
  /// way it missed being a counted loop.
  LoopFacts recognise(ForStmt* FS, LoopFacts F) {
    using Miss = AnalysisMiss;
    Proven<LoopFacts> L = recogniseCountedForLoop(FS);
    if (!L) {
      F.missed(L.why(), L.where());
      return F;
    }
    // An early return can skip the forward loop while the master reverse
    // sweep still runs, so a recomputed count would be the full one for a
    // loop that never ran.
    if (m_Request.hasEarlyReturns()) {
      F.missed(Miss::FunctionReturnsEarly, FS->getForLoc());
      return F;
    }
    if (const Stmt* Exit = findEarlyExit(FS->getBody())) {
      F.missed(Miss::BodyExitsEarly, Exit->getBeginLoc());
      return F;
    }
    // The increment is the only thing allowed to move the induction
    // variable; a body that also writes it -- directly, or by handing it
    // to a callee as a non-const reference -- runs a number of times the
    // bounds do not say.
    std::set<const VarDecl*> writtenInBody =
        AccessAnalysis::writtenVarsIn(m_Request.Function, FS->getBody());
    if (writtenInBody.count(L->IndVar)) {
      F.missed(Miss::BodyMovesIndex, FS->getBody()->getBeginLoc());
      return F;
    }
    F = *L;
    F.OwnsIndVar = isa<DeclStmt>(FS->getInit());
    collectAdjointReductions(m_Request, FS, L->IndVar, writtenInBody,
                             m_OnlyIndexed, m_Context, F.Reductions);
    // Counted either way: what is left decides only whether the reverse sweep
    // can work the count out rather than count it.
    if (!isStable(L->Init))
      F.missed(Miss::StartNotStable, L->Init->getBeginLoc());
    else if (!isStable(L->Bound))
      F.missed(Miss::BoundNotStable, L->Bound->getBeginLoc());
    else
      F.BoundsAreStable = true;
    // A count known while compiling, the common `i < 3`. Both ends are
    // widened to int64_t and subtracted, so each has to leave room for the
    // difference and for the inclusive bound's extra iteration; half the
    // positive range apiece is plenty for a loop count.
    if (F.BoundsAreStable) {
      static constexpr unsigned MaxCountBits = 62;
      clad_compat::llvm_Optional<llvm::APSInt> Start =
          L->Init->getIntegerConstantExpr(m_Context);
      clad_compat::llvm_Optional<llvm::APSInt> Bound =
          L->Bound->getIntegerConstantExpr(m_Context);
      if (Start && Bound && Start->isNonNegative() && Bound->isNonNegative() &&
          Start->getActiveBits() <= MaxCountBits &&
          Bound->getActiveBits() <= MaxCountBits) {
        int64_t Count = static_cast<int64_t>(Bound->getZExtValue()) -
                        static_cast<int64_t>(Start->getZExtValue()) +
                        (F.Inclusive ? 1 : 0);
        F.Count = Count > 0 ? Count : 0;
        F.Start = static_cast<int64_t>(Start->getZExtValue());
      } else {
        F.ArrayWhy = Miss::CountNotLiteral;
        F.ArrayMissedAt = (Start ? L->Bound : L->Init)->getBeginLoc();
      }
    }
    return F;
  }

  bool TraverseForStmt(ForStmt* FS) {
    LoopFacts F;
    F = recognise(FS, F);
    if (m_AnyCheckpoint)
      F.CarriedRead = carriedRead(m_Request.Function, FS->getBody(), F.IndVar);
    m_Out[FS] = F;
    // A loop counted at all offers its index to the loops inside it, even
    // when its own bounds are not stable: its reverse still steps that index
    // back one per iteration.
    if (F.IndVar)
      m_EnclosingIndVars.push_back(F.IndVar);
    bool res = RecursiveASTVisitor::TraverseForStmt(FS);
    if (F.IndVar)
      m_EnclosingIndVars.pop_back();
    return res;
  }

  // A loop no counted construct describes still carries values, which is the
  // one fact proven without a count. A range `for` is not here: the pragma
  // that asks refuses to attach to one (tools/ClangPlugin.cpp).
  bool VisitWhileStmt(WhileStmt* WS) {
    if (m_AnyCheckpoint)
      m_Out[WS].CarriedRead =
          carriedRead(m_Request.Function, WS->getBody(), /*IndVar=*/nullptr);
    return true;
  }
  bool VisitDoStmt(DoStmt* DS) {
    if (m_AnyCheckpoint)
      m_Out[DS].CarriedRead =
          carriedRead(m_Request.Function, DS->getBody(), /*IndVar=*/nullptr);
    return true;
  }
};
} // namespace

/// Fills \p Out with what every `for` in \p R's primal is. One walk, because
/// deciding it needs the chain of loops a statement sits in, which a visit of a
/// single loop does not have.
static void
collectCountedLoops(const DiffRequest& R,
                    std::unordered_map<const Stmt*, LoopFacts>& Out) {
  // analyzeLoops, the only caller, resolved this definition to decide it had
  // a body worth walking.
  const FunctionDecl* Def = R.Function->getDefinition();
  CountedLoopCollector C(R, Def->getASTContext(), Def->getBody(), Out);
  C.TraverseStmt(Def->getBody());
}

static const Stmt* findEarlyExit(const Stmt* S) {
  if (!S)
    return nullptr;
  if (isa<BreakStmt>(S) || isa<ContinueStmt>(S) || isa<ReturnStmt>(S) ||
      isa<GotoStmt>(S) || isa<IndirectGotoStmt>(S) || isa<LabelStmt>(S))
    return S;
  for (const Stmt* C : S->children())
    if (const Stmt* Exit = findEarlyExit(C))
      return Exit;
  return nullptr;
}

static Proven<LoopFacts> recogniseCountedForLoop(const ForStmt* FS) {
  assert(FS && "nothing to recognise");
  // Where a part of the header is missing altogether there is no token of its
  // own to underline, so the miss lands on the `for`.
  SourceLocation Head = FS->getForLoc();
  using Miss = AnalysisMiss;
  auto miss = [](Miss M, SourceLocation At) {
    return Proven<LoopFacts>::miss(M, At);
  };

  // `v < bound` or `v <= bound`, naming the variable on the left.
  const auto* Cond = dyn_cast_or_null<BinaryOperator>(FS->getCond());
  if (!Cond)
    return miss(Miss::CondNotComparison,
                FS->getCond() ? FS->getCond()->getBeginLoc() : Head);
  bool Inclusive = Cond->getOpcode() == BO_LE;
  if (!Inclusive && Cond->getOpcode() != BO_LT)
    return miss(Miss::CondNotBelow, Cond->getOperatorLoc());
  const auto* CondLHS =
      dyn_cast<DeclRefExpr>(Cond->getLHS()->IgnoreParenImpCasts());
  if (!CondLHS)
    return miss(Miss::IndexNotVariable, Cond->getLHS()->getBeginLoc());
  const auto* IndVar = dyn_cast<VarDecl>(CondLHS->getDecl());
  // Integer only: a floating induction variable makes the iteration count
  // depend on rounding.
  if (!IndVar || !IndVar->getType()->isIntegerType())
    return miss(Miss::IndexNotInteger, CondLHS->getBeginLoc());

  // `T v = init` or `v = init`, naming that same variable.
  const Expr* Init = nullptr;
  if (const auto* DS = dyn_cast_or_null<DeclStmt>(FS->getInit())) {
    if (DS->isSingleDecl() && DS->getSingleDecl() == IndVar)
      Init = IndVar->getInit();
  } else if (const auto* BO = dyn_cast_or_null<BinaryOperator>(FS->getInit())) {
    const auto* LHS =
        dyn_cast<DeclRefExpr>(BO->getLHS()->IgnoreParenImpCasts());
    if (BO->getOpcode() == BO_Assign && LHS && LHS->getDecl() == IndVar)
      Init = BO->getRHS();
  }
  if (!Init)
    return miss(Miss::NoStart,
                FS->getInit() ? FS->getInit()->getBeginLoc() : Head);

  const UnaryOperator* Step = stepOf(FS->getInc(), IndVar);
  if (!Step)
    return miss(Miss::StepNotOne,
                FS->getInc() ? FS->getInc()->getBeginLoc() : Head);

  LoopFacts L;
  L.IndVar = IndVar;
  L.Step = Step;
  L.Init = Init->IgnoreParenImpCasts();
  L.Bound = Cond->getRHS()->IgnoreParenImpCasts();
  L.Inclusive = Inclusive;
  return L;
}

/// Whether a caller could see a write through this parameter at all: a
/// pointer or reference to something not const.
static bool parameterMayBeWritten(QualType T) {
  return (T->isPointerType() && !T->getPointeeType().isConstQualified()) ||
         (T->isLValueReferenceType() &&
          !T.getNonReferenceType().isConstQualified());
}

/// Fills \p Extents with the extent each parameter of \p FD is written over,
/// one entry per parameter, in parameter order, from the extents the access
/// layer computes for each parameter's pointee.
static void
computeWrittenExtents(const FunctionDecl* FD,
                      llvm::SmallVectorImpl<WrittenExtent>& Extents) {
  Extents.clear();
  Extents.resize(FD->getNumParams());
  // No body to inspect. None would read as "writes nothing", which is the one
  // thing this analysis must never say without having looked -- an extern may
  // write all of a buffer it is handed.
  if (!FD->doesThisDeclarationHaveABody()) {
    for (unsigned i = 0, e = FD->getNumParams(); i != e; ++i)
      if (parameterMayBeWritten(FD->getParamDecl(i)->getType())) {
        Extents[i].K = WrittenExtent::Kind::Unknown;
        Extents[i].Why = AnalysisMiss::NoDefinition;
        Extents[i].RefusedAt = FD->getLocation();
      }
    return;
  }
  const AccessSummary& S =
      AccessAnalysis::forContext(FD->getASTContext()).get(FD);
  for (unsigned i = 0, e = FD->getNumParams(); i != e; ++i) {
    const ParmVarDecl* P = FD->getParamDecl(i);
    if (!parameterMayBeWritten(P->getType()))
      continue;
    // A summary cut short by a call cycle may miss writes.
    if (S.Recursive) {
      Extents[i].K = WrittenExtent::Kind::Unknown;
      Extents[i].Why = AnalysisMiss::OpaqueWrite;
      Extents[i].RefusedAt = FD->getLocation();
      continue;
    }
    auto It = S.ParamWrites.find(P);
    if (It == S.ParamWrites.end())
      continue;
    // A reference names one object, which a write covers whole.
    if (P->getType()->isReferenceType()) {
      Extents[i].K = WrittenExtent::Kind::Element;
      continue;
    }
    auto E = S.Extents.find(P);
    if (E == S.Extents.end())
      continue;
    const ParamExtent& X = E->second;
    WrittenExtent& W = Extents[i];
    W.Why = X.Why;
    W.RefusedAt = X.At;
    switch (X.K) {
    case ParamExtent::None:
      break;
    case ParamExtent::Element:
      W.K = WrittenExtent::Kind::Element;
      W.Offset = static_cast<uint64_t>(X.Offset);
      break;
    case ParamExtent::Range:
      W.K = WrittenExtent::Kind::Range;
      if (const auto* B = dyn_cast_or_null<ParmVarDecl>(X.End.Sym)) {
        W.BoundIsParam = true;
        W.BoundParamIdx = B->getFunctionScopeIndex();
      } else {
        W.BoundConst = static_cast<uint64_t>(X.End.Off);
      }
      break;
    case ParamExtent::Unknown:
      W.K = WrittenExtent::Kind::Unknown;
      break;
    }
  }
}

const LoopFacts::AdjointReduction*
LoopFacts::reductionFor(const Expr* Base) const {
  const auto* DRE = dyn_cast<DeclRefExpr>(Base->IgnoreParenImpCasts());
  const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
  if (!VD)
    return nullptr;
  const auto* It = llvm::find_if(
      Reductions, [VD](const AdjointReduction& A) { return A.Base == VD; });
  return It == Reductions.end() ? nullptr : It;
}

void analyzeLoops(const DiffRequest& R, FunctionLoopFacts& Out) {
  // The extents are read off the declaration a call site names, so a callee
  // defined only later in the file reports NoDefinition rather than a guess.
  computeWrittenExtents(R.Function, Out.Extents);
  const FunctionDecl* Def = R.Function->getDefinition();
  if (Def && Def->hasBody())
    collectCountedLoops(R, Out.Loops);
}

void findRecomputableLocals(const DiffRequest& R,
                            llvm::SmallPtrSetImpl<const VarDecl*>& Out,
                            llvm::DenseMap<const VarDecl*, AnalysisMiss>* Why) {
  const FunctionDecl* Fn = R.Function ? R.Function->getDefinition() : nullptr;
  if (!Fn || !Fn->hasBody() || R.Mode == DiffMode::reverse_mode_forward_pass)
    return;
  // An initializer that loads memory loads the same values as in the forward
  // pass only if the function stores to nothing but its own locals.
  const bool OnlyLocals = R.writesOnlyLocals();
  // The counted loops around the statement being looked at, innermost last.
  llvm::SmallVector<const LoopFacts*, 4> Loops;
  // An unwritten parameter, or the index of an enclosing loop that the
  // reverse pass restores before it enters the body: by the reverse of the
  // increment, or else from the loop's slots, which need a literal count.
  auto holds = [&](const VarDecl* Read) {
    if (!R.writesVariable(Read))
      return isa<ParmVarDecl>(Read);
    for (const LoopFacts* F : llvm::reverse(Loops))
      if (F->IndVar == Read)
        return F->Step && (R.shouldBeRecorded(F->Step->getSubExpr()) ||
                           (F->Count >= 0 && F->OwnsIndVar));
    return false;
  };
  // A few operations on such values and on elements they point to are
  // cheaper to recompute than to store.
  unsigned Ops = 0;
  std::function<bool(const Expr*)> ok = [&](const Expr* E) -> bool {
    E = E->IgnoreParens();
    if (!isa<CastExpr>(E) && ++Ops > 8)
      return false;
    if (isa<IntegerLiteral, FloatingLiteral>(E))
      return true;
    if (const auto* CE = dyn_cast<CastExpr>(E)) {
      if (CE->getCastKind() != CK_LValueToRValue)
        return ok(CE->getSubExpr());
      const Expr* Sub = CE->getSubExpr()->IgnoreParens();
      if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(Sub))
        return ok(ASE->getBase()) && ok(ASE->getIdx());
      const auto* DRE = dyn_cast<DeclRefExpr>(Sub);
      const auto* Read = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
      return Read && holds(Read);
    }
    if (const auto* UO = dyn_cast<UnaryOperator>(E))
      return UO->getOpcode() == UO_Minus && ok(UO->getSubExpr());
    if (const auto* BO = dyn_cast<BinaryOperator>(E))
      return (BO->isAdditiveOp() || BO->isMultiplicativeOp()) &&
             ok(BO->getLHS()) && ok(BO->getRHS());
    return false;
  };
  // An address, loading nothing: from a pointer such a value holds, null,
  // a test of a pointer, `+` or `-` an index, `&p[i]`, with indices as ok
  // takes them.
  std::function<bool(const Expr*)> address = [&](const Expr* E) -> bool {
    E = E->IgnoreParens();
    if (!isa<CastExpr>(E) && ++Ops > 8)
      return false;
    if (isa<CXXNullPtrLiteralExpr, GNUNullExpr>(E))
      return true;
    if (const auto* CE = dyn_cast<CastExpr>(E)) {
      switch (CE->getCastKind()) {
      case CK_NoOp:
      case CK_BitCast:
      case CK_NullToPointer:
      case CK_PointerToBoolean:
        return address(CE->getSubExpr());
      case CK_LValueToRValue: {
        const auto* DRE =
            dyn_cast<DeclRefExpr>(CE->getSubExpr()->IgnoreParens());
        const auto* Read = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
        return Read && Read->getType()->isPointerType() && holds(Read);
      }
      default:
        return false;
      }
    }
    if (const auto* UO = dyn_cast<UnaryOperator>(E);
        UO && UO->getOpcode() == UO_AddrOf)
      if (const auto* ASE =
              dyn_cast<ArraySubscriptExpr>(UO->getSubExpr()->IgnoreParens()))
        return address(ASE->getBase()) && ok(ASE->getIdx());
    if (const auto* BO = dyn_cast<BinaryOperator>(E);
        BO && BO->isAdditiveOp() && BO->getType()->isPointerType())
      return address(BO->getLHS()) && ok(BO->getRHS());
    if (const auto* CO = dyn_cast<ConditionalOperator>(E))
      return address(CO->getCond()) && address(CO->getTrueExpr()) &&
             address(CO->getFalseExpr());
    return false;
  };
  // Every iteration the reverse pass enters ran the declaration: it is
  // directly in the body of a counted loop, which no statement leaves early.
  std::function<void(const Stmt*)> walk = [&](const Stmt* S) {
    if (!S)
      return;
    const auto* FS = dyn_cast<ForStmt>(S);
    const LoopFacts* F = FS ? &R.getLoopFacts(FS) : nullptr;
    if (!F || !F->IndVar || !F->BoundsAreStable) {
      for (const Stmt* Child : S->children())
        walk(Child);
      return;
    }
    Loops.push_back(F);
    if (const auto* Body = dyn_cast<CompoundStmt>(FS->getBody()))
      for (const Stmt* B : Body->body())
        if (const auto* DS = dyn_cast<DeclStmt>(B))
          for (const Decl* D : DS->decls()) {
            const auto* VD = dyn_cast<VarDecl>(D);
            // A local written after its declaration no longer holds the
            // initial value at the end of the iteration.
            Ops = 0;
            if (!VD || !VD->getInit())
              continue;
            AnalysisMiss Miss = AnalysisMiss::None;
            if (VD->getType()->isPointerType()) {
              // An address loads nothing, so what the function writes cannot
              // change it.
              if (R.writesVariable(VD))
                Miss = AnalysisMiss::RecomputeRewritten;
              else if (!address(VD->getInit()))
                Miss = AnalysisMiss::RecomputeInitNotSimple;
            } else if (!VD->getType()->isArithmeticType()) {
              Miss = AnalysisMiss::RecomputeNotNumber;
            } else if (!OnlyLocals) {
              Miss = AnalysisMiss::RecomputeWritesMemory;
            } else if (R.writesVariable(VD)) {
              Miss = AnalysisMiss::RecomputeRewritten;
            } else if (!ok(VD->getInit())) {
              Miss = AnalysisMiss::RecomputeInitNotSimple;
            }
            if (Miss == AnalysisMiss::None)
              Out.insert(VD);
            else if (Why)
              (*Why)[VD] = Miss;
          }
    walk(FS->getBody());
    Loops.pop_back();
  };
  walk(Fn->getBody());
  // Switched off, the analysis gives no reason: the switch is the reason.
  if (!Why || !R.EnableLoopAnalysis)
    return;
  // Every other local a loop declares the reverse pass stores: say why it
  // was not considered. The innermost loop decides. A declaration without
  // an initializer is not stored as one: what it is assigned is.
  std::function<void(const Stmt*, const Stmt*)> rest = [&](const Stmt* S,
                                                           const Stmt* Loop) {
    if (!S)
      return;
    if (const auto* DS = dyn_cast<DeclStmt>(S); DS && Loop)
      for (const Decl* D : DS->decls())
        if (const auto* VD = dyn_cast<VarDecl>(D);
            VD && !Out.contains(VD) && !Why->count(VD)) {
          if (!VD->getInit())
            continue;
          const auto* FS = dyn_cast<ForStmt>(Loop);
          const LoopFacts* F = FS ? &R.getLoopFacts(FS) : nullptr;
          Why->try_emplace(VD, !F || !F->IndVar || !F->BoundsAreStable
                                   ? AnalysisMiss::RecomputeLoopNotCounted
                                   : AnalysisMiss::RecomputeNotInLoopBody);
        }
    // A for loop's init runs once per iteration of the loop around it;
    // the rest of a loop, its condition variable too, once per its own.
    const Stmt* Inner = Loop;
    if (isa<ForStmt, WhileStmt, DoStmt, CXXForRangeStmt>(S))
      Inner = S;
    const auto* FS = dyn_cast<ForStmt>(S);
    for (const Stmt* Child : S->children())
      rest(Child, FS && Child == FS->getInit() ? Loop : Inner);
  };
  rest(Fn->getBody(), /*Loop=*/nullptr);
}

} // namespace clad
