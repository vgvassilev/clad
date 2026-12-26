#include "LoopAnalyzer.h"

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
#include "clang/Basic/LLVM.h"
#include "clang/Basic/OperatorKinds.h"
#include "clang/Basic/SourceLocation.h"
#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/FoldingSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <functional>
#include <optional>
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

/// Recognise an index of the form `IndVar + constant` or
/// `IndVar - constant`. Returns the constant offset when recognised.
static std::optional<int64_t> getIndVarOffset(const Expr* E,
                                              const VarDecl* IndVar) {
  E = E->IgnoreParenImpCasts();

  if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
    if (DRE->getDecl() == IndVar)
      return 0;
    return std::nullopt;
  }
  const auto* BO = dyn_cast<BinaryOperator>(E);
  if (!BO || !BO->isAdditiveOp())
    return std::nullopt;

  const Expr* LHS = BO->getLHS()->IgnoreParenImpCasts();
  const Expr* RHS = BO->getRHS()->IgnoreParenImpCasts();

  const auto* LInt = dyn_cast<IntegerLiteral>(LHS);
  const auto* RInt = dyn_cast<IntegerLiteral>(RHS);

  if (const auto* DRE = dyn_cast<DeclRefExpr>(LHS)) {
    if (DRE->getDecl() == IndVar && RInt) {
      int64_t Offset = RInt->getValue().getSExtValue();
      return BO->getOpcode() == BO_Add ? Offset : -Offset;
    }
  }

  if (BO->getOpcode() == BO_Add) {
    if (const auto* DRE = dyn_cast<DeclRefExpr>(RHS)) {
      if (DRE->getDecl() == IndVar && LInt)
        return LInt->getValue().getSExtValue();
    }
  }

  return std::nullopt;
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

  struct IndexedUse {
    const VarDecl* Base = nullptr;
    const Expr* Index = nullptr;
  };

  /// Every subscript of a variable, in the order met.
  llvm::SmallVector<IndexedUse, 8> IndexedUses;
  /// Whether the body reaches memory some way the subscripts above do not
  /// show: a subscript of a member, or a dereference.
  bool OpaqueAccess = false;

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
      IndexedUses.push_back({VD, ASE->getIdx()});
    } else if (!isa<ArraySubscriptExpr>(
                   ASE->getBase()->IgnoreParenImpCasts())) {
      OpaqueAccess = true;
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
    else if (UO->getOpcode() == UO_Deref)
      OpaqueAccess = true;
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

bool reverseWritesMayOverlap(const ForStmt* FS, const VarDecl* IndVar,
                             ASTContext& C) {
  SubscriptUses Uses(C);
  Uses.TraverseStmt(const_cast<Stmt*>(FS->getBody()));
  if (Uses.OpaqueAccess)
    return true;
  llvm::DenseMap<const VarDecl*, int64_t> Offsets;
  for (const SubscriptUses::IndexedUse& U : Uses.IndexedUses) {
    // An array declared in the body is a fresh one per iteration.
    if (Uses.DeclaredHere.count(U.Base))
      continue;
    std::optional<int64_t> Offset = getIndVarOffset(U.Index, IndVar);
    if (!Offset ||
        Offsets.try_emplace(U.Base, *Offset).first->second != *Offset)
      return true;
  }
  return false;
}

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
static const DeclRefExpr* carriedRead(Stmt* Body, const VarDecl* IndVar) {
  std::set<const VarDecl*> Written;
  utils::collectWrittenVars(Body, Written);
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
/// Collects the arguments a function passes its callback parameter, in
/// the order it passes them, where that order is known when compiling.
class UnrolledCallbacks {
  const ASTContext& m_Context;
  llvm::SmallVectorImpl<int64_t>& m_Args;
  /// How many calls deep the walk is, against a callee that recurses
  /// without end.
  unsigned m_Depth = 0;

  static bool refersTo(const Expr* E, const ParmVarDecl* F) {
    const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreImplicit());
    return DRE && DRE->getDecl() == F;
  }

  /// A call that uses F: one to F with a constant, or one passing F on to
  /// a function, once and as it is.
  bool walkCall(const CallExpr* CE, const ParmVarDecl* F) {
    const auto* OCE = dyn_cast<CXXOperatorCallExpr>(CE);
    if (OCE && OCE->getOperator() == OO_Call && refersTo(CE->getArg(0), F)) {
      Expr::EvalResult R;
      bool Known = CE->getNumArgs() == 2 &&
                   !utils::namesVar(CE->getArg(1), F) &&
                   CE->getArg(1)->EvaluateAsInt(R, m_Context);
      if (Known)
        m_Args.push_back(R.Val.getInt().getExtValue());
      return Known;
    }
    const FunctionDecl* Callee = CE->getDirectCallee();
    bool OnlyArg = Callee && !isa<CXXMethodDecl>(Callee) &&
                   !utils::namesVar(CE->getCallee(), F) && m_Depth < 1024;
    const ParmVarDecl* Passed = nullptr;
    for (unsigned I = 0, N = CE->getNumArgs(); I < N && OnlyArg; ++I) {
      if (!utils::namesVar(CE->getArg(I), F))
        continue;
      OnlyArg =
          !Passed && refersTo(CE->getArg(I), F) && I < Callee->getNumParams();
      Passed = OnlyArg ? Callee->getParamDecl(I) : nullptr;
    }
    ++m_Depth;
    bool Known = OnlyArg && Passed && walkFunction(Callee, Passed);
    --m_Depth;
    return Known;
  }

  /// Whether the calls \p S makes to F are known; \p Returned is set when
  /// \p S returns, so that nothing after it runs. A return reached only
  /// through `if constexpr` is decided when compiling; one inside a branch
  /// decided when the function runs makes the count unknown.
  bool walkStmt(const Stmt* S, const ParmVarDecl* F, bool& Returned) {
    if (isa<ReturnStmt>(S)) {
      Returned = true;
      return !utils::namesVar(S, F);
    }
    if (const auto* CS = dyn_cast<CompoundStmt>(S)) {
      bool Known = true;
      for (const Stmt* Child : CS->body())
        if (Known && !Returned)
          Known = walkStmt(Child, F, Returned);
      return Known;
    }
    // Only the branch an `if constexpr` takes is there to run, even
    // where the other one is all that calls F.
    const auto* IS = dyn_cast<IfStmt>(S);
    if (IS && IS->isConstexpr()) {
      bool Cond = false;
      bool Known = !IS->getInit() &&
                   IS->getCond()->EvaluateAsBooleanCondition(Cond, m_Context);
      const Stmt* Taken = Cond ? IS->getThen() : IS->getElse();
      return Known && (!Taken || walkStmt(Taken, F, Returned));
    }
    if (!utils::namesVar(S, F))
      return !findEarlyExit(S);
    const auto* E = dyn_cast<Expr>(S);
    const auto* CE = E ? dyn_cast<CallExpr>(E->IgnoreImplicit()) : nullptr;
    return CE && walkCall(CE, F);
  }

public:
  UnrolledCallbacks(const ASTContext& C, llvm::SmallVectorImpl<int64_t>& Args)
      : m_Context(C), m_Args(Args) {}

  bool walkFunction(const FunctionDecl* FD, const ParmVarDecl* F) {
    const FunctionDecl* Def = nullptr;
    const Stmt* Body = FD->getBody(Def);
    bool Returned = false;
    // The parameter of the definition, where the declaration differs.
    return Body && walkStmt(Body, Def->getParamDecl(F->getFunctionScopeIndex()),
                            Returned);
  }
};
} // namespace

/// Whether the call \p CE runs the lambda \p LE it passes (GetCallbackLambda)
/// once for each of Begin, Begin + 1, ..., End - 1, in that order, as a loop
/// unrolled when compiling does:
///
///   template <int I, int N, class F> void unroll(const F& f) {
///     if constexpr (I < N) { f(I); unroll<I + 1, N>(f); }
///   }
///
/// The callee may only pass the lambda its arguments as constants, and reach
/// those calls through `if constexpr` and calls it passes the lambda on to,
/// not through branches or loops taken when it runs.
static bool unrolledRange(const CallExpr* CE, const LambdaExpr* LE,
                          int64_t& Begin, int64_t& End) {
  const FunctionDecl* FD = CE->getDirectCallee();
  unsigned Idx = 0;
  while (utils::GetLambdaArg(CE->getArg(Idx)) != LE)
    ++Idx;
  llvm::SmallVector<int64_t, 16> Args;
  UnrolledCallbacks Walk(FD->getASTContext(), Args);
  if (Idx >= FD->getNumParams() ||
      !Walk.walkFunction(FD, FD->getParamDecl(Idx)))
    return false;
  Begin = Args.empty() ? 0 : Args.front();
  End = Begin + static_cast<int64_t>(Args.size());
  return llvm::all_of(llvm::enumerate(Args), [Begin](const auto& A) {
    return A.value() == Begin + static_cast<int64_t>(A.index());
  });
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
    std::set<const VarDecl*> writtenInBody;
    utils::collectWrittenVars(FS->getBody(), writtenInBody);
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

  /// A function template passed a lambda that it calls once for each index
  /// of a range fixed when compiling, as an unrolled loop does, runs the
  /// lambda's body as a counted loop runs its own, with a count known while
  /// compiling. Not where the function can return before the call, nor where
  /// the body leaves early or moves its index, as for a `for`.
  bool VisitCallExpr(CallExpr* CE) {
    const LambdaExpr* LE = utils::GetCallbackLambda(CE);
    if (!LE)
      return true;
    const CXXMethodDecl* Op = LE->getCallOperator();
    const ParmVarDecl* Index =
        Op->getNumParams() == 1 ? Op->getParamDecl(0) : nullptr;
    std::set<const VarDecl*> Written;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    utils::collectWrittenVars(const_cast<Stmt*>(Op->getBody()), Written);
    int64_t Begin = 0;
    int64_t End = 0;
    LoopFacts F;
    if (Index && Index->getType()->isIntegralOrEnumerationType() &&
        !m_Request.hasEarlyReturns() && !findEarlyExit(Op->getBody()) &&
        !Written.count(Index) && unrolledRange(CE, LE, Begin, End)) {
      F.IndVar = Index;
      F.OwnsIndVar = true;
      F.BoundsAreStable = true;
      F.InitIsNonNegative = Begin >= 0;
      F.Start = Begin;
      F.Count = End - Begin;
    }
    m_Out[Op->getBody()] = F;
    return true;
  }

  bool TraverseForStmt(ForStmt* FS) {
    LoopFacts F;
    F = recognise(FS, F);
    if (m_AnyCheckpoint)
      F.CarriedRead = carriedRead(FS->getBody(), F.IndVar);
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
      m_Out[WS].CarriedRead = carriedRead(WS->getBody(), /*IndVar=*/nullptr);
    return true;
  }
  bool VisitDoStmt(DoStmt* DS) {
    if (m_AnyCheckpoint)
      m_Out[DS].CarriedRead = carriedRead(DS->getBody(), /*IndVar=*/nullptr);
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

namespace {
/// The counted loops enclosing whatever the extent walk is currently looking
/// at, so it can ask which enclosing loop, if any, steps a given variable.
class CountedLoopStack {
  llvm::SmallVector<LoopFacts, 4> m_Loops;

public:
  /// Recognises \p FS and pushes it. Returns whether it was pushed, which the
  /// caller must hand back to leave() so the two stay paired.
  bool enter(const ForStmt* FS) {
    Proven<LoopFacts> V = recogniseCountedForLoop(FS);
    if (!V)
      return false;
    LoopFacts L = *V;
    // Computed here rather than at recognition: it depends on the loops this
    // one sits inside, which only the stack knows.
    L.InitIsNonNegative = isNonNegative(L.Init);
    m_Loops.push_back(L);
    return true;
  }
  void leave(bool Entered) {
    if (Entered)
      m_Loops.pop_back();
  }

  /// The innermost enclosing loop that steps \p V, or null if none does.
  const LoopFacts* steppedBy(const VarDecl* V) const {
    for (const LoopFacts& L : llvm::reverse(m_Loops))
      if (L.IndVar == V)
        return &L;
    return nullptr;
  }

private:
  /// Whether \p E is provably at or above zero, given the loops already on
  /// the stack -- which is what makes `i + 1` non-negative inside a loop over
  /// `i` that starts at zero.
  bool isNonNegative(const Expr* E) const {
    // Recognition fails a loop whose index has no start, so a loop on the
    // stack always has one, and the operands below are an expression's own.
    assert(E && "nothing to bound");
    E = E->IgnoreParenImpCasts();
    if (const auto* IL = dyn_cast<IntegerLiteral>(E))
      return !IL->getValue().isNegative();
    // A loop index already on the stack is non-negative if its own start was.
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      const LoopFacts* L = steppedBy(dyn_cast<VarDecl>(DRE->getDecl()));
      return L && L->InitIsNonNegative;
    }
    if (const auto* BO = dyn_cast<BinaryOperator>(E))
      if (BO->getOpcode() == BO_Add)
        return isNonNegative(BO->getLHS()) && isNonNegative(BO->getRHS());
    return false;
  }
};

/// The variables a statement only ever reads: every mention of one is
/// loaded as a value on the spot. A mention that is assigned, stepped, has its
/// address taken, is bound to a reference or is in an unevaluated operand is
/// not such a load, and disqualifies the variable.
class ReadOnlyVars : public RecursiveASTVisitor<ReadOnlyVars> {
  llvm::DenseMap<const VarDecl*, std::pair<unsigned, unsigned>> m_Uses;

public:
  explicit ReadOnlyVars(const Stmt* S) { TraverseStmt(const_cast<Stmt*>(S)); }
  bool VisitDeclRefExpr(DeclRefExpr* DRE) {
    if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
      m_Uses[VD].first++;
    return true;
  }
  bool VisitImplicitCastExpr(ImplicitCastExpr* ICE) {
    if (ICE->getCastKind() == CK_LValueToRValue)
      if (const auto* DRE =
              dyn_cast<DeclRefExpr>(ICE->getSubExpr()->IgnoreParens()))
        if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
          m_Uses[VD].second++;
    return true;
  }
  [[nodiscard]] bool onlyRead(const VarDecl* VD) const {
    auto it = m_Uses.find(VD);
    return it == m_Uses.end() || it->second.first == it->second.second;
  }
};

/// An integer index as `C + sum(a_k * v_k)`, with constant `C` and `a_k`, and
/// each `v_k` the index of an enclosing counted loop with constant bounds.
/// Such loops range over a product of intervals, so the extremes of the sum
/// are the corners: no interval arithmetic guesses, and the bound computed is
/// a value the index really takes.
struct AffineIndex {
  llvm::SmallVector<std::pair<const VarDecl*, int64_t>, 4> Terms;
  int64_t C = 0;
};

/// Each coefficient and constant is kept below this, so no sum or product of
/// two of them overflows int64_t on the way to the next check.
constexpr int64_t AffineLimit = int64_t(1) << 40;

class ExtentVisitor : public RecursiveASTVisitor<ExtentVisitor> {
  llvm::SmallVectorImpl<WrittenExtent>& m_Extents;
  llvm::DenseMap<const ParmVarDecl*, unsigned> m_ParamIdx;
  CountedLoopStack m_Loops;
  bool m_Opaque = false;
  /// The first write this analysis could not attribute; the later ones say
  /// nothing more, since every parameter is already reported unbounded.
  clang::SourceLocation m_OpaqueAt;
  const ASTContext& m_Context;
  /// The variables the function never writes after their initialiser.
  ReadOnlyVars m_ReadOnly;
  /// The enclosing loops whose index takes every value of a constant
  /// interval, innermost last.
  struct IndexRange {
    const VarDecl* Var;
    int64_t Lo, Hi;
  };
  llvm::SmallVector<IndexRange, 4> m_Ranges;
  /// A local the function never writes again, as an affine form of the loop
  /// indices around its declaration, which are still around every use of it.
  llvm::DenseMap<const VarDecl*, AffineIndex> m_LocalForms;
  /// The enclosing loops that count their index down to zero, as
  /// `for (i = B; i > 0; --i)` does, with each one's start B.
  llvm::SmallVector<std::pair<const VarDecl*, const Expr*>, 2> m_CountDowns;
  /// Per parameter, one past the last element every complete run writes, by
  /// a statement of the body itself ahead of anything that may leave early:
  /// the elements below it exist.
  llvm::DenseMap<unsigned, uint64_t> m_UncondEnd;
  /// Per parameter, one past the last element any constant extent covers,
  /// and the parameters some write of which is not constant.
  llvm::DenseMap<unsigned, uint64_t> m_ConstEnd;
  llvm::DenseSet<unsigned> m_NonConst;

  /// Raises \p M's entry for \p K to at least \p V.
  static void raise(llvm::DenseMap<unsigned, uint64_t>& M, unsigned K,
                    uint64_t V) {
    auto [It, Inserted] = M.try_emplace(K, V);
    if (!Inserted)
      It->second = std::max(It->second, V);
  }

  static bool mayLeave(const Stmt* S) {
    if (!S)
      return false;
    if (isa<ReturnStmt, GotoStmt, IndirectGotoStmt, LabelStmt, CXXThrowExpr>(S))
      return true;
    return llvm::any_of(S->children(), mayLeave);
  }

  void noteUnconditionalWrites(const Stmt* Body) {
    const auto* CS = dyn_cast<CompoundStmt>(Body);
    // Both arms of the same type: LLVM 23 converts body_const_range and
    // ArrayRef<Stmt*> into each other, which makes a mix ambiguous.
    for (const Stmt* S :
         CS ? CS->body() : CompoundStmt::body_const_range(nullptr, nullptr)) {
      if (mayLeave(S))
        return;
      const auto* BO = dyn_cast<BinaryOperator>(S);
      if (!BO || !BO->isAssignmentOp())
        continue;
      const Expr* LHS = BO->getLHS()->IgnoreParenImpCasts();
      const Expr* Base = nullptr;
      int64_t At = 0;
      Expr::EvalResult R;
      if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(LHS)) {
        if (!ASE->getIdx()->EvaluateAsInt(R, m_Context) ||
            R.Val.getInt().isNegative())
          continue;
        At = R.Val.getInt().getExtValue();
        Base = ASE->getBase();
      } else if (const auto* UO = dyn_cast<UnaryOperator>(LHS);
                 UO && UO->getOpcode() == UO_Deref) {
        Base = UO->getSubExpr();
      } else {
        continue;
      }
      const auto* DRE = dyn_cast<DeclRefExpr>(Base->IgnoreParenImpCasts());
      const auto* PVD = DRE ? dyn_cast<ParmVarDecl>(DRE->getDecl()) : nullptr;
      auto It = PVD ? m_ParamIdx.find(PVD) : m_ParamIdx.end();
      if (It != m_ParamIdx.end())
        raise(m_UncondEnd, It->second, At + 1);
    }
  }

public:
  ExtentVisitor(const FunctionDecl* FD,
                llvm::SmallVectorImpl<WrittenExtent>& Extents)
      : m_Extents(Extents), m_Context(FD->getASTContext()),
        m_ReadOnly(FD->getBody()) {
    for (unsigned i = 0, e = FD->getNumParams(); i != e; ++i)
      m_ParamIdx[FD->getParamDecl(i)] = i;
    noteUnconditionalWrites(FD->getBody());
  }

  /// Constant extents that disagree, `p[0]` and `p[1]` say, are covered by
  /// `[0, n)` where every complete run writes up to `p[n - 1]`: those
  /// elements exist, and putting back one the call did not write leaves it
  /// as it was.
  void coverPrefix() {
    for (auto E : llvm::enumerate(m_Extents)) {
      auto i = static_cast<unsigned>(E.index());
      WrittenExtent& W = E.value();
      auto End = m_ConstEnd.find(i);
      auto Uncond = m_UncondEnd.find(i);
      if (W.K != WrittenExtent::Kind::Unknown ||
          W.Why != AnalysisMiss::WritesDisagree || m_NonConst.contains(i) ||
          End == m_ConstEnd.end() || Uncond == m_UncondEnd.end() ||
          End->second > Uncond->second)
        continue;
      W.K = WrittenExtent::Kind::Range;
      W.Why = AnalysisMiss::None;
      W.BoundIsParam = false;
      W.BoundConst = End->second;
    }
  }

  bool TraverseForStmt(ForStmt* FS) {
    bool Entered = !breaksShape(FS) && m_Loops.enter(FS);
    bool Ranged = Entered && pushIndexRange(FS);
    const Expr* Start = nullptr;
    const VarDecl* Down = Entered ? nullptr : countsDown(FS, Start);
    if (Down)
      m_CountDowns.push_back({Down, Start});
    bool res = RecursiveASTVisitor::TraverseForStmt(FS);
    if (Down)
      m_CountDowns.pop_back();
    if (Ranged)
      m_Ranges.pop_back();
    m_Loops.leave(Entered);
    return res;
  }

  // FIXME: Each shape this walk proves is a rule of its own: `p[i]` over a
  // loop that counts up, `p[i - 1]` over one that counts down, a bound that
  // is a parameter divided by a constant. One symbolic form would cover them
  // and more, such as `p[2 * i]` or `p[n - 1 - i]`: read a subscript as a
  // sum of loop indices and by-value parameters with constant factors,
  // divided by a constant if need be, take its least and greatest values
  // over the bounds of the loops, and keep the bound in that form in
  // WrittenExtent for a call site to fill in with its arguments. Loops that
  // count down would then be recognised with those that count up, in
  // recogniseCountedForLoop, and the reverse sweep could work out their
  // trip counts too.
  /// The index of \p FS when it counts down to zero, as in
  /// `for (i = B; i > 0; --i)`, with B in \p Start. As for a counted loop,
  /// the body may only read the index and may not leave early, and B has to
  /// hold still for the whole call. The index then takes B, ..., 1.
  const VarDecl* countsDown(const ForStmt* FS, const Expr*& Start) const {
    const auto* Cond = dyn_cast_or_null<BinaryOperator>(FS->getCond());
    const Expr* Index = nullptr;
    const Expr* Zero = nullptr;
    if (Cond && Cond->getOpcode() == BO_GT) { // i > 0
      Index = Cond->getLHS();
      Zero = Cond->getRHS();
    } else if (Cond && Cond->getOpcode() == BO_LT) { // 0 < i
      Index = Cond->getRHS();
      Zero = Cond->getLHS();
    }
    const VarDecl* VD = Index ? namedVar(Index) : nullptr;
    Expr::EvalResult R;
    bool ToZero = VD && Zero && VD->getType()->isIntegerType() &&
                  Zero->EvaluateAsInt(R, m_Context) && R.Val.getInt().isZero();
    const auto* DS = dyn_cast_or_null<DeclStmt>(FS->getInit());
    const auto* BO = dyn_cast_or_null<BinaryOperator>(FS->getInit());
    if (ToZero && DS && DS->isSingleDecl() && DS->getSingleDecl() == VD)
      Start = VD->getInit();
    else if (ToZero && BO && BO->getOpcode() == BO_Assign &&
             namedVar(BO->getLHS()) == VD)
      Start = BO->getRHS();
    const auto* Dec = dyn_cast_or_null<UnaryOperator>(FS->getInc());
    const VarDecl* StartVD = Start ? namedVar(Start) : nullptr;
    bool Shaped = ToZero && Start && Dec && Dec->isDecrementOp() &&
                  namedVar(Dec->getSubExpr()) == VD &&
                  ReadOnlyVars(FS->getBody()).onlyRead(VD) &&
                  !findEarlyExit(FS->getBody()) &&
                  (!StartVD || m_ReadOnly.onlyRead(StartVD));
    return Shaped ? VD : nullptr;
  }

  /// The variable \p E names, if it is one.
  static const VarDecl* namedVar(const Expr* E) {
    const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
    return DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
  }

  /// The start of the loop counting down that \p Idx is one below the index
  /// of, as `i - 1` is: such a subscript takes B - 1, ..., 0, inside
  /// [0, B). Null for any other subscript.
  const Expr* countedDownFrom(const Expr* Idx) const {
    const auto* BO = dyn_cast<BinaryOperator>(Idx);
    const auto* One =
        BO && BO->getOpcode() == BO_Sub
            ? dyn_cast<IntegerLiteral>(BO->getRHS()->IgnoreParenImpCasts())
            : nullptr;
    if (!One || One->getValue() != 1)
      return nullptr;
    const VarDecl* VD = namedVar(BO->getLHS());
    for (const auto& [Index, Start] : llvm::reverse(m_CountDowns))
      if (Index == VD)
        return Start;
    return nullptr;
  }

  bool VisitVarDecl(VarDecl* VD) {
    if (isa<ParmVarDecl>(VD) || !VD->hasLocalStorage() || !VD->getInit() ||
        !VD->getType()->isIntegerType() ||
        VD->getType().isVolatileQualified() || !m_ReadOnly.onlyRead(VD))
      return true;
    AffineIndex F;
    if (affineOf(VD->getInit(), F) && fits(F, VD->getType()))
      m_LocalForms[VD] = F;
    return true;
  }

  bool VisitBinaryOperator(BinaryOperator* BO) {
    if (BO->isAssignmentOp())
      recordWrite(BO->getLHS());
    return true;
  }

  bool VisitUnaryOperator(UnaryOperator* UO) {
    if (UO->isIncrementDecrementOp())
      recordWrite(UO->getSubExpr());
    return true;
  }

  /// A callee can write through anything it is handed by pointer or by
  /// non-const reference -- its object included -- and its body is not
  /// examined here. Such an argument therefore defeats the analysis, unless it
  /// demonstrably designates this function's own local storage, which no
  /// parameter can alias.
  bool VisitCallExpr(CallExpr* CE) {
    // A member call does not carry its object among its arguments, but a
    // non-const method writes through it just the same.
    if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE)) {
      const CXXMethodDecl* MD = MCE->getMethodDecl();
      const Expr* Obj = MCE->getImplicitObjectArgument();
      if (Obj && (!MD || !MD->isConst()) &&
          !utils::designatesLocallyOwnedStorage(
              Obj, /*asPointerValue=*/Obj->getType()->isPointerType())) {
        m_Opaque = true;
        if (m_OpaqueAt.isInvalid())
          m_OpaqueAt = Obj->getBeginLoc();
        return true;
      }
    }
    const FunctionDecl* Callee = CE->getDirectCallee();
    // An overloaded operator passes its object as argument zero, so the
    // arguments sit one ahead of the parameters when it is a member.
    unsigned Offset =
        isa<CXXOperatorCallExpr>(CE) && isa_and_nonnull<CXXMethodDecl>(Callee);
    for (unsigned i = Offset, e = CE->getNumArgs(); i != e; ++i) {
      const Expr* Arg = CE->getArg(i);
      QualType ArgTy = Arg->getType();
      // The parameter says whether the callee may write, not the argument: an
      // argument bound to a `double&` is still spelled `double` here. Where
      // there is no parameter to consult -- an indirect call, or the variadic
      // tail -- every argument counts as written.
      unsigned P = i - Offset;
      if (Callee && P < Callee->getNumParams())
        ArgTy = Callee->getParamDecl(P)->getType();
      bool MayWrite = !Callee || P >= Callee->getNumParams() ||
                      (ArgTy->isPointerType() &&
                       !ArgTy->getPointeeType().isConstQualified()) ||
                      (ArgTy->isLValueReferenceType() &&
                       !ArgTy.getNonReferenceType().isConstQualified());
      if (MayWrite && !utils::designatesLocallyOwnedStorage(
                          Arg, /*asPointerValue=*/ArgTy->isPointerType())) {
        m_Opaque = true;
        if (m_OpaqueAt.isInvalid())
          m_OpaqueAt = Arg->getBeginLoc();
        return true;
      }
    }
    return true;
  }

  /// Whether acting on \p FS's recognised construct would be unsound here.
  ///
  /// recogniseCountedForLoop reads the header alone. An index the body moves
  /// need not stay under the bound, and a bound the function changes is not
  /// the value a caller substitutes. The two are watched over different
  /// reaches. The index
  /// only has to hold still while the loop runs. The bound has to hold still
  /// for the whole call, because a call site works the range out from the
  /// argument it passed and reads it much later.
  [[nodiscard]] bool breaksShape(const ForStmt* FS) const {
    Proven<LoopFacts> V = recogniseCountedForLoop(FS);
    if (!V)
      return false; // Not recognised anyway; nothing to break.
    const LoopFacts& L = *V;
    // Only a read keeps a variable still; a reference or address handed on,
    // e.g. to a callee taking `int&`, can move it.
    if (!ReadOnlyVars(FS->getBody()).onlyRead(L.IndVar))
      return true;
    const auto* BoundDRE = dyn_cast<DeclRefExpr>(L.Bound);
    const auto* BoundVD =
        BoundDRE ? dyn_cast<VarDecl>(BoundDRE->getDecl()) : nullptr;
    return BoundVD && !m_ReadOnly.onlyRead(BoundVD);
  }

  [[nodiscard]] bool sawOpaqueWrite() const { return m_Opaque; }
  [[nodiscard]] clang::SourceLocation opaqueWriteLoc() const {
    return m_OpaqueAt;
  }

private:
  /// \p V as an int64_t inside AffineLimit, or false.
  static bool toSmall(const llvm::APSInt& V, int64_t& Out) {
    if (V.isSigned() ? !V.isSignedIntN(41) : !V.isIntN(40))
      return false;
    Out = V.getExtValue();
    return Out > -AffineLimit && Out < AffineLimit;
  }

  /// Pushes the interval \p FS's index takes every value of, in order, when
  /// there is one: the loop declares the index, so nothing before it can hold
  /// its address; both ends fold to constants, so the interval does not move
  /// with an enclosing loop; it runs at least once; nothing leaves the body
  /// early; and the body only reads the index. Returns whether it pushed.
  bool pushIndexRange(const ForStmt* FS) {
    Proven<LoopFacts> V = recogniseCountedForLoop(FS);
    if (!V || !isa_and_nonnull<DeclStmt>(FS->getInit()) ||
        findEarlyExit(FS->getBody()))
      return false;
    const LoopFacts& L = *V;
    Expr::EvalResult Start;
    Expr::EvalResult Bound;
    int64_t Lo = 0;
    int64_t Hi = 0;
    if (!L.Init->EvaluateAsInt(Start, m_Context) ||
        !L.Bound->EvaluateAsInt(Bound, m_Context) ||
        !toSmall(Start.Val.getInt(), Lo) || !toSmall(Bound.Val.getInt(), Hi))
      return false;
    if (!L.Inclusive)
      --Hi;
    if (Lo > Hi || !ReadOnlyVars(FS->getBody()).onlyRead(L.IndVar))
      return false;
    m_Ranges.push_back({L.IndVar, Lo, Hi});
    return true;
  }

  /// The least and the greatest value \p F takes, or false if it names a
  /// variable whose interval is not known here or the values do not stay
  /// inside AffineLimit.
  bool rangeOf(const AffineIndex& F, int64_t& Lo, int64_t& Hi) const {
    Lo = Hi = F.C;
    for (const auto& T : F.Terms) {
      const auto* R = llvm::find_if(
          m_Ranges, [&](const IndexRange& IR) { return IR.Var == T.first; });
      if (R == m_Ranges.end())
        return false;
      int64_t A = T.second;
      int64_t L = A > 0 ? R->Lo : R->Hi;
      int64_t H = A > 0 ? R->Hi : R->Lo;
      // Each factor is inside AffineLimit, so the products cannot overflow.
      Lo += A * L;
      Hi += A * H;
      if (Lo <= -AffineLimit || Hi >= AffineLimit || Lo >= AffineLimit ||
          Hi <= -AffineLimit)
        return false;
    }
    return true;
  }

  /// Whether every value \p F takes is representable in \p Ty, so the
  /// expression computed it without wrapping and means what the sum says.
  bool fits(const AffineIndex& F, QualType Ty) const {
    int64_t Lo = 0;
    int64_t Hi = 0;
    if (!Ty->isIntegerType() || !rangeOf(F, Lo, Hi))
      return false;
    unsigned W = m_Context.getIntWidth(Ty);
    if (W >= 64)
      return Ty->isSignedIntegerOrEnumerationType() || Lo >= 0;
    if (!Ty->isSignedIntegerOrEnumerationType())
      return Lo >= 0 && Hi < (int64_t(1) << W);
    return Lo >= -(int64_t(1) << (W - 1)) && Hi < (int64_t(1) << (W - 1));
  }

  /// `F += K * G`, or false if a coefficient leaves AffineLimit.
  static bool addScaled(AffineIndex& F, const AffineIndex& G, int64_t K) {
    auto mulAdd = [K](int64_t& Acc, int64_t X) {
      int64_t P = 0;
      if (llvm::MulOverflow(X, K, P) || llvm::AddOverflow(Acc, P, Acc))
        return false;
      return Acc > -AffineLimit && Acc < AffineLimit;
    };
    if (!mulAdd(F.C, G.C))
      return false;
    for (const auto& T : G.Terms) {
      auto* It = llvm::find_if(
          F.Terms, [&](const auto& FT) { return FT.first == T.first; });
      if (It == F.Terms.end()) {
        F.Terms.emplace_back(T.first, 0);
        It = &F.Terms.back();
      }
      if (!mulAdd(It->second, T.second))
        return false;
    }
    llvm::erase_if(F.Terms, [](const auto& T) { return T.second == 0; });
    return true;
  }

  /// Reads \p E as an AffineIndex. A whitelist: integer constants, `+`, `-`,
  /// a product with a constant, value-preserving integer conversions, the
  /// index of a loop on m_Ranges, and a local in m_LocalForms. Every
  /// intermediate value has to fit its own type, which is what rules out a
  /// wrap the sum would not see.
  bool affineOf(const Expr* E, AffineIndex& F) const {
    E = E->IgnoreParens();
    if (E->isValueDependent() || !E->getType()->isIntegerType())
      return false;
    Expr::EvalResult R;
    if (!E->HasSideEffects(m_Context) && E->EvaluateAsInt(R, m_Context)) {
      F = AffineIndex();
      return toSmall(R.Val.getInt(), F.C);
    }
    if (const auto* ICE = dyn_cast<ImplicitCastExpr>(E)) {
      CastKind K = ICE->getCastKind();
      if (K != CK_LValueToRValue && K != CK_IntegralCast && K != CK_NoOp)
        return false;
      return affineOf(ICE->getSubExpr(), F) && fits(F, E->getType());
    }
    if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
      UnaryOperatorKind Op = UO->getOpcode();
      AffineIndex G;
      if ((Op != UO_Plus && Op != UO_Minus) || !affineOf(UO->getSubExpr(), G))
        return false;
      F = AffineIndex();
      return addScaled(F, G, Op == UO_Minus ? -1 : 1) && fits(F, E->getType());
    }
    if (const auto* BO = dyn_cast<BinaryOperator>(E)) {
      BinaryOperatorKind Op = BO->getOpcode();
      AffineIndex L;
      AffineIndex Rt;
      if ((Op != BO_Add && Op != BO_Sub && Op != BO_Mul) ||
          !affineOf(BO->getLHS(), L) || !affineOf(BO->getRHS(), Rt))
        return false;
      F = AffineIndex();
      bool OK = false;
      if (Op != BO_Mul)
        OK = addScaled(F, L, 1) && addScaled(F, Rt, Op == BO_Sub ? -1 : 1);
      else if (L.Terms.empty())
        OK = addScaled(F, Rt, L.C);
      else if (Rt.Terms.empty())
        OK = addScaled(F, L, Rt.C);
      return OK && fits(F, E->getType());
    }
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
      if (!VD)
        return false;
      F = AffineIndex();
      if (llvm::any_of(m_Ranges,
                       [&](const IndexRange& IR) { return IR.Var == VD; }))
        F.Terms.push_back({VD, 1});
      else {
        auto It = m_LocalForms.find(VD);
        if (It == m_LocalForms.end())
          return false;
        F = It->second;
      }
      return fits(F, E->getType());
    }
    return false;
  }

  /// Records in \p E what an index read by affineOf covers: the element, if
  /// it takes one value, and otherwise `[0, Hi]`. Leaves \p E alone and
  /// returns false when the index is not affine or can go below zero.
  bool classifyAffine(const Expr* Idx, WrittenExtent& E) const {
    AffineIndex F;
    int64_t Lo = 0;
    int64_t Hi = 0;
    if (!affineOf(Idx, F) || !rangeOf(F, Lo, Hi) || Lo < 0)
      return false;
    E.Why = AnalysisMiss::None;
    if (Lo == Hi) {
      E.K = WrittenExtent::Kind::Element;
      E.Offset = static_cast<uint64_t>(Lo);
    } else {
      E.K = WrittenExtent::Kind::Range;
      E.BoundIsParam = false;
      E.BoundConst = static_cast<uint64_t>(Hi) + 1;
    }
    return true;
  }

  /// Records `[0, Bound)` in \p E when a call site can work Bound out for
  /// itself -- when it folds to a constant, or names a by-value parameter it
  /// passed, directly or through a local that only its initialiser writes,
  /// such as `n = bytes / sizeof(T)`. Marks \p E BoundNotReadable otherwise,
  /// leaving it Unknown.
  void classifyBound(const Expr* B, WrittenExtent& E) const {
    E.Why = AnalysisMiss::BoundNotUsable;
    B = B->IgnoreParenImpCasts();
    // Folded, not matched against a literal: a dimension is usually written
    // as a constexpr variable, an enumerator or a template argument, and all
    // of those are as readable at a call site as the number itself.
    Expr::EvalResult R;
    if (B->EvaluateAsInt(R, m_Context)) {
      const llvm::APSInt& V = R.Val.getInt();
      // Zero-extending a negative bound would name almost all of memory, and
      // the loop it describes never runs anyway.
      if (V.isNegative())
        return;
      E.K = WrittenExtent::Kind::Range;
      E.Why = AnalysisMiss::None;
      E.BoundIsParam = false;
      E.BoundConst = V.getZExtValue();
      return;
    }
    uint64_t Divisor = 1;
    const VarDecl* VD = namedVar(B);
    if (VD && !isa<ParmVarDecl>(VD)) {
      // A local stands for what initialised it while nothing else writes it,
      // and so does the parameter that is made from.
      const Expr* Init = VD->hasLocalStorage() && m_ReadOnly.onlyRead(VD)
                             ? VD->getInit()
                             : nullptr;
      const auto* Div =
          Init ? dyn_cast<BinaryOperator>(Init->IgnoreParenImpCasts())
               : nullptr;
      if (Div && Div->getOpcode() == BO_Div &&
          Div->getRHS()->EvaluateAsInt(R, m_Context) &&
          R.Val.getInt().isStrictlyPositive()) {
        Divisor = R.Val.getInt().getZExtValue();
        Init = Div->getLHS();
      }
      VD = Init ? namedVar(Init) : nullptr;
      if (VD && !m_ReadOnly.onlyRead(VD))
        VD = nullptr;
    }
    if (const auto* PVD = dyn_cast_or_null<ParmVarDecl>(VD)) {
      auto it = m_ParamIdx.find(PVD);
      // A reference parameter names storage a callee can change under us.
      if (it == m_ParamIdx.end() || PVD->getType()->isReferenceType())
        return;
      E.K = WrittenExtent::Kind::Range;
      E.Why = AnalysisMiss::None;
      E.BoundIsParam = true;
      E.BoundParamIdx = it->second;
      E.BoundDivisor = Divisor;
    }
  }

  /// Widens the recorded extent for `Idx` so it also covers `New`. Two
  /// descriptions widen to the larger only when it provably contains the
  /// other, and to Unknown otherwise rather than to a guessed union: a wrong
  /// union would under-record.
  void widen(unsigned Idx, const WrittenExtent& New) {
    if (New.K == WrittenExtent::Kind::Element)
      raise(m_ConstEnd, Idx, New.Offset + 1);
    else if (New.K == WrittenExtent::Kind::Range && !New.BoundIsParam)
      raise(m_ConstEnd, Idx, New.BoundConst);
    else
      m_NonConst.insert(Idx);
    WrittenExtent& Cur = m_Extents[Idx];
    if (Cur.K == WrittenExtent::Kind::None) {
      Cur = New;
      return;
    }
    if (Cur.K == WrittenExtent::Kind::Unknown ||
        New.K == WrittenExtent::Kind::Unknown) {
      // Keep the refusal that was already recorded: the first thing the
      // analysis could not bound is the one worth reporting.
      if (Cur.K != WrittenExtent::Kind::Unknown) {
        Cur.Why = New.Why;
        Cur.RefusedAt = New.RefusedAt;
      }
      Cur.K = WrittenExtent::Kind::Unknown;
      return;
    }
    // A single element inside an already-recorded range adds nothing, and a
    // range subsumes a single element only when the element is provably
    // inside it -- which needs the bound's value, so do not assume it.
    bool same =
        Cur.K == New.K && (Cur.K == WrittenExtent::Kind::Element
                               ? Cur.Offset == New.Offset
                               : Cur.BoundIsParam == New.BoundIsParam &&
                                     Cur.BoundParamIdx == New.BoundParamIdx &&
                                     Cur.BoundDivisor == New.BoundDivisor &&
                                     Cur.BoundConst == New.BoundConst);
    if (same)
      return;
    // With the bound a constant it is known, and every range starts at zero,
    // so of a range and anything inside it the range is the exact union:
    // `[0, 36)` followed by `[7]` is still `[0, 36)`, and two constant ranges
    // always nest. Two separate elements do not make a range, and neither
    // does an element past the range's end; the hull of either would claim
    // elements nothing writes.
    auto constRange = [](const WrittenExtent& W) {
      return W.K == WrittenExtent::Kind::Range && !W.BoundIsParam;
    };
    auto contains = [&](const WrittenExtent& Outer, const WrittenExtent& In) {
      if (!constRange(Outer))
        return false;
      if (In.K == WrittenExtent::Kind::Element)
        return In.Offset < Outer.BoundConst;
      return constRange(In) && In.BoundConst <= Outer.BoundConst;
    };
    if (contains(Cur, New))
      return;
    if (contains(New, Cur)) {
      Cur = New;
      return;
    }
    {
      Cur.K = WrittenExtent::Kind::Unknown;
      Cur.Why = AnalysisMiss::WritesDisagree;
      Cur.RefusedAt = New.RefusedAt;
    }
  }

  /// Whether \p E names storage inside one of this function's own automatic
  /// objects, reached without loading a pointer on the way: subscripts of
  /// arrays that decay in place, and members reached with `.`.
  ///
  /// Narrower than utils::designatesLocallyOwnedStorage on purpose. That one
  /// peels any subscript, so it would also accept `ptrs[0][1]` for a local
  /// array of pointers, which writes wherever `ptrs[0]` points -- possibly a
  /// parameter's buffer. Here every subscript's base has to be an array.
  static bool isInsideLocalObject(const Expr* E) {
    E = E->IgnoreParens();
    while (true) {
      const Expr* Arr = nullptr;
      if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E))
        Arr = ASE->getBase();
      else if (const auto* UO = dyn_cast<UnaryOperator>(E);
               UO && UO->getOpcode() == UO_Deref)
        Arr = UO->getSubExpr();
      else if (const auto* ME = dyn_cast<MemberExpr>(E)) {
        if (ME->isArrow())
          return false;
        E = ME->getBase()->IgnoreParens();
        continue;
      } else
        break;
      // `a[i]` and `*a` stay inside `a` only when `a` is an array in place,
      // not a pointer value that was loaded from somewhere.
      const auto* ICE = dyn_cast<ImplicitCastExpr>(Arr->IgnoreParens());
      if (!ICE || ICE->getCastKind() != CK_ArrayToPointerDecay)
        return false;
      E = ICE->getSubExpr()->IgnoreParens();
    }
    const auto* DRE = dyn_cast<DeclRefExpr>(E);
    const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
    // A by-value parameter is a local too, but an array parameter is a
    // pointer, and a reference names someone else's object.
    return VD && VD->hasLocalStorage() && !isa<ParmVarDecl>(VD) &&
           !VD->getType()->isReferenceType();
  }

  /// Attributes a write to a parameter and classifies the range it covers.
  void recordWrite(const Expr* LHS) {
    LHS = LHS->IgnoreParenImpCasts();
    const Expr* Base = nullptr;
    WrittenExtent E;
    // Every write carries where it is, not just the ones that give up: a
    // disagreement is discovered at the second write and has to point there.
    E.RefusedAt = LHS->getBeginLoc();

    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(LHS)) {
      Base = ASE->getBase();
      const Expr* Idx = ASE->getIdx()->IgnoreParenImpCasts();
      if (const auto* IL = dyn_cast<IntegerLiteral>(Idx)) {
        E.K = WrittenExtent::Kind::Element;
        E.Offset = IL->getValue().getZExtValue();
      } else if (const auto* DRE = dyn_cast<DeclRefExpr>(Idx)) {
        const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
        E.K = WrittenExtent::Kind::Unknown;
        E.Why = AnalysisMiss::IndexNotCounted;
        E.RefusedAt = Idx->getBeginLoc();
        const LoopFacts* L = m_Loops.steppedBy(VD);
        // A subscript by the loop variable falls inside [0, Bound) only if
        // the loop starts at or above zero and a call site can read Bound.
        // Not Inclusive: `i <= d` reaches out[d], which [0, d) excludes.
        if (L && L->InitIsNonNegative && !L->Inclusive)
          classifyBound(L->Bound, E);
        // A variable that is not, or not usably, a loop's own index may still
        // be one with constant bounds, or a local computed from such.
        if (E.K == WrittenExtent::Kind::Unknown)
          classifyAffine(Idx, E);
      } else if (const Expr* Start = countedDownFrom(Idx)) {
        E.K = WrittenExtent::Kind::Unknown;
        E.RefusedAt = Idx->getBeginLoc();
        classifyBound(Start, E);
      } else if (!classifyAffine(Idx, E)) {
        E.K = WrittenExtent::Kind::Unknown;
        E.Why = AnalysisMiss::IndexNotUnderstood;
        E.RefusedAt = Idx->getBeginLoc();
      }
    } else if (const auto* UO = dyn_cast<UnaryOperator>(LHS)) {
      if (UO->getOpcode() != UO_Deref)
        return;
      Base = UO->getSubExpr();
      E.K = WrittenExtent::Kind::Element;
      E.Offset = 0;
    } else {
      // A write to something that is not reached through a pointer -- a local
      // scalar, a member -- cannot land in a parameter's buffer.
      return;
    }

    // Reached through a pointer, but not one of this function's parameters:
    // it may alias any of them, and nothing here rules that out -- unless the
    // pointer is a local array decaying, which is storage of this frame.
    const auto* DRE = dyn_cast<DeclRefExpr>(Base->IgnoreParenImpCasts());
    const auto* PVD = DRE ? dyn_cast<ParmVarDecl>(DRE->getDecl()) : nullptr;
    auto it = PVD ? m_ParamIdx.find(PVD) : m_ParamIdx.end();
    if (it == m_ParamIdx.end()) {
      if (Base->getType()->isPointerType() && !isInsideLocalObject(LHS)) {
        m_Opaque = true;
        if (m_OpaqueAt.isInvalid())
          m_OpaqueAt = LHS->getBeginLoc();
      }
      return;
    }
    widen(it->second, E);
  }
};

} // namespace

/// Whether a caller could see a write through this parameter at all: a
/// pointer or reference to something not const.
static bool parameterMayBeWritten(QualType T) {
  return (T->isPointerType() && !T->getPointeeType().isConstQualified()) ||
         (T->isLValueReferenceType() &&
          !T.getNonReferenceType().isConstQualified());
}

/// Fills \p Extents with the extent each parameter of \p FD is written over,
/// one entry per parameter, in parameter order.
///
/// The constructs it can prove are a short whitelist: a constant subscript, a
/// dereference, and a subscript by the induction variable of an enclosing
/// counted loop. Everything else is Kind::Unknown, including every write it
/// cannot attribute to a parameter.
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
  ExtentVisitor V(FD, Extents);
  V.TraverseStmt(FD->getBody());
  V.coverPrefix();
  // Something in the body could write through a parameter without this
  // analysis seeing which one. Report every parameter it could have been as
  // unbounded rather than as untouched, so a caller that gates on isProven()
  // does not mistake silence for proof.
  if (V.sawOpaqueWrite())
    for (unsigned i = 0, e = FD->getNumParams(); i != e; ++i) {
      if (parameterMayBeWritten(FD->getParamDecl(i)->getType())) {
        Extents[i].K = WrittenExtent::Kind::Unknown;
        Extents[i].Why = AnalysisMiss::OpaqueWrite;
        Extents[i].RefusedAt = V.opaqueWriteLoc();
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
                            llvm::SmallPtrSetImpl<const VarDecl*>& Out) {
  const FunctionDecl* Fn = R.Function ? R.Function->getDefinition() : nullptr;
  // The initializer loads the same values as in the forward pass only if the
  // function stores to nothing but its own locals.
  if (!Fn || !Fn->hasBody() || R.Mode == DiffMode::reverse_mode_forward_pass ||
      !R.writesOnlyLocals())
    return;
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
            if (VD && VD->getInit() && VD->getType()->isArithmeticType() &&
                !R.writesVariable(VD) && ok(VD->getInit()))
              Out.insert(VD);
          }
    walk(FS->getBody());
    Loops.pop_back();
  };
  walk(Fn->getBody());
}

} // namespace clad
