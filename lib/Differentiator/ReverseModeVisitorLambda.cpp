//===- ReverseModeVisitorLambda.cpp - Lambdas in reverse mode -------------===//
//
// The pullback of a lambda, built as a lambda of its own, and of a call that
// passes a lambda to a function template.
//
//===----------------------------------------------------------------------===//

#include "clad/Differentiator/ReverseModeVisitor.h"

#include "ConstantFolder.h"
#include "LoopAnalyzer.h"
#include "LoopScope.h"

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/DerivativeBuilder.h"
#include "clad/Differentiator/DiffMode.h"
#include "clad/Differentiator/DiffPlanner.h"
#include "clad/Differentiator/StmtClone.h"
#include "clad/Differentiator/VisitorBase.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/AST/TemplateBase.h"
#include "clang/AST/Type.h"
#include "clang/Basic/LLVM.h"
#include "clang/Basic/Lambda.h"
#include "clang/Basic/Version.h"
#include "clang/Sema/DeclSpec.h"
#include "clang/Sema/Ownership.h"
#include "clang/Sema/ParsedAttr.h"
#include "clang/Sema/Scope.h"
#include "clang/Sema/ScopeInfo.h"
#include "clang/Sema/Sema.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cassert>
#include <utility>

using namespace clang;

namespace clad {
#if CLANG_VERSION_MAJOR > 16
clang::Expr* ReverseModeVisitor::buildDerivedLambda(const LambdaExpr* LE) {
  LambdaBuilder LBuilder(*this);
  LBuilder.start(LE, GetLambdaDerivativeType(LE),
                 [&](llvm::SmallVectorImpl<ParmVarDecl*>& params) {
                   BuildParams(params, LE);
                 });

  Stmts OuterGlobals;
  std::swap(m_Globals, OuterGlobals);

  beginBlock();

  StmtDiff BodyDiff = Visit(LE->getCallOperator()->getBody());
  for (auto* S : cast<CompoundStmt>(BodyDiff.getStmt())->body())
    addToCurrentBlock(S);
  for (auto* S : cast<CompoundStmt>(BodyDiff.getStmt_dx())->body())
    addToCurrentBlock(S);

  CompoundStmt* DerivedBody = endBlock();

  if (!m_Globals.empty()) {
    llvm::SmallVector<Stmt*, 32> NewBodyStmts;
    NewBodyStmts.append(m_Globals.begin(), m_Globals.end());
    NewBodyStmts.append(DerivedBody->body().begin(), DerivedBody->body().end());

    DerivedBody = CompoundStmt::Create(
        m_Sema.getASTContext(), NewBodyStmts, FPOptionsOverride(),
        DerivedBody->getLBracLoc(), DerivedBody->getRBracLoc());
  }
  m_Globals.clear();
  std::swap(m_Globals, OuterGlobals);

  return LBuilder.finish(DerivedBody);
}

StmtDiff ReverseModeVisitor::VisitLambdaExpr(const LambdaExpr* LE) {
  // Snapshot each by-copy capture where the lambda is created, as the closure
  // does: the expression that initializes the capture is differentiated like
  // any other initializer, so its reverse sweep feeds the snapshot's adjoint
  // back into what it was computed from. For a capture of a variable that is
  // the variable (a copy constructor's pullback for a class, a loop over the
  // elements for an array); for an init-capture it is its initializer.
  for (auto [Capture, Init] : llvm::zip(LE->captures(), LE->capture_inits())) {
    if (!Capture.capturesVariable() || Capture.getCaptureKind() != LCK_ByCopy)
      continue;
    auto* capVD = cast<VarDecl>(Capture.getCapturedVar());
    const FieldDecl* field = getCaptureField(LE, capVD);
    if (m_LambdaCaptureSnapshots.contains(field))
      continue;
    QualType ty = getCaptureValueType(capVD);
    VarDecl* snap = nullptr;
    VarDecl* dsnap = nullptr;
    if (const auto* AILE = dyn_cast<ArrayInitLoopExpr>(Init)) {
      // An array has no copy initialization to write: `T _t[N];` and an
      // element-wise copy, `clad::move(arr, _t);`. Its adjoint is zeroed
      // where it is declared and accumulated back element by element.
      dsnap = BuildVarDecl(ty, "_d_t", getZeroInit(ty));
      AddToGlobalBlock(BuildDeclStmt(dsnap));
      Visit(AILE, BuildDeclRef(dsnap));
      snap = BuildVarDecl(ty, "_t");
      addToCurrentBlock(BuildDeclStmt(snap), direction::forward);
      addToCurrentBlock(
          BuildArrayAssignment(BuildDeclRef(snap),
                               Clone(AILE->getCommonExpr()->getSourceExpr())),
          direction::forward);
      m_Variables[snap] = {dsnap};
    } else if (ty->isPointerType()) {
      // The adjoint of a pointer is the pointer to the adjoints of what it
      // points to; the copy shares it, so there is nothing to feed back.
      // A pointer to const has an adjoint that points to writable memory.
      QualType dTy =
          utils::GetParameterDerivativeType(m_Sema, DiffMode::pullback, ty);
      StmtDiff InitDiff = Visit(Init);
      snap = BuildVarDecl(ty, "_t", InitDiff.getExpr());
      addToCurrentBlock(BuildDeclStmt(snap), direction::forward);
      dsnap = BuildVarDecl(dTy, "_d_t", getZeroInit(dTy));
      AddToGlobalBlock(BuildDeclStmt(dsnap));
      if (Expr* dInit = InitDiff.getExpr_dx())
        addToCurrentBlock(BuildOp(BO_Assign, BuildDeclRef(dsnap), dInit),
                          direction::forward);
      m_Variables[snap] = {dsnap};
    } else {
      // A class without a default constructor has no `{}` to start its
      // adjoint from. It starts from the snapshot instead, as a variable of
      // such a class does (DifferentiateVarDecl): `clad::zero_like(_t)`.
      // Until then it is declared with `*nullptr`, as DifferentiateVarDecl
      // does, since it needs a name to be fed back through before the
      // snapshot exists.
      bool FromValue =
          ty->isRecordType() && !utils::isValueInitializable(m_Sema, ty);
      Expr* dInit = getZeroInit(ty);
      if (FromValue)
        dInit = BuildOp(UO_Deref, getZeroInit(m_Context.getPointerType(ty)));
      dsnap = BuildVarDecl(ty, "_d_t", dInit);
      if (!FromValue)
        AddToGlobalBlock(BuildDeclStmt(dsnap));
      StmtDiff InitDiff = Visit(Init, BuildDeclRef(dsnap));
      snap = BuildVarDecl(ty, "_t", InitDiff.getExpr());
      addToCurrentBlock(BuildDeclStmt(snap), direction::forward);
      if (FromValue) {
        if (Expr* Zero = GetCladZeroLike(BuildDeclRef(snap))) {
          SetDeclInit(dsnap, Zero, /*DirectInit=*/true);
          addToCurrentBlock(BuildDeclStmt(dsnap), direction::forward);
        } else {
          SetDeclInit(dsnap, BuildDeclRef(snap));
          addToCurrentBlock(BuildDeclStmt(dsnap), direction::forward);
          llvm::SmallVector<Expr*, 1> ZeroArgs{BuildDeclRef(dsnap)};
          addToCurrentBlock(GetCladZeroInit(ZeroArgs), direction::forward);
        }
      }
      m_Variables[snap] = {dsnap};
    }
    m_LambdaCaptureSnapshots.try_emplace(field, snap);
  }
  DiffRequest LambdaReq = m_DiffReq;
  LambdaReq.Function = LE->getCallOperator();
  LambdaReq.Functor = LE->getLambdaClass();

  ReverseModeVisitor NestedVisitor(m_Builder, LambdaReq);
  Expr* lambdaE = NestedVisitor.buildDerivedLambda(LE);

  // Build the primal with a fresh closure so it does not share the operator()
  // body with the original lambda (or with a second primal clone emitted in
  // the derivative lambda).
  return {buildClonedLambda(LE), lambdaE};
}
#endif // CLANG_VERSION_MAJOR

StmtDiff ReverseModeVisitor::DifferentiateCallbackCall(const CallExpr* CE,
                                                       const LambdaExpr* LE) {
  if (diagnoseUnsupportedCallback(CE, LE))
    return {};
  const CXXMethodDecl* CallOp = LE->getCallOperator();
  // Where the callee runs the lambda for a range of indices fixed when
  // compiling, the loop analysis counts the calls as it counts a `for`: the
  // reverse sweep runs as many times and works each index out again, and
  // what the body stores takes a slot by the index (see MakeCladTapeFor).
  const LoopFacts& Facts = m_DiffReq.getLoopFacts(CallOp->getBody());
  bool Counted = Facts.IndVar != nullptr;
  QualType CountTy = m_Context.getSizeType();
  Expr* TripCount =
      Counted
          ? ConstantFolder::synthesizeLiteral(CountTy, m_Context, Facts.Count)
          : nullptr;

  beginBlock(direction::reverse);
  LoopCounter loopCounter(*this, TripCount, Counted ? CountTy : QualType());
  ScopeRAII callScope(*this, Scope::DeclScope | Scope::ControlScope |
                                 Scope::BreakScope | Scope::ContinueScope);
  LoopScope Loop(*this);
  Loop.Tapes = true;
  Loop.Facts = &Facts;
  llvm::SaveAndRestore<Expr*> SaveCurrentBreakFlagExpr(m_CurrentBreakFlagExpr);
  m_CurrentBreakFlagExpr = nullptr;
  llvm::SaveAndRestore<llvm::SmallVector<Expr*, 4>> SaveLoopAdjointIterators(
      m_LoopAdjointIterators);
  m_LoopAdjointIterators.push_back(nullptr);

  // Each parameter becomes a variable of the derivative, which every call
  // sets in the forward sweep and the reverse sweep restores.
  llvm::SmallVector<VarDecl*, 2> ParamVars;
  llvm::SmallVector<StmtDiff, 2> ParamStores;
  for (const ParmVarDecl* PVD : CallOp->parameters()) {
    QualType T = PVD->getType().getNonReferenceType().getUnqualifiedType();
    VarDecl* VD = BuildGlobalVarDecl(
        T, PVD->getDeclName() ? PVD->getName() : "_t", getZeroInit(T));
    AddToGlobalBlock(BuildDeclStmt(VD));
    m_DeclReplacements[PVD] = VD;
    ParamVars.push_back(VD);
    if (!Counted)
      ParamStores.push_back(StoreAndRestore(BuildDeclRef(VD)));
  }
  if (Counted)
    Loop.Index = ParamVars.front();
  StmtDiff BodyDiff = DifferentiateLoopBody(
      CallOp->getBody(), loopCounter, /*condVarDiff=*/nullptr,
      /*forLoopIncDiff=*/nullptr, /*isForLoop=*/Counted, LE->getBeginLoc());
  for (const ParmVarDecl* PVD : CallOp->parameters())
    m_DeclReplacements.erase(PVD);
  // The reverse sweep runs in the derivative, where what the lambda captured
  // is a local again.
  LambdaCaptures Locals(*this);
  Locals.collect(BodyDiff.getStmt_dx());
  Locals.resolve(BodyDiff.getStmt_dx());

  // [&](int i0) { clad::push(_t1, i); i = i0; <forward sweep of the body> }
  Expr* Closure =
      buildCallbackClosure(LE, [&](llvm::ArrayRef<ParmVarDecl*> Params) {
        for (unsigned I = 0, N = ParamVars.size(); I < N; ++I) {
          if (!Counted)
            addToCurrentBlock(ParamStores[I].getStmt(), direction::forward);
          addToCurrentBlock(BuildOp(BO_Assign, BuildDeclRef(ParamVars[I]),
                                    BuildDeclRef(Params[I])),
                            direction::forward);
        }
        for (Stmt* S : cast<CompoundStmt>(BodyDiff.getStmt())->body())
          addToCurrentBlock(S, direction::forward);
      });

  Expr* Call = buildCallWithCallback(CE, LE, Closure);

  if (Counted) {
    // for (_t0 = Count; _t0; _t0--) {
    //   i = Start - 1 + _t0; <reverse sweep of the body>
    // }
    // A reverse block comes out last statement first.
    beginBlock(direction::reverse);
    addToCurrentBlock(BodyDiff.getStmt_dx(), direction::reverse);
    QualType IndexTy = ParamVars.front()->getType();
    Expr* Counter = m_Sema
                        .BuildCStyleCastExpr(
                            noLoc, m_Context.getTrivialTypeSourceInfo(IndexTy),
                            noLoc, loopCounter.cloneRef())
                        .get();
    addToCurrentBlock(BuildOp(BO_Assign, BuildDeclRef(ParamVars.front()),
                              BuildOp(BO_Add,
                                      ConstantFolder::synthesizeLiteral(
                                          IndexTy, m_Context, Facts.Start - 1),
                                      Counter)),
                      direction::reverse);
    CompoundStmt* RevBody = endBlock(direction::reverse);
    Stmt* Reverse = new (m_Context) ForStmt(
        m_Context, loopCounter.getCounterInit(),
        loopCounter.getCounterConditionResult().get().second, nullptr,
        loopCounter.getCounterDecrement(), RevBody, noLoc, noLoc, noLoc);
    addToCurrentBlock(Reverse, direction::reverse);
    Reverse = utils::unwrapIfSingleStmt(endBlock(direction::reverse));
    addToCurrentBlock(Reverse, direction::reverse);
    return StmtDiff(Call);
  }

  // while (_t0) { <reverse sweep of the body>; _t0--; i = clad::pop(_t1); }
  // A reverse block comes out last statement first.
  beginBlock(direction::reverse);
  for (StmtDiff& Store : ParamStores)
    addToCurrentBlock(Store.getStmt_dx(), direction::reverse);
  addToCurrentBlock(BodyDiff.getStmt_dx(), direction::reverse);
  CompoundStmt* RevBody = endBlock(direction::reverse);
  Sema::ConditionResult CounterCondition =
      loopCounter.getCounterConditionResult();
  addToCurrentBlock(m_Sema
                        .ActOnWhileStmt(/*WhileLoc=*/noLoc, /*LParenLoc=*/noLoc,
                                        CounterCondition,
                                        /*RParenLoc=*/noLoc, RevBody)
                        .get(),
                    direction::reverse);
  Stmt* Reverse = utils::unwrapIfSingleStmt(endBlock(direction::reverse));
  addToCurrentBlock(Reverse, direction::reverse);
  return StmtDiff(Call);
}
} // end namespace clad
