#include "clad/Differentiator/ReverseModeForwPassVisitor.h"
#include "clad/Differentiator/VisitorBase.h"

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/DiffPlanner.h"
#include "clad/Differentiator/ErrorEstimator.h"
#include "clad/Differentiator/ParseDiffArgsTypes.h"

#include "llvm/Support/SaveAndRestore.h"

#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclarationName.h"
#include "clang/AST/Expr.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/Type.h"
#include "clang/Basic/LLVM.h"

#include <algorithm>
#include <iterator>

using namespace clang;

namespace clad {

ReverseModeForwPassVisitor::ReverseModeForwPassVisitor(
    DerivativeBuilder& builder, const DiffRequest& request)
    : ReverseModeVisitor(builder, request) {}

DerivativeAndOverload ReverseModeForwPassVisitor::Derive() {
  const FunctionDecl* FD = m_DiffReq.Function;

  assert(m_DiffReq.Mode == DiffMode::reverse_mode_forward_pass);
  AccessChecksOff NoAccessChecks(m_Sema, m_DiffReq.isFreeMemberDerivative());

  assert(m_DiffReq.Function && "Must not be null.");

  auto fnName =
      clad::utils::ComputeEffectiveFnName(m_DiffReq.Function) + "_reverse_forw";
  auto fnDNI = utils::BuildDeclarationNameInfo(m_Sema, fnName);

  auto fnType = GetDerivativeType();

  llvm::SaveAndRestore<DeclContext*> saveContext(m_Sema.CurContext);
  llvm::SaveAndRestore<Scope*> saveScope(getCurrentScope(),
                                         getEnclosingNamespaceOrTUScope());
  DeclContext* DC = m_DiffReq.getDerivativeDeclContext();

  m_Sema.CurContext = DC;
  SourceLocation validLoc{m_DiffReq->getLocation()};
  // `fnBuildRes` owns the namespace Scopes cloneFunction opens; its
  // destructor pops them before saveScope restores.
  ClonedFunction fnBuildRes = m_Builder.cloneFunction(
      m_DiffReq.Function, *this, m_Sema.CurContext, validLoc, fnDNI, fnType);
  m_Derivative = fnBuildRes.fd;

  beginScope(Scope::FunctionPrototypeScope | Scope::FunctionDeclarationScope |
             Scope::DeclScope);
  m_Sema.PushFunctionScope();
  m_Sema.PushDeclContext(getCurrentScope(), m_Derivative);

  DiffParams args{};
  std::copy(FD->param_begin(), FD->param_end(), std::back_inserter(args));
  auto params = BuildParams(args);
  PrependTemplateTagParams(params);
  PrependSelfParam(params);
  utils::SetParams(m_Derivative, params);
  m_Derivative->setBody(nullptr);

  if (!m_DiffReq.DeclarationOnly) {
    beginScope(Scope::FnScope | Scope::DeclScope);
    m_DerivativeFnScope = getCurrentScope();

    beginBlock();
    beginBlock(direction::reverse);

    // If we the differentiated function is a constructor, generate `this`
    // object and differentiate its inits.
    llvm::SmallVector<Stmt*, 4> ctorEpilogue;
    if (const auto* CD = dyn_cast<CXXConstructorDecl>(m_DiffReq.Function)) {
      QualType thisTy = CD->getThisType();
      StmtDiff thisObj = BuildThisExpr(thisTy);
      StmtDiff dthisObj = BuildThisExpr(thisTy, /*isDerivedThis=*/true);
      m_ThisExprDerivative = dthisObj.getExpr();
      addToCurrentBlock(dthisObj.getStmt_dx());
      for (CXXCtorInitializer* CI : CD->inits()) {
        // _this is reused by every initializer and the return below; clone it
        // so each occurrence owns its node.
        StmtDiff CI_diff =
            DifferentiateCtorInit(CI, CloneNode(thisObj.getExpr()));
        addToCurrentBlock(CI_diff.getStmt(), direction::forward);
        addToCurrentBlock(CI_diff.getStmt_dx(), direction::forward);
      }
      // Build `_ret = {*_this, *_d_this}; free(_this); free(_d_this);
      // return _ret;`. Both objects are malloc'd above, so the result has to
      // be copied out of them before they are released; returning the list
      // directly leaves nowhere for the free()s to go, and both blocks leak
      // for the lifetime of the program.
      SourceLocation validLoc{CD->getBeginLoc()};
      for (const FieldDecl* FD : CD->getParent()->fields()) {
        QualType FT = FD->getType().getCanonicalType();
        if (!FT->isIntegerType() && !FT->isEnumeralType())
          continue;
        Expr* primalField =
            utils::BuildMemberExpr(m_Sema, getCurrentScope(),
                                   CloneNode(thisObj.getExpr()), FD->getName());
        Expr* adjointField = utils::BuildMemberExpr(
            m_Sema, getCurrentScope(), CloneNode(dthisObj.getExpr()),
            FD->getName());
        if (primalField && adjointField)
          ctorEpilogue.push_back(BuildOp(BO_Assign, adjointField, primalField));
      }
      llvm::SmallVector<Expr*, 2> returnArgs = {
          BuildOp(UO_Deref, CloneNode(thisObj.getExpr())),
          BuildOp(UO_Deref, CloneNode(dthisObj.getExpr()))};
      Expr* returnInitList =
          m_Sema.ActOnInitList(validLoc, returnArgs, validLoc).get();
      VarDecl* resultDecl =
          BuildVarDecl(m_Derivative->getReturnType(), "_ret", returnInitList);
      ctorEpilogue.push_back(BuildDeclStmt(resultDecl));
      // Both objects own what their constructors allocated, which the copies
      // in _ret have duplicated, so both are destroyed before being freed.
      // _this was constructed in place. _d_this never was, but BuildThisExpr
      // zeroes it right after its malloc, so a pointer member the derived
      // constructor did not assign is null here and deleting it is a no-op.
      if (CD->getParent()->hasNonTrivialDestructor()) {
        CanQualType recordTy =
            m_Context.getCanonicalType(thisTy->getPointeeType());
        DeclarationNameInfo dtorName(
            m_Context.DeclarationNames.getCXXDestructorName(recordTy),
            validLoc);
        for (Expr* obj : {thisObj.getExpr(), dthisObj.getExpr()}) {
          CXXScopeSpec SS;
          Expr* dtor = m_Sema
                           .BuildMemberReferenceExpr(
                               CloneNode(obj), obj->getType(), validLoc,
                               /*IsArrow=*/true, SS, noLoc,
                               /*FirstQualifierInScope=*/nullptr, dtorName,
                               /*TemplateArgs=*/nullptr, getCurrentScope())
                           .get();
          ctorEpilogue.push_back(m_Sema
                                     .ActOnCallExpr(getCurrentScope(), dtor,
                                                    validLoc, {}, validLoc)
                                     .get());
        }
      }
      // BuildThisExpr pairs the object's malloc with a free and hands it back;
      // the derived object is allocated the same way and needs its own.
      ctorEpilogue.push_back(thisObj.getStmt_dx());
      llvm::SmallVector<Expr*, 1> dThisArg{CloneNode(dthisObj.getExpr())};
      ctorEpilogue.push_back(GetFunctionCall("free", "", dThisArg));
      ctorEpilogue.push_back(
          m_Sema.BuildReturnStmt(validLoc, BuildDeclRef(resultDecl)).get());
    }

    StmtDiff bodyDiff = Visit(m_DiffReq->getBody());
    Stmt* forward = bodyDiff.getStmt();

    for (Stmt* S : m_Globals)
      addToCurrentBlock(S);

    if (auto* CS = dyn_cast_or_null<CompoundStmt>(forward))
      for (Stmt* S : CS->body())
        addToCurrentBlock(S);
    else
      addToCurrentBlock(forward);

    for (Stmt* S : ctorEpilogue)
      addToCurrentBlock(S);

    Stmt* fnBody = endBlock();
    m_Derivative->setBody(fnBody);
    endScope();
  }
  m_Sema.PopFunctionScopeInfo();
  m_Sema.PopDeclContext();
  endScope();
  return DerivativeAndOverload{m_Derivative, nullptr};
}

llvm::SmallVector<clang::ParmVarDecl*, 8>
ReverseModeForwPassVisitor::BuildParams(DiffParams& diffParams) {
  llvm::SmallVector<clang::ParmVarDecl*, 8> params;
  llvm::SmallVector<clang::ParmVarDecl*, 8> paramDerivatives;
  params.reserve(m_DiffReq->getNumParams() + diffParams.size());
  const auto* derivativeFnType =
      cast<FunctionProtoType>(m_Derivative->getType());

  // The derivative's type starts with its template tags, which are added to
  // params last.
  std::size_t dParamTypesIdx =
      m_DiffReq.takesSelf() + getNumTemplateTags() + m_DiffReq->getNumParams();

  QualType tagType;
  if (const auto* CD = dyn_cast<CXXConversionDecl>(m_DiffReq.Function))
    tagType = CD->getConversionType();
  else if (const auto* CD = dyn_cast<CXXConstructorDecl>(m_DiffReq.Function))
    tagType = CD->getThisType()->getPointeeType();
  if (!tagType.isNull()) {
    QualType typeTag = utils::GetCladTagOfType(m_Sema, tagType);
    IdentifierInfo* emptyII = &m_Context.Idents.get("");
    ParmVarDecl* typeTagPVD =
        utils::BuildParmVarDecl(m_Sema, m_Derivative, emptyII, typeTag);
    params.push_back(typeTagPVD);
    m_Sema.PushOnScopeChains(typeTagPVD, getCurrentScope(),
                             /*AddToContext=*/false);
    ++dParamTypesIdx;
  }

  if (const auto* MD = dyn_cast<CXXMethodDecl>(m_DiffReq.Function)) {
    const CXXRecordDecl* RD = MD->getParent();
    if (MD->isInstance() && !RD->isLambda() && !isa<CXXConstructorDecl>(MD)) {
      QualType thisDType = derivativeFnType->getParamType(dParamTypesIdx);
      if (thisDType->isPointerType() &&
          thisDType->getPointeeType().isConstQualified())
        thisDType = utils::getNonConstType(thisDType, m_Sema);
      auto* thisDerivativePVD = utils::BuildParmVarDecl(
          m_Sema, m_Derivative, CreateUniqueIdentifier("_d_this"), thisDType);
      paramDerivatives.push_back(thisDerivativePVD);

      if (thisDerivativePVD->getIdentifier())
        m_Sema.PushOnScopeChains(thisDerivativePVD, getCurrentScope(),
                                 /*AddToContext=*/false);

      m_ThisExprDerivative = BuildDeclRef(thisDerivativePVD);
      ++dParamTypesIdx;
    }
  }
  for (auto* PVD : m_DiffReq->parameters()) {
    // FIXME: Call expression may contain default arguments that we are now
    // removing. This may cause issues.
    auto* newPVD = utils::BuildParmVarDecl(
        m_Sema, m_Derivative, PVD->getIdentifier(), PVD->getType(),
        PVD->getStorageClass(), /*DefArg=*/nullptr, PVD->getTypeSourceInfo());
    params.push_back(newPVD);

    if (newPVD->getIdentifier())
      m_Sema.PushOnScopeChains(newPVD, getCurrentScope(),
                               /*AddToContext=*/false);
    else {
      IdentifierInfo* newName = CreateUniqueIdentifier("arg");
      newPVD->setDeclName(newName);
    }
    // A lambda that captures the parameter finds its copy here.
    m_DeclReplacements[PVD] = newPVD;
  }
  // The adjoints come after every parameter is in scope: the adjoint of `x`
  // must not take the name of a parameter `_d_x`.
  for (auto* PVD : m_DiffReq->parameters()) {
    auto* newPVD = cast<ParmVarDecl>(m_DeclReplacements[PVD]);
    auto* it = std::find(std::begin(diffParams), std::end(diffParams), PVD);
    if (it != std::end(diffParams)) {
      *it = newPVD;
      QualType dType = derivativeFnType->getParamType(dParamTypesIdx);
      if (dType->isPointerType() && dType->getPointeeType().isConstQualified())
        dType = utils::getNonConstType(dType, m_Sema);
      IdentifierInfo* dII =
          CreateUniqueIdentifier("_d_" + newPVD->getNameAsString());
      auto* dPVD = utils::BuildParmVarDecl(m_Sema, m_Derivative, dII, dType,
                                           PVD->getStorageClass());
      paramDerivatives.push_back(dPVD);
      ++dParamTypesIdx;

      if (dPVD->getIdentifier())
        m_Sema.PushOnScopeChains(dPVD, getCurrentScope(),
                                 /*AddToContext=*/false);
      m_Variables[*it] = {dPVD};
    }
  }
  if (m_DiffReq.UseRestoreTracker) {
    QualType trackerTy = utils::GetRestoreTrackerType(m_Sema);
    trackerTy = m_Sema.getASTContext().getLValueReferenceType(trackerTy);
    ParmVarDecl* trackerPVD = utils::BuildParmVarDecl(
        m_Sema, m_Derivative, CreateUniqueIdentifier("_tracker"), trackerTy);
    paramDerivatives.push_back(trackerPVD);
    m_Sema.PushOnScopeChains(trackerPVD, getCurrentScope(),
                             /*AddToContext=*/false);
    m_RestoreTracker = BuildDeclRef(trackerPVD);
  }
  params.insert(params.end(), paramDerivatives.begin(), paramDerivatives.end());
  return params;
}

StmtDiff ReverseModeForwPassVisitor::StoreAndRestore(
    clang::Expr* E, llvm::StringRef prefix, bool moveToTape,
    llvm::SmallVectorImpl<clang::Stmt*>* /*restoreAgain*/) {
  if (!m_RestoreTracker)
    return {};
  // Storage owned by this function's locals is gone by the time the caller
  // restores the tracker; recording it would replay bytes into freed memory.
  // A local reference bound to such storage is no different.
  if (utils::designatesLocallyOwnedStorage(E, /*asPointerValue=*/false,
                                           /*followLocalReferences=*/true))
    return {};
  // Clone both the tracker base (reused across every store call) and the stored
  // expression E (the caller passes the same node it emits into the primal), so
  // the store call is a distinct subtree.
  Expr* storedE = CloneNode(E);
  Expr* storeCall =
      BuildCallExprToMemFn(CloneNode(m_RestoreTracker),
                           /*MemberFunctionName=*/"store", {storedE});
  return {storeCall};
}

StmtDiff
ReverseModeForwPassVisitor::VisitCompoundStmt(const clang::CompoundStmt* CS) {
  ScopeRAII compoundScope(*this, Scope::DeclScope);
  beginBlock();
  for (const Stmt* S : CS->body()) {
    llvm::SmallVector<const Stmt*, 2> Parts;
    utils::SplitCommaStmt(S, Parts);
    for (const Stmt* Part : Parts)
      addToCurrentBlock(Visit(Part).getStmt());
  }
  CompoundStmt* forward = endBlock();
  return {forward};
}

StmtDiff ReverseModeForwPassVisitor::VisitUnaryOperator(
    const clang::UnaryOperator* UnOp) {
  StmtDiff UnOpDiff = ReverseModeVisitor::VisitUnaryOperator(UnOp);
  if (UnOp->isIncrementDecrementOp()) {
    auto* base = cast<UnaryOperator>(UnOpDiff.getExpr())->getSubExpr();
    StmtDiff pushPop = StoreAndRestore(base);
    addToCurrentBlock(pushPop.getExpr());
  }
  return UnOpDiff;
}

ReverseModeForwPassVisitor::DelayedStoreResult
ReverseModeForwPassVisitor::DelayedGlobalStoreAndRef(Expr* E,
                                                     llvm::StringRef prefix,
                                                     bool forceStore,
                                                     bool isNeeded) {
  assert(E && "must be provided");
  StmtDiff Ediff = Visit(E);
  return DelayedStoreResult{*this, Ediff,
                            /*Declaration=*/nullptr,
                            /*isInsideLoop=*/false,
                            /*isFnScope=*/false};
}

StmtDiff ReverseModeForwPassVisitor::VisitDeclRefExpr(const DeclRefExpr* DRE) {
  DeclRefExpr* clonedDRE = nullptr;
  // Check if referenced Decl was "replaced" with another identifier inside
  // the derivative
  const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
  auto it = m_DeclReplacements.find(VD);
  if (it != std::end(m_DeclReplacements))
    clonedDRE = BuildDeclRef(it->second);
  else
    clonedDRE = cast<DeclRefExpr>(Clone(DRE));

  auto* decl = dyn_cast<VarDecl>(clonedDRE->getDecl());
  auto foundAdjoint = m_Variables.find(decl);
  Expr* adjoint = nullptr;
  if (foundAdjoint != m_Variables.end())
    adjoint = buildAdjoint(foundAdjoint->second, DRE);

  return StmtDiff(clonedDRE, adjoint);
}

StmtDiff
ReverseModeForwPassVisitor::VisitReturnStmt(const clang::ReturnStmt* RS) {
  const Expr* value = RS->getRetValue();
  StmtDiff returnDiff;
  if (value)
    returnDiff = Visit(value);
  SourceLocation validLoc{RS->getBeginLoc()};
  if (!utils::returnsAdjoint(m_DiffReq->getReturnType()))
    return m_Sema.BuildReturnStmt(validLoc, returnDiff.getExpr()).get();
  llvm::SmallVector<Expr*, 2> returnArgs = {returnDiff.getExpr(),
                                            returnDiff.getExpr_dx()};
  if (!returnArgs[1])
    return {nullptr, nullptr};
  if (const auto* CTSD = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
          m_Derivative->getReturnType()->getAsCXXRecordDecl()))
    if (CTSD->getTemplateArgs().size() >= 2)
      returnArgs[1] = castAwayAdjointConst(
          returnArgs[1], CTSD->getTemplateArgs()[1].getAsType());
  // An rvalue reference is initialized by an xvalue, the adjoint as the value.
  if (m_DiffReq->getReturnType()->isRValueReferenceType())
    for (Expr*& Arg : returnArgs)
      if (!Arg->isXValue())
        Arg = utils::BuildStaticCastToRValue(m_Sema, Arg);
  Expr* returnInitList =
      m_Sema.ActOnInitList(validLoc, returnArgs, validLoc).get();
  Stmt* newRS = m_Sema.BuildReturnStmt(validLoc, returnInitList).get();
  return {newRS};
}

DeclDiff<clang::VarDecl>
ReverseModeForwPassVisitor::DifferentiateVarDecl(const clang::VarDecl* VD,
                                                 bool /*keepLocal*/) {
  QualType DerivedType = CloneType(VD->getType());
  StmtDiff initDiff;
  if (const Expr* init = VD->getInit())
    initDiff = Visit(init);
  // A rebuilt lambda has a closure type of its own; let `auto` take it.
  QualType DeclType = DerivedType;
  TypeSourceInfo* TSI = nullptr;
  if (isa_and_nonnull<LambdaExpr>(VD->getInit())) {
    DeclType = m_Context.getAutoDeductType();
    TSI = m_Context.getTrivialTypeSourceInfo(DeclType, noLoc);
  }
  auto* VDCloned =
      BuildGlobalVarDecl(DeclType, VD->getNameAsString(), initDiff.getExpr(),
                         VD->isDirectInit(), TSI);
  // Adjoints should always be initialized
  if (!initDiff.getExpr_dx()) {
    Expr* value = VD->hasInit() ? BuildDeclRef(VDCloned) : nullptr;
    Expr* zero = BuildZeroAdjoint(value, DerivedType);
    initDiff.updateStmtDx(zero);
  }
  auto* VDDerived =
      BuildGlobalVarDecl(DeclType, "_d_" + VD->getNameAsString(),
                         initDiff.getExpr_dx(), VD->isDirectInit(), TSI);
  m_Variables.emplace(VDCloned, AdjointInfo{VDDerived});
  // Register the primal clone unconditionally so references rebind by map
  // lookup rather than the scope-dependent name-lookup fallback (see the
  // matching change in ReverseModeVisitor::DifferentiateVarDecl).
  m_DeclReplacements[VD] = VDCloned;
  return {VDCloned, VDDerived};
}

} // namespace clad
