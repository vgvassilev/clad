//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang-based Automatic Differentiator
// version: $Id: ClangPlugin.cpp 7 2013-06-01 22:48:03Z v.g.vassilev@gmail.com $
// author:  Vassil Vassilev <vvasilev-at-cern.ch>
//------------------------------------------------------------------------------

#include "clad/Differentiator/ReverseModeVisitor.h"
#include "ASTIntegrity.h"
#include "ConstantFolder.h"
#include "GeneratedCode.h"

#include "LoopAnalyzer.h"
#include "LoopScope.h"
#include "TBRAnalyzer.h"
#include "clad/Differentiator/DerivativeBuilder.h"
#include "clad/Differentiator/DiffPlanner.h"
#include "clad/Differentiator/ErrorEstimator.h"
#include "clad/Differentiator/ExternalRMVSource.h"
#include "clad/Differentiator/MultiplexExternalRMVSource.h"
#include "clad/Differentiator/VisitorBase.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTLambda.h"
#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclBase.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/DeclarationName.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/IgnoreExpr.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/AST/TemplateBase.h"
#include "clang/AST/Type.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Basic/ExceptionSpecificationType.h"
#include "clang/Basic/LLVM.h" // for clang::isa
#include "clang/Basic/Lambda.h"
#include "clang/Basic/OperatorKinds.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/Specifiers.h"
#include "clang/Basic/TargetInfo.h"
#include "clang/Basic/TokenKinds.h"
#include "clang/Basic/TypeTraits.h"
#include "clang/Basic/Version.h"
#include "clang/Sema/DeclSpec.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Overload.h"
#include "clang/Sema/Ownership.h"
#include "clang/Sema/ParsedAttr.h"
#include "clang/Sema/Scope.h"
#include "clang/Sema/ScopeInfo.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/SemaInternal.h"
#include "clang/Sema/Template.h"

#include "llvm/ADT/APSInt.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/Compatibility.h"

using namespace clang;

namespace clad {

using AllocCallInfo = DiffRequest::AllocCallInfo;

ReverseModeVisitor::LoopScope::LoopScope(ReverseModeVisitor& V)
    : m_V(V), m_Enclosing(V.m_CurrentLoop),
      Tapes(V.m_CurrentLoop && V.m_CurrentLoop->Tapes),
      Checkpointed(V.m_CurrentLoop && V.m_CurrentLoop->Checkpointed),
      Sums(V.m_CurrentLoop ? V.m_CurrentLoop->Sums : nullptr) {
  V.m_CurrentLoop = this;
}

ReverseModeVisitor::LoopScope::~LoopScope() { m_V.m_CurrentLoop = m_Enclosing; }

bool ReverseModeVisitor::isInsideLoop() const {
  return m_CurrentLoop && m_CurrentLoop->Tapes;
}

Expr* ReverseModeVisitor::getStdInitListSizeExpr(const Expr* E) {
  if (E)
    if (const auto* CXXILE =
            dyn_cast<CXXStdInitializerListExpr>(E->IgnoreImplicit()))
      if (const auto* ILE =
              dyn_cast<InitListExpr>(CXXILE->getSubExpr()->IgnoreImplicit())) {
        unsigned numInits = ILE->getNumInits();
        return ConstantFolder::synthesizeLiteral(
            clad_compat::getSizeType(m_Context), m_Context, numInits);
      }
  return nullptr;
}

  Expr* ReverseModeVisitor::CladTapeResult::Last() {
    if (!Indices.empty())
      return V.BuildSlot(Ref, Indices);
    LookupResult Back = V.GetCladTapeBack();
    CXXScopeSpec CSS;
    CSS.Extend(V.m_Context, utils::GetCladNamespace(V.m_Sema), noLoc, noLoc);
    Expr* BackDRE = utils::BuildDeclarationNameExpr(V.m_Sema, CSS, Back);
    // Ref is reused by every push and back call on this tape; clone so each
    // call owns its tape reference. A local lvalue is required: the single
    // element is passed as a MultiExprArg, which stores a pointer to it.
    Expr* RefClone = V.CloneNode(Ref);
    return V.BuildCallExpr(BackDRE, RefClone);
  }

  Expr* ReverseModeVisitor::BuildSlot(Expr* Array,
                                      llvm::ArrayRef<Expr*> Indices) {
    Expr* Slot = CloneNode(Array);
    for (Expr* I : Indices) {
      Expr* Idx = CloneNode(I);
      Slot = BuildArraySubscript(Slot, Idx);
    }
    return Slot;
  }

  bool ReverseModeVisitor::loopsForSlots(
      QualType Type, llvm::SmallVectorImpl<LoopScope*>& Loops) const {
    // A slot holds by value what a tape holds by value, in an array declared
    // without an initializer and assigned into: a scalar, or a fixed-size
    // array of them. Anything with a constructor stays on the tape.
    QualType Elem = Type;
    while (const auto* AT = m_Context.getAsConstantArrayType(Elem))
      Elem = AT->getElementType();
    if (!Elem->isScalarType())
      return false;
    // Past a page the array is no longer a few locals' worth of frame, and
    // the tape, which grows on the heap, is the right home.
    static constexpr uint64_t MaxSlotBytes = 4096;
    uint64_t Bytes = m_Context.getTypeSizeInChars(Type).getQuantity();
    for (LoopScope* L = m_CurrentLoop; L; L = L->m_Enclosing) {
      if (!L->Tapes || !L->Index || L->Facts->Count <= 0)
        return false;
      auto Count = static_cast<uint64_t>(L->Facts->Count);
      if (Bytes > MaxSlotBytes / Count)
        return false;
      Bytes *= Count;
      Loops.push_back(L);
    }
    std::reverse(Loops.begin(), Loops.end());
    return !Loops.empty();
  }

  ReverseModeVisitor::CladTapeResult
  ReverseModeVisitor::MakeCladTapeFor(Expr* E, llvm::StringRef prefix,
                                      clang::QualType type, bool AllowSlots) {
    assert(E && "must be provided");
    E = E->IgnoreImplicit();
    if (type.isNull())
      type = E->getType();
    type.removeLocalConst();
    llvm::SmallVector<LoopScope*, 2> Loops;
    if (AllowSlots && !isInsideOMPBlock && loopsForSlots(type, Loops)) {
      // `T name[N0][N1]...`, one dimension per loop, outermost first. The
      // loops are nested, so the slot of an iteration is unique, and the
      // reverse sweep, which walks the same nest backwards, finds it by the
      // indices it restores on its way.
      QualType ArrTy = type;
      for (LoopScope* L : llvm::reverse(Loops))
        ArrTy = m_Context.getConstantArrayType(
            ArrTy, llvm::APInt(64, static_cast<uint64_t>(L->Facts->Count)),
            /*SizeExpr=*/nullptr, clad_compat::ArraySizeModifier_Normal,
            /*IndexTypeQuals=*/0);
      // Left uninitialized: every slot is written before it is read, since
      // the analysis counts no loop a return can skip (LoopAnalyzer.cpp).
      VarDecl* VD = GlobalStoreImpl(ArrTy, prefix, /*init=*/nullptr, SC_None);
      VD->setLocation(m_DiffReq->getLocation());
      CladTapeResult Slots{*this, nullptr, nullptr, BuildDeclRef(VD), {}};
      for (LoopScope* L : Loops) {
        L->UsesSlots = true;
        Expr* Idx = BuildDeclRef(L->Index);
        if (L->Facts->Start)
          Idx = BuildOp(BO_Sub, Idx,
                        ConstantFolder::synthesizeLiteral(
                            L->Index->getType(), m_Context, L->Facts->Start));
        Slots.Indices.push_back(Idx);
      }
      Expr* Slot = Slots.Last();
      Slots.Push = isa<ArrayType>(type) ? BuildArrayAssignment(Slot, E)
                                        : BuildOp(BO_Assign, Slot, E);
      Slots.Pop = Slots.Last();
      return Slots;
    }
    QualType TapeType = GetCladTapeOfType(type);
    LookupResult Push = GetCladTapePush();
    LookupResult Pop = GetCladTapePop();

    // Threadprivate tapes must be static
    StorageClass SC = isInsideOMPBlock ? SC_Static : SC_None;
    Expr* TapeRef = BuildDeclRef(
        GlobalStoreImpl(TapeType, prefix, getZeroInit(TapeType), SC));
    auto* VD = cast<VarDecl>(cast<DeclRefExpr>(TapeRef)->getDecl());
    // Add fake location, since Clang AST does assert(Loc.isValid()) somewhere.
    VD->setLocation(m_DiffReq->getLocation());

    CXXScopeSpec CSS;
    CSS.Extend(m_Context, utils::GetCladNamespace(m_Sema), noLoc, noLoc);
    auto* PopDRE = utils::BuildDeclarationNameExpr(m_Sema, CSS, Pop);
    auto* PushDRE = utils::BuildDeclarationNameExpr(m_Sema, CSS, Push);
    Expr* PopExpr = BuildCallExpr(PopDRE, TapeRef);
    // pop, push and the returned last-ref each get their own tape DeclRef so
    // the same node is not parented by both the push and pop CallExprs.
    Expr* CallArgs[] = {CloneNode(TapeRef), E};
    Expr* PushExpr = BuildCallExpr(PushDRE, CallArgs);

    if (isInsideOMPBlock)
      MarkDeclThreadPrivate(VD);
    return CladTapeResult{*this, PushExpr, PopExpr, CloneNode(TapeRef), {}};
  }

  bool ReverseModeVisitor::shouldUseCudaAtomicOps(const Expr* E) {
    if (!m_Context.getLangOpts().CUDA)
      return false;
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      if (const auto* PVD = dyn_cast<ParmVarDecl>(DRE->getDecl())) {
        if (m_DiffReq->hasAttr<clang::CUDAGlobalAttr>())
          // Check whether this param is in the global memory of the GPU
          return m_DiffReq.HasIndependentParameter(PVD);
        if (m_DiffReq->hasAttr<clang::CUDADeviceAttr>()) {
          for (auto index : m_DiffReq.CUDAGlobalArgsIndexes) {
            const auto* PVDOrig = m_DiffReq->getParamDecl(index);
            if ("_d_" + PVDOrig->getNameAsString() == PVD->getNameAsString() &&
                (utils::isArrayOrPointerType(PVDOrig->getType()) ||
                 PVDOrig->getType()->isReferenceType()))
              return true;
          }
        }
      }
    } else if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E)) {
      const auto* base =
          dyn_cast<DeclRefExpr>(ASE->getBase()->IgnoreImpCasts());
      if (const auto* PVD = dyn_cast<ParmVarDecl>(base->getDecl())) {
        const auto* idx = ASE->getIdx();
        if (m_DiffReq->hasAttr<clang::CUDAGlobalAttr>())
          // Check whether this param is in the global memory of the GPU and
          // if index is injective.
          return m_DiffReq.HasIndependentParameter(PVD) &&
                 !clad::utils::isInjective(idx, m_DiffReq.m_AnalysisDC);
        if (m_DiffReq->hasAttr<clang::CUDADeviceAttr>()) {
          for (auto index : m_DiffReq.CUDAGlobalArgsIndexes) {
            const auto* PVDOrig = m_DiffReq->getParamDecl(index);
            if ("_d_" + PVDOrig->getNameAsString() == PVD->getNameAsString() &&
                (utils::isArrayOrPointerType(PVDOrig->getType()) ||
                 PVDOrig->getType()->isReferenceType()))
              return !clad::utils::isInjective(idx, m_DiffReq.m_AnalysisDC);
          }
        }
      }
    }
    return false;
  }

  clang::Expr* ReverseModeVisitor::BuildCallToCudaAtomicAdd(clang::Expr* LHS,
                                                            clang::Expr* RHS) {
    DeclarationName atomicAddId = &m_Context.Idents.get("atomicAdd");
    LookupResult lookupResult(m_Sema, atomicAddId, SourceLocation(),
                              Sema::LookupOrdinaryName);
    m_Sema.LookupQualifiedName(lookupResult,
                               m_Context.getTranslationUnitDecl());

    CXXScopeSpec SS;
    Expr* UnresolvedLookup =
        utils::BuildDeclarationNameExpr(m_Sema, SS, lookupResult, /*ADL=*/true);

    Expr* finalLHS = LHS;
    if (auto* UO = dyn_cast<UnaryOperator>(LHS)) {
      if (UO->getOpcode() == UnaryOperatorKind::UO_Deref)
        finalLHS = UO->getSubExpr()->IgnoreImplicit();
    } else if (!LHS->getType()->isPointerType() &&
               !LHS->getType()->isReferenceType())
      finalLHS = BuildOp(UnaryOperatorKind::UO_AddrOf, LHS);

    llvm::SmallVector<Expr*, 2> atomicArgs = {finalLHS, RHS};

    assert(!m_Builder.noOverloadExists(UnresolvedLookup, atomicArgs) &&
           "atomicAdd function not found");

    Expr* atomicAddCall =
        m_Sema
            .ActOnCallExpr(
                getCurrentScope(),
                /*Fn=*/UnresolvedLookup,
                /*LParenLoc=*/GenLoc(),
                /*ArgExprs=*/llvm::MutableArrayRef<Expr*>(atomicArgs),
                /*RParenLoc=*/m_DiffReq->getLocation())
            .get();

    return atomicAddCall;
  }

  // Both LHS (the memset destination) and the size expression are cloned here:
  // callers pass the derived pointer they also assign to and the malloc/realloc
  // size they also pass to that call, so cloning keeps the memset a distinct
  // subtree.
  Expr* ReverseModeVisitor::CheckAndBuildCallToMemset(Expr* LHS, Expr* RHS) {
    Expr* size = AllocCallInfo::recognize(RHS).memsetByteSize();
    if (size) {
      llvm::SmallVector<Expr*, 3> args = {
          CloneNode(LHS), getZeroInit(m_Context.IntTy), CloneNode(size)};
      return GetFunctionCall("memset", "", args);
    }

    return nullptr;
  }

  Expr* ReverseModeVisitor::buildAllocByteSize(Expr* allocExpr) {
    // A pointer's initial allocation is malloc(n) or calloc(k, s); a realloc is
    // a reassignment handled at the assignment, not a declaration initialiser.
    // Report the byte size of the former two, null for anything else.
    AllocCallInfo ac = AllocCallInfo::recognize(allocExpr);
    CallExpr* call = ac.getCall();
    switch (ac.getKind()) {
    case AllocCallInfo::Kind::Malloc:
      return call->getArg(0);
    case AllocCallInfo::Kind::Calloc:
      return BuildOp(BO_Mul, call->getArg(0), call->getArg(1));
    default:
      return nullptr;
    }
  }

  ReverseModeVisitor::ReverseModeVisitor(DerivativeBuilder& builder,
                                         const DiffRequest& request)
      : VisitorBase(builder, request) {}

  ReverseModeVisitor::~ReverseModeVisitor() = default;

  DerivativeAndOverload ReverseModeVisitor::Derive() {
    assert(m_DiffReq.Function && "Must not be null.");
    PrettyStackTraceDerivative CrashInfo(m_DiffReq, m_Blocks, m_Sema,
                                         &m_CurVisitedStmt);
    AccessChecksOff NoAccessChecks(m_Sema, m_DiffReq.isFreeMemberDerivative());

    if (m_ExternalSource)
      m_ExternalSource->ActOnStartOfDerive();

    QualType returnTy = m_DiffReq->getReturnType();
    // If reverse mode differentiates only part of the arguments it needs to
    // generate an overload that can take in all the diff variables
    bool shouldCreateOverload = false;
    // FIXME: Gradient overload doesn't know how to handle additional parameters
    // added by the plugins yet.
    if (m_DiffReq.Mode == DiffMode::reverse) {
      if (returnTy->isRealType())
        m_Pullback.push_back(ConstantFolder::synthesizeLiteral(m_Context.IntTy,
                                                               m_Context,
                                                               /*val=*/1));
      else if (!returnTy->isVoidType()) {
        diag(DiagnosticsEngine::Warning, m_DiffReq.Function->getBeginLoc(),
             "clad::gradient only supports differentiation functions of real "
             "return types. Return stmt ignored")
            << m_DiffReq.Function->getReturnTypeSourceRange();
        diag(DiagnosticsEngine::Note, m_DiffReq.CallContext->getBeginLoc(),
             "use clad::jacobian to compute derivatives of multiple real "
             "outputs w.r.t. multiple real inputs");
      }
      shouldCreateOverload = !m_ExternalSource;
    }
    QualType dFnType = GetDerivativeType();

    // Check if the function is already declared as a custom derivative.
    std::string name = m_DiffReq.ComputeDerivativeName();

    DeclContext* DC = m_DiffReq.getDerivativeDeclContext();

    // Create the gradient function declaration.
    llvm::SaveAndRestore<DeclContext*> SaveContext(m_Sema.CurContext);
    llvm::SaveAndRestore<Scope*> SaveScope(getCurrentScope(),
                                           getEnclosingNamespaceOrTUScope());
    m_Sema.CurContext = DC;
    SourceLocation loc = m_DiffReq->getLocation();
    DeclarationNameInfo DNI = utils::BuildDeclarationNameInfo(m_Sema, name);
    // `result` owns the namespace Scopes cloneFunction opens; its
    // destructor pops them before SaveScope restores -- declaration order
    // gives the correct LIFO unwind.
    ClonedFunction result = m_Builder.cloneFunction(m_DiffReq.Function, *this,
                                                    DC, loc, DNI, dFnType);
    m_Derivative = result.fd;

    // Function declaration scope
    beginScope(Scope::FunctionPrototypeScope | Scope::FunctionDeclarationScope |
               Scope::DeclScope);

    m_Sema.PushFunctionScope();
    m_Sema.PushDeclContext(getCurrentScope(), m_Derivative);

    llvm::SmallVector<ParmVarDecl*, 8> params;
    BuildParams(params);

    if (m_ExternalSource)
      m_ExternalSource->ActAfterCreatingDerivedFnParams(params);
    PrependTemplateTagParams(params);
    PrependSelfParam(params);

    utils::SetParams(m_Derivative, params);
    m_Derivative->setBody(nullptr);

    m_Sema.PopFunctionScopeInfo();
    m_Sema.PopDeclContext();

    if (!m_DiffReq.DeclarationOnly) {
      m_Sema.ActOnStartOfFunctionDef(getCurrentScope(), m_Derivative);

      // Function body scope.
      beginScope(Scope::FnScope | Scope::DeclScope);
      m_DerivativeFnScope = getCurrentScope();
      beginBlock();
      if (m_ExternalSource)
        m_ExternalSource->ActOnStartOfDerivedFnBody(m_DiffReq);

      if (m_DiffReq.use_enzyme) {
        assert(m_DiffReq.Mode == DiffMode::reverse && "Not in reverse?");
        DifferentiateWithEnzyme();
      } else {
        DifferentiateWithClad();
      }

      Stmt* fnBody = endBlock();
      m_Derivative->setBody(fnBody);
      // FIXME: Nothing the visitor emits jumps any more, so Sema's jump-scope
      // check would pass; enabling this is a change of its own.
      // // If ActOnFinishFunctionBody should pop the current DeclContext.
      // bool IsInstantiation = false;
      // m_Sema.ActOnFinishFunctionBody(m_Derivative, fnBody, IsInstantiation);

      m_Sema.PopFunctionScopeInfo();
      m_Sema.PopDeclContext();
      endScope(); // Function body scope
    }

    endScope(); // Function decl scope

    defineDeclaredMemberOutOfLine();

    if (!shouldCreateOverload)
      return DerivativeAndOverload{result.fd, /*overload=*/nullptr};

    return DerivativeAndOverload{result.fd, CreateDerivativeOverload()};
  }

  void ReverseModeVisitor::DifferentiateWithClad() {
    // A pullback takes no adjoint for a parameter outside its request, as the
    // pullback of a hessian's pushforward does for every parameter the hessian
    // is not taken with respect to. A parameter passed by value is the
    // pullback's own copy, though, and can still come to depend on the
    // requested ones (`cm.a[0] *= k`): it needs an adjoint all the same, local
    // like the copy. The adjoint of anything passed by address belongs to the
    // caller, which did not provide one.
    bool isPullback = m_DiffReq.Mode == DiffMode::pullback;
    if ((m_DiffReq.Mode == DiffMode::reverse || isPullback) &&
        !m_ExternalSource) {
      // create derived variables for parameters which are not part of
      // independent variables (args).
      for (const ParmVarDecl* param : m_NonIndepParams) {
        QualType paramTy = param->getType();
        if (const auto* DT = dyn_cast<DecayedType>(paramTy))
          paramTy = DT->getOriginalType();
        if (isPullback) {
          if (paramTy->isReferenceType() ||
              utils::isArrayOrPointerType(paramTy) ||
              !utils::IsDifferentiableType(paramTy))
            continue;
          // A copy the body never writes keeps the caller's value, which the
          // requested parameters do not reach.
          const ParmVarDecl* orig = nullptr;
          for (const ParmVarDecl* P : m_DiffReq->parameters())
            if (P->getName() == param->getName())
              orig = P;
          if (!orig || !m_DiffReq.writesVariable(orig))
            continue;
        }
        if (utils::isArrayOrPointerType(paramTy) &&
            !paramTy->isConstantArrayType()) {
          // We cannot initialize derived variable for pointer types because
          // we do not know the correct size.
          if (!utils::GetValueType(paramTy).isConstQualified()) {
            SourceLocation L = param->getLocation();
            diag(DiagnosticsEngine::Error, L,
                 "dependent non-const pointer and array parameters "
                 "are not supported; differentiate w.r.t. %0 or mark it const")
                << param << L;
            return;
          }
          continue;
        }
        auto VDDerivedType = utils::getNonConstType(paramTy, m_Sema);
        VDDerivedType = VDDerivedType.getNonReferenceType();
        ParmVarDecl* newFuncParam = nullptr;
        for (auto* p : m_Derivative->parameters()) {
          if (p->getName() == param->getName()) {
            newFuncParam = p;
            break;
          }
        }
        assert(newFuncParam &&
               "Could not find corresponding parameter in derivative function");
        // A class keeps its structure in its adjoint: clad::zero_like.
        Expr* initExpr = nullptr;
        if (VDDerivedType->isRecordType())
          initExpr =
              GetCladZeroLike(BuildDeclRef(newFuncParam->getDefinition()));
        bool isDirectInit = initExpr;
        if (!initExpr)
          initExpr = getZeroInit(VDDerivedType);
        auto* VDDerived = BuildGlobalVarDecl(
            VDDerivedType, "_d_" + param->getName().ltrim('_').str(), initExpr,
            isDirectInit);
        m_Variables[param] = {VDDerived};
        addToBlock(BuildDeclStmt(VDDerived), m_Globals);
      }
    }

    // If we the differentiated function is a constructor, generate `this`
    // object and differentiate its inits.
    Stmts initsDiff;
    if (const auto* CD = dyn_cast<CXXConstructorDecl>(m_DiffReq.Function)) {
      StmtDiff thisObj;
      // Constructors with only linear operations do not require
      // `_this` in the reverse sweep.
      // FIXME: remove this check when our analysis is powerful enough.
      if (!utils::isLinearConstructor(CD, m_Context)) {
        QualType thisTy = CD->getThisType();
        thisObj = BuildThisExpr(thisTy);
        initsDiff.push_back(thisObj.getStmt_dx());
      }

      for (CXXCtorInitializer* CI : CD->inits()) {
        // _this is reused by every initializer; clone so each owns its node.
        StmtDiff CI_diff =
            DifferentiateCtorInit(CI, CloneNode(thisObj.getExpr()));
        addToCurrentBlock(CI_diff.getStmt(), direction::forward);
        if (Stmt* unwrappedCIDiff =
                utils::unwrapIfSingleStmt(CI_diff.getRevSweepStmt()))
          initsDiff.push_back(unwrappedCIDiff);
      }
    }

    if (m_DiffReq.hasEarlyReturns())
      numberUngatedReturns(m_DiffReq->getBody());

    // The reverse sweep resets the adjoint of a parameter the function writes,
    // which would discard what the caller's adjoint already held: a gradient
    // adds to it (#888). Set that aside, start from zero, and add it back at
    // the end. A kernel's threads share the adjoint, and a plain save and
    // restore would race, so a kernel is left as it was.
    llvm::SmallVector<std::pair<VarDecl*, VarDecl*>, 4> SavedAdjoints;
    if (m_DiffReq.Mode == DiffMode::reverse &&
        !m_DiffReq->hasAttr<CUDAGlobalAttr>()) {
      for (const ParmVarDecl* PVD : m_DiffReq->parameters()) {
        if (PVD->getType()->isReferenceType() ||
            !PVD->getType()->isArithmeticType() || !m_DiffReq.writesParam(PVD))
          continue;
        auto Clone = m_DeclReplacements.find(PVD);
        if (Clone == m_DeclReplacements.end())
          continue;
        // Only an adjoint parameter carries the caller's value; a parameter
        // not differentiated has a local adjoint instead.
        auto It = m_Variables.find(Clone->second);
        if (It == m_Variables.end() || It->second.Wrap != AdjointInfo::Deref ||
            !isa<ParmVarDecl>(It->second.Decl))
          continue;
        VarDecl* dPVD = It->second.Decl;
        QualType Ty = dPVD->getType()->getPointeeType();
        VarDecl* Saved =
            BuildGlobalVarDecl(Ty.getUnqualifiedType(), dPVD->getName(),
                               BuildOp(UO_Deref, BuildDeclRef(dPVD)));
        addToBlock(BuildDeclStmt(Saved), m_Globals);
        addToBlock(BuildOp(BO_Assign, BuildOp(UO_Deref, BuildDeclRef(dPVD)),
                           getZeroInit(Ty)),
                   m_Globals);
        SavedAdjoints.emplace_back(dPVD, Saved);
      }
    }
    // Start the visitation process which outputs the statements in the
    // current block.
    StmtDiff BodyDiff = Visit(m_DiffReq->getBody());
    Stmt* Forward = BodyDiff.getStmt();
    Stmt* Reverse = BodyDiff.getStmt_dx();
    if (!SavedAdjoints.empty()) {
      Stmts Flushed;
      utils::AppendIndividualStmts(Flushed, Reverse);
      for (auto [dPVD, Saved] : SavedAdjoints)
        Flushed.push_back(BuildOp(BO_AddAssign,
                                  BuildOp(UO_Deref, BuildDeclRef(dPVD)),
                                  BuildDeclRef(Saved)));
      Reverse = MakeCompoundStmt(Flushed);
    }
    // Create the body of the function.
    // Firstly, all "global" Stmts are put into fn's body.
    for (Stmt* S : m_Globals)
      addToCurrentBlock(S, direction::forward);

    // The reverse sweep puts back the globals the calls it replays assign. A
    // gradient keeps what the forward sweep left in them, and leaves them so:
    // as the function itself would.
    llvm::SmallVector<std::pair<VarDecl*, VarDecl*>, 4> FinalGlobals;
    auto keepFinalGlobals = [&]() {
      if (m_DiffReq.Mode != DiffMode::reverse)
        return;
      for (const VarDecl* G : m_ReplayedGlobals) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        auto* Global = const_cast<VarDecl*>(G);
        VarDecl* Final = BuildVarDecl(Global->getType().getUnqualifiedType(),
                                      "_final", BuildDeclRef(Global));
        addToCurrentBlock(BuildDeclStmt(Final), direction::forward);
        FinalGlobals.emplace_back(Global, Final);
      }
    };

    if (!m_DiffReq.hasEarlyReturns()) {
      // Forward pass.
      if (auto* CS = dyn_cast_or_null<CompoundStmt>(Forward))
        for (Stmt* S : CS->body())
          addToCurrentBlock(S, direction::forward);
      else
        addToCurrentBlock(Forward, direction::forward);
      keepFinalGlobals();
      // Reverse pass.
      if (auto* RCS = dyn_cast_or_null<CompoundStmt>(Reverse))
        for (Stmt* S : RCS->body())
          addToCurrentBlock(S, direction::forward);
      else
        addToCurrentBlock(Reverse, direction::forward);
    } else {
      // A return before the tail cannot fall through into the reverse sweep.
      // The forward sweep therefore runs as a closure handed to
      // clad::forward_sweep, each early return a return from it, and the
      // reverse follows the call, so it runs on every path. The helper's
      // declaration forces the closure inline; out of line, every local the
      // closure touches would live in memory behind a reference.
      //
      // Every local of the sweep has to outlive it. The reverse reads what
      // it names, and it also reads through what it does not: a hoisted
      // pointer that stands in for a reference, a restore tracker that
      // recorded an address. Split the forward sweep into its leading run of
      // DeclStmts and the rest, and let the hoister move every declaration
      // out of the rest, leaving an assignment where the original computed
      // the value.
      llvm::SmallVector<Stmt*, 8> ForwardDeclPrefix;
      llvm::SmallVector<Stmt*, 16> ForwardCompSuffix;
      bool inDecls = true;
      // A function body is a compound statement ([dcl.fct.def.general]), so
      // each sweep of it is one too, here and for the reverse below.
      auto* FwdCS = cast_or_null<CompoundStmt>(Forward);
      if (FwdCS)
        for (Stmt* S : FwdCS->body()) {
          if (inDecls && isa<DeclStmt>(S)) {
            ForwardDeclPrefix.push_back(S);
            continue;
          }
          inDecls = false;
          ForwardCompSuffix.push_back(S);
        }

      // An ExternalSource (error estimation) appends an epilogue after the
      // reverse sweep -- `_final_error += ...` for each parameter and the
      // return value. It has to run on every return path, so it follows the
      // call with the reverse. ActOnEndOfDerivedFnBody is a no-op without
      // such a source, yielding an empty block that folds to nothing.
      CompoundStmt* Epilogue = nullptr;
      if (m_ExternalSource) {
        beginBlock(direction::forward);
        m_ExternalSource->ActOnEndOfDerivedFnBody();
        Epilogue = endBlock(direction::forward);
      }
      llvm::SmallVector<Stmt*, 2> ReverseBody;
      if (Reverse)
        ReverseBody.push_back(Reverse);
      if (Epilogue)
        ReverseBody.push_back(Epilogue);

      LambdaCaptures Hoisted(*this);
      Hoisted.collect(ReverseBody);
      for (Stmt* S : ForwardCompSuffix)
        if (auto* DS = dyn_cast<DeclStmt>(S))
          for (Decl* D : DS->decls())
            if (auto* VD = dyn_cast<VarDecl>(D))
              Hoisted.add(VD);
      Hoisted.orderCaptureDecls(ForwardDeclPrefix, ForwardCompSuffix);
      for (Stmt* S : ForwardDeclPrefix)
        addToCurrentBlock(S, direction::forward);

      // The closure's body was built at function scope, so Sema recorded no
      // capture for it: every local and parameter it reads but does not
      // declare is rebuilt inside the closure, where the reference registers
      // the capture. Collected from the body as it is now, after the hoist:
      // an array the hoister had to leave inside is declared by the closure,
      // and a rebuilt reference to it would capture it from a scope where it
      // does not exist.
      LambdaCaptures Free(*this);
      Free.collect(ForwardCompSuffix);
      Expr* Sweep =
          buildLambda(*this, m_Sema, m_DiffReq.Function->getBody(), [&] {
            for (Stmt* S : ForwardCompSuffix)
              addToCurrentBlock(S, direction::forward);
            // Each marker gets its own return; one shared node would have
            // several parents. Built here so that it is the closure's.
            patchEarlyReturnMarkers([&]() -> Stmt* {
              return m_Sema
                  .ActOnReturnStmt(noLoc, /*RetValExpr=*/nullptr,
                                   getCurrentScope())
                  .get();
            });
            Free.resolve(getCurrentBlock(direction::forward));
          });
      // Looked up and deduced, the way a push is built, so the call is the
      // one a hand-written `clad::forward_sweep(...)` resolves to.
      LookupResult SweepLR = LookupCladTapeMethod("forward_sweep");
      CXXScopeSpec CSS;
      CSS.Extend(m_Context, utils::GetCladNamespace(m_Sema), noLoc, noLoc);
      Expr* Callee = utils::BuildDeclarationNameExpr(m_Sema, CSS, SweepLR);
      Expr* SweepArgs[] = {Sweep};
      addToCurrentBlock(
          m_Sema
              .ActOnCallExpr(getCurrentScope(), Callee, noLoc, SweepArgs, noLoc)
              .get(),
          direction::forward);
      // The tail-return seed is the closure's last statement
      // (VisitReturnStmt), so it runs on fall-through only; the reverse
      // follows the call.
      keepFinalGlobals();
      for (Stmt* S : ReverseBody)
        for (Stmt* SS : cast<CompoundStmt>(S)->body())
          addToCurrentBlock(SS, direction::forward);
    }
    for (auto S = initsDiff.rbegin(), S_end = initsDiff.rend(); S != S_end; ++S)
      addToCurrentBlock(*S, direction::forward);
    // Add delete statements present in m_DeallocExprs to the current block.
    for (auto* S : m_DeallocExprs)
      if (auto* CS = dyn_cast<CompoundStmt>(S))
        for (Stmt* S : CS->body())
          addToCurrentBlock(S, direction::forward);
      else
        addToCurrentBlock(S, direction::forward);
    for (auto& [Global, Final] : FinalGlobals)
      addToCurrentBlock(
          BuildOp(BO_Assign, BuildDeclRef(Global), BuildDeclRef(Final)),
          direction::forward);

    // For early-return functions the epilogue was already folded into the
    // lambda (above) so it runs on every return path; emit it at the tail
    // only when there is no lambda.
    if (m_ExternalSource && !m_DiffReq.hasEarlyReturns())
      m_ExternalSource->ActOnEndOfDerivedFnBody();
  }

  StmtDiff ReverseModeVisitor::BuildThisExpr(QualType thisTy,
                                             bool isDerivedThis /*=false*/) {
    // Build `sizeof(T)`
    QualType recordTy = thisTy->getPointeeType();
    TypeSourceInfo* TSI = m_Context.getTrivialTypeSourceInfo(recordTy, noLoc);
    Expr* size = new (m_Context) UnaryExprOrTypeTraitExpr(
        UETT_SizeOf, TSI, clad_compat::getSizeType(m_Context), noLoc, noLoc);

    // Build `malloc(sizeof(T))`
    llvm::SmallVector<clang::Expr*, 1> param{size};
    Expr* init = GetFunctionCall("malloc", "", param);

    // Build `(T*)malloc(sizeof(T))`
    TypeSourceInfo* ptr_TSI = m_Context.getTrivialTypeSourceInfo(thisTy, noLoc);
    init = m_Sema.BuildCStyleCastExpr(noLoc, ptr_TSI, noLoc, init).get();

    // Build T* _this = (T*)malloc(sizeof(T));
    std::string name = isDerivedThis ? "_d_this" : "_this";
    VarDecl* thisDecl = BuildGlobalVarDecl(thisTy, name, init);
    addToCurrentBlock(BuildDeclStmt(thisDecl), direction::forward);

    param[0] = BuildDeclRef(thisDecl);
    Expr* setCall = nullptr;
    if (isDerivedThis) {
      // size already parents the malloc call above; clone for the memset.
      Expr* dest = BuildDeclRef(thisDecl);
      if (!thisTy->getPointeeType().isTriviallyCopyableType(m_Context)) {
        TypeSourceInfo* voidPtrTSI =
            m_Context.getTrivialTypeSourceInfo(m_Context.VoidPtrTy, noLoc);
        dest = m_Sema.BuildCStyleCastExpr(noLoc, voidPtrTSI, noLoc, dest).get();
      }
      llvm::SmallVector<Expr*, 3> args = {dest, getZeroInit(m_Context.IntTy),
                                          CloneNode(size)};
      setCall = GetFunctionCall("memset", "", args);
    } else
      setCall = GetFunctionCall("free", "", param);
    return {BuildDeclRef(thisDecl), setCall};
  }

  StmtDiff ReverseModeVisitor::VisitCXXTryStmt(const CXXTryStmt* TS) {
    // FIXME: Add support for try statements.
    diagUnsupported(TS);
    return StmtDiff();
  }

  StmtDiff ReverseModeVisitor::DifferentiateCtorInit(CXXCtorInitializer* CI,
                                                     Expr* thisExpr) {
    // If we're dealing with a delegating constructor or a
    // base initializer, we need to differentiate it as
    // ```
    // new (_this) ClassTy(args...);
    // ...
    // ClassTy::constructor_pullback(args..., _d_this, _d_args...);
    // ```
    if (!CI->isMemberInitializer()) {
      beginBlock(direction::reverse);
      Expr* dthisObj = BuildOp(UO_Deref, cloneThisExprDerivative());
      StmtDiff initDiff = Visit(CI->getInit(), dthisObj);
      // Build the placement new.
      Expr* initCall = nullptr;
      if (thisExpr) {
        QualType baseTy = utils::makeTypeReadable(
            m_Sema, CI->getTypeSourceInfo()->getType(), m_DiffReq.Function);
        TypeSourceInfo* baseTSI = m_Context.getTrivialTypeSourceInfo(baseTy);
        if (CI->isBaseInitializer()) {
          Expr* placementArg = thisExpr;
          // If a base initializer is used, we need to explicitly cast the
          // pointer to the base type. new (static_cast<BaseTy*>(derived_ptr))
          // BaseTy(args...); Note: `derived_ptr` might not be the same memory
          // address as after the cast, e.g. when having multiple inheritances.
          QualType ptrBaseTy = m_Context.getPointerType(baseTy);
          TypeSourceInfo* ptrTSI =
              m_Context.getTrivialTypeSourceInfo(ptrBaseTy);
          placementArg =
              m_Sema
                  .BuildCXXNamedCast(noLoc, tok::TokenKind::kw_static_cast,
                                     ptrTSI, thisExpr, noLoc, noLoc)
                  .get();
          initCall = utils::BuildCXXNewExpr(m_Sema, baseTy, nullptr,
                                            initDiff.getExpr(), baseTSI,
                                            {placementArg});
        } else if (CI->isDelegatingInitializer()) {
          // Placement-new into the malloc'd `_this` (paired with free(_this)),
          // as the base-initializer path above does. An allocating
          // `new ClassTy(args)` here would be freed with free() -- a mismatch.
          initCall =
              utils::BuildCXXNewExpr(m_Sema, baseTy, /*arraySize=*/nullptr,
                                     initDiff.getExpr(), baseTSI, {thisExpr});
        }
      }
      CompoundStmt* block = endBlock(direction::reverse);
      std::reverse(block->body_begin(), block->body_end());
      return {initCall, nullptr, block};
    }
    llvm::StringRef fieldName = CI->getMember()->getName();
    Expr* memberDiff = utils::BuildMemberExpr(
        m_Sema, getCurrentScope(), cloneThisExprDerivative(), fieldName);

    beginBlock(direction::reverse);
    QualType memberTy = CI->getMember()->getType();
    if (memberTy->isRealType()) {
      Stmt* assign_zero = BuildOp(BO_Assign, CloneNode(memberDiff),
                                  getZeroInit(memberDiff->getType()));
      addToCurrentBlock(assign_zero, direction::reverse);
    }
    // A reference member is bound rather than given a value. The adjoint
    // object is built the same way, so its member already refers to the
    // adjoint of what this one refers to, and nothing flows back here.
    StmtDiff initDiff = Visit(
        CI->getInit(), memberTy->isReferenceType() ? nullptr : memberDiff);
    addToCurrentBlock(initDiff.getStmt_dx(), direction::reverse);
    Stmt* init = nullptr;
    Stmt* initDx = nullptr;
    if (thisExpr) {
      Expr* member = utils::BuildMemberExpr(m_Sema, getCurrentScope(), thisExpr,
                                            fieldName);
      // initDiff's forward/adjoint exprs may already be parented by the
      // constructor clone or the reverse sweep; clone so the member
      // assignments own distinct nodes.
      init = BuildOp(BO_Assign, member, CloneNode(initDiff.getExpr()));
      Expr* memberDx = utils::BuildMemberExpr(
          m_Sema, getCurrentScope(), cloneThisExprDerivative(), fieldName);
      if (!memberDx->getType()->isRealType())
        initDx = BuildOp(BO_Assign, memberDx, CloneNode(initDiff.getExpr_dx()));
    }
    return {init, initDx, endBlock(direction::reverse)};
  }

  StmtDiff ReverseModeVisitor::VisitCXXStdInitializerListExpr(
      const clang::CXXStdInitializerListExpr* ILE) {
    return Visit(ILE->getSubExpr(), dfdx());
  }

  StmtDiff
  ReverseModeVisitor::VisitArrayInitLoopExpr(const ArrayInitLoopExpr* AILE) {
    // Since ArrayInitLoopExpr is not possible to express with regular syntax,
    // we have to replicate it with loops.
    // The code we're differentiated is of the form
    // res = ArrayInitLoopExpr(arr[ArrayInitIndexExpr])
    // We have to replace ArrayInitIndexExpr with an actual index `i`
    // and wrap the code in a for loop to compute the derivative as follows:
    // for (int i = 0; i < N; ++i)
    //   _d_arr[i] += _d_res[i];
    ScopeRAII arrayInitScope(*this, Scope::DeclScope);
    VarDecl* idxDecl = BuildVarDecl(m_Context.UnsignedIntTy, "i",
                                    getZeroInit(m_Context.IntTy));
    // Push the index to the queue so that we can replace ArrayInitIndexExpr
    // when we encounter it.
    m_ArrayInitLoopIdx.push(idxDecl);
    Expr* idx = BuildDeclRef(idxDecl);
    // Build `_d_res[i]`
    Expr* diff = BuildArraySubscript(dfdx(), idx);
    beginBlock(direction::reverse);
    Visit(AILE->getSubExpr(), diff);
    Stmt* block = utils::unwrapIfSingleStmt(endBlock(direction::reverse));
    Stmt* loopDiff = BuildStandardForLoop(
        idxDecl, AILE->getArraySize().getZExtValue(), block);
    addToCurrentBlock(loopDiff, direction::reverse);
    // We cannot clone ArrayInitLoopExpr because it's not possible to express
    // with standard c++ syntax.
    return {};
  }

  StmtDiff
  ReverseModeVisitor::VisitArrayInitIndexExpr(const ArrayInitIndexExpr* AIIE) {
    VarDecl* idxDecl = m_ArrayInitLoopIdx.front();
    m_ArrayInitLoopIdx.pop();
    return {BuildDeclRef(idxDecl)};
  }

  StmtDiff
  ReverseModeVisitor::VisitOpaqueValueExpr(const OpaqueValueExpr* OVE) {
    return Visit(OVE->getSourceExpr(), dfdx());
  }

  StmtDiff ReverseModeVisitor::VisitStmt(const Stmt* S) {
    diagUnsupported(S);
    // Unknown stmt, just clone it.
    return StmtDiff(Clone(S));
  }

  StmtDiff ReverseModeVisitor::VisitAttributedStmt(const AttributedStmt* S) {
    const Stmt* SubStmt = utils::SkipLikelihoodHints(S);
    return SubStmt == S ? VisitStmt(S) : Visit(SubStmt);
  }

  StmtDiff ReverseModeVisitor::VisitCXXRewrittenBinaryOperator(
      const CXXRewrittenBinaryOperator* RBO) {
    // A comparison rewritten to operator<=> or operator== has no adjoint, as
    // a builtin comparison has none.
    return BuildOp(RBO->getOperator(), Visit(RBO->getLHS()).getExpr(),
                   Visit(RBO->getRHS()).getExpr());
  }

  StmtDiff
  ReverseModeVisitor::VisitCompoundLiteralExpr(const CompoundLiteralExpr* CLE) {
    StmtDiff result = Visit(CLE->getInitializer());
    ParsedType PT = ParsedType::make(CLE->getType());
    result.updateStmt(
        m_Sema.ActOnCompoundLiteral(noLoc, PT, noLoc, result.getExpr()).get());
    result.updateStmtDx(
        m_Sema.ActOnCompoundLiteral(noLoc, PT, noLoc, result.getExpr_dx())
            .get());
    return result;
  }

  // True when S always leaves the remaining statements of its enclosing
  // compound unexecuted (return / break / continue, or an if whose every
  // taken branch does).
  static bool stmtAlwaysExits(const Stmt* S) {
    if (!S)
      return false;
    if (isa<ReturnStmt>(S) || isa<BreakStmt>(S) || isa<ContinueStmt>(S))
      return true;
    if (const auto* CS = dyn_cast<CompoundStmt>(S)) {
      for (const Stmt* C : CS->body())
        if (stmtAlwaysExits(C))
          return true;
      return false;
    }
    if (const auto* IS = dyn_cast<IfStmt>(S))
      return stmtAlwaysExits(IS->getThen()) && stmtAlwaysExits(IS->getElse());
    return false;
  }

  // Appends the returns of S to Out, in the order they appear, but not those
  // of a lambda in it: they leave the lambda only.
  static void collectReturns(const Stmt* S,
                             llvm::SmallVectorImpl<const ReturnStmt*>& Out) {
    if (!S || isa<LambdaExpr>(S))
      return;
    if (const auto* RS = dyn_cast<ReturnStmt>(S)) {
      Out.push_back(RS);
      return;
    }
    for (const Stmt* C : S->children())
      collectReturns(C, Out);
  }

  // Appends the returns of S after which VisitCompoundStmt cannot gate the
  // rest of the block on the condition of S: those of S unless S is an `if`
  // and they are in a branch that always exits. After an S that always exits
  // nothing of the block runs at all.
  static void
  collectUngatedReturns(const Stmt* S,
                        llvm::SmallVectorImpl<const ReturnStmt*>& Out) {
    if (stmtAlwaysExits(S))
      return;
    if (const auto* If = dyn_cast<IfStmt>(S)) {
      if (!stmtAlwaysExits(If->getThen()))
        collectReturns(If->getThen(), Out);
      if (!stmtAlwaysExits(If->getElse()))
        collectReturns(If->getElse(), Out);
      return;
    }
    collectReturns(S, Out);
  }

  void ReverseModeVisitor::numberUngatedReturns(const Stmt* Body) {
    // Each block whose statements come after an ungated return, and these
    // returns. The body of a switch is left alone: its reverse is entered at
    // the case labels, which a guard around a statement would hide.
    struct Finder : RecursiveASTVisitor<Finder> {
      llvm::SmallPtrSet<const Stmt*, 4> SwitchBodies;
      llvm::SmallPtrSet<const ReturnStmt*, 4> Ungated;
      llvm::SmallPtrSetImpl<const CompoundStmt*>& Blocks;
      const ReturnStmt* Tail;
      Finder(llvm::SmallPtrSetImpl<const CompoundStmt*>& B, const ReturnStmt* T)
          : Blocks(B), Tail(T) {}
      static bool TraverseLambdaExpr(LambdaExpr*) { return true; }
      bool VisitSwitchStmt(SwitchStmt* SS) {
        SwitchBodies.insert(SS->getBody());
        return true;
      }
      bool VisitCompoundStmt(CompoundStmt* CS) {
        // The tail return has no reverse of its own to skip: its seed is the
        // last statement of the forward sweep.
        size_t N = CS->size();
        if (N && CS->body_back() == Tail)
          --N;
        if (N < 2 || SwitchBodies.count(CS))
          return true;
        llvm::SmallVector<const ReturnStmt*, 4> Rets;
        for (const Stmt* S : llvm::ArrayRef<Stmt*>(CS->body_begin(), N - 1))
          collectUngatedReturns(S, Rets);
        if (Rets.empty())
          return true;
        Blocks.insert(CS);
        Ungated.insert(Rets.begin(), Rets.end());
        return true;
      }
    } F(m_ReturnGuardedBlocks, m_DiffReq.getTailReturn());
    F.TraverseStmt(const_cast<Stmt*>(Body));
    if (F.Ungated.empty())
      return;
    // Numbered in the order they appear: a later statement of a block skips
    // its reverse when the return taken is numbered no higher than the last
    // ungated one before it.
    llvm::SmallVector<const ReturnStmt*, 8> All;
    collectReturns(Body, All);
    for (const ReturnStmt* RS : All)
      if (F.Ungated.count(RS))
        m_ReturnIds[RS] = m_ReturnIds.size() + 1;
    // Above every number: no return was taken.
    m_ReturnedAt = BuildGlobalVarDecl(
        m_Context.IntTy, "_returnedAt",
        ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context,
                                          m_ReturnIds.size() + 1));
    addToBlock(BuildDeclStmt(m_ReturnedAt), m_Globals);
  }

  StmtDiff ReverseModeVisitor::VisitCompoundStmt(const CompoundStmt* CS) {
    int scopeFlags = Scope::DeclScope;
    // If this is the outermost compound statement of the function,
    // propagate the function scope.
    if (getCurrentScope() == m_DerivativeFnScope)
      scopeFlags |= Scope::FnScope;
    ScopeRAII compoundScope(*this, scopeFlags);
    beginBlock(direction::forward);
    beginBlock(direction::reverse);
    // After `if (c) return; stmt;`, stmt does not run on the path that
    // returned. Its reverse must not either -- otherwise loop-iteration tapes
    // (restore_trackers, conds) are popped on an iteration that never pushed.
    // Several such exits accumulate: after `if (a) return; if (b) return;`,
    // later statements run only when `!a && !b`.
    Expr* skipRestWhen = nullptr;
    bool skipRestAlways = false;
    auto noteExitWhen = [&](Expr* exitWhen) {
      skipRestWhen = skipRestWhen
                         ? BuildOp(BinaryOperatorKind::BO_LOr,
                                   BuildParens(CloneNode(skipRestWhen)),
                                   BuildParens(CloneNode(exitWhen)))
                         : exitWhen;
    };
    // After `if (c) { if (d) return; }`, or a loop that returns, there is no
    // condition to gate on: the forward sweep records which return it took.
    // `lastUngated` is the number of the last such return so far.
    bool guardReturns = m_ReturnGuardedBlocks.count(CS);
    int lastUngated = 0;
    for (Stmt* S : CS->body()) {
      if (m_ExternalSource)
        m_ExternalSource->ActBeforeDifferentiatingStmtInVisitCompoundStmt();
      StmtDiff SDiff = DifferentiateSingleStmt(S);
      addToCurrentBlock(SDiff.getStmt(), direction::forward);
      Stmt* rev = SDiff.getStmt_dx();
      if (rev && skipRestAlways) {
        rev = nullptr;
      } else if (rev && skipRestWhen) {
        Expr* gate = BuildOp(clang::UnaryOperatorKind::UO_LNot,
                             BuildParens(CloneNode(skipRestWhen)));
        rev = clad_compat::IfStmt_Create(
            m_Context, noLoc, /*IsConstexpr=*/false, /*Init=*/nullptr,
            /*Var=*/nullptr, gate, noLoc, noLoc, rev, noLoc, /*Else=*/nullptr);
      }
      if (rev && lastUngated && !isa<NullStmt>(rev)) {
        Expr* reached = BuildOp(BO_LT,
                                ConstantFolder::synthesizeLiteral(
                                    m_Context.IntTy, m_Context, lastUngated),
                                BuildDeclRef(m_ReturnedAt));
        rev = clad_compat::IfStmt_Create(
            m_Context, noLoc, /*IsConstexpr=*/false, /*Init=*/nullptr,
            /*Var=*/nullptr, reached, noLoc, noLoc, rev, noLoc,
            /*Else=*/nullptr);
      }
      addToCurrentBlock(rev, direction::reverse);
      if (guardReturns) {
        llvm::SmallVector<const ReturnStmt*, 4> Rets;
        collectUngatedReturns(S, Rets);
        for (const ReturnStmt* RS : Rets)
          lastUngated = std::max(lastUngated, m_ReturnIds.lookup(RS));
      }

      if (!skipRestAlways) {
        if (const auto* If = dyn_cast<IfStmt>(S)) {
          bool thenExits = stmtAlwaysExits(If->getThen());
          bool elseExits = stmtAlwaysExits(If->getElse());
          Expr* cond = SDiff.getRevSweepAsExpr();
          if (thenExits && elseExits)
            skipRestAlways = true;
          else if (thenExits && cond)
            noteExitWhen(cond);
          else if (elseExits && cond)
            noteExitWhen(BuildOp(clang::UnaryOperatorKind::UO_LNot,
                                 BuildParens(CloneNode(cond))));
        }
      }

      if (m_ExternalSource)
        m_ExternalSource->ActAfterProcessingStmtInVisitCompoundStmt();
    }
    CompoundStmt* Forward = endBlock(direction::forward);
    CompoundStmt* Reverse = endBlock(direction::reverse);
    return StmtDiff(Forward, Reverse);
  }

  // Whether \p Cond is an &&, whose value VisitBinaryOperator stores.
  static bool isLogicalAnd(const Expr* Cond) {
    const auto* BO = dyn_cast<BinaryOperator>(Cond->IgnoreParenImpCasts());
    return BO && BO->getOpcode() == BO_LAnd;
  }

  StmtDiff ReverseModeVisitor::VisitIfStmt(const clang::IfStmt* If) {
    // Control scope of the IfStmt. E.g., in if (double x = ...) {...}, x goes
    // to this scope.
    ScopeRAII ifScope(*this, Scope::DeclScope | Scope::ControlScope);

    // Create a block "around" if statement, e.g:
    // {
    //   ...
    //  if (...) {...}
    // }
    beginBlock(direction::forward);
    beginBlock(direction::reverse);
    StmtDiff condDiff;
    // if the statement has an init, we process it
    if (If->hasInitStorage()) {
      StmtDiff initDiff = Visit(If->getInit());
      addToCurrentBlock(initDiff.getStmt(), direction::forward);
      addToCurrentBlock(initDiff.getStmt_dx(), direction::reverse);
    }
    // this ensures we can differentiate conditions that affect the derivatives
    // as well as declarations inside the condition:
    beginBlock(direction::reverse);
    if (const auto* condDeclStmt = If->getConditionVariableDeclStmt()) {
      condDiff = Visit(condDeclStmt);
      // A reverse_forw declares the variable where it was rather than
      // promoting it, and gives no expression for it: the condition is the
      // variable itself.
      auto Clone = m_DeclReplacements.find(If->getConditionVariable());
      if (!condDiff.getExpr() && Clone != m_DeclReplacements.end())
        condDiff = StmtDiff(BuildDeclRef(Clone->second));
    } else {
      condDiff = Visit(If->getCond());
    }
    CompoundStmt* RCS = endBlock(direction::reverse);
    if (!RCS->body_empty()) {
      std::reverse(
          RCS->body_begin(),
          RCS->body_end()); // it is reversed in the endBlock() but we don't
                            // actually need this, so we reverse it once again
      addToCurrentBlock(RCS, direction::reverse);
    }

    // Condition has to be stored as a "global" variable, to take the correct
    // branch in the reverse pass.
    // An && condition was stored where it was lowered.
    Expr* condDiffStored =
        isLogicalAnd(If->getCond())
            ? condDiff.getExpr()
            : GlobalStoreAndRef(condDiff.getExpr(), m_Context.BoolTy, "_cond",
                                /*force=*/false, m_DiffReq.hasEarlyReturns());
    // Convert cond to boolean condition.
    if (condDiffStored)
      condDiffStored =
          m_Sema
              .ActOnCondition(getCurrentScope(), noLoc, condDiffStored,
                              Sema::ConditionKind::Boolean)
              .get()
              .second;

    auto VisitBranch = [&](const Stmt* Branch) -> StmtDiff {
      if (!Branch)
        return {};
      if (isa<CompoundStmt>(Branch)) {
        StmtDiff BranchDiff = Visit(Branch);
        return BranchDiff;
      }
      beginBlock(direction::forward);
      if (m_ExternalSource)
        m_ExternalSource
            ->ActBeforeDifferentiatingSingleStmtBranchInVisitIfStmt();
      StmtDiff BranchDiff = DifferentiateSingleStmt(Branch, /*dfdS=*/nullptr);
      addToCurrentBlock(BranchDiff.getStmt(), direction::forward);

      if (m_ExternalSource)
        m_ExternalSource
            ->ActBeforeFinalizingVisitBranchSingleStmtInIfVisitStmt();

      Stmt* Forward = utils::unwrapIfSingleStmt(endBlock(direction::forward));
      if (!Forward)
        Forward = MakeCompoundStmt({});
      Stmt* Reverse = utils::unwrapIfSingleStmt(BranchDiff.getStmt_dx());
      return StmtDiff(Forward, Reverse);
    };

    StmtDiff thenDiff = VisitBranch(If->getThen());
    StmtDiff elseDiff = VisitBranch(If->getElse());
    // The stored condition reference (_condN) is consumed by the forward if,
    // the reverse if, and the returned reverse-sweep value. Insert a fresh
    // clone at each so the node is never parented more than once.
    Stmt* Forward = clad_compat::IfStmt_Create(
        m_Context, noLoc, If->isConstexpr(), /*Init=*/nullptr, /*Var=*/nullptr,
        CloneNode(condDiffStored), noLoc, noLoc, thenDiff.getStmt(), noLoc,
        elseDiff.getStmt());
    addToCurrentBlock(Forward, direction::forward);

    Stmt* Reverse = nullptr;
    // thenDiff.getStmt_dx() might be empty if TBR is on leadinf to a crash in
    // case of the braceless if.
    if (thenDiff.getStmt_dx())
      Reverse = clad_compat::IfStmt_Create(
          m_Context, noLoc, If->isConstexpr(), /*Init=*/nullptr,
          /*Var=*/nullptr, CloneNode(condDiffStored), noLoc, noLoc,
          thenDiff.getStmt_dx(), noLoc, elseDiff.getStmt_dx());
    else if (elseDiff.getStmt_dx())
      Reverse = clad_compat::IfStmt_Create(
          m_Context, noLoc, If->isConstexpr(), /*Init=*/nullptr,
          /*Var=*/nullptr,
          BuildOp(clang::UnaryOperatorKind::UO_LNot,
                  BuildParens(CloneNode(condDiffStored))),
          noLoc, noLoc, elseDiff.getStmt_dx(), noLoc, {});
    addToCurrentBlock(Reverse, direction::reverse);
    CompoundStmt* ForwardBlock = endBlock(direction::forward);
    CompoundStmt* ReverseBlock = endBlock(direction::reverse);
    return StmtDiff(utils::unwrapIfSingleStmt(ForwardBlock),
                    utils::unwrapIfSingleStmt(ReverseBlock),
                    /*valueForRevSweep=*/CloneNode(condDiffStored));
  }

  StmtDiff ReverseModeVisitor::VisitConditionalOperator(
      const clang::ConditionalOperator* CO) {
    beginBlock(direction::reverse);
    // The reverse of the condition, such as the pop of a stored &&, runs
    // after the reverse of the branches that read its value, in its own
    // order, as in VisitIfStmt.
    beginBlock(direction::reverse);
    StmtDiff condDiff = Visit(CO->getCond());
    CompoundStmt* condRev = endBlock(direction::reverse);
    if (!condRev->body_empty()) {
      std::reverse(condRev->body_begin(), condRev->body_end());
      addToCurrentBlock(condRev, direction::reverse);
    }
    addToCurrentBlock(condDiff.getStmt_dx(), direction::reverse);
    // Condition has to be stored as a "global" variable, to take the correct
    // branch in the reverse pass. Store it as bool -- a conditional operator's
    // condition is contextually converted to bool ([expr.cond]/1); storing the
    // raw operand would drop qualifiers, e.g. a `const char*` condition (as in
    // libstdc++'s basic_string(const char*) constructor) becomes an ill-formed
    // `char* _cond = <const char*>`.
    // A condition on parameters the function never writes, such as a null
    // check of an adjoint pointer, is re-evaluated instead of stored.
    Expr* condStored =
        m_DiffReq.readsOnlyUnwrittenParams(CO->getCond()) ||
                isLogicalAnd(CO->getCond())
            ? condDiff.getExpr()
            : GlobalStoreAndRef(condDiff.getExpr(), m_Context.BoolTy, "_cond",
                                /*force=*/false, m_DiffReq.hasEarlyReturns());
    // Convert cond to boolean condition.
    condStored = m_Sema
                     .ActOnCondition(getCurrentScope(), noLoc, condStored,
                                     Sema::ConditionKind::Boolean)
                     .get()
                     .second;

    auto* ifTrue = CO->getTrueExpr();
    auto* ifFalse = CO->getFalseExpr();

    auto VisitBranch =
        [&](const Expr* Branch,
            std::function<Expr*()> dfdx) -> std::pair<StmtDiff, StmtDiff> {
      ScopeRAII branchScope(*this, Scope::DeclScope);
      auto Result = DifferentiateSingleExpr(Branch, std::move(dfdx));
      StmtDiff BranchDiff = Result.first;
      StmtDiff ExprDiff = Result.second;
      Stmt* Forward = utils::unwrapIfSingleStmt(BranchDiff.getStmt());
      Stmt* Reverse = utils::unwrapIfSingleStmt(BranchDiff.getStmt_dx());
      return {StmtDiff(Forward, Reverse), ExprDiff};
    };

    StmtDiff ifTrueDiff;
    StmtDiff ifTrueExprDiff;
    StmtDiff ifFalseDiff;
    StmtDiff ifFalseExprDiff;

    // Both arms claim a shared seed lazily: only an arm whose reverse code
    // consumes it pulls, so a constant arm builds nothing and the seed is
    // parented once across the two arms.
    Expr* dfdxExpr = dfdx();
    VarDecl* seedDecl = nullptr;
    if (dfdxExpr && dfdxExpr->HasSideEffects(m_Context)) {
      seedDecl = BuildVarDecl(dfdxExpr->getType(), "_r", dfdxExpr);
      dfdxExpr = BuildDeclRef(seedDecl);
    }
    SeedClaim seed(*this, dfdxExpr);
    bool seedUsed = false;
    auto seedThunk = [&seed, &seedUsed]() -> Expr* {
      seedUsed = static_cast<bool>(seed);
      return seed ? seed.claim() : nullptr;
    };
    std::tie(ifTrueDiff, ifTrueExprDiff) = VisitBranch(ifTrue, seedThunk);
    std::tie(ifFalseDiff, ifFalseExprDiff) = VisitBranch(ifFalse, seedThunk);

    // Clone the stored condition inside, after the empty-branch check, so an
    // if that is never built (e.g. a conditional operator whose branches have
    // no reverse sweep) does not orphan a clone of the condition.
    auto BuildIf = [&](Expr* Cond, Stmt* Then, Stmt* Else) -> Stmt* {
      if (!Then && !Else)
        return nullptr;
      if (!Then)
        Then = m_Sema.ActOnNullStmt(noLoc).get();
      return clad_compat::IfStmt_Create(m_Context, noLoc, false, nullptr,
                                        nullptr, CloneNode(Cond), noLoc, noLoc,
                                        Then, noLoc, Else);
    };

    // A fresh clone of the stored condition per consumer (forward if, reverse
    // if, and each conditional operator) so it is never parented twice.
    Stmt* Forward =
        BuildIf(condStored, ifTrueDiff.getStmt(), ifFalseDiff.getStmt());
    Stmt* Reverse =
        BuildIf(condStored, ifTrueDiff.getStmt_dx(), ifFalseDiff.getStmt_dx());
    if (Forward)
      addToCurrentBlock(Forward, direction::forward);
    if (Reverse)
      addToCurrentBlock(Reverse, direction::reverse);
    // Added after the if: a reverse block is emitted back to front.
    if (seedDecl && seedUsed)
      addToCurrentBlock(BuildDeclStmt(seedDecl), direction::reverse);

    Expr* condExpr =
        m_Sema
            .ActOnConditionalOp(noLoc, noLoc, CloneNode(condStored),
                                ifTrueExprDiff.getExpr(),
                                ifFalseExprDiff.getExpr())
            .get();
    // If result is a glvalue, we should keep it as it can potentially be
    // assigned as in (c ? a : b) = x;
    bool isPtr = CO->getType()->isPointerType();
    bool isAssignable = CO->isModifiableLvalue(m_Context) == Expr::MLV_Valid;
    Expr* ResultRef = nullptr;
    if ((isPtr || isAssignable) && ifTrueExprDiff.getExpr_dx() &&
        ifFalseExprDiff.getExpr_dx()) {
      ResultRef = m_Sema
                      .ActOnConditionalOp(noLoc, noLoc, CloneNode(condStored),
                                          ifTrueExprDiff.getExpr_dx(),
                                          ifFalseExprDiff.getExpr_dx())
                      .get();
      if (isAssignable &&
          ResultRef->isModifiableLvalue(m_Context) != Expr::MLV_Valid)
        ResultRef = nullptr;
    }
    Stmt* revBlock = utils::unwrapIfSingleStmt(endBlock(direction::reverse));
    addToCurrentBlock(revBlock, direction::reverse);
    return StmtDiff(condExpr, ResultRef);
  }

  StmtDiff
  ReverseModeVisitor::VisitCXXForRangeStmt(const CXXForRangeStmt* FRS) {
    beginBlock(direction::reverse);
    LoopCounter loopCounter(*this);
    ScopeRAII rangeScope(*this, Scope::DeclScope | Scope::ControlScope |
                                    Scope::BreakScope | Scope::ContinueScope);

    const Stmt* Init = FRS->getInit();
    StmtDiff VisitInit = Init ? DifferentiateSingleStmt(Init) : StmtDiff{};
    addToCurrentBlock(VisitInit.getStmt());

    const auto* RangeDecl = cast<VarDecl>(FRS->getRangeStmt()->getSingleDecl());
    const auto* BeginDecl = cast<VarDecl>(FRS->getBeginStmt()->getSingleDecl());
    DeclDiff<VarDecl> VisitRange =
        DifferentiateVarDecl(RangeDecl, /*keepLocal=*/true);
    DeclDiff<VarDecl> VisitBegin =
        DifferentiateVarDecl(BeginDecl, /*keepLocal=*/true);

    llvm::SaveAndRestore<Expr*> SaveCurrentBreakFlagExpr(
        m_CurrentBreakFlagExpr);
    m_CurrentBreakFlagExpr = nullptr;
    // DifferentiateLoopBody owns the break/continue handler. Registering a
    // second handler here records two cases for one early return and nests
    // duplicate labels in the same reverse switch.
    const VarDecl* LoopVD = FRS->getLoopVariable();

    // Whether an enclosing loop runs this one more than once and tapes what
    // changes from one of its iterations to the next.
    bool inTapedLoop = isInsideLoop();
    Stmt* restoreEnd = nullptr;
    // The range and its iterators are rebuilt in the reverse sweep rather
    // than taped, so nothing declared for them is stored per iteration.
    LoopScope Loop(*this);
    Loop.Tapes = false;

    beginBlock(direction::reverse);
    // Create all declarations needed.
    DeclRefExpr* beginDeclRef = BuildDeclRef(VisitBegin.getDecl());
    Expr* d_beginDeclRef = buildAdjoint(m_Variables[beginDeclRef->getDecl()]);
    addToCurrentBlock(BuildDeclStmt(VisitRange.getDecl()));
    if (VisitRange.getDecl_dx())
      addToCurrentBlock(BuildDeclStmt(VisitRange.getDecl_dx()));
    addToCurrentBlock(BuildDeclStmt(VisitBegin.getDecl()));
    // The reverse sweep decrements the adjoint iterator, but its loop is a
    // sibling of the forward one -- for a nested loop no block encloses both
    // short of the function body. Hoist the declaration to function scope so
    // both sweeps name the same object, and keep the initialization here,
    // where the adjoint range it reads is in scope.
    if (VarDecl* DBegin = VisitBegin.getDecl_dx()) {
      Expr* Init = DBegin->getInit();
      DBegin->setInit(inTapedLoop ? getZeroInit(DBegin->getType()) : nullptr);
      addToBlock(BuildDeclStmt(DBegin), m_Globals);
      // Each run of this loop leaves the adjoint iterator at the end of the
      // range, where its reverse sweep starts. When an enclosing loop runs it
      // again, the next run starts the iterator over, so the end the earlier
      // run left has to be put back once this run's reverse sweep is done.
      if (Init && inTapedLoop) {
        llvm::SaveAndRestore<bool> SaveTapes(Loop.Tapes, true);
        StmtDiff StoreEnd = StoreAndRestore(BuildDeclRef(DBegin));
        addToCurrentBlock(StoreEnd.getStmt());
        restoreEnd = StoreEnd.getStmt_dx();
      }
      if (Init)
        addToCurrentBlock(BuildOp(BO_Assign, BuildDeclRef(DBegin), Init));
    }

    const auto* EndDecl = cast<VarDecl>(FRS->getEndStmt()->getSingleDecl());
    QualType endType = CloneType(EndDecl->getType());
    std::string endName = EndDecl->getNameAsString();
    Expr* endInit = Visit(EndDecl->getInit()).getExpr();
    VarDecl* endVarDecl =
        BuildGlobalVarDecl(endType, endName, endInit, /*DirectInit=*/false);
    addToCurrentBlock(BuildDeclStmt(endVarDecl));
    DeclRefExpr* endExpr = BuildDeclRef(endVarDecl);
    Expr* incBegin = BuildOp(UO_PreInc, beginDeclRef);

    beginBlock(direction::forward);
    DeclDiff<VarDecl> LoopVDDiff = DifferentiateVarDecl(LoopVD);
    Stmt* adjLoopVDAddAssign =
        utils::unwrapIfSingleStmt(endBlock(direction::forward));

    // From here the statements are the loop's own, one set per iteration.
    Loop.Tapes = true;

    // beginDeclRef and d_beginDeclRef are each reused across the increment,
    // decrement, condition and deref below; clone at the later uses so the
    // iterator references are not shared.
    Expr* d_incBegin = BuildOp(UO_PreInc, d_beginDeclRef);
    Expr* d_decBegin = BuildOp(UO_PostDec, CloneNode(d_beginDeclRef));
    Expr* forwardCond = BuildOp(BO_NE, CloneNode(beginDeclRef), endExpr);
    const Stmt* body = FRS->getBody();
    llvm::SaveAndRestore<llvm::SmallVector<Expr*, 4>> SaveLoopAdjointIterators(
        m_LoopAdjointIterators);
    m_LoopAdjointIterators.push_back(d_beginDeclRef);
    StmtDiff bodyDiff =
        DifferentiateLoopBody(body, loopCounter, nullptr, nullptr,
                              /*isForLoop=*/true, FRS->getForLoc());

    StmtDiff storeLoop = StoreAndRestore(BuildDeclRef(LoopVDDiff.getDecl()));

    StmtDiff storeAdjLoop;
    if (LoopVDDiff.getDecl_dx())
      storeAdjLoop = StoreAndRestore(BuildDeclRef(LoopVDDiff.getDecl_dx()));
    // The reverse sweep restores the loop variable and its adjoint from the
    // tape, but it does so from a sibling block of the forward loop. Declare
    // both at function scope so the restore names the same object; each is
    // zero-initialized, so nothing in the initializer needs the loop's scope.
    if (LoopVDDiff.getDecl_dx())
      addToBlock(BuildDeclStmt(LoopVDDiff.getDecl_dx()), m_Globals);
    Expr* loopInit = LoopVDDiff.getDecl()->getInit();
    SetDeclInit(LoopVDDiff.getDecl(),
                getZeroInit(LoopVDDiff.getDecl()->getType()));
    if (LoopVDDiff.getDecl())
      addToBlock(BuildDeclStmt(LoopVDDiff.getDecl()), m_Globals);
    Expr* assignLoop =
        BuildOp(BO_Assign, BuildDeclRef(LoopVDDiff.getDecl()), loopInit);

    Expr* d_LoopVD = nullptr;
    if (!LoopVD->getType()->isReferenceType() && LoopVDDiff.getDecl_dx()) {
      d_LoopVD = BuildDeclRef(LoopVDDiff.getDecl_dx());
      adjLoopVDAddAssign = BuildOp(
          BO_Assign, d_LoopVD, BuildOp(UO_Deref, CloneNode(d_beginDeclRef)));
    }

    beginBlock(direction::forward);
    addToCurrentBlock(adjLoopVDAddAssign);
    addToCurrentBlock(assignLoop);
    addToCurrentBlock(storeLoop.getStmt());
    addToCurrentBlock(storeAdjLoop.getStmt());
    CompoundStmt* LoopVDForwardDiff = endBlock(direction::forward);
    CompoundStmt* bodyForward = utils::PrependAndCreateCompoundStmt(
        m_Sema.getASTContext(), bodyDiff.getStmt(), LoopVDForwardDiff);

    beginBlock(direction::forward);
    addToCurrentBlock(d_decBegin);
    addToCurrentBlock(storeLoop.getStmt_dx());
    addToCurrentBlock(storeAdjLoop.getStmt_dx());
    CompoundStmt* LoopVDReverseDiff = endBlock(direction::forward);
    CompoundStmt* bodyReverse = utils::PrependAndCreateCompoundStmt(
        m_Sema.getASTContext(), bodyDiff.getStmt_dx(), LoopVDReverseDiff);

    Expr* inc = incBegin;
    if (d_incBegin)
      inc = BuildOp(BO_Comma, incBegin, d_incBegin);
    Stmt* Forward = new (m_Context) ForStmt(
        m_Context, /*Init=*/nullptr, forwardCond, /*CondVar=*/nullptr, inc,
        bodyForward, FRS->getForLoc(), FRS->getBeginLoc(), FRS->getEndLoc());
    Expr* counterCondition =
        loopCounter.getCounterConditionResult().get().second;
    Expr* counterDecrement = loopCounter.getCounterDecrement();

    Stmt* Reverse = bodyReverse;
    addToCurrentBlock(Reverse, direction::reverse);
    Reverse = endBlock(direction::reverse);

    Reverse = new (m_Context)
        ForStmt(m_Context, /*Init=*/nullptr, counterCondition,
                /*CondVar=*/nullptr, counterDecrement, Reverse,
                FRS->getForLoc(), FRS->getBeginLoc(), FRS->getEndLoc());
    // The reverse block runs bottom-up: the restore follows the loop.
    addToCurrentBlock(VisitInit.getStmt_dx(), direction::reverse);
    addToCurrentBlock(restoreEnd, direction::reverse);
    addToCurrentBlock(Reverse, direction::reverse);
    Reverse = endBlock(direction::reverse);

    return {utils::unwrapIfSingleStmt(Forward),
            utils::unwrapIfSingleStmt(Reverse)};
  }

  ReverseModeVisitor::CountedLoopCode
  ReverseModeVisitor::BuildCountedLoop(const LoopFacts& F) {
    // Nothing is decided here: whether the loop is counted, and whether its
    // bounds hold still across the sweeps, was settled once for the whole
    // primal. What is left is building the count, which needs Sema and the
    // scope this visitor is standing in.
    CountedLoopCode CL;
    if (!F || !F.BoundsAreStable)
      return CL;
    const VarDecl* indVar = F.IndVar;
    const Expr* init = F.Init;
    const Expr* bound = F.Bound;
    const bool inclusive = F.Inclusive;

    // The count is `bound - init`, one more when the bound is inclusive, and
    // zero when the loop body never runs. Guarding on the same comparison the
    // loop itself uses keeps the two in step; without it an empty loop would
    // wrap the subtraction around and iterate the reverse sweep forever.
    // The induction variable steps once per iteration within its own type, so
    // the count fits that type's unsigned counterpart.
    QualType sizeTy = CL.CountType = utils::getSpellableType(
        utils::getUnsignedType(indVar->getType(), m_Context), m_Derivative,
        m_Context);
    // A count the analysis knows -- the common `i < 3` -- is spelled out;
    // arithmetic over literals would say the same thing longer.
    if (F.Count >= 0) {
      CL.TripCount =
          ConstantFolder::synthesizeLiteral(sizeTy, m_Context, F.Count);
      CL.IndVarEnd = ConstantFolder::synthesizeLiteral(
          indVar->getType(), m_Context, F.Start + F.Count);
      return CL;
    }
    // clang returned llvm::Optional here before 16, and the two spell the
    // same thing differently.
    clad_compat::llvm_Optional<llvm::APSInt> initVal =
        init->getIntegerConstantExpr(m_Context);
    static constexpr unsigned MaxCountBits = 62;

    auto toSize = [&](const Expr* E) {
      // A cast binds tighter than the arithmetic it may contain, so a compound
      // operand needs parentheses to print back as what it is.
      Expr* operand = Clone(E);
      if (!isa<DeclRefExpr>(operand) && !isa<ParenExpr>(operand) &&
          !isa<IntegerLiteral>(operand))
        operand = BuildParens(operand);
      return m_Sema
          .BuildCStyleCastExpr(
              noLoc, m_Context.getTrivialTypeSourceInfo(sizeTy), noLoc, operand)
          .get();
    };
    // Casting both sides before subtracting keeps a negative init exact: the
    // wrapped values differ by the same amount the originals do.
    Expr* count = toSize(bound);
    if (initVal && initVal->isNonNegative() &&
        initVal->getActiveBits() <= MaxCountBits) {
      // A constant start folds into the inclusive bound's extra iteration,
      // rather than emitting the two of them as `- 1 + 1`.
      int64_t offset =
          static_cast<int64_t>(initVal->getZExtValue()) - (inclusive ? 1 : 0);
      if (offset)
        count = BuildOp(
            offset > 0 ? BO_Sub : BO_Add, count,
            ConstantFolder::synthesizeLiteral(
                sizeTy, m_Context, /*val=*/offset > 0 ? offset : -offset));
    } else {
      count = BuildOp(BO_Sub, count, toSize(init));
      if (inclusive)
        count = BuildOp(BO_Add, count,
                        ConstantFolder::synthesizeLiteral(sizeTy, m_Context,
                                                          /*val=*/1));
    }
    auto guard = [&](Expr* ran, Expr* didNot) {
      Expr* runs =
          BuildOp(inclusive ? BO_GE : BO_GT, Clone(bound), Clone(init));
      return m_Sema.ActOnConditionalOp(noLoc, noLoc, runs, ran, didNot).get();
    };
    CL.TripCount =
        guard(BuildParens(count),
              ConstantFolder::synthesizeLiteral(sizeTy, m_Context, /*val=*/0));
    // Where the index is left: at the bound, one past it when the bound is
    // inclusive, and untouched when the loop body never ran.
    Expr* end = Clone(bound);
    if (inclusive)
      end = BuildOp(BO_Add, end,
                    ConstantFolder::synthesizeLiteral(indVar->getType(),
                                                      m_Context,
                                                      /*val=*/1));
    CL.IndVarEnd = guard(end, Clone(init));
    return CL;
  }

  StmtDiff ReverseModeVisitor::VisitForStmt(const ForStmt* FS) {
    beginBlock(direction::reverse);
    const LoopFacts& CLF = m_DiffReq.getLoopFacts(FS);
    CountedLoopCode CL = BuildCountedLoop(CLF);
    LoopCounter loopCounter(*this, CL.TripCount, CL.CountType);
    ScopeRAII forScope(*this, Scope::DeclScope | Scope::ControlScope |
                                  Scope::BreakScope | Scope::ContinueScope);
    llvm::SaveAndRestore<Expr*> SaveCurrentBreakFlagExpr(
        m_CurrentBreakFlagExpr);
    m_CurrentBreakFlagExpr = nullptr;
    llvm::SaveAndRestore<llvm::SmallVector<Expr*, 4>> SaveLoopAdjointIterators(
        m_LoopAdjointIterators);
    m_LoopAdjointIterators.push_back(nullptr);
    const Stmt* init = FS->getInit();
    if (m_ExternalSource)
      m_ExternalSource->ActBeforeDifferentiatingLoopInitStmt();
    // Promoting a loop-local declaration to function scope makes the forward
    // sweep save whatever the name held before, so that the reverse sweep can
    // put it back. A loop that declares its own index and whose reverse sets
    // that index on entry needs neither: the value saved is one no statement
    // can observe. Only a nested loop saves it at all -- an outermost one is
    // already at function-body level.
    bool unsavedIndex = CL.TripCount && CLF.OwnsIndVar && isInsideLoop();
    StmtDiff initResult;
    {
      // Read far below in DifferentiateVarDeclStmt, which nothing else can
      // hand it to; scoped so it cannot outlive the one statement it is about.
      llvm::SaveAndRestore<const VarDecl*> SaveUnsaved(m_UnsavedLoopIndex);
      if (unsavedIndex)
        m_UnsavedLoopIndex = CLF.IndVar;
      initResult = init ? DifferentiateSingleStmt(init) : StmtDiff{};
    }

    // The loop the statements below sit in.
    LoopScope Loop(*this);
    Loop.Tapes = true;
    Loop.Facts = &CLF;
    // A count the analysis knows lets a store in the body take an array
    // slot at the loop's index (see MakeCladTapeFor).
    if (CLF.Count >= 0) {
      auto Clone = m_DeclReplacements.find(CLF.IndVar);
      if (Clone != m_DeclReplacements.end())
        Loop.Index = Clone->second;
    }
    StmtDiff condVarRes;
    VarDecl* condVarClone = nullptr;
    if (FS->getConditionVariable()) {
      condVarRes = DifferentiateSingleStmt(FS->getConditionVariableDeclStmt());
      if (isa<DeclStmt>(condVarRes.getStmt())) {
        Decl* decl = cast<DeclStmt>(condVarRes.getStmt())->getSingleDecl();
        condVarClone = cast<VarDecl>(decl);
      }
    }

    // but it is not generally true, e.g. for (...; (x = y); ...)...
    StmtDiff condDiff;
    StmtDiff condExprDiff;
    if (FS->getCond())
      std::tie(condDiff, condExprDiff) = DifferentiateSingleExpr(FS->getCond());

    // Differentiate the increment expression of the for loop
    StmtDiff incDiff;
    if (const Expr* inc = FS->getInc()) {
      // The increment steps the index between storing a value and reading it
      // back, so a slot at the index would not be found again: what it stores
      // goes on a tape.
      llvm::SaveAndRestore<VarDecl*> NoSlots(Loop.Index, nullptr);
      // incExprDiff.getExpr() is the reconstructed expression,
      // incDiff.getStmt() a block with all the intermediate statements used to
      // reconstruct it on the forward pass, incDiff.getStmt_dx() is the reverse
      // pass block.
      StmtDiff incExprDiff;
      std::tie(incDiff, incExprDiff) = DifferentiateSingleExpr(inc);
      // If any additional statements were created, join them with comas.
      auto CommaJoin = [this](Expr* Acc, Stmt* S) {
        Expr* E = cast<Expr>(S);
        return BuildOp(BO_Comma, E, BuildParens(Acc));
      };
      auto* Additional = cast<CompoundStmt>(incDiff.getStmt());
      incDiff.updateStmt(std::accumulate(Additional->body_rbegin(),
                                         Additional->body_rend(),
                                         incExprDiff.getExpr(), CommaJoin));
    }

    const Stmt* body = FS->getBody();
    VarDecl* completed = nullptr;
    if ((condDiff.getStmt_dx() || incDiff.getStmt_dx()) &&
        m_DiffReq.hasEarlyReturns()) {
      llvm::SmallVector<const ReturnStmt*, 4> returns;
      collectReturns(body, returns);
      if (!returns.empty()) {
        completed = BuildGlobalVarDecl(m_Context.BoolTy, "_loopCompleted",
                                       getZeroInit(m_Context.BoolTy));
        addToBlock(BuildDeclStmt(completed), m_Globals);
        m_CurrentBreakFlagExpr = BuildDeclRef(completed);
      }
    }
    StmtDiff BodyDiff;
    {
      // Only this loop's own facts apply inside it: an inner loop the analysis
      // did not count sums nothing, and hides what the loops around it sum.
      // For the body alone, so that what the reverse sweep builds afterwards
      // reads no accumulator of this loop.
      llvm::SaveAndRestore<LoopScope*> SumHere(Loop.Sums,
                                               CLF.IndVar ? &Loop : nullptr);
      BodyDiff = DifferentiateLoopBody(
          body, loopCounter, condVarRes.getStmt_dx(), incDiff.getStmt_dx(),
          /*isForLoop=*/true, FS->getForLoc());
    }
    // A slot is read back by the index, so the reverse sweep steps it back
    // in every iteration, ahead of the body that reads it. The increment's
    // own reverse already does so when something to be restored reads the
    // index; only the other case needs the step here.
    if (Loop.UsesSlots && !m_DiffReq.shouldBeRecorded(CLF.Step->getSubExpr())) {
      auto Dec = CLF.Step->getOpcode() == UO_PostInc ? UO_PostDec : UO_PreDec;
      BodyDiff.updateStmtDx(utils::PrependAndCreateCompoundStmt(
          m_Context, BodyDiff.getStmt_dx(),
          BuildOp(Dec, BuildDeclRef(Loop.Index))));
    }
    /// FIXME: This part in necessary to replace local variables inside loops
    /// with function globals and replace initializations with assignments.
    /// This is a temporary measure to avoid the bug that arises from
    /// overwriting local variables on different loop passes.
    Expr* forwardCond = condExprDiff.getExpr();
    /// If there is a declaration in the condition, `cond` will be
    /// a DeclRefExpr of the declared variable. There is no point in
    /// inserting it since condVarRes.getExpr() represents an assignment with
    /// that variable on the LHS.
    /// e.g. for condition `int x = y`,
    /// condVarRes.getExpr() will represent `x = y`
    if (condVarRes.getExpr() != nullptr && isa<Expr>(condVarRes.getExpr()))
      forwardCond = cast<Expr>(condVarRes.getExpr());

    Stmt* breakStmt =
        clad_compat::ActOnBreakStmt(m_Sema, noLoc, getCurrentScope()).get();

    if (Stmt* condDiffUnwrap = utils::unwrapIfSingleStmt(condDiff.getStmt())) {
      /// This part adds the forward pass of loop condition stmt in the body
      /// In this first loop condition diff stmts execute then loop condition
      /// is checked if and loop is terminated.
      beginBlock();
      addToCurrentBlock(condDiffUnwrap);

      Stmt* IfStmt = clad_compat::IfStmt_Create(
          /*Ctx=*/m_Context, /*IL=*/noLoc, /*IsConstexpr=*/false,
          /*Init=*/nullptr, /*Var=*/nullptr,
          /*Cond=*/
          BuildOp(clang::UnaryOperatorKind::UO_LNot, BuildParens(forwardCond)),
          /*LPL=*/noLoc, /*RPL=*/noLoc,
          /*Then=*/breakStmt,
          /*EL=*/noLoc,
          /*Else=*/nullptr);
      forwardCond = nullptr;
      addToCurrentBlock(IfStmt);

      Stmt* forwardCondStmts = endBlock();
      BodyDiff.updateStmt(utils::PrependAndCreateCompoundStmt(
          m_Context, BodyDiff.getStmt(), forwardCondStmts));
    }

    Stmt* Forward = new (m_Context)
        ForStmt(m_Context, initResult.getStmt(), forwardCond, condVarClone,
                incDiff.getExpr(), BodyDiff.getStmt(), noLoc, noLoc, noLoc);

    // Create a condition testing counter for being zero, and its decrement.
    // To match the number of iterations in the forward pass, the reverse loop
    // will look like: for(; Counter; Counter--) ...
    Expr*
        CounterCondition = loopCounter.getCounterConditionResult().get().second;
    Expr* CounterDecrement = loopCounter.getCounterDecrement();

    if (completed) {
      auto setCompleted = [&](bool value) {
        return BuildOp(BO_Assign, BuildDeclRef(completed),
                       ConstantFolder::synthesizeLiteral(m_Context.BoolTy,
                                                         m_Context, value));
      };
      Forward =
          MakeCompoundStmt({setCompleted(false), Forward, setCompleted(true)});
      // A return can skip the increment and condition only on the first
      // reverse iteration of the last invocation of this loop.
      CounterDecrement =
          BuildOp(BO_Comma, CounterDecrement, setCompleted(true));
    }

    if (condDiff.getStmt_dx()) {
      /// This part adds the reverse pass of loop condition stmt in the body
      beginBlock(direction::reverse);
      Stmt* RevIfStmt = clad_compat::IfStmt_Create(
          /*Ctx=*/m_Context, /*IL=*/noLoc, /*IsConstexpr=*/false,
          /*Init=*/nullptr, /*Var=*/nullptr,
          /*Cond=*/BuildOp(clang::UnaryOperatorKind::UO_LNot, CounterCondition),
          /*LPL=*/noLoc, /*RPL=*/noLoc,
          /*Then=*/Clone(breakStmt),
          /*EL=*/noLoc,
          /*Else=*/nullptr);
      addToCurrentBlock(RevIfStmt, direction::reverse);

      if (m_CurrentBreakFlagExpr) {
        // CounterCondition was already consumed by the RevIfStmt above; clone
        // it so the two guards do not share the negated condition.
        Expr* loopBreakFlagCond = BuildOp(
            BinaryOperatorKind::BO_LOr,
            BuildOp(UnaryOperatorKind::UO_LNot, CloneNode(CounterCondition)),
            BuildParens(CloneNode(m_CurrentBreakFlagExpr)));
        auto* RevIfStmt = clad_compat::IfStmt_Create(
            m_Context, noLoc, false, nullptr, nullptr, loopBreakFlagCond, noLoc,
            noLoc, condDiff.getStmt_dx(), noLoc, nullptr);
        addToCurrentBlock(RevIfStmt, direction::reverse);
      } else {
        addToCurrentBlock(condDiff.getStmt_dx(), direction::reverse);
      }
      CounterCondition = nullptr;
      Stmt* revPassCondStmts = endBlock(direction::reverse);
      BodyDiff.updateStmtDx(utils::PrependAndCreateCompoundStmt(
          m_Context, BodyDiff.getStmt_dx(), revPassCondStmts));
    }

    Stmt* revInit = nullptr;
    if (loopCounter.getNumRevIterations())
      revInit = BuildDeclStmt(loopCounter.getNumRevIterations());
    else if (loopCounter.isRecomputed()) {
      Expr* revInitExpr = loopCounter.getCounterInit();
      if (unsavedIndex) {
        // Seed the index with what the forward loop left in it, so the
        // per-iteration step-back below walks it to where the loop started.
        auto it = m_DeclReplacements.find(CLF.IndVar);
        assert(it != m_DeclReplacements.end() && "index must be remapped");
        revInitExpr =
            BuildOp(BO_Comma,
                    BuildOp(BO_Assign, BuildDeclRef(it->second), CL.IndVarEnd),
                    revInitExpr);
      }
      revInit = revInitExpr;
    }
    Stmt* Reverse = nullptr;
    if (BodyDiff.getStmt_dx())
      Reverse = new (m_Context)
          ForStmt(m_Context, revInit, CounterCondition, nullptr,
                  CounterDecrement, BodyDiff.getStmt_dx(), noLoc, noLoc, noLoc);

    addToCurrentBlock(initResult.getStmt_dx(), direction::reverse);
    // A reduced adjoint sums in its register across the reverse loop and
    // reaches memory once after it. The reverse block is assembled back to
    // front, so the flush goes in first and the declaration last.
    for (const LoopScope::Accumulator& A : Loop.Accumulators)
      addToCurrentBlock(BuildOp(BO_AddAssign, A.Target, BuildDeclRef(A.Acc)),
                        direction::reverse);
    addToCurrentBlock(Reverse, direction::reverse);
    for (const LoopScope::Accumulator& A : Loop.Accumulators)
      addToCurrentBlock(BuildDeclStmt(A.Acc), direction::reverse);
    Reverse = endBlock(direction::reverse);

    return {utils::unwrapIfSingleStmt(Forward),
            utils::unwrapIfSingleStmt(Reverse)};
  }

  StmtDiff
  ReverseModeVisitor::VisitCXXDefaultArgExpr(const CXXDefaultArgExpr* DE) {
    return Visit(DE->getExpr(), dfdx());
  }

  StmtDiff
  ReverseModeVisitor::VisitCXXBoolLiteralExpr(const CXXBoolLiteralExpr* BL) {
    return Clone(BL);
  }

  StmtDiff
  ReverseModeVisitor::VisitCharacterLiteral(const CharacterLiteral* CL) {
    return Clone(CL);
  }

  StmtDiff ReverseModeVisitor::VisitConstantExpr(const ConstantExpr* CE) {
    // A constant, such as the condition of an `if constexpr`, whose discarded
    // branch is not in the instantiation: its derivative is 0.
    return StmtDiff(Clone(CE), getZeroInit(CE->getType()));
  }

  StmtDiff ReverseModeVisitor::VisitStringLiteral(const StringLiteral* SL) {
    return StmtDiff(
        Clone(SL),
        StringLiteral::Create(m_Context, "", SL->getKind(), SL->isPascal(),
                              utils::getNonConstType(SL->getType(), m_Sema),
                              GenLoc()));
  }

  StmtDiff ReverseModeVisitor::VisitCXXNullPtrLiteralExpr(
      const CXXNullPtrLiteralExpr* NPE) {
    return StmtDiff(Clone(NPE), m_Sema.ActOnCXXNullPtrLiteral(noLoc).get());
  }

  StmtDiff ReverseModeVisitor::VisitReturnStmt(const ReturnStmt* RS) {
    // A void function seeds nothing. Its tail return falls through into the
    // reverse sweep; an early one leaves the forward sweep like any other.
    if (m_DiffReq->getReturnType()->isVoidType()) {
      if (RS == m_DiffReq.getTailReturn() || !m_DiffReq.hasEarlyReturns())
        return {nullptr, nullptr};
      return markEarlyReturn(RS, m_Sema.ActOnNullStmt(noLoc).get());
    }
    // Initially, df/df = 1.
    const Expr* value = RS->getRetValue();
    QualType type = value->getType();
    Expr* dfdf = nullptr;
    // m_Pullback.back() is a single template node shared by every return in the
    // function; each return needs its own seed subtree, because once a seed is
    // parented raw a template shared across returns would acquire two parents.
    // The literal seed (df/df = 1) is re-synthesized fresh rather than cloned,
    // so no intermediate clone is orphaned when the seed is dropped; other
    // seeds (e.g. a pullback parameter reference) are cloned.
    if (!m_Pullback.empty()) {
      Expr* pullback = m_Pullback.back();
      if (const auto* IL = dyn_cast<IntegerLiteral>(pullback))
        dfdf = ConstantFolder::synthesizeLiteral(IL->getType(), m_Context,
                                                 IL->getValue().getZExtValue());
      else
        dfdf = CloneNode(pullback);
    }
    if (dfdf && (isa<FloatingLiteral>(dfdf) || isa<IntegerLiteral>(dfdf)) &&
        type->isScalarType()) {
      ExprResult tmp = dfdf;
      dfdf = m_Sema
                 .ImpCastExprToType(tmp.get(), type,
                                    m_Sema.PrepareScalarCast(tmp, type))
                 .get();
    }
    auto ReturnResult = DifferentiateSingleExpr(value, dfdf);
    StmtDiff ReturnDiff = ReturnResult.first;
    StmtDiff ExprDiff = ReturnResult.second;
    Stmt* Reverse = ReturnDiff.getStmt_dx();
    for (Stmt* S : cast<CompoundStmt>(ReturnDiff.getStmt())->body())
      addToCurrentBlock(S, direction::forward);

    // FIXME: When the return type of a function is a class, ExprDiff.getExpr()
    // returns nullptr, which is a bug. For the time being, the only use case of
    // a return type being class is in pushforwards. Hence a special case has
    // been made to to not do the StoreAndRef operation when return type is
    // ValueAndPushforward.
    if (!utils::IsCladValueAndPushforwardType(type)) {
      if (m_ExternalSource)
        m_ExternalSource->ActBeforeFinalizingVisitReturnStmt(ExprDiff);
    }

    // If this return stmt is the last stmt in the function body, the forward
    // sweep falls through into the reverse sweep without needing any jump or
    // call. When there are also early returns, however, the master reverse is
    // reached from the natural and the early-return paths alike; applying this
    // tail seed inside it would double-apply it on every early-return path.
    // Emit it into the forward sweep instead -- it is the last statement
    // visited, so it lands on the fall-through path, at the end of the
    // forward-sweep closure (see DifferentiateWithClad).
    if (RS == m_DiffReq.getTailReturn()) {
      if (m_DiffReq.hasEarlyReturns()) {
        addToCurrentBlock(Reverse, direction::forward);
        return {nullptr, nullptr};
      }
      return {nullptr, Reverse};
    }

    // Early return. The adjoint-seed Reverse goes to the current reverse
    // block unwrapped -- the cond-tape gating in the surrounding reverse loop
    // selects this seed only on the iteration whose forward push corresponded
    // to this return -- and a NullStmt marker goes in the forward direction.
    // Finalization (DifferentiateWithClad) replaces every marker with a
    // return from the forward-sweep closure.
    if (!Reverse)
      Reverse = m_Sema.ActOnNullStmt(noLoc).get();
    return markEarlyReturn(RS, Reverse);
  }

  Stmt* ReverseModeVisitor::markEarlyReturn(const ReturnStmt* RS,
                                            Stmt* Reverse) {
    // A return inside a switch case terminates that case's fall-through group,
    // exactly like a break. Close the group so the reverse switch enters only
    // this case's adjoint; the entry label must precede the adjoint it guards.
    if (!m_BreakContStmtHandlers.empty() &&
        GetActiveBreakContStmtHandler()->m_IsInvokedBySwitchStmt)
      addToCurrentBlock(CloseReverseSwitchCaseGroup(*GetActiveSwitchStmtInfo()),
                        direction::reverse);
    // A return mid-iteration must record a control-flow-tape case, same as
    // continue. Otherwise a loop that also has break/continue still pops the
    // size_t tape in reverse, but this iteration never pushed (the fallthrough
    // push lives at the end of the body, which the return skipped).
    for (BreakContStmtHandler& H : m_BreakContStmtHandlers) {
      // Only a loop that breaks or continues records which way an iteration
      // left; the return is then one more way.
      if (H.m_IsInvokedBySwitchStmt ||
          !m_DiffReq.hasBreakOrContinue(H.m_LoopBody))
        continue;
      addToCurrentBlock(H.GetNextCFCaseStmt(), direction::reverse);
      addToCurrentBlock(H.CreateCFTapePushExprToCurrentCase(),
                        direction::forward);
    }
    addToCurrentBlock(Reverse, direction::reverse);
    for (Expr* It : m_LoopAdjointIterators)
      if (It)
        addToCurrentBlock(BuildOp(UO_PreInc, CloneNode(It)),
                          direction::forward);
    // Record the return for the statements after it (VisitCompoundStmt), and
    // forget it once the reverse sweep reaches it: an earlier iteration of a
    // loop around it did not take it.
    if (int Id = m_ReturnIds.lookup(RS)) {
      auto setReturnedAt = [&](int V) {
        return BuildOp(
            BO_Assign, BuildDeclRef(m_ReturnedAt),
            ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context, V));
      };
      addToCurrentBlock(setReturnedAt(Id), direction::forward);
      addToCurrentBlock(setReturnedAt(m_ReturnIds.size() + 1),
                        direction::reverse);
    }

    Stmt* marker = m_Sema.ActOnNullStmt(noLoc).get();
    m_EarlyReturnMarkers.insert(marker);
    return marker;
  }

  void ReverseModeVisitor::patchEarlyReturnMarkers(
      llvm::function_ref<Stmt*()> MakeReplacement) {
    // Replace each marker with what MakeReplacement builds, a return from the
    // forward-sweep closure. Each site gets its own node; sharing one across
    // would give it several parents and break the single-parent AST
    // invariant. We mutate via the child-iterator pattern used by
    // PlaceholderReplacer; Stmt::children() returns a writable range of Stmt*&.
    class Patcher : public RecursiveASTVisitor<Patcher> {
    public:
      const llvm::SmallPtrSetImpl<Stmt*>* Markers;
      llvm::function_ref<Stmt*()> Make;
      Patcher(const llvm::SmallPtrSetImpl<Stmt*>* M,
              llvm::function_ref<Stmt*()> Mk)
          : Markers(M), Make(Mk) {}
      bool VisitStmt(Stmt* S) {
        for (Stmt*& Child : S->children())
          if (Child && Markers->count(Child))
            Child = Make();
        return true;
      }
    };
    Patcher P(&m_EarlyReturnMarkers, MakeReplacement);
    Stmts& Block = getCurrentBlock(direction::forward);
    for (Stmt*& S : Block)
      if (m_EarlyReturnMarkers.count(S))
        S = MakeReplacement();
      else
        P.TraverseStmt(S);
  }

  StmtDiff ReverseModeVisitor::VisitParenExpr(const ParenExpr* PE) {
    StmtDiff subStmtDiff = Visit(PE->getSubExpr(), dfdx());
    return StmtDiff(BuildParens(subStmtDiff.getExpr()),
                    BuildParens(subStmtDiff.getExpr_dx()),
                    BuildParens(subStmtDiff.getRevSweepAsExpr()));
  }

  StmtDiff ReverseModeVisitor::VisitInitListExpr(const InitListExpr* ILE) {
    QualType ILEType = ILE->getType();
    llvm::SmallVector<Expr*, 16> clonedExprs(ILE->getNumInits());
    llvm::SmallVector<Expr*, 16> exprsDiff(ILE->getNumInits());
    for (unsigned i = 0, e = ILE->getNumInits(); i < e; i++) {
      Expr* I =
          ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context, i);
      Expr* elemDfDx = dfdx();
      if (dfdx()) {
        // dfdx() is the aggregate adjoint reused as the base for every element;
        // clone it so each element access owns its base.
        if (ILEType->isArrayType()) {
          elemDfDx = BuildArraySubscript(CloneNode(dfdx()), I);
        } else if (ILEType->isRecordType()) {
          // An aggregate initializes its bases first, then its fields.
          const auto* RD = ILEType->getAsCXXRecordDecl();
          unsigned numBases = RD->getNumBases();
          if (i < numBases) {
            QualType baseTy = m_Context.getLValueReferenceType(
                (RD->bases_begin() + i)->getType());
            elemDfDx = m_Sema
                           .BuildCXXNamedCast(
                               noLoc, tok::TokenKind::kw_static_cast,
                               m_Context.getTrivialTypeSourceInfo(baseTy),
                               CloneNode(dfdx()), noLoc, noLoc)
                           .get();
          } else {
            auto field_iterator = RD->field_begin();
            std::advance(field_iterator, i - numBases);
            // A reference field of the adjoint refers to the adjoint of what
            // this one refers to, so nothing flows back through it.
            if ((*field_iterator)->getType()->isReferenceType())
              elemDfDx = nullptr;
            else
              elemDfDx = utils::BuildMemberExpr(m_Sema, getCurrentScope(),
                                                CloneNode(dfdx()),
                                                (*field_iterator)->getName());
          }
        }
      }
      // A reference field bound to a temporary refers to an object no
      // variable names, so the temporary is given an adjoint of its own, for
      // the adjoint's field to refer to and to flow back from.
      Expr* tempAdjoint = nullptr;
      if (dfdx() && ILEType->isRecordType() &&
          isa<MaterializeTemporaryExpr>(ILE->getInit(i)->IgnoreParens())) {
        QualType tempTy = ILE->getInit(i)->getType().getUnqualifiedType();
        VarDecl* tempAdjointVD =
            BuildGlobalVarDecl(tempTy, "_d_tmp", getZeroInit(tempTy));
        addToBlock(BuildDeclStmt(tempAdjointVD), m_Globals);
        tempAdjoint = BuildDeclRef(tempAdjointVD);
        elemDfDx = CloneNode(tempAdjoint);
      }
      StmtDiff elemDiff = Visit(ILE->getInit(i), elemDfDx);
      if (tempAdjoint)
        elemDiff = StmtDiff(elemDiff.getExpr(), tempAdjoint);
      clonedExprs[i] = elemDiff.getExpr();
      if (elemDiff.getExpr_dx())
        exprsDiff[i] = elemDiff.getExpr_dx();
      else
        exprsDiff[i] = getZeroInit(ILE->getInit(i)->getType());
    }

    Expr* clonedILE = BuildInitList(clonedExprs);
    Expr* ILEDiff = BuildInitList(exprsDiff);
    return StmtDiff(clonedILE, ILEDiff);
  }

  Expr* ReverseModeVisitor::BuildDiffIncrement(Expr* E) {
    if (!dfdx() || !E || !E->getType()->isRealType())
      return nullptr;
    Expr* base = E;
    if (auto* UO = dyn_cast<UnaryOperator>(E))
      base = UO->getSubExpr()->IgnoreImpCasts();
    // dfdx() is the top-of-stack adjoint seed, a node shared by every leaf it
    // reaches (e.g. `_d_a += dfdx` and `_d_b += dfdx` for `a + b`). dfdx()
    // hands the seed out raw the first time and clones it on reuse, so each
    // increment owns its subtree without orphaning an eager clone of the seed.
    if (shouldUseCudaAtomicOps(base))
      return BuildCallToCudaAtomicAdd(E, dfdx());
    return BuildOp(BO_AddAssign, E, dfdx());
  }

  Expr* ReverseModeVisitor::LoopScope::accumulatorFor(const Expr* Base,
                                                      Expr* Target) {
    // What the sum may be kept in is this end's business: a type `+` accepts,
    // and not one whose adjoint CUDA would have updated atomically.
    if (!Sums || !m_V.dfdx() || !Target->getType()->isRealType() ||
        m_V.shouldUseCudaAtomicOps(Target))
      return nullptr;
    const LoopFacts::AdjointReduction* Fact = Sums->Facts->reductionFor(Base);
    if (!Fact)
      return nullptr;
    for (const Accumulator& A : Sums->Accumulators)
      if (A.Fact == Fact)
        return m_V.BuildDeclRef(A.Acc);
    // The analysis vouched for every subscript of Base in this body taking the
    // same index, so the first one met is the one added to.
    QualType Ty = Target->getType();
    VarDecl* Acc = m_V.BuildVarDecl(Ty, "_acc", m_V.getZeroInit(Ty));
    Sums->Accumulators.push_back({Fact, Acc, m_V.CloneNode(Target)});
    return m_V.BuildDeclRef(Acc);
  }

  StmtDiff
  ReverseModeVisitor::VisitArraySubscriptExpr(const ArraySubscriptExpr* ASE) {
    auto ASI = SplitArraySubscript(ASE);
    const Expr* Base = ASI.first;
    const auto& Indices = ASI.second;
    StmtDiff BaseDiff = Visit(Base);
    llvm::SmallVector<Expr*, 4> clonedIndices(Indices.size());
    llvm::SmallVector<Expr*, 4> reverseIndices(Indices.size());
    for (std::size_t i = 0; i < Indices.size(); i++) {
      // FIXME: Remove redundant indices vectors.
      StmtDiff IdxDiff = Visit(Indices[i]);
      clonedIndices[i] = Clone(IdxDiff.getExpr());
      reverseIndices[i] = IdxDiff.getRevSweepAsExpr();
    }
    auto* cloned = BuildArraySubscript(BaseDiff.getExpr(), clonedIndices);
    // Clone the base: it is already consumed by `cloned` above.
    auto* valueForRevSweep =
        BuildArraySubscript(CloneNode(BaseDiff.getExpr()), reverseIndices);
    Expr* target = BaseDiff.getExpr_dx();
    if (!target)
      return cloned;
    Expr* result = nullptr;
    // Create the target[idx] expression. reverseIndices are consumed by
    // valueForRevSweep above, so clone them for this subscript.
    llvm::SmallVector<Expr*, 4> resultIndices(reverseIndices.size());
    std::transform(reverseIndices.begin(), reverseIndices.end(),
                   resultIndices.begin(),
                   [this](Expr* E) { return CloneNode(E); });
    result = BuildArraySubscript(target, resultIndices);
    // Create the (target += dfdx) statement. result is also returned as the
    // adjoint below, so clone it for the increment to avoid sharing.
    Expr* incTarget = m_CurrentLoop && Indices.size() == 1
                          ? m_CurrentLoop->accumulatorFor(Base, result)
                          : nullptr;
    if (!incTarget)
      incTarget = CloneNode(result);
    if (Expr* add_assign = BuildDiffIncrement(incTarget))
      addToCurrentBlock(add_assign, direction::reverse);
    if (m_ExternalSource)
      m_ExternalSource->ActAfterProcessingArraySubscriptExpr(valueForRevSweep);
    return StmtDiff(cloned, result, valueForRevSweep);
  }

  StmtDiff ReverseModeVisitor::VisitDeclRefExpr(const DeclRefExpr* DRE) {
    // A structured binding names part of the variable it decomposes, or the
    // variable a tuple-like type introduces for it: differentiate what it
    // stands for, `_bind.a` or `a`.
    if (const auto* BD = dyn_cast<BindingDecl>(DRE->getDecl()))
      return Visit(BD->getBinding(), dfdx());
    // Resolve the remapped primal decl. Every reverse-mode param/local clone is
    // registered in m_DeclReplacements, so for those leaves the decl is a plain
    // map probe and the forward value can be built lazily (BuildDeclRef) -- it
    // is constructed only if a consumer reads it, avoiding an orphaned
    // Clone(DRE). References the map does not cover (globals, functions, decls
    // outside the function) fall back to the eager remapping clone.
    VarDecl* VD = nullptr;
    StmtDiff::In primal;
    if (const auto* OrigVD = dyn_cast<VarDecl>(DRE->getDecl())) {
      auto rit = m_DeclReplacements.find(OrigVD);
      if (rit != m_DeclReplacements.end()) {
        VD = rit->second;
        // Ref-type variables that became function-global are pointers; the
        // forward value dereferences them (their inits cannot be hoisted).
        bool needDeref = OrigVD->getType()->isReferenceType() &&
                         VD->getType()->isPointerType();
        clad_compat::NestedNameSpecifierTy NNS = DRE->getQualifier();
        SourceLocation Loc = DRE->getLocation();
        primal = LazyBuild([this, VD, needDeref, NNS, Loc]() -> Stmt* {
          // Construct the forward value directly (BuildDeclRef, not a
          // clone+remap), keeping DRE's source location, which diagnostics key
          // on. Runs only if a consumer reads the forward value.
          auto* E = BuildDeclRef(VD, clad_compat::hasQualifier(NNS)
                                         ? NNS
                                         : clad_compat::nullNNS());
          E->setLocation(Loc);
          if (needDeref)
            return BuildOp(UnaryOperatorKind::UO_Deref, E);
          return static_cast<Expr*>(E);
        });
      }
    }
    Expr* clonedDRE = nullptr;
    if (!VD) {
      clonedDRE = Clone(DRE);
      VD = dyn_cast<VarDecl>(cast<DeclRefExpr>(clonedDRE)->getDecl());
      // This case happens when ref-type variables have to become function
      // global. Ref-type declarations cannot be moved to the function global
      // scope because they can't be separated from their inits.
      if (VD && DRE->getDecl()->getType()->isReferenceType() &&
          VD->getType()->isPointerType())
        clonedDRE = BuildOp(UO_Deref, clonedDRE);
      primal = clonedDRE;
    }
    // Check if referenced Decl was "replaced" with another identifier inside
    // the derivative
    if (VD) {
      // Check DeclRefExpr is a reference to an independent variable.
      auto it = m_Variables.find(VD);
      if (it == std::end(m_Variables)) {
        if (VD->isFileVarDecl() && !VD->getType().isConstQualified()) {
          // VD is a global variable, attempt to find its adjoint.
          llvm::StringRef Name = VD->getName();
          std::string CleanName = Name.ltrim('_').str();
          std::string nameDiff_str = "_d_" + CleanName;
          DeclarationName nameDiff = &m_Context.Idents.get(nameDiff_str);
          DeclContext* DC = VD->getDeclContext();
          LookupResult result(m_Sema, nameDiff, noLoc,
                              Sema::LookupOrdinaryName);
          m_Sema.LookupQualifiedName(result, DC);
          // If not found, consider non-differentiable.
          if (result.empty())
            return StmtDiff(primal);
          // Found, return a reference
          Expr* foundExpr =
              utils::BuildDeclarationNameExpr(m_Sema, CXXScopeSpec{}, result);
          it = m_Variables.emplace(VD, adjointInfoFrom(foundExpr)).first;
          // On the start of computing every derivative, we have to reset the
          // global adjoint to zero in case it was used by another gradient.
          // An array cannot be assigned, so zero it element by element.
          if (m_DiffReq.Mode == DiffMode::reverse) {
            if (foundExpr->getType()->isArrayType()) {
              Expr* adjoint = Clone(foundExpr);
              addToBlock(GetCladZeroInit(adjoint), m_Globals);
            } else
              addToBlock(BuildOp(BO_Assign, Clone(foundExpr),
                                 getZeroInit(foundExpr->getType())),
                         m_Globals);
          }
        } else
          // Is not an independent variable, ignored.
          return StmtDiff(primal);
      }

      const AdjointInfo& A = it->second;
      if (!A.Decl)
        return StmtDiff(primal);

      // Emit the (_d_param[idx] += dfdx) statement with a freshly rebuilt
      // adjoint reference -- but only when a seed is present, since without one
      // BuildDiffIncrement returns null and the node would be orphaned.
      if (hasDfdx())
        if (Expr* add_assign = BuildDiffIncrement(buildAdjoint(A, DRE)))
          addToCurrentBlock(add_assign, direction::reverse);
      // The adjoint (getExpr_dx, e.g. *_d_x) is read only by parents that
      // propagate a subexpression's derivative -- a conditional, a paren, an
      // array-subscript base; a terminal product-rule leaf, having already
      // emitted its own increment above, never reads it. Defer the rebuild so
      // those terminal leaves allocate nothing, while a consumer materializes a
      // distinct node (no sharing). The reverse-sweep value defaults to it.
      return StmtDiff(primal, std::function<clang::Stmt*()>([this, A, DRE] {
                        return buildAdjoint(A, DRE);
                      }));
    }

    return StmtDiff(primal);
  }

  StmtDiff ReverseModeVisitor::VisitIntegerLiteral(const IntegerLiteral* IL) {
    auto* Constant0 =
        ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context, 0);
    // The forward value (also the reverse-sweep default) is a copy of the
    // literal, needed only if a parent reads it; clone it lazily so a leaf no
    // parent reads allocates nothing. The derivative of a constant is 0.
    return StmtDiff(LazyClone(IL), Constant0);
  }

  StmtDiff ReverseModeVisitor::VisitFloatingLiteral(const FloatingLiteral* FL) {
    return StmtDiff(LazyClone(FL), getZeroInit(FL->getType()));
  }

  static bool isNAT(QualType T) {
    T = utils::GetValueType(T);
    if (const auto* RT = T->getAs<RecordType>()) {
      const RecordDecl* RD = RT->getDecl();
      if (RD->getNameAsString() == "__nat")
        return true;
    }
    return false;
  }

  StmtDiff ReverseModeVisitor::DifferentiateCallArg(
      const Expr* arg, const ParmVarDecl* param,
      llvm::SmallVectorImpl<clang::Stmt*>& PreCallStmts, bool isNonDiff,
      bool isCUDAKernel, llvm::SmallVectorImpl<clang::Stmt*>* PostCallStmts,
      bool calleeRestores) {
    // Constructors inside arguments do not directly initialize a variable,
    // even when the enclosing call does.
    llvm::SaveAndRestore<bool> saveTrackVarDecl(m_TrackVarDeclConstructor,
                                                false);
    StmtDiff result;
    StmtDiff argDiff{};
    // FIXME: We handle parameters with default values by setting them
    // explicitly. However, some of them have private types and cannot be set.
    // For this reason, we ignore std::__nat. We need to come up with a
    // general solution.
    if (isNAT(arg->getType()))
      return {};

    if (clad::utils::hasNonDifferentiableAttribute(arg))
      isNonDiff = true;
    // We do not need to create result arg for arguments passed by reference
    // because the derivatives of arguments passed by reference are directly
    // modified by the derived callee function.
    if (utils::IsReferenceOrPointerArg(arg) || isNonDiff) {
      argDiff = Visit(arg);
      result.updateStmtDx(argDiff.getExpr_dx());
    } else {
      // Create temporary variables corresponding to derivative of each
      // argument, so that they can be referred to when arguments is visited.
      // Variables will be initialized later after arguments is visited. This
      // is done to reduce cloning complexity and only clone once. The type is
      // same as the call expression as it is the type used to declare the
      // _gradX array
      QualType dArgTy =
          utils::getNonConstType(CloneType(arg->getType()), m_Sema);
      Expr* init = getStdInitListSizeExpr(arg);
      bool shouldCopyInitialize = false;
      if (!init) {
        if (const CXXRecordDecl* CRD = dArgTy->getAsCXXRecordDecl())
          shouldCopyInitialize = utils::isCopyable(CRD);
        // Temporarily initialize the object with `*nullptr` to avoid
        // a potential error because of non-existing default constructor.
        if (shouldCopyInitialize) {
          QualType ptrType =
              m_Context.getPointerType(dArgTy.getUnqualifiedType());
          Expr* dummy = getZeroInit(ptrType);
          init = BuildOp(UO_Deref, dummy);
        }
      }
      if (!init)
        init = getZeroInit(dArgTy);
      QualType ReadableTy =
          utils::makeTypeReadable(m_Sema, dArgTy, m_DiffReq.Function);
      VarDecl* dArgDecl = BuildVarDecl(ReadableTy, "_r", init);
      PreCallStmts.push_back(BuildDeclStmt(dArgDecl));
      DeclRefExpr* dArgRef = BuildDeclRef(dArgDecl);
      if (isCUDAKernel) {
        // Create variables to be allocated and initialized on the device, and
        // then be passed to the kernel pullback.
        //
        // These need to be pointers because cudaMalloc expects a
        // pointer-to-pointer as an arg.
        // The memory addresses they point to are initialized to zero through
        // cudaMemset.
        // After the pullback call, their values will be copied back to the
        // corresponding _r variables on the host and the device variables
        // will be freed.
        //
        // Example of the generated code:
        //
        // double _r0 = 0;
        // double* _r1 = nullptr;
        // cudaMalloc(&_r1, sizeof(double));
        // cudaMemset(_r1, 0, 8);
        // kernel_pullback<<<...>>>(..., _r1);
        // cudaMemcpy(&_r0, _r1, 8, cudaMemcpyDeviceToHost);
        // cudaFree(_r1);

        // Create a literal for the size of the type
        Expr* sizeLiteral = ConstantFolder::synthesizeLiteral(
            m_Context.IntTy, m_Context, m_Context.getTypeSize(dArgTy) / 8);
        dArgTy = m_Context.getPointerType(dArgTy);
        VarDecl* dArgDeclCUDA = BuildVarDecl(dArgTy, "_r", getZeroInit(dArgTy));

        // Create the cudaMemcpyDeviceToHost argument
        LookupResult deviceToHostResult =
            utils::LookupQualifiedName("cudaMemcpyDeviceToHost", m_Sema);
        if (deviceToHostResult.empty()) {
          SourceLocation L = arg->getBeginLoc();
          diag(DiagnosticsEngine::Error, L,
               "'cudaMemcpyDeviceToHost' not found and cannot create call to"
               "'cudaMemcpy'; creating kernel pullback aborted")
              << L;
          return Visit(arg);
        }
        CXXScopeSpec SS;
        Expr* deviceToHostExpr =
            utils::BuildDeclarationNameExpr(m_Sema, SS, deviceToHostResult);

        // Add calls to cudaMalloc, cudaMemset, cudaMemcpy, and cudaFree
        PreCallStmts.push_back(BuildDeclStmt(dArgDeclCUDA));
        Expr* refOp = BuildOp(UO_AddrOf, BuildDeclRef(dArgDeclCUDA));
        // sizeLiteral is consumed by three separate calls; clone it for the
        // second and third so each owns its node.
        llvm::SmallVector<Expr*, 3> mallocArgs = {refOp, sizeLiteral};
        PreCallStmts.push_back(GetFunctionCall("cudaMalloc", "", mallocArgs));
        llvm::SmallVector<Expr*, 3> memsetArgs = {BuildDeclRef(dArgDeclCUDA),
                                                  getZeroInit(m_Context.IntTy),
                                                  CloneNode(sizeLiteral)};
        PreCallStmts.push_back(GetFunctionCall("cudaMemset", "", memsetArgs));
        llvm::SmallVector<Expr*, 4> cudaMemcpyArgs = {
            BuildOp(UO_AddrOf, dArgRef), BuildDeclRef(dArgDeclCUDA),
            CloneNode(sizeLiteral), deviceToHostExpr};
        addToCurrentBlock(GetFunctionCall("cudaMemcpy", "", cudaMemcpyArgs),
                          direction::reverse);
        llvm::SmallVector<Expr*, 3> freeArgs = {BuildDeclRef(dArgDeclCUDA)};
        addToCurrentBlock(GetFunctionCall("cudaFree", "", freeArgs),
                          direction::reverse);

        // Update arg to be passed to pullback call
        dArgRef = BuildDeclRef(dArgDeclCUDA);
      }
      result.updateStmtDx(dArgRef);
      if (arg->getType()->isIntegerType() &&
          isa<MemberExpr>(arg->IgnoreParenImpCasts()))
        argDiff = Visit(arg);
      else
        // Visit using uninitialized reference.
        argDiff = Visit(arg, BuildDeclRef(dArgDecl));
      if (shouldCopyInitialize) {
        if (Expr* dInit = argDiff.getExpr_dx())
          SetDeclInit(dArgDecl, dInit);
        else
          SetDeclInit(dArgDecl, getZeroInit(dArgTy));
      }
    }
    // An argument that writes something, such as `a[i++]` or `x + i++`, has
    // to be evaluated once, though the call, the stores around it and its
    // pullback each use it. The planner lists its writes. A number passed by
    // value: keep it. Passed by reference, keep the addresses of the object
    // and its adjoint, taken through their reverse-sweep forms, which read the
    // state from before the writes; then make the writes, once.
    if (const auto* writes = isNonDiff ? nullptr : m_DiffReq.argWrites(arg)) {
      auto keepAddress = [this](Expr* E) {
        llvm::SmallVector<Expr*, 1> args{E};
        Expr* address = GetFunctionCall("clad_addressof", "", args);
        return BuildOp(UO_Deref, GlobalStoreAndRef(address, address->getType(),
                                                   "_t", /*force=*/true));
      };
      if (param->getType()->isReferenceType()) {
        Expr* object = keepAddress(argDiff.getRevSweepAsExpr());
        if (Expr* adjoint = argDiff.getExpr_dx()) {
          Expr* kept = keepAddress(adjoint);
          argDiff.updateStmtDx(kept);
          result.updateStmtDx(CloneNode(kept));
        }
        for (const Expr* write : *writes)
          addToCurrentBlock(Clone(write), direction::forward);
        argDiff.updateStmt(object);
      } else
        argDiff.updateStmt(
            GlobalStoreAndRef(argDiff.getExpr(), "_t", /*force=*/true));
    }
    // The adjoint can also initialize a reverse-sweep argument temporary.
    // Give the reverse-forward argument its own expression tree.
    if (argDiff.getExpr_dx())
      result.updateRevSweep(CloneNode(argDiff.getExpr_dx()));
    else
      result.updateRevSweep(BuildZeroAdjoint(
          argDiff.getExpr(), arg->getType(), [this, &argDiff](Expr* value) {
            // Both sweeps can need the primal. Store glvalues by address to
            // preserve identity, and let GlobalStoreAndRef handle loop tapes.
            if (value->isGLValue()) {
              value = StoreAndRef(
                  value, m_Context.getReferenceQualifiedType(value),
                  direction::forward, "_ref", /*forceDeclCreation=*/true);
              llvm::SmallVector<Expr*, 1> args{value};
              Expr* address = GetFunctionCall("clad_addressof", "", args);
              value = BuildOp(UO_Deref,
                              GlobalStoreAndRef(address, address->getType(),
                                                "_t", /*force=*/true));
            } else
              value = GlobalStoreAndRef(value, "_t", /*force=*/true);
            argDiff.updateStmt(value);
            return value;
          }));
    if (isNonDiff)
      result.updateStmtDx(nullptr);
    QualType paramTy = param->getType();
    // For pullback args, take '&' of the adjoint unless the parameter is
    // already a pointer/array. Strip only rvalue references so Args&& in
    // std::thread (e.g. double*&&) is treated as a pointer, while double*&
    // still gets an extra '&' (double**).
    QualType paramValueTy = paramTy;
    if (paramTy->isRValueReferenceType())
      paramValueTy = paramTy.getNonReferenceType();
    if (Expr* adjointArg = result.getExpr_dx()) {
      // An argument of an opaque (non-differentiable) type carries no adjoint,
      // so its adjoint expression has void type. Taking its address for the
      // pullback (`&<void>`) is ill-formed, so drop it rather than thread it
      // through.
      if (adjointArg->getType()->isVoidType())
        result.updateStmtDx(nullptr);
      else if (!(isNonDiff || utils::isArrayOrPointerType(paramValueTy) ||
                 isCUDAKernel))
        result.updateStmtDx(
            BuildOp(UO_AddrOf, adjointArg, m_DiffReq->getLocation()));
    }

    // If a function returns an object by value, there
    // are an implicit move constructor and an implicit
    // cast to XValue. However, when providing arguments,
    // we have to cast explicitly with std::move.
    if (arg->isXValue() && argDiff.getExpr()->isLValue()) {
      llvm::SmallVector<Expr*, 1> moveArg = {argDiff.getExpr()};
      Expr* moveCall = GetFunctionCall("move", "std", moveArg);
      argDiff.updateStmt(moveCall);
    }
    if (argDiff.getExpr_dx() && arg->isXValue() &&
        argDiff.getExpr_dx()->isLValue()) {
      llvm::SmallVector<Expr*, 1> moveArg = {argDiff.getExpr_dx()};
      Expr* moveCall = GetFunctionCall("move", "std", moveArg);
      result.updateRevSweep(moveCall);
    }

    // Save cloned arg in a "global" variable, so that it is accessible from
    // the reverse pass.
    // For example:
    // ```
    // // forward pass
    // _t0 = a;
    // modify(a); // a is modified so we store it
    //
    // // reverse pass
    // a = _t0;
    // modify_pullback(a, ...); // the pullback should always keep `a` intact
    // ```
    // FIXME: Handle storing data passed through pointers and structures.
    // FIXME: Improve TBR to handle these stores.
    bool passByRef = paramTy->isLValueReferenceType() &&
                     !paramTy.getNonReferenceType().isConstQualified();
    const CXXRecordDecl* argRD =
        arg->getType().getNonReferenceType()->getAsCXXRecordDecl();
    // A function or a non-copyable object cannot be taped by value. A function
    // cannot change. A non-copyable object is restored around the pullback by
    // the callee's reverse_forw, which records what it writes in a
    // restore_tracker; a callee that does not restore leaves nothing to put
    // it back.
    QualType storedTy = argDiff.getExpr()->getType().getNonReferenceType();
    bool canTape = !storedTy->isFunctionType();
    if (const CXXRecordDecl* storedRD = storedTy->getAsCXXRecordDecl())
      canTape = utils::isCopyable(storedRD);
    bool needsStore = passByRef && m_DiffReq.shouldBeRecorded(arg) &&
                      !utils::hasNoPrimalTapeAttribute(m_Sema, argRD);
    if (needsStore && !canTape && !calleeRestores &&
        !storedTy->isFunctionType())
      diag(DiagnosticsEngine::Error, arg->getBeginLoc(),
           "cannot restore %0, which cannot be copied, around a custom "
           "pullback without a custom reverse_forw; its gradient would be "
           "wrong")
          << storedTy;
    if (needsStore && canTape) {
      // argDiff.getExpr() is also returned below as the call argument; clone
      // it for the store/restore so the node is not shared with the call.
      StmtDiff pushPop =
          StoreAndRestore(CloneNode(argDiff.getExpr()), "_t",
                          /*moveToTape=*/false, /*restoreAgain=*/PostCallStmts);
      addToCurrentBlock(pushPop.getStmt());
      PreCallStmts.push_back(pushPop.getStmt_dx());
    }
    result.updateStmt(argDiff.getExpr());
    return result;
  }

  /// Whether \p FD is declared in clad::custom_derivatives, as a user's
  /// derivative is.
  static bool isInCustomDerivatives(const FunctionDecl* FD) {
    for (const DeclContext* DC = FD->getDeclContext(); DC; DC = DC->getParent())
      if (const auto* NS = dyn_cast<NamespaceDecl>(DC))
        if (NS->getName() == "custom_derivatives")
          return true;
    return false;
  }

  /// \p Adjoint, cast to \p ParamTy where it differs from it only in being
  /// const: a pointer to a const object passed for a pointer to it, or a const
  /// object for a reference to it.
  static Expr* castAwayAdjointConst(Sema& S, Expr* Adjoint, QualType ParamTy) {
    ASTContext& C = S.getASTContext();
    QualType ArgTy = Adjoint->getType();
    QualType Want;
    QualType Have;
    if (ParamTy->isPointerType() && ArgTy->isPointerType()) {
      Want = ParamTy->getPointeeType();
      Have = ArgTy->getPointeeType();
    } else if (ParamTy->isLValueReferenceType() && Adjoint->isLValue()) {
      Want = ParamTy.getNonReferenceType();
      Have = ArgTy;
    }
    if (Want.isNull() || Want.isConstQualified() || !Have.isConstQualified() ||
        !C.hasSameUnqualifiedType(Want, Have))
      return Adjoint;
    ExprResult Cast = S.BuildCXXNamedCast(noLoc, tok::TokenKind::kw_const_cast,
                                          C.getTrivialTypeSourceInfo(ParamTy),
                                          Adjoint, noLoc, noLoc);
    return Cast.isUsable() ? Cast.get() : Adjoint;
  }

  StmtDiff ReverseModeVisitor::VisitCallExpr(const CallExpr* CE) {
    // FIXME: Add general support for non-direct calls
    // Pseudo and trivial destructors do nothing and there's no need to
    // differentiate or clone them.
    if (utils::isNoOpDestructorCall(CE))
      return {};
    if (utils::isAddressOfCall(CE))
      return DifferentiateAddressOfCall(CE, Visit(CE->getArg(0)));
    const FunctionDecl* FD = CE->getDirectCallee();
    if (!FD) {
      diagUnsupportedIndirectCalls(CE);
      return StmtDiff(Clone(CE));
    }
    // A byte copy of floating-point data is differentiated as the element-wise
    // copy it stands for. That call is not in the body; what the body does
    // with the value is asked of the call that is.
    const CallExpr* InBody = CE;
    if (CallExpr* typed = utils::BuildTypedByteCopy(m_Sema, CE)) {
      CE = typed;
      FD = typed->getDirectCallee();
    }
    if (const LambdaExpr* LE = utils::GetCallbackLambda(CE))
      return DifferentiateCallbackCall(CE, LE);

    const auto* MD = dyn_cast<CXXMethodDecl>(FD);
    Expr* LambdaCallOpExpr = nullptr;
    const LambdaExpr* calledLambda = nullptr;
    if (MD) {
      if (isLambdaCallOperator(MD)) {
        const auto* CallE = CE->getArg(0)->IgnoreParenImpCasts();
        // FIXME: Handle direct calls when we properly clone lambdas.
        if (isa<LambdaExpr>(CallE)) {
          SourceLocation L = CallE->getBeginLoc();
          diag(DiagnosticsEngine::Warning, L,
               "direct lambda calls are not supported, ignored")
              << L;
          return getZeroInit(CE->getType());
        }

        if (const auto* DRE = llvm::dyn_cast<DeclRefExpr>(CallE)) {
          const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
          calledLambda = utils::getLambdaInit(VD);
          LambdaCallOpExpr = getLambdaDerivative(VD);
        }
        // A capturing lambda with no derivative was refused; any other lambda
        // is differentiated like a call to its operator().
        if (!LambdaCallOpExpr && calledLambda && calledLambda->capture_size())
          return getZeroInit(CE->getType());
      }
    }

    Expr* CUDAExecConfig = nullptr;
    if (const auto* KCE = dyn_cast<CUDAKernelCallExpr>(CE))
      CUDAExecConfig = Clone(KCE->getConfig());

    // begin and end are common enough to have a more efficient and nice-looking
    // special case. Instead of _forw and a useless _pullback functions, we can
    // express the result in terms of the same std::begin / std::end. Note:
    // since std::initializer_list is replaced with clad::array, this is the
    // simplest way to support begin/end functions of the former and not deal
    // with the type mismatch.
    std::string FDName = FD->getNameAsString();
    if (FDName == "begin" || FDName == "end") {
      const Expr* arg = nullptr;
      const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE);
      if (MCE)
        arg = MCE->getImplicitObjectArgument();
      else
        arg = CE->getArg(0);
      if (const auto* CXXCE = dyn_cast<CXXConstructExpr>(arg))
        arg = CXXCE->getArg(0);
      StmtDiff argDiff = Visit(arg);
      // A member called through a pointer, as `end()` is on `this` inside
      // another member: std::end takes the object.
      if (MCE && arg->getType()->isPointerType()) {
        argDiff.updateStmt(BuildOp(UO_Deref, argDiff.getExpr()));
        if (Expr* dx = argDiff.getExpr_dx())
          argDiff.updateStmtDx(BuildOp(UO_Deref, dx));
      }

      llvm::SmallVector<Expr*, 1> params{argDiff.getExpr()};
      Expr* call = GetFunctionCall(FDName, "std", params);

      if (!argDiff.getExpr_dx())
        return StmtDiff(call);

      llvm::SmallVector<Expr*, 1> paramsDiff{argDiff.getExpr_dx()};
      Expr* callDiff = GetFunctionCall(FDName, "std", paramsDiff);
      return {call, callDiff};
    }

    SourceLocation Loc = CE->getExprLoc();
    bool shouldWrapInStdMove = false;
    bool isCastSem = false;
    // std::forward and the one-argument std::move are casts: the adjoint of
    // the result is the adjoint of the argument.
    if (clang::AnalysisDeclContext::isInStdNamespace(FD) &&
        (FDName == "forward" ||
         (FDName == "move" && FD->getNumParams() == 1))) {
      isCastSem = true;
      if (!FD->getReturnType()->isLValueReferenceType())
        shouldWrapInStdMove = true;
    }

    auto NArgs = FD->getNumParams();

    // Cloned original args
    llvm::SmallVector<Expr*, 16> CallArgs{};
    // Args to be used in the pullback after the original args
    llvm::SmallVector<Expr*, 16> CallArgDx{};

    // Determine the base of the call if any.
    const Expr* baseOriginalE = nullptr;
    if (MD && MD->isInstance()) {
      if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE))
        baseOriginalE = MCE->getImplicitObjectArgument();
      else if (const auto* OCE = dyn_cast<CXXOperatorCallExpr>(CE))
        baseOriginalE = OCE->getArg(0);
    }

    // detach has no happens-before with the worker pullback (scheduled on the
    // constructor's reverse sweep). Require join instead.
    if (MD && MD->isInstance() && FDName == "detach" && baseOriginalE) {
      QualType baseTy =
          baseOriginalE->getType().getNonReferenceType().getUnqualifiedType();
      if (const auto* BaseRD = baseTy->getAsCXXRecordDecl()) {
        if (utils::isStdThreadLike(BaseRD)) {
          diag(DiagnosticsEngine::Error, Loc,
               "detach is not supported in reverse-mode AD of std::thread; "
               "join the thread so the worker completes before the reverse "
               "sweep");
          return StmtDiff(Clone(CE));
        }
      }
    }

    // Lookup a reverse_forw function and build if necessary.
    DiffRequest calleeFnForwPassReq;
    calleeFnForwPassReq.Function = FD;
    calleeFnForwPassReq.Mode = DiffMode::reverse_mode_forward_pass;
    calleeFnForwPassReq.BaseFunctionName =
        clad::utils::ComputeEffectiveFnName(FD);
    FunctionDecl* calleeFnForwPassFD = FindDerivedFunction(calleeFnForwPassReq);
    // A pure element accessor called on the adjoint object gives the adjoint
    // of the element, as an elidable custom reverse_forw does.
    bool elideReverseForw =
        (calleeFnForwPassFD &&
         utils::hasElidableReverseForwAttribute(calleeFnForwPassFD)) ||
        isCastSem || m_DiffReq.ElementAccesses.count(CE);
    bool usingRestoreTracker = false;
    QualType trackerType = utils::GetRestoreTrackerType(m_Sema);
    // We need to check if the last parameter is actually a tracker because
    // custom derivatives currently don't have it.
    if (calleeFnForwPassFD) {
      if (!calleeFnForwPassFD->parameters().empty()) {
        QualType lastParamType =
            calleeFnForwPassFD->parameters().back()->getType();
        usingRestoreTracker = clad_compat::hasSameUnqualifiedType(
            m_Context, utils::GetValueType(lastParamType), trackerType);
      }
    }
    // The forward sweep leaves out a call nothing reads, and the pullback of
    // an output-only call leaves the memory its arguments point to as it
    // finds it: nothing changes that memory, so there is nothing to put back.
    bool restoresNothing = m_DiffReq.OutputOnlyCalls.count(InBody) &&
                           m_DiffReq.isUnreadCall(InBody);

    // A custom reverse_forw may take a trailing clad::pullback_state<S>&
    // out-param to hand per-call state to its pullback (like restore_tracker,
    // but consumed by the pullback). The request records it at scheduling; the
    // value type is the carrier clad threads into both calls.
    QualType pullbackStateType;
    if (!calleeFnForwPassReq.PullbackStateParam.isNull())
      pullbackStateType =
          calleeFnForwPassReq.PullbackStateParam.getNonReferenceType();
    // A reverse_forw that fills a carrier cannot be elided in favour of the
    // primal -- its pullback needs the state -- so force the full path.
    if (!pullbackStateType.isNull())
      elideReverseForw = false;
    // Declared on first use and reused by both calls, so the reverse_forw's
    // out-argument is present even if the pullback later fails to resolve.
    Expr* pullbackStateRef = nullptr;
    auto getPullbackStateRef = [&]() -> Expr* {
      if (!pullbackStateRef && !pullbackStateType.isNull()) {
        VarDecl* stateDecl = BuildVarDecl(pullbackStateType, "_state",
                                          getZeroInit(pullbackStateType));
        addToCurrentBlock(BuildDeclStmt(stateDecl));
        pullbackStateRef = BuildDeclRef(stateDecl);
      }
      return pullbackStateRef;
    };

    // FIXME: consider moving non-diff analysis to DiffPlanner.
    bool nonDiff = clad::utils::hasNonDifferentiableAttribute(CE) ||
                   clad::utils::callOperatesOnNonDifferentiableType(m_Sema, CE);
    if (nonDiff)
      warnIfNumDiffDerivative(CE);
    // If the result does not depend on the result of the call, just clone
    // the call and visit arguments (since they may contain side-effects like
    // f(x = y))
    // If the callee function takes arguments by reference then it can affect
    // derivatives even if there is no `dfdx()` and thus we should call the
    // derived function. In the case of member functions, `implicit`
    // this object is always passed by reference.
    bool isRefReturningInstanceCall =
        MD && MD->isInstance() &&
        utils::isNonConstReferenceType(FD->getReturnType());
    bool needsPullbackForRefReturningInstance =
        isRefReturningInstanceCall && !elideReverseForw;
    // A non-elidable reverse_forw for a reference-returning member function
    // leaves the adjoint on the returned reference. Keep the call
    // differentiable so its statically scheduled pullback can propagate it
    // through the implicit object.
    // A call that moves a derivative through a global needs its pullback.
    // A lambda that captures by reference may write through its captures what
    // a function writes through its reference parameters.
    bool capturesByRef =
        calledLambda &&
        llvm::any_of(calledLambda->captures(), [](const LambdaCapture& C) {
          return C.capturesVariable() && C.getCaptureKind() == LCK_ByRef;
        });
    if (!nonDiff && !dfdx() && !utils::hasMemoryTypeParams(FD) &&
        !needsPullbackForRefReturningInstance && !capturesByRef &&
        !m_DiffReq.touchesActiveGlobal(CE))
      nonDiff = true;

    // If all arguments are constant literals, then this does not contribute to
    // the gradient.
    if (!nonDiff && !isa<CXXMemberCallExpr>(CE) &&
        !isa<CXXOperatorCallExpr>(CE)) {
      nonDiff = true;
      for (const Expr* arg : CE->arguments()) {
        if (m_DiffReq.isVaried(arg)) {
          nonDiff = false;
          break;
        }
      }
      // Unless a global's adjoint carries it.
      if (m_DiffReq.touchesActiveGlobal(CE))
        nonDiff = false;
    }

    QualType returnType = FD->getReturnType();
    // FIXME: Decide this in the diff planner
    // A callee allocating into a record argument must shape its adjoint too.
    bool needsForwPass =
        utils::needsReverseForw(FD) || utils::allocatesIntoRecordParam(FD);
    // Nothing reads the result of a call made for what it writes, such as a
    // memcpy, so nothing needs the adjoint a reverse_forw would return with
    // it either.
    bool resultUnused =
        !dfdx() && utils::hasUnusedReturnValue(m_Context, InBody);
    bool hasStoredParams = false;
    // If the function has a single arg and does not return a reference or
    // take arg by reference, we can request a derivative w.r.t. to this arg
    // using the forward mode.
    // A pushforward cannot reach a global's adjoint.
    bool asGrad = !utils::canUsePushforwardInRevMode(FD, CE) ||
                  m_DiffReq.touchesActiveGlobal(CE);

    // Build the DiffRequest
    DiffRequest pullbackRequest{};
    // Named, and given the analyses, whether or not the callee is
    // differentiated: the call site reads its written extents from this
    // request further down.
    pullbackRequest.Function = FD;
    pullbackRequest.inheritAnalysesFrom(m_DiffReq);
    FunctionDecl* pullbackFD = nullptr;
    if (!nonDiff) {
      pullbackRequest.BaseFunctionName =
          clad::utils::ComputeEffectiveFnName(FD);
      pullbackRequest.Mode =
          asGrad ? DiffMode::pullback : DiffMode::pushforward;
      pullbackRequest.EnableErrorEstimation = m_DiffReq.EnableErrorEstimation;
      // Error estimation only uses forward mode derivatives if they are
      // user-prodived to handle builtin derivatives. We cannot determine which
      // mode is used unless we check both.
      if (pullbackRequest.EnableErrorEstimation && !asGrad) {
        pullbackFD = FindDerivedFunction(pullbackRequest);
        if (!pullbackFD) {
          pullbackRequest.Mode = DiffMode::pullback;
          asGrad = true;
        }
      }
      if (asGrad) {
        size_t i = 0;
        for (const ParmVarDecl* PVD : FD->parameters()) {
          pullbackRequest.DVI.push_back(PVD);
          if (!m_DiffReq.CUDAGlobalArgsIndexes.empty() &&
              m_DiffReq.HasIndependentParameter(PVD))
            pullbackRequest.CUDAGlobalArgsIndexes.push_back(i);
          ++i;
        }
      }
      pullbackFD = FindDerivedFunction(pullbackRequest);
      if (pullbackFD && utils::isNoopDerivative(pullbackFD) &&
          !needsPullbackForRefReturningInstance)
        nonDiff = true;
      // Custom elidable reverse_forw helpers propagate their adjoint directly
      // and intentionally have no pullback, for example smart pointers.
      if (!pullbackFD && isRefReturningInstanceCall && elideReverseForw)
        nonDiff = true;
      if (elideReverseForw && MD && MD->isInstance() &&
          FD->getReturnType()->isReferenceType())
        nonDiff = true;
    }

    llvm::SmallVector<Stmt*, 16> PreCallStmts{};
    // Save current index in the current block, to potentially put some
    // statements there later.
    std::size_t insertionPoint = getCurrentBlock(direction::reverse).size();

    // Method operators have a base like methods do but it's included in the
    // call arguments so we have to shift the indexing of call arguments.
    bool isMethodOperatorCall = MD && isa<CXXOperatorCallExpr>(CE);
    // The set of arguments to be used in a ``reverse_forw`` after the original
    // args.
    llvm::SmallVector<Expr*, 16> revForwAdjointArgs{};

    /// Add base derivative expression in the derived call output args list if
    /// `CE` is a call to an instance member function.
    if (MD && !isLambdaCallOperator(MD)) {
      if (MD->isInstance()) {
        // The differentiation result of implicit `this` object.
        StmtDiff baseDiff;
        bool isPassedByRef = utils::IsReferenceOrPointerArg(baseOriginalE);
        if (!isPassedByRef) {
          QualType dBaseTy =
              utils::getNonConstType(baseOriginalE->getType(), m_Sema);
          VarDecl* dBaseDecl =
              BuildVarDecl(dBaseTy, "_r", getZeroInit(dBaseTy));
          PreCallStmts.push_back(BuildDeclStmt(dBaseDecl));
          DeclRefExpr* dBaseRef = BuildDeclRef(dBaseDecl);
          llvm::SaveAndRestore<const Expr*> discardAdjoint(
              m_UnusedAdjointExpr,
              IgnoreExprNodes(baseOriginalE, IgnoreImplicitSingleStep,
                              IgnoreParensSingleStep));
          baseDiff = Visit(baseOriginalE, dBaseRef);
          baseDiff.updateStmtDx(Clone(dBaseRef));
        } else
          baseDiff = Visit(baseOriginalE);
        Expr* baseExpr = baseDiff.getExpr();
        CallArgs.push_back(baseExpr);
        if (isPassedByRef && !MD->isConst() &&
            m_DiffReq.shouldBeRecorded(baseOriginalE)) {
          hasStoredParams = true;
          // If the user-provided derivative doesn't use clad::restore_tracker,
          // attempt to store the base manually
          bool isCopiable = utils::isCopyable(MD->getParent());
          // Save primals only when there is a reverse sweep.
          bool hasReverseSweep =
              m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass;
          if (!usingRestoreTracker && isCopiable && hasReverseSweep) {
            // baseExpr is already in CallArgs; the record/restore below needs
            // its own copy of the base so the stored temp and the restore
            // assignment do not share nodes with the call argument.
            Expr* recBase = baseExpr->getType()->isPointerType()
                                ? BuildOp(UO_Deref, CloneNode(baseExpr))
                                : CloneNode(baseExpr);
            Expr* baseDiffStore =
                GlobalStoreAndRef(recBase, "_t", /*force=*/true);
            if (baseDiffStore != recBase) {
              Expr* assign =
                  BuildOp(BO_Assign, CloneNode(recBase), baseDiffStore);
              PreCallStmts.push_back(assign);
            }
          }
        }
        Expr* baseDerivative = baseDiff.getExpr_dx();
        // A synthesized zero init (e.g. the `0` a pointer base without an
        // adjoint differentiates to) is an rvalue whose address cannot be
        // taken; treat it as an absent adjoint.
        if (baseDerivative && !baseDerivative->getType()->isPointerType() &&
            !baseDerivative->isLValue())
          baseDerivative = nullptr;
        if (!baseDerivative && !nonDiff) {
          // The base has no adjoint of its own -- e.g. a read-only global, or
          // an object reached through a cast address. The `_d_this` slot of
          // the pullback must stay filled nonetheless: pass a zero-initialized
          // placeholder whose contribution is discarded.
          QualType dBaseTy = baseOriginalE->getType();
          if (dBaseTy->isPointerType())
            dBaseTy = dBaseTy->getPointeeType();
          dBaseTy =
              utils::getNonConstType(dBaseTy.getNonReferenceType(), m_Sema);
          Expr* baseValue = CloneNode(baseDiff.getExpr());
          if (baseValue->getType()->isPointerType())
            baseValue = BuildOp(UO_Deref, baseValue);
          VarDecl* dBaseDecl =
              BuildVarDecl(dBaseTy, "_r", BuildZeroAdjoint(baseValue, dBaseTy));
          PreCallStmts.push_back(BuildDeclStmt(dBaseDecl));
          baseDerivative = BuildDeclRef(dBaseDecl);
        }
        if (baseDerivative) {
          if (!baseDerivative->getType()->isPointerType())
            baseDerivative = BuildOp(UO_AddrOf, baseDerivative);
          CallArgDx.push_back(baseDerivative);
          // revForwAdjointArgs feeds the reverse-forward call while CallArgDx
          // feeds the pullback; clone so the same `&_d_base` is not parented by
          // both calls.
          revForwAdjointArgs.push_back(CloneNode(baseDerivative));
        }
      }
    }

    // A restore_tracker gives the pullback the state from before the call,
    // and gives it back once more after the pullback, whose replay changes it
    // again. Where the callee writes only into objects passed by reference
    // that hold no pointer, and this function stores each of them anyway, the
    // stored copies do both: restore them before the pullback as usual, and
    // once more after it. The forward sweep then calls the primal.
    llvm::SmallVector<Stmt*, 4> PostCallStmts;
    bool nonReplayingCall = m_DiffReq.NonReplayingCalls.count(CE) != 0;
    bool callerRestoresWrites = false;
    if (!nonDiff && usingRestoreTracker && !m_RestoreTracker &&
        m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass &&
        !needsForwPass && pullbackStateType.isNull() &&
        !isa<CUDAKernelCallExpr>(CE))
      callerRestoresWrites = m_DiffReq.restoresCallWrites(CE);

    for (std::size_t skip_this = static_cast<std::size_t>(isMethodOperatorCall),
                     i = skip_this, e = CE->getNumArgs();
         i != e; ++i) {
      const Expr* arg = CE->getArg(i);
      if ((i - skip_this) >= FD->getNumParams()) {
        CallArgs.push_back(Clone(arg));
        continue;
      }
      const auto* PVD = FD->getParamDecl(i - skip_this);
      StmtDiff argDiff =
          DifferentiateCallArg(arg, PVD, PreCallStmts, /*isNonDiff=*/nonDiff,
                               isa<CUDAKernelCallExpr>(CE),
                               callerRestoresWrites ? &PostCallStmts : nullptr,
                               /*calleeRestores=*/!nonReplayingCall);

      Expr* finalArg = argDiff.getExpr();
      if (const auto* ICE = dyn_cast<ImplicitCastExpr>(arg)) {
        auto CK = ICE->getCastKind();
        if (CK == CK_IntegralToFloating || CK == CK_FloatingCast ||
            CK == CK_IntegralCast || CK == CK_FloatingToIntegral) {
          if (finalArg->isGLValue()) {
            ExprResult rvalueRes = m_Sema.DefaultLvalueConversion(finalArg);
            if (rvalueRes.isUsable())
              finalArg = rvalueRes.get();
          }
          ExprResult castExpr = m_Sema.ImpCastExprToType(
              finalArg, ICE->getType(), CK, ICE->getValueKind());
          if (castExpr.isUsable())
            finalArg = castExpr.get();
        }
      }
      CallArgs.push_back(finalArg);

      // finalArg is already in CallArgs (the forward primal call); clone so the
      // reverse-forward call does not share the same argument node.
      if (elideReverseForw && PVD->getType()->isIntegerType())
        revForwAdjointArgs.push_back(CloneNode(finalArg));
      else
        revForwAdjointArgs.push_back(CloneNode(argDiff.getRevSweepAsExpr()));

      CallArgDx.push_back(argDiff.getExpr_dx());
      if (m_DiffReq.shouldBeRecorded(arg))
        hasStoredParams = true;

      // A pointer to non-const lets the callee write what it points to. The
      // restore_tracker of a reverse_forw puts that back. A call without one,
      // such as `m.scale_pushforward(k, &_d_m, _d_k)` in a pullback, needs
      // the variable it takes the address of stored, as the object of a
      // method is.
      const auto* addrOf = dyn_cast<UnaryOperator>(finalArg->IgnoreImpCasts());
      QualType pointee = PVD->getType()->getPointeeType();
      if (!nonDiff && !usingRestoreTracker && !restoresNothing &&
          m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass &&
          !pointee.isNull() && !pointee.isConstQualified() && addrOf &&
          addrOf->getOpcode() == UO_AddrOf &&
          isa<DeclRefExpr>(addrOf->getSubExpr()) &&
          utils::reachesNoOtherMemory(m_Context, pointee) &&
          m_DiffReq.shouldBeRecorded(arg)) {
        StmtDiff pushPop = StoreAndRestore(
            CloneNode(addrOf->getSubExpr()), "_t", /*moveToTape=*/false,
            /*restoreAgain=*/callerRestoresWrites ? &PostCallStmts : nullptr);
        addToCurrentBlock(pushPop.getStmt());
        PreCallStmts.push_back(pushPop.getStmt_dx());
      }
    }

    // The pullback of a lambda reads its by-reference captures as they were
    // before the call, which may write them: store those it writes and put
    // them back before the pullback, as for an argument passed by reference.
    if (capturesByRef && !nonDiff &&
        m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass)
      for (const VarDecl* capVD : m_DiffReq.lambdaCaptureWrites(calledLambda)) {
        StmtDiff pushPop =
            StoreAndRestore(BuildDeclRef(getEnclosingCaptureClone(capVD)), "_t",
                            /*moveToTape=*/false);
        addToCurrentBlock(pushPop.getStmt());
        PreCallStmts.push_back(pushPop.getStmt_dx());
      }

    // The pullback replays the globals the call assigns. Put them back before
    // it, as the call found them, and once more after it, for the reverse of
    // what came before the call.
    auto writtenGlobals = m_DiffReq.CalleeGlobalWrites.find(CE);
    if (!nonDiff && m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass &&
        writtenGlobals != m_DiffReq.CalleeGlobalWrites.end())
      for (const VarDecl* VD : writtenGlobals->second) {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        StmtDiff pushPop = StoreAndRestore(
            BuildDeclRef(const_cast<VarDecl*>(VD)), "_t", /*moveToTape=*/false,
            /*restoreAgain=*/&PostCallStmts);
        addToCurrentBlock(pushPop.getStmt());
        PreCallStmts.push_back(pushPop.getStmt_dx());
        m_ReplayedGlobals.insert(VD);
      }

    Expr* OverloadedDerivedFn = nullptr;
    bool hasDynamicNonDiffParams = false;
    if (!nonDiff && m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass) {
      // Build the args for the pullback. Clone each so the pullback call and
      // the forward primal call (built below from CallArgs) do not share arg
      // nodes -- the same node would otherwise be parented twice. Aggregate and
      // array args are safe to clone now that StmtClone copies InitListExpr
      // structurally instead of re-running Sema.
      llvm::SmallVector<Expr*, 16> pullbackCallArgs;
      for (Expr* arg : CallArgs)
        pullbackCallArgs.push_back(CloneNode(arg));
      // The arguments of a call to a derivative: the template tags first,
      // after the object a member's is called on. Not those of a numerical
      // derivative, which calls the function itself.
      auto withTemplateTags = [&](llvm::ArrayRef<Expr*> Args) {
        llvm::SmallVector<Expr*, 16> Tagged(Args.begin(), Args.end());
        InsertTemplateTagArgs(FD, Tagged,
                              (bool)MD && MD->isInstance() &&
                                  !isLambdaCallOperator(MD));
        return Tagged;
      };
      if (!(utils::isNonConstReferenceType(returnType) ||
            returnType->isPointerType() || returnType->isVoidType())) {
        if (Expr* pullback = dfdx())
          pullbackCallArgs.push_back(pullback);
        else
          pullbackCallArgs.push_back(getZeroInit(returnType));
      }
      for (Expr* arg : CallArgDx)
        if (arg)
          pullbackCallArgs.push_back(arg);

      // Thread the reverse_forw's pullback_state into the pullback as its
      // trailing by-value argument. The carrier is filled in the forward sweep
      // (by the reverse_forw) and read here in the reverse sweep.
      if (asGrad)
        if (Expr* st = getPullbackStateRef())
          pullbackCallArgs.push_back(CloneNode(st));

      if (!asGrad) {
        pullbackCallArgs.resize(1);
        pullbackCallArgs.push_back(ConstantFolder::synthesizeLiteral(
            pullbackCallArgs.front()->getType(), m_Context, /*val=*/1));
      }

      // FIXME: No call context corresponds to second derivatives
      // used in hessians, which aren't scheduled statically yet.
      hasDynamicNonDiffParams = false;
      pullbackRequest.DVI.clear();
      pullbackRequest.CUDAGlobalArgsIndexes.clear();
      if (asGrad)
        for (size_t i = 0, e = FD->getNumParams(); i < e; ++i) {
          const auto* PVD = FD->getParamDecl(i);
          // static member function doesn't have `this` pointer
          size_t offset =
              (bool)MD && MD->isInstance() && !isLambdaCallOperator(MD);
          if (CallArgDx[i + offset]) {
            if (!m_DiffReq.CUDAGlobalArgsIndexes.empty() &&
                m_DiffReq.HasIndependentParameter(PVD))
              pullbackRequest.CUDAGlobalArgsIndexes.push_back(i);
            pullbackRequest.DVI.push_back(PVD);
          } else
            hasDynamicNonDiffParams = true;
        }
      bool unplannedBody =
          m_Builder.m_Scheduler.getDerivedFns().IsCladDerivative(
              m_DiffReq.Function);
      if (!m_DiffReq.CallContext || hasDynamicNonDiffParams || unplannedBody ||
          FD->getNameAsString() == "cudaMemcpy") {
        pullbackFD = nullptr;
        // Try to find it in builtin derivatives.
        std::string customPullback = pullbackRequest.ComputeDerivativeName();
        llvm::SmallVector<Expr*, 16> taggedArgs =
            withTemplateTags(pullbackCallArgs);
        OverloadedDerivedFn =
            m_Builder.BuildCallToCustomDerivativeOrNumericalDiff(
                customPullback, taggedArgs, getCurrentScope(), CE,
                /*forCustomDerv=*/true, /*namespaceShouldExist=*/true,
                CUDAExecConfig);
        if (auto* foundCE = cast_or_null<CallExpr>(OverloadedDerivedFn))
          pullbackFD = foundCE->getDirectCallee();

        // A user's pullback takes every parameter: hand it a zero adjoint for
        // an argument passed by reference that has none.
        if (!pullbackFD && hasDynamicNonDiffParams && asGrad) {
          llvm::SmallVector<Expr*, 16> fullArgs;
          llvm::SmallVector<Stmt*, 4> zeros;
          for (Expr* arg : CallArgs)
            fullArgs.push_back(CloneNode(arg));
          if (!(utils::isNonConstReferenceType(returnType) ||
                returnType->isPointerType() || returnType->isVoidType()))
            fullArgs.push_back(dfdx() ? CloneNode(dfdx())
                                      : getZeroInit(returnType));
          size_t offset =
              (bool)MD && MD->isInstance() && !isLambdaCallOperator(MD);
          for (Expr* dx : llvm::ArrayRef<Expr*>(CallArgDx).take_front(offset))
            if (dx)
              fullArgs.push_back(CloneNode(dx));
          bool complete = true;
          for (size_t i = 0, e = FD->getNumParams(); i < e && complete; ++i) {
            if (Expr* dx = CallArgDx[i + offset]) {
              fullArgs.push_back(CloneNode(dx));
              continue;
            }
            QualType T = FD->getParamDecl(i)->getType();
            complete = T->isReferenceType();
            if (!complete)
              break;
            QualType dT =
                utils::getNonConstType(T.getNonReferenceType(), m_Sema);
            Expr* value = CloneNode(CallArgs[i + offset]);
            VarDecl* zero = BuildVarDecl(dT, "_r", BuildZeroAdjoint(value, dT));
            zeros.push_back(BuildDeclStmt(zero));
            fullArgs.push_back(BuildOp(UO_AddrOf, BuildDeclRef(zero)));
          }
          if (complete) {
            if (Expr* state = getPullbackStateRef())
              fullArgs.push_back(CloneNode(state));
            DiffRequest fullRequest = pullbackRequest;
            fullRequest.DVI.clear();
            for (const ParmVarDecl* PVD : FD->parameters())
              fullRequest.DVI.push_back(PVD);
            // The one the planner found, which a method's pullback needs to
            // be called with its object; else look it up by name.
            FunctionDecl* fullFD = FindDerivedFunction(fullRequest);
            if (fullFD && !isInCustomDerivatives(fullFD))
              fullFD = nullptr;
            if (!fullFD) {
              llvm::SmallVector<Expr*, 16> taggedFullArgs =
                  withTemplateTags(fullArgs);
              OverloadedDerivedFn =
                  m_Builder.BuildCallToCustomDerivativeOrNumericalDiff(
                      fullRequest.ComputeDerivativeName(), taggedFullArgs,
                      getCurrentScope(), CE, /*forCustomDerv=*/true,
                      /*namespaceShouldExist=*/true, CUDAExecConfig);
              if (auto* foundCE = cast_or_null<CallExpr>(OverloadedDerivedFn))
                fullFD = foundCE->getDirectCallee();
            }
            if (fullFD) {
              pullbackFD = fullFD;
              PreCallStmts.append(zeros.begin(), zeros.end());
              pullbackCallArgs = fullArgs;
            }
          }
        }

        // Else the planner planned it.
        if (!pullbackFD)
          pullbackFD = FindDerivedFunction(pullbackRequest);
      }

      if (pullbackFD) {
        llvm::SmallVector<Expr*, 16> taggedArgs =
            withTemplateTags(pullbackCallArgs);
        if (m_ExternalSource && taggedArgs.size() != pullbackFD->getNumParams())
          m_ExternalSource->ActBeforeDifferentiatingCallExpr(taggedArgs);
        OverloadedDerivedFn =
            BuildCallExprToFunction(pullbackFD, taggedArgs, CUDAExecConfig);
      } else if (MD && isLambdaCallOperator(MD)) {
        if (calledLambda) {
          for (const LambdaCapture& Capture : calledLambda->captures()) {
            auto* capVD = cast<VarDecl>(Capture.getCapturedVar());
            auto [val, adjoint] = getCaptureValueAndAdjoint(
                calledLambda, capVD, Capture.getCaptureKind() == LCK_ByCopy);
            // A capture that does not vary has nothing to receive; the
            // derivative of the lambda still takes somewhere to put it.
            if (!adjoint) {
              QualType Ty = utils::getNonConstType(
                  capVD->getType().getNonReferenceType(), m_Sema);
              VarDecl* Dummy = BuildGlobalVarDecl(Ty, "_r", getZeroInit(Ty));
              AddToGlobalBlock(BuildDeclStmt(Dummy));
              adjoint = BuildDeclRef(Dummy);
            }
            pullbackCallArgs.push_back(val);
            pullbackCallArgs.push_back(BuildOp(UO_AddrOf, adjoint));
          }
        }
        OverloadedDerivedFn =
            m_Sema
                .ActOnCallExpr(
                    getCurrentScope(),
                    /*Fn=*/LambdaCallOpExpr,
                    /*LParenLoc=*/GenLoc(),
                    /*ArgExprs=*/llvm::MutableArrayRef<Expr*>(pullbackCallArgs),
                    /*RParenLoc=*/m_DiffReq->getLocation(), CUDAExecConfig)
                .get();
      } else if (Expr* NumDiffCallee =
                     GetNumDiffCallee(FD, Clone(CE->getCallee()), CE)) {
        // FIXME: Add support for reference arguments to the numerical diff. If
        // it already correctly support reference arguments then confirm the
        // support and add tests for the same.
        //
        // Clad failed to derive it. Try numerically deriving it.
        if (NArgs == 1) {
          OverloadedDerivedFn = GetSingleArgCentralDiffCall(
              NumDiffCallee, pullbackCallArgs.front(),
              /*targetPos=*/0,
              /*numArgs=*/1, pullbackCallArgs, CUDAExecConfig);
          asGrad = !OverloadedDerivedFn;
        } else {
          auto CEType = utils::getNonConstType(CE->getType(), m_Sema);
          GetMultiArgCentralDiffCall(NumDiffCallee, CEType.getCanonicalType(),
                                     CE->getNumArgs(), dfdx(), PreCallStmts,
                                     pullbackCallArgs, CallArgDx,
                                     CUDAExecConfig);
        }
      }
      // If the derivative is called through _darg0 instead of _grad.
      if (OverloadedDerivedFn && !asGrad) {
        if (utils::IsCladValueAndPushforwardType(
                OverloadedDerivedFn->getType()))
          OverloadedDerivedFn = utils::BuildResultMember(
              m_Sema, getCurrentScope(), OverloadedDerivedFn, "pushforward");
        Expr* d = BuildOp(BO_Mul, CloneNode(dfdx()), OverloadedDerivedFn);
        auto* UnOp = cast<UnaryOperator>(CallArgDx[0]);
        OverloadedDerivedFn =
            BuildOp(BO_AddAssign, Clone(UnOp->getSubExpr()), d);
      }

      if (m_ExternalSource)
        m_ExternalSource->ActBeforeFinalizingVisitCallExpr(
            CE, OverloadedDerivedFn, pullbackCallArgs, CallArgDx, asGrad);
    }

    // Put Result array declaration in the function body.
    // Call the gradient, passing Result as the last Arg.
    //
    Stmts& block = getCurrentBlock(direction::reverse);
    Stmts::iterator it = std::begin(block) + insertionPoint;
    // Insert PreCallStmts
    it = block.insert(it, PreCallStmts.begin(), PreCallStmts.end());
    it += PreCallStmts.size();

    Stmts* pullbackBlock = nullptr;
    if (OverloadedDerivedFn) {
      // Insert the CallExpr to the derived function
      it = block.insert(it, OverloadedDerivedFn);
      it++;
      pullbackBlock = &block;
    }

    if (isa<CUDAKernelCallExpr>(CE) || (MD && isLambdaCallOperator(MD)))
      return StmtDiff(Clone(CE));

    Expr* call = nullptr;
    if (elideReverseForw) {
      if (!isCastSem)
        call = BuildCallExprToFunction(FD, CallArgs, CUDAExecConfig);
      else if (shouldWrapInStdMove) {
        llvm::SmallVector<Expr*, 1> params{CallArgs[0]};
        call = GetFunctionCall("move", "std", params);
      } else {
        call = CallArgs[0];
      }

      if (MD && MD->isInstance()) {
        revForwAdjointArgs[0] = BuildOp(UO_Deref, revForwAdjointArgs[0]);
        if (isa<UnaryOperator>(revForwAdjointArgs[0]))
          revForwAdjointArgs[0] =
              utils::BuildParenExpr(m_Sema, revForwAdjointArgs[0]);
      }
      Expr* call_dx = nullptr;
      if (!isCastSem)
        call_dx =
            BuildCallExprToFunction(FD, revForwAdjointArgs, CUDAExecConfig);
      else
        call_dx = revForwAdjointArgs[0];

      if (Expr* add_assign = BuildDiffIncrement(call_dx)) {
        Stmts& block = getCurrentBlock(direction::reverse);
        it = std::begin(block) + insertionPoint;
        block.insert(it, add_assign);
      }
      if (FD->getNameAsString() == "cudaMalloc") {
        if (auto* addrOp = dyn_cast<UnaryOperator>(revForwAdjointArgs[0]))
          if (addrOp->getOpcode() == UO_AddrOf)
            revForwAdjointArgs[0] = addrOp->getSubExpr(); // get the pointer
        // Both the pointer (still inside call_dx's `&ptr`) and the size
        // (call_dx's second argument) belong to the cudaMalloc call_dx; clone
        // them so the cudaMemset owns its own nodes.
        llvm::SmallVector<Expr*, 3> args = {CloneNode(revForwAdjointArgs[0]),
                                            getZeroInit(m_Context.IntTy),
                                            CloneNode(revForwAdjointArgs[1])};
        addToCurrentBlock(call_dx, direction::forward);
        addToCurrentBlock(GetFunctionCall("cudaMemset", "", args));
        call_dx = nullptr;
      }
      // Don't add any statements either in forward or reverse
      // pass. Instead, add it in m_DeallocExprs.
      if (utils::IsMemoryDeallocationFunction(FD)) {
        m_DeallocExprs.push_back(call);
        if (const auto* DRE =
                dyn_cast<DeclRefExpr>(CE->getArg(0)->IgnoreImplicit()))
          // If the arg is used as independent variable, then we cannot free it
          // as it holds the result to be returned to the user.
          if (!llvm::is_contained(m_DiffReq.DVI, DRE->getDecl()))
            m_DeallocExprs.push_back(call_dx);
        return StmtDiff{};
      }
      return {call, call_dx};
    }

    // Every mutable argument is storage owned by one of this function's own
    // locals. Their addresses die with this frame, so nothing outlives it to
    // restore them and the callee's records are never read.
    // A struct passed by value can hold a pointer or a reference into the
    // caller's memory. Where the callee writes through one, only its
    // reverse_forw records what it changed there.
    bool writesThroughValueArg = m_DiffReq.writesThroughValueParam(FD);
    bool mutatesOnlyOwnLocals = !writesThroughValueArg;
    for (std::size_t i = 0, e = FD->getNumParams(); i < e; ++i) {
      QualType parTy = FD->getParamDecl(i)->getType();
      bool mayWrite = (parTy->isPointerType() &&
                       !parTy->getPointeeType().isConstQualified()) ||
                      (parTy->isLValueReferenceType() &&
                       !parTy.getNonReferenceType().isConstQualified());
      if (!mayWrite)
        continue;
      std::size_t argIdx = i + static_cast<std::size_t>(isMethodOperatorCall);
      if (argIdx >= CE->getNumArgs() ||
          !utils::designatesLocallyOwnedStorage(
              CE->getArg(argIdx),
              /*asPointerValue=*/parTy->isPointerType(),
              /*followLocalReferences=*/true)) {
        mutatesOnlyOwnLocals = false;
        break;
      }
    }
    // When those records are the only reason to take the reverse_forw, the
    // primal does the same work without them. This is the forward sweep of a
    // reverse_forw, so there is no reverse sweep here to consume anything else
    // the reverse_forw would produce.
    bool recordsAreDead =
        usingRestoreTracker && m_RestoreTracker && mutatesOnlyOwnLocals;

    // Where the extent of every buffer the callee writes is known, recording
    // those ranges replaces the tracker: one copy per buffer instead of an
    // address and a scan per element. Only where the tracker's records are the
    // sole reason to route through the reverse_forw, since the primal is then
    // equivalent. A reverse_forw records the ranges in its own tracker.
    struct RecordedRange {
      Expr* Buffer;  // the argument whose range is recorded
      Expr* Bound;   // how many elements, evaluated at this call site
      QualType Elem; // what the tape holds
    };
    llvm::SmallVector<RecordedRange, 4> recordedRanges;
    bool useRangeRecords = false;
    // The pullback of such a call does not re-execute the callee, so these
    // range records are the only restore.
    bool nonReplaying = m_DiffReq.NonReplayingCalls.count(CE) != 0;
    // The tracker is taken for stored arguments, or for the adjoint a
    // reverse_forw returns; where nothing reads that, its records are all it
    // gives.
    bool onlyForRecords = !utils::allocatesIntoRecordParam(FD) &&
                          (!utils::needsReverseForw(FD) || resultUnused);
    if ((usingRestoreTracker || (nonReplaying && !m_RestoreTracker)) &&
        !recordsAreDead && !restoresNothing &&
        (hasStoredParams || needsForwPass) && onlyForRecords &&
        pullbackStateType.isNull() && !isMethodOperatorCall &&
        !callerRestoresWrites) {
      llvm::ArrayRef<WrittenExtent> extents =
          pullbackRequest.getWrittenExtents();
      // Empty where the loop analysis did not run, and there is then nothing
      // to record from: the tracker stays. For a non-replaying call, treat
      // every pointer-to-non-const argument as written, with unknown extent.
      bool haveExtents = extents.size() == FD->getNumParams();
      useRangeRecords = haveExtents || nonReplaying;
      for (std::size_t i = 0, e = FD->getNumParams(); i != e && useRangeRecords;
           ++i) {
        QualType parTy = FD->getParamDecl(i)->getType();
        WrittenExtent Unbounded;
        Unbounded.K = parTy->isPointerType() &&
                              !parTy->getPointeeType().isConstQualified()
                          ? WrittenExtent::Kind::Unknown
                          : WrittenExtent::Kind::None;
        // A copy: GCC 13 takes a reference into the ArrayRef temporary for a
        // dangling one.
        const WrittenExtent W =
            haveExtents ? extents.drop_front(i).front() : Unbounded;
        if (W.K == WrittenExtent::Kind::None)
          continue;
        if (i >= CE->getNumArgs() || !parTy->isPointerType() ||
            parTy->getPointeeType().isConstQualified()) {
          useRangeRecords = false;
          break;
        }
        Expr* bound = nullptr;
        if (W.K == WrittenExtent::Kind::Element && W.Offset == 0) {
          bound = ConstantFolder::synthesizeLiteral(m_Context.UnsignedLongTy,
                                                    m_Context, /*val=*/1);
        } else if (W.K == WrittenExtent::Kind::Range) {
          if (W.BoundIsParam && W.BoundParamIdx < CE->getNumArgs()) {
            const Expr* arg = CE->getArg(W.BoundParamIdx);
            // The extent is spelled out four times below. An argument spelled
            // as a call would run at each of them, and one whose value changed
            // in between would leave the record and its replays disagreeing
            // about how many elements there are. Read it once instead; inside
            // a loop that tapes it, so each iteration replays its own extent.
            // A constant needs none of this. A bound counted in bytes is
            // divided into elements.
            uint64_t div = W.BoundDivisor;
            if (auto val = arg->getIntegerConstantExpr(m_Context)) {
              bound = ConstantFolder::synthesizeLiteral(
                  m_Context.UnsignedLongTy, m_Context,
                  val->getZExtValue() / div);
            } else {
              Expr* count = Clone(arg);
              if (div != 1)
                count = BuildOp(BO_Div, BuildParens(count),
                                ConstantFolder::synthesizeLiteral(
                                    m_Context.UnsignedLongTy, m_Context, div));
              bound = GlobalStoreAndRef(count, m_Context.UnsignedLongTy,
                                        "_recn", /*force=*/true);
            }
          } else if (!W.BoundIsParam)
            bound = ConstantFolder::synthesizeLiteral(m_Context.UnsignedLongTy,
                                                      m_Context, W.BoundConst);
        }
        // Unknown extent: save the whole local array passed as the argument.
        const auto* arr =
            nonReplaying
                ? dyn_cast<DeclRefExpr>(CE->getArg(i)->IgnoreImpCasts())
                : nullptr;
        const auto* arrTy =
            arr ? m_Context.getAsConstantArrayType(arr->getType()) : nullptr;
        if (!bound && arrTy && arrTy->getElementType()->isArithmeticType())
          bound = ConstantFolder::synthesizeLiteral(
              m_Context.UnsignedLongTy, m_Context,
              arrTy->getSize().getZExtValue());
        if (!bound) {
          useRangeRecords = false;
          break;
        }
        recordedRanges.push_back(
            {Clone(CE->getArg(i)), bound,
             parTy->getPointeeType().getUnqualifiedType()});
      }
      // Nothing to record means the tracker was not carrying anything either;
      // leave that case to the existing paths rather than growing a third.
      if (recordedRanges.empty())
        useRangeRecords = false;
    }

    // A reverse_forw that carries pullback_state is mandatory even when clad
    // could otherwise call the primal directly: the pullback consumes state
    // only the reverse_forw produces, so eliding it would leave the carrier
    // empty and silently wrong.
    // A missing adjoint for a non-differentiated argument (a data pointer)
    // must not suppress a reverse_forw that is only needed for its stores:
    // suppressing it silently drops the pre-call state the reverse sweep
    // relies on. The missing slot is filled with a null-pointer or zero
    // literal, which is why this is restricted to calls whose returned
    // ValueAndAdjoint is unused: those bodies only replay the primal.
    // Recording the ranges replaces what the reverse_forw was carrying, so the
    // primal is enough here too.
    if (useRangeRecords && m_RestoreTracker) {
      for (const RecordedRange& R : recordedRanges) {
        llvm::SmallVector<Expr*, 2> args{CloneNode(R.Buffer),
                                         CloneNode(R.Bound)};
        addToCurrentBlock(BuildCallExprToMemFn(CloneNode(m_RestoreTracker),
                                               "store_range", args),
                          direction::forward);
      }
    } else if (useRangeRecords) {
      llvm::SmallVector<Stmt*, 4> peeksBefore;
      llvm::SmallVector<Stmt*, 8> peeksAfter;
      for (const RecordedRange& R : recordedRanges) {
        QualType tapeTy = GetCladTapeOfType(R.Elem);
        Expr* tape =
            BuildDeclRef(GlobalStoreImpl(tapeTy, "_rec", getZeroInit(tapeTy)));
        auto call = [&](const char* name, llvm::SmallVector<Expr*, 3> args) {
          return GetFunctionCall(name, "clad", args);
        };
        addToCurrentBlock(
            call("record_range",
                 {CloneNode(tape), CloneNode(R.Buffer), CloneNode(R.Bound)}),
            direction::forward);
        peeksBefore.push_back(
            call("peek_range",
                 {CloneNode(tape), CloneNode(R.Buffer), CloneNode(R.Bound)}));
        // The pullback's own replay mutates what the first peek put back, so
        // the pre-call state has to be replayed again before the sweep moves
        // on to statements that precede this call.
        peeksAfter.push_back(
            call("peek_range",
                 {CloneNode(tape), CloneNode(R.Buffer), CloneNode(R.Bound)}));
        peeksAfter.push_back(
            call("drop_range", {CloneNode(tape), CloneNode(R.Bound)}));
      }
      Stmts& block = getCurrentBlock(direction::reverse);
      auto* it = std::begin(block) + insertionPoint;
      block.insert(it, peeksBefore.begin(), peeksBefore.end());
      std::size_t postPullback = insertionPoint + peeksBefore.size() +
                                 PreCallStmts.size() +
                                 (OverloadedDerivedFn ? 1 : 0);
      it = std::begin(block) + postPullback;
      block.insert(it, peeksAfter.begin(), peeksAfter.end());
    }

    // A reshaping call needs its reverse_forw to give the adjoint a buffer.
    bool inReverseForw =
        m_DiffReq.Mode == DiffMode::reverse_mode_forward_pass && MD &&
        MD->isInstance() && !MD->isConst() &&
        utils::isMemoryType(MD->getThisType()->getPointeeType());
    if (!PostCallStmts.empty()) {
      Stmts& block = getCurrentBlock(direction::reverse);
      std::size_t postPullback =
          insertionPoint + PreCallStmts.size() + (OverloadedDerivedFn ? 1 : 0);
      block.insert(std::begin(block) + postPullback, PostCallStmts.begin(),
                   PostCallStmts.end());
    }

    if (!useRangeRecords && !restoresNothing && calleeFnForwPassFD &&
        (!hasDynamicNonDiffParams || !needsForwPass) &&
        (((hasStoredParams || writesThroughValueArg) && !recordsAreDead &&
          !callerRestoresWrites) ||
         needsForwPass || !pullbackStateType.isNull() || inReverseForw)) {
      llvm::SmallVector<Expr*, 16> forwCallArgs(CallArgs.begin(),
                                                CallArgs.end());
      InsertTemplateTagArgs(FD, forwCallArgs,
                            (bool)MD && MD->isInstance() &&
                                !isLambdaCallOperator(MD));
      if (const auto* CD = dyn_cast<CXXConversionDecl>(FD)) {
        Expr* tag = utils::GetCladTagExpr(m_Sema, CD->getConversionType());
        // A derived reverse_forw is a member called on the object, (Tag,
        // d_obj); a custom one is free and takes (Tag, &obj, d_obj).
        if (isa<CXXMethodDecl>(calleeFnForwPassFD)) {
          forwCallArgs.push_back(tag);
        } else {
          Expr*& obj = forwCallArgs.front();
          if (!utils::isArrayOrPointerType(obj->getType())) {
            if (obj->isPRValue())
              obj = StoreAndRef(obj, direction::forward, "_t",
                                /*forceDeclCreation=*/true);
            obj = BuildOp(UO_AddrOf, obj);
          }
          forwCallArgs.insert(forwCallArgs.begin(), tag);
        }
      }
      std::size_t FirstAdjointArg = forwCallArgs.size();
      forwCallArgs.insert(forwCallArgs.end(), revForwAdjointArgs.begin(),
                          revForwAdjointArgs.end());
      // FIXME: A reverse_forw takes as writable the adjoint of the object or
      // parameter it returns a reference into, but the reverse_forw calling it
      // may hold that adjoint as const: it copies the constness of its own
      // parameter. An adjoint is clad's writable storage, so cast the const
      // away until reverse_forw signatures agree on it.
      for (std::size_t I = FirstAdjointArg,
                       E = std::min<std::size_t>(
                           FirstAdjointArg + revForwAdjointArgs.size(),
                           calleeFnForwPassFD->getNumParams());
           I < E; ++I)
        forwCallArgs[I] = castAwayAdjointConst(
            m_Sema, forwCallArgs[I],
            calleeFnForwPassFD->getParamDecl(I)->getType());
      // Pass the same _state carrier the pullback receives, so the reverse_forw
      // fills it in the forward sweep. It precedes any restore_tracker, which
      // remains the trailing argument.
      if (Expr* st = getPullbackStateRef())
        forwCallArgs.push_back(CloneNode(st));
      // Build the restore_tracker parameter
      // ```
      // clad::restore_tracker _tracker0 = {};
      // f_reverse_forw(..., _tracker0);
      // ...
      // _tracker0.restore();
      // f_pullback(...);
      // _tracker0.restore();
      // ```
      // The tracker restores the pre-call state twice: once so the pullback's
      // forward replay starts from it, and once after the pullback, whose
      // replay re-mutates the very state the first restore put back, so that
      // earlier reverse-sweep consumers see pre-call values again.
      Expr* trackerExpr = nullptr;
      if (usingRestoreTracker) {
        if (m_RestoreTracker) {
          // If the current function already has a restore tracker (i.e. a
          // reverse_forw is being built), just propagate the restore_tracker.
          // ```
          // f_reverse_forw(..., clad::restore_tracker& _tracker0) {
          //   g_reverse_forw(..., _tracker0); // do not generate a new tracker
          // ```
          // Do not propagate when every mutable argument is storage owned by
          // one of this reverse_forw's locals: those addresses are dead by
          // the time the caller restores, so a record of them would write
          // into freed memory. Such state is caller-invisible, so a
          // throwaway tracker is enough. (Reaching here with
          // mutatesOnlyOwnLocals means the reverse_forw was taken for a
          // reason other than its records -- see recordsAreDead above.)
          if (mutatesOnlyOwnLocals) {
            if (!m_UnusedRestoreTracker) {
              VarDecl* unusedDecl = GlobalStoreImpl(
                  trackerType, "_tracker_unused", getZeroInit(trackerType));
              m_UnusedRestoreTracker = BuildDeclRef(unusedDecl);
            }
            trackerExpr = m_UnusedRestoreTracker;
          } else {
            trackerExpr = m_RestoreTracker;
          }
        } else {
          Expr* trackerPop = nullptr;
          if (isInsideLoop()) {
            // Every iteration needs its own snapshot: one tracker shared by
            // the whole loop keeps only the first iteration's values, since
            // storing an address twice keeps the first store. Tape a fresh
            // tracker per iteration and pop it once its reverse iteration is
            // done.
            Expr* freshTracker =
                utils::BuildDefaultConstructExpr(m_Sema, trackerType);
            auto CladTape =
                MakeCladTapeFor(freshTracker, "_tracker", trackerType);
            addToCurrentBlock(CladTape.Push, direction::forward);
            trackerExpr = CladTape.Last();
            trackerPop = CladTape.Pop;
          } else {
            // Otherwise, generate the declaration
            // ``clad::restore_tracker _tracker0 = {};``
            // The declaration must live at function scope: the matching
            // restore() below goes into the reverse sweep, which for a call
            // inside a branch is a different block than the forward one, so a
            // block-local declaration would leave the reverse-sweep reference
            // out of scope. A clear() at the former declaration point keeps
            // the per-visit semantics (only state recorded since the last
            // forward visit is restored).
            VarDecl* trackerDecl = GlobalStoreImpl(trackerType, "_tracker",
                                                   getZeroInit(trackerType));
            Expr* clearCall =
                BuildCallExprToMemFn(BuildDeclRef(trackerDecl),
                                     /*MemberFunctionName=*/"clear",
                                     /*ArgExprs=*/{}, Loc);
            addToCurrentBlock(clearCall);
            trackerExpr = BuildDeclRef(trackerDecl);
          }
          Expr* restoreCall = BuildCallExprToMemFn(
              CloneNode(trackerExpr), /*MemberFunctionName=*/"restore",
              /*ArgExprs=*/{}, Loc);
          it = std::begin(block) + insertionPoint;
          block.insert(it, restoreCall);
          // Re-restore after the pullback's replay; then the loop tape can
          // drop this iteration's tracker.
          Expr* restoreCall2 = BuildCallExprToMemFn(
              CloneNode(trackerExpr), /*MemberFunctionName=*/"restore",
              /*ArgExprs=*/{}, Loc);
          std::size_t postPullback = insertionPoint + 1 + PreCallStmts.size() +
                                     (OverloadedDerivedFn ? 1 : 0);
          it = std::begin(block) + postPullback;
          it = block.insert(it, restoreCall2);
          if (trackerPop)
            block.insert(std::next(it), trackerPop);
        }
      }
      // Add the tracker as the last argument of the reverse_forw. A propagated
      // m_RestoreTracker is reused across nested reverse_forw calls; clone it.
      if (trackerExpr)
        forwCallArgs.push_back(CloneNode(trackerExpr));
      call = BuildCallExprToFunction(calleeFnForwPassFD, forwCallArgs,
                                     CUDAExecConfig);
      // Sema can reject the reverse-forward call -- e.g. its signature was
      // synthesized for a function clad cannot actually differentiate (an
      // operation reached through an opaque type). Fall through to recreating
      // the original call rather than storing a null expression.
      if (call) {
        QualType forwRetTy = calleeFnForwPassFD->getReturnType();
        bool forwReturnsPair =
            forwRetTy->getAsCXXRecordDecl() &&
            forwRetTy->getAsCXXRecordDecl()->getName() == "ValueAndAdjoint";
        if (!needsForwPass || !forwReturnsPair || resultUnused) {
          // The result is returned by value and its adjoint arrives through
          // dfdx(); like the plain call below, hand back a zero to start a
          // declaration's adjoint from, rather than leaving it uninitialized.
          if (isa<CXXOperatorCallExpr>(CE) || call->getType()->isVoidType() ||
              call->getType()->isReferenceType() || !call->isPRValue())
            return StmtDiff(call);
          return StmtDiff(call, getZeroInit(call->getType()));
        }
        Expr* callRes = nullptr;
        Expr* resValue = nullptr;
        Expr* resAdjoint = nullptr;
        // The adjoint increment built below goes into the reverse sweep.
        // For a call inside a sub-block that is a different block than the
        // forward one, so a block-local store would be out of scope there.
        // Early returns wrap the reverse sweep in lambdas, which must not
        // capture block-locals either. In both cases hoist the store to
        // function scope. A result with reference members cannot be hoisted
        // whole: a reference cannot be declared unset and assigned later.
        // Store it block-locally instead and hoist pointers to the
        // referents, which outlive the block; both sweeps then go through
        // the pointers. (With early returns GlobalStoreAndRef tapes the
        // ValueAndAdjoint store, which also handles reference members.)
        // FIXME: a result mixing reference and non-reference members (only
        // producible by a custom reverse_forw) still emits the block-local
        // form and trips the use-before-declaration integrity check: a
        // pointer into the block-local struct would dangle.
        bool anyRef = false;
        bool allRefs = true;
        if (const auto* RD = call->getType()->getAsCXXRecordDecl())
          for (const FieldDecl* FD : RD->fields()) {
            anyRef |= FD->getType()->isReferenceType();
            allRefs &= FD->getType()->isReferenceType();
          }
        // Outside a loop, pointers to the referents need no tape, early
        // returns or not: a pointer can be declared unset. (A reverse_forw
        // has no reverse sweep to read them; it keeps the result local.)
        bool hoistPointers =
            !isInsideLoop() && anyRef && allRefs &&
            m_DiffReq.hasEarlyReturns() &&
            m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass;
        bool tapeStore =
            isInsideLoop() || (m_DiffReq.hasEarlyReturns() && !hoistPointers);
        if (!tapeStore && !hoistPointers &&
            (getCurrentScope()->isFunctionScope() || (anyRef && !allRefs)))
          callRes = StoreAndRef(call);
        else if (tapeStore || !anyRef)
          callRes = GlobalStoreAndRef(call, /*prefix=*/"_t",
                                      /*force=*/true);
        else {
          callRes = StoreAndRef(call);
          Expr* valueAddr = BuildOp(
              UO_AddrOf, utils::BuildResultMember(m_Sema, getCurrentScope(),
                                                  callRes, "value"));
          Expr* adjointAddr = BuildOp(
              UO_AddrOf, utils::BuildMemberExpr(m_Sema, getCurrentScope(),
                                                CloneNode(callRes), "adjoint"));
          resValue = BuildOp(UO_Deref,
                             GlobalStoreAndRef(valueAddr, valueAddr->getType(),
                                               /*prefix=*/"_t",
                                               /*force=*/true));
          resAdjoint = BuildOp(UO_Deref, GlobalStoreAndRef(adjointAddr,
                                                           /*prefix=*/"_t",
                                                           /*force=*/true));
        }
        if (!resValue) {
          resValue = utils::BuildResultMember(m_Sema, getCurrentScope(),
                                              callRes, "value");
          // Clone the base so `_t0.value` and `_t0.adjoint` own distinct
          // nodes.
          resAdjoint = utils::BuildMemberExpr(m_Sema, getCurrentScope(),
                                              CloneNode(callRes), "adjoint");
        }
        if (Expr* add_assign = BuildDiffIncrement(resAdjoint)) {
          Stmts& block = getCurrentBlock(direction::reverse);
          it = std::begin(block) + insertionPoint;
          block.insert(it, add_assign);
          QualType retTy = FD->getReturnType();
          bool pullbackTookSeed =
              !(utils::isNonConstReferenceType(retTy) ||
                retTy->isPointerType() || retTy->isVoidType());
          if (OverloadedDerivedFn && MD && MD->isInstance() &&
              retTy->isReferenceType() && pullbackTookSeed) {
            bool paramsCarryAdjoint = false;
            for (const ParmVarDecl* PVD : FD->parameters()) {
              QualType PT = PVD->getType();
              // IsDifferentiableType counts integers as real types
              if (PT.getCanonicalType()->isIntegerType())
                continue;
              paramsCarryAdjoint |= utils::IsDifferentiableType(PT);
            }
            if (!paramsCarryAdjoint && pullbackBlock) {
              auto* pullbackIt = std::find(std::begin(*pullbackBlock),
                                           std::end(*pullbackBlock),
                                           cast<Stmt>(OverloadedDerivedFn));
              if (pullbackIt != std::end(*pullbackBlock))
                pullbackBlock->erase(pullbackIt);
            }
          }
        }
        return StmtDiff(resValue, resAdjoint);
      }
    } // Recreate the original call expression.

    const auto* OCE = dyn_cast<CXXOperatorCallExpr>(CE);
    if (OCE)
      call = BuildOperatorCall(OCE->getOperator(), CallArgs);
    else {
      Expr* clonedCallee = Clone(CE->getCallee());
      if (MD && MD->isInstance()) {
        Expr* base = CallArgs.front();
        // The receiver has already been visited. Keep the resolved member and
        // its qualifiers/template arguments, but use the transformed receiver.
        if (MD->getRefQualifier() == RQ_RValue && base->isLValue())
          base = utils::BuildStaticCastToRValue(m_Sema, base);
        auto* member = cast<MemberExpr>(clonedCallee->IgnoreParenImpCasts());
        if (isa<ParenExpr>(member->getBase()->IgnoreImpCasts()) &&
            !isa<ParenExpr>(base))
          base = utils::BuildParenExpr(m_Sema, base);
        member->setBase(base);
        CallArgs.erase(CallArgs.begin());
      }
      call = m_Sema
                 .ActOnCallExpr(getCurrentScope(), clonedCallee, Loc, CallArgs,
                                Loc, CUDAExecConfig)
                 .get();
    }

    // A call that writes its arguments, inside a larger expression, runs in
    // place: a later call in the expression sees what it wrote, and it runs
    // even when nothing reads its value.
    if (hasStoredParams && m_DiffReq.isCallInExpression(CE)) {
      if (isInsideLoop())
        call = GlobalStoreAndRef(call, "_t", /*force=*/true);
      else
        call = StoreAndRef(call, direction::forward, "_t",
                           /*forceDeclCreation=*/true);
    }

    // Resolve zero_like before storing the primal so a failed lookup leaves
    // no extra temporaries or loop tapes on the fallback path.
    if (FunctionDecl* zeroLike =
            m_DiffReq.getDefaultAdjoint(m_Sema, CE, nonDiff)) {
      auto storeForReverse = [this](Expr* value, llvm::StringRef prefix) {
        if (isInsideLoop())
          return GlobalStoreAndRef(value, prefix, /*force=*/true);
        return StoreAndRef(value, direction::forward, prefix,
                           /*forceDeclCreation=*/true);
      };
      Expr* callRef = storeForReverse(call, /*prefix=*/"_t");
      if (CE == m_UnusedAdjointExpr)
        return StmtDiff(callRef);

      llvm::SmallVector<Expr*, 1> args{CloneNode(callRef)};
      Expr* adjoint = BuildCallExpr(BuildDeclRef(zeroLike), args);
      Expr* adjointRef = storeForReverse(adjoint, /*prefix=*/"_r");
      return StmtDiff(callRef, adjointRef);
    }

    if (OCE)
      return StmtDiff(call);
    return StmtDiff(call, getZeroInit(call->getType()));
  }

  void ReverseModeVisitor::GetMultiArgCentralDiffCall(
      Expr* targetFuncCall, QualType retType, unsigned numArgs, Expr* dfdx,
      llvm::SmallVectorImpl<Stmt*>& PreCallStmts,
      llvm::SmallVectorImpl<Expr*>& args,
      llvm::SmallVectorImpl<Expr*>& outputArgs,
      Expr* CUDAExecConfig /*=nullptr*/) {
    m_Builder.noteFallbackDecision();
    // Off, the adjoints keep the zero they were declared with.
    if (!m_DiffReq.EnableNumericalDiffFallback)
      return;
    int printErrorInf = m_Builder.shouldPrintNumDiffErrs();
    llvm::SmallVector<Expr*, 16U> NumDiffArgs = {};
    NumDiffArgs.push_back(targetFuncCall);
    // build the output array declaration.
    Expr* size =
        ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context, numArgs);
    QualType GradType = clad_compat::getConstantArrayType(
        m_Context, retType,
        llvm::APInt(m_Context.getTargetInfo().getIntWidth(), numArgs),
        /*SizeExpr=*/size,
        /*ASM=*/clad_compat::ArraySizeModifier_Normal,
        /*IndexTypeQuals*/ 0);
    Expr* zero =
        ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context, 0);
    Expr* init = BuildInitList({zero});
    auto* VD = BuildVarDecl(GradType, "_grad", init);

    NumDiffArgs.push_back(BuildDeclRef(VD));
    NumDiffArgs.push_back(ConstantFolder::synthesizeLiteral(
        m_Context.IntTy, m_Context, printErrorInf));

    // Build the tape push expressions.
    VD->setLocation(m_DiffReq->getLocation());
    for (unsigned i = 0, e = numArgs; i < e; i++) {
      Expr* gradRef = BuildDeclRef(VD);
      Expr* idx =
          ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context, i);
      Expr* gradElem = BuildArraySubscript(gradRef, idx);
      // dfdx is reused for every argument; clone so the products do not share.
      Expr* gradExpr = BuildOp(BO_Mul, CloneNode(dfdx), gradElem);
      // Inputs were not pointers, so the output args are not in global GPU
      // memory. Hence, no need to use atomic ops.
      Expr* dArgE = cast<UnaryOperator>(outputArgs[i])->getSubExpr();
      auto* dArgVD = cast<VarDecl>(cast<DeclRefExpr>(dArgE)->getDecl());
      SetDeclInit(dArgVD, gradExpr);
      // args[i] is also embedded in targetFuncCall (the reconstructed primal
      // call); clone so the numerical-diff call does not share the node.
      NumDiffArgs.push_back(CloneNode(args[i]));
    }
    Expr* call = BuildNumericalDiffCall("central_difference", NumDiffArgs,
                                        CUDAExecConfig);
    // The call and the `_grad` declaration must go before the declarations of
    // `_r` temporaries.
    PreCallStmts.insert(PreCallStmts.begin(), call);
    PreCallStmts.insert(PreCallStmts.begin(), BuildDeclStmt(VD));
  }

  StmtDiff ReverseModeVisitor::VisitUnaryOperator(const UnaryOperator* UnOp) {
    auto opCode = UnOp->getOpcode();
    Expr* valueForRevPass = nullptr;
    StmtDiff diff{};
    Expr* E = UnOp->getSubExpr();
    // If it is a post-increment/decrement operator, its result is a reference
    // and we should return it.
    Expr* ResultRef = nullptr;

    // For increment/decrement of pointer, perform the same on the
    // derivative pointer also.
    bool isPointerOp = E->getType()->isPointerType();

    if (opCode == UO_Plus)
      // xi = +xj
      // dxi/dxj = +1.0
      // df/dxj += df/dxi * dxi/dxj = df/dxi
      diff = Visit(E, dfdx());
    else if (opCode == UO_Minus) {
      // xi = -xj
      // dxi/dxj = -1.0
      // df/dxj += df/dxi * dxi/dxj = -df/dxi
      auto* d = BuildOp(UO_Minus, dfdx());
      diff = Visit(E, d);
    } else if (opCode == UO_PostInc || opCode == UO_PostDec) {
      diff = Visit(E, dfdx());
      Expr* diff_dx = diff.getExpr_dx();
      // diff_dx (the adjoint pointer) is mirrored in the forward and reverse
      // passes and also returned as ResultRef; clone at each op so the three
      // uses do not share the node.
      if (isPointerOp)
        addToCurrentBlock(BuildOp(opCode, CloneNode(diff_dx)),
                          direction::forward);
      auto op = opCode == UO_PostInc ? UO_PostDec : UO_PostInc;
      if (m_DiffReq.shouldBeRecorded(E))
        addToCurrentBlock(BuildOp(op, Clone(diff.getRevSweepAsExpr())),
                          direction::reverse);
      if (isPointerOp)
        addToCurrentBlock(BuildOp(op, CloneNode(diff_dx)), direction::reverse);

      ResultRef = diff_dx;
      valueForRevPass = diff.getRevSweepAsExpr();
      if (m_ExternalSource)
        m_ExternalSource->ActBeforeFinalizingPostIncDecOp(diff);
    } else if (opCode == UO_PreInc || opCode == UO_PreDec) {
      diff = Visit(E, dfdx());
      Expr* diff_dx = diff.getExpr_dx();
      // Clone the adjoint pointer for the forward and reverse mirror ops so
      // they do not share the node (see the post-inc/dec case above).
      if (isPointerOp)
        addToCurrentBlock(BuildOp(opCode, CloneNode(diff_dx)),
                          direction::forward);
      auto op = opCode == UO_PreInc ? UO_PreDec : UO_PreInc;
      if (m_DiffReq.shouldBeRecorded(E))
        addToCurrentBlock(BuildOp(op, Clone(diff.getRevSweepAsExpr())),
                          direction::reverse);
      if (isPointerOp)
        addToCurrentBlock(BuildOp(op, CloneNode(diff_dx)), direction::reverse);
      auto binOp = opCode == UO_PreInc ? BinaryOperatorKind::BO_Add
                                       : BinaryOperatorKind::BO_Sub;
      auto* sum = BuildOp(
          binOp, diff.getRevSweepAsExpr(),
          ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context, 1));
      valueForRevPass = utils::BuildParenExpr(m_Sema, sum);
    } else if (opCode == UnaryOperatorKind::UO_Real ||
               opCode == UnaryOperatorKind::UO_Imag) {
      diff = Visit(E);
      ResultRef = BuildOp(opCode, diff.getExpr_dx());
      /// Create and add `__real r += dfdx()` expression.
      if (dfdx()) {
        Expr* add_assign = BuildOp(BO_AddAssign, ResultRef, dfdx());
        // Add it to the body statements.
        addToCurrentBlock(add_assign, direction::reverse);
      }
    } else if (opCode == UnaryOperatorKind::UO_AddrOf) {
      diff = Visit(E);
      Expr* cloneE = RebuildAddrOf(diff.getExpr());
      Expr* derivedE = BuildOp(UnaryOperatorKind::UO_AddrOf, diff.getExpr_dx());
      return {cloneE, derivedE};
    } else if (opCode == UnaryOperatorKind::UO_Deref) {
      beginBlock(direction::reverse);
      diff = Visit(E);
      Stmts revBlock = EndBlockWithoutCreatingCS(direction::reverse);
      Expr* cloneE = BuildOp(UnaryOperatorKind::UO_Deref, diff.getExpr());

      // If we have a pointer to a member expression, which is
      // non-differentiable, we just return a clone of the original expression.
      if (auto* ME = dyn_cast<MemberExpr>(diff.getExpr()))
        if (clad::utils::hasNonDifferentiableAttribute(ME->getMemberDecl()))
          return {cloneE};

      Expr* diff_dx = diff.getExpr_dx();
      Expr* derivedE = BuildOp(UnaryOperatorKind::UO_Deref, diff_dx);
      // Create the (target += dfdx) statement.
      if (Expr* add_assign = BuildDiffIncrement(derivedE))
        addToCurrentBlock(add_assign, direction::reverse);
      for (Stmt* S : revBlock)
        addToCurrentBlock(S, direction::reverse);
      return {cloneE, derivedE};
    } else if (opCode == UnaryOperatorKind::UO_Extension) {
      diff = Visit(E);
      ResultRef = diff.getExpr_dx();
      valueForRevPass = diff.getRevSweepAsExpr();
    } else {
      if (opCode != UO_LNot)
        // We should only output warnings on visiting boolean conditions
        // when it is related to some indepdendent variable and causes
        // discontinuity in the function space.
        // FIXME: We should support boolean differentiation or ignore it
        // completely
        unsupportedOpWarn(UnOp->getOperatorLoc());
      diff = Visit(E);
      ResultRef = diff.getExpr_dx();
    }
    Expr* op = BuildOp(opCode, diff.getExpr());
    return StmtDiff(op, ResultRef, valueForRevPass);
  }

  StmtDiff
  ReverseModeVisitor::VisitBinaryOperator(const BinaryOperator* BinOp) {
    auto opCode = BinOp->getOpcode();
    StmtDiff Ldiff{};
    StmtDiff Rdiff{};
    Expr* valueForRevPass = nullptr;
    auto* L = BinOp->getLHS();
    auto* R = BinOp->getRHS();
    // If it is an assignment operator, its result is a reference to LHS and
    // we should return it.
    Expr* ResultRef = getZeroInit(BinOp->getType());

    bool isPointerOp =
        L->getType()->isPointerType() || R->getType()->isPointerType();

    if (opCode == BO_Add) {
      // xi = xl + xr; dxi/dxl = dxi/dxr = 1, so df/dxl and df/dxr each +=
      // df/dxi. Both operands claim the same seed: the first to pull takes it,
      // the other gets a clone; an operand that never pulls builds nothing.
      SeedClaim seed(*this, dfdx());
      Ldiff = seed ? Visit(L, [&seed]() -> Expr* { return seed.claim(); })
                   : Visit(L, static_cast<Expr*>(nullptr));
      Rdiff = seed ? Visit(R, [&seed]() -> Expr* { return seed.claim(); })
                   : Visit(R, static_cast<Expr*>(nullptr));
    } else if (opCode == BO_Sub) {
      // xi = xl - xr; df/dxl += df/dxi, df/dxr += -df/dxi.
      SeedClaim seed(*this, dfdx());
      Ldiff = seed ? Visit(L, [&seed]() -> Expr* { return seed.claim(); })
                   : Visit(L, static_cast<Expr*>(nullptr));
      Rdiff = seed ? Visit(R,
                           [this, &seed]() -> Expr* {
                             return BuildOp(UO_Minus, seed.claim());
                           })
                   : Visit(R, static_cast<Expr*>(nullptr));
    } else if (opCode == BO_Mul) {
      // xi = xl * xr
      // dxi/xl = xr
      // df/dxl += df/dxi * dxi/xl = df/dxi * xr
      // Create uninitialized "global" variable for the right multiplier.
      // It will be assigned later after R is visited and cloned. This allows
      // to reduce cloning complexity and only clones once. Storing it in a
      // global variable allows to save current result and make it accessible
      // in the reverse pass.
      // A factor that does not vary has no adjoint, and the other factor is
      // read only by that adjoint: it is stored only for a varied factor.
      bool diffL = !m_DiffReq.carriesNoDerivative(L);
      bool diffR = !m_DiffReq.carriesNoDerivative(R);
      DelayedStoreResult RDelayed = DelayedGlobalStoreAndRef(
          R, /*prefix=*/"_t", /*forceStore=*/false, /*isNeeded=*/diffL);
      StmtDiff& RResult = RDelayed.Result;

      // dl = df/dxi * xr (for L), built lazily so a constant L builds nothing.
      // dl and dr claim the shared seed -- one takes it raw, the other clones
      // -- so it is never orphaned nor doubly parented.
      SeedClaim seed(*this, dfdx());
      Ldiff = seed && diffL
                  ? Visit(L,
                          [this, &seed,
                           rp = RResult.getRevSweepAsExpr()]() -> Expr* {
                            return BuildOp(BO_Mul, seed.claim(), CloneNode(rp));
                          })
                  : Visit(L, static_cast<Expr*>(nullptr));
      // dxi/xr = xl
      // df/dxr += df/dxi * dxi/xr = df/dxi * xl
      // Store left multiplier and assign it with L.
      StmtDiff LStored = Ldiff;
      // Catch the pop statement and emit it after
      // the LStored value is used.
      // This workaround is necessary because GlobalStoreAndRef
      // is designed to work with the reversed order of statements
      // in the reverse sweep and in RMV::VisitBinaryOperator
      // the order is not reversed.
      beginBlock(direction::reverse);
      if (diffR && !utils::ShouldRecompute(LStored.getExpr(), m_Context))
        LStored = GlobalStoreAndRef(LStored.getExpr(), /*prefix=*/"_t",
                                    /*force=*/true);
      Stmt* LPop = endBlock(direction::reverse);
      // dr = xl * df/dxi (for R), built lazily; claims the shared seed (a clone
      // if dl already took it raw).
      Rdiff = seed && diffR
                  ? Visit(R,
                          [this, &seed,
                           lp = LStored.getRevSweepAsExpr()]() -> Expr* {
                            return BuildOp(BO_Mul, CloneNode(lp), seed.claim());
                          })
                  : Visit(R, static_cast<Expr*>(nullptr));
      // Assign right multiplier's variable with R.
      RDelayed.Finalize(Rdiff.getExpr());
      addToCurrentBlock(utils::unwrapIfSingleStmt(LPop), direction::reverse);
      std::tie(Ldiff, Rdiff) = std::make_pair(LStored, RResult);
    } else if (opCode == BO_Div) {
      // xi = xl / xr
      // dxi/xl = 1 / xr
      // df/dxl += df/dxi * dxi/xl = df/dxi * (1/xr)
      auto RDelayed = DelayedGlobalStoreAndRef(R, /*prefix=*/"_t",
                                               /*forceStore=*/true);
      StmtDiff& RResult = RDelayed.Result;
      Expr* RRev = RResult.getRevSweepAsExpr();
      if (dfdx())
        RRev = StoreAndRef(RRev, direction::reverse);
      Expr* dl = nullptr;
      if (dfdx())
        dl = BuildOp(BO_Div, CloneNode(dfdx()), CloneNode(RRev));
      Ldiff = Visit(L, dl);
      StmtDiff LStored = Ldiff;
      // Catch the pop statement and emit it after
      // the LStored value is used.
      // This workaround is necessary because GlobalStoreAndRef
      // is designed to work with the reversed order of statements
      // in the reverse sweep and in RMV::VisitBinaryOperator
      // the order is not reversed.
      // Only the derivative with respect to the denominator reads the
      // numerator, and a constant denominator has none.
      Expr::EvalResult dummy;
      bool diffR =
          !R->EvaluateAsConstantExpr(dummy, m_Context) || RDelayed.needsUpdate;
      beginBlock(direction::reverse);
      if (diffR && !utils::ShouldRecompute(LStored.getExpr(), m_Context))
        LStored = GlobalStoreAndRef(LStored.getExpr(), /*prefix=*/"_t",
                                    /*force=*/true);
      Stmt* LPop = endBlock(direction::reverse);
      if (diffR) {
        // dxi/xr = -xl / (xr * xr)
        // df/dxl += df/dxi * dxi/xr = df/dxi * (-xl /(xr * xr))
        // Wrap R * R in parentheses: (R * R). otherwise code like 1 / R * R is
        // produced instead of 1 / (R * R).
        Expr* dr = nullptr;
        if (dfdx()) {
          Expr* RxR =
              BuildParens(BuildOp(BO_Mul, CloneNode(RRev), CloneNode(RRev)));
          dr = BuildOp(
              BO_Mul, dfdx(),
              BuildOp(
                  UO_Minus,
                  BuildParens(BuildOp(
                      BO_Div, CloneNode(LStored.getRevSweepAsExpr()), RxR))));
          dr = StoreAndRef(dr, direction::reverse);
        }
        Rdiff = Visit(R, dr);
        RDelayed.Finalize(Rdiff.getExpr());
      }
      addToCurrentBlock(utils::unwrapIfSingleStmt(LPop), direction::reverse);
      std::tie(Ldiff, Rdiff) = std::make_pair(LStored, RResult);
    } else if (BinOp->isAssignmentOp()) {
      assert(L->isModifiableLvalue(m_Context) == Expr::MLV_Valid &&
             "LHS of an assignment is not modifiable");

      // Visit LHS, but delay emission of its derivative statements, save them
      // in Lblock
      beginBlock(direction::reverse);
      Ldiff = Visit(L, dfdx());

      // Re-evaluate the element access in the reverse pass, as for an array
      // subscript, instead of storing its address.
      if (L->HasSideEffects(m_Context) &&
          !(utils::isPureElementAccess(L, m_Context) &&
            utils::isPureElementAccess(Ldiff.getExpr(), m_Context))) {
        Expr* E = Ldiff.getExpr();
        llvm::SmallVector<Expr*, 4> returnExprs;
        utils::GetInnermostReturnExpr(E, returnExprs);
        if (returnExprs.size() == 1) {
          // Only an lvalue inside E, such as `t` in `(t = x) = y`, leaves
          // something to do first. When E is the lvalue itself, evaluating it
          // as a statement would repeat its side effects.
          if (returnExprs[0] != E) {
            addToCurrentBlock(E, direction::forward);
            // returnExprs[0] is the innermost lvalue still parented inside E,
            // which was just emitted; clone it so the enclosing assignment
            // rebuilt below (e.g. the outer `= y` in `(t = x) = y`) does not
            // share the node with E.
            Ldiff.updateStmt(CloneNode(returnExprs[0]));
          }
        } else {
          auto* storeE = GlobalStoreAndRef(BuildOp(UO_AddrOf, E));
          Ldiff.updateStmt(BuildOp(UO_Deref, storeE));
        }
      }

      // `%=`, `&=`, `|=`, `^=`, `<<=` and `>>=` act on integers and their
      // result is piecewise constant in both operands.
      BinaryOperatorKind baseOp =
          BinOp->isCompoundAssignmentOp()
              ? BinaryOperator::getOpForCompoundAssignment(opCode)
              : opCode;
      bool isDiscreteAssign = baseOp == BO_Rem ||
                              BinaryOperator::isBitwiseOp(baseOp) ||
                              BinaryOperator::isShiftOp(baseOp);

      bool indepSides = false;
      if (opCode == BO_Assign || opCode == BO_AddAssign ||
          opCode == BO_SubAssign) {
        llvm::SmallVector<Expr*, 4> LHSExprs;
        utils::GetInnermostReturnExpr(L, LHSExprs);
        if (LHSExprs.size() == 1) {
          if (const auto* DRE = dyn_cast<DeclRefExpr>(LHSExprs[0])) {
            const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
            if (VD->getType()->isRealType() &&
                !utils::exprDependsOnVarDecl(R, VD))
              indepSides = true;
          }
        }
      }

      Stmts Lblock = EndBlockWithoutCreatingCS(direction::reverse);

      Expr* LCloned = Ldiff.getExpr();
      // For x, ResultRef is _d_x, for x[i] its _d_x[i], for reference exprs
      // like (x = y) it propagates recursively, so _d_x is also returned.
      ResultRef = Ldiff.getExpr_dx();
      // If assigned expr is dependent, first update its derivative;
      if (dfdx() && !Lblock.empty()) {
        addToCurrentBlock(*Lblock.begin(), direction::reverse);
        Lblock.erase(Lblock.begin());
      }

      // For an in-place `p = realloc(p, sz)`, realloc frees the old block, so
      // saving p to restore it in the reverse sweep would dangle (and be
      // double-freed at cleanup). Keep the reallocated pointer instead, for
      // both p and its adjoint _d_p.
      bool isReallocAssignment =
          opCode == BO_Assign &&
          AllocCallInfo::recognize(R).isInPlaceRealloc(L);

      // For an in-place realloc whose buffer size we tracked at allocation,
      // undo the resize in the reverse sweep: restore p and its adjoint _d_p to
      // their pre-realloc byte size so statements that ran before the realloc
      // access valid indices again (clad::reverse_realloc also zeroes the
      // re-grown adjoint tail). Without a tracked size we fall back to keeping
      // the reallocated pointer, which is correct only for grow/same-size.
      if (isReallocAssignment) {
        const auto* pDRE = cast<DeclRefExpr>(L->IgnoreParenCasts());
        // Resolve the pointer to its adjoint record via the primal clone (the
        // key m_Variables uses), then read the allocation-size shadow off it.
        auto replIt = m_DeclReplacements.find(cast<VarDecl>(pDRE->getDecl()));
        auto varIt = replIt == m_DeclReplacements.end()
                         ? m_Variables.end()
                         : m_Variables.find(replIt->second);
        if (varIt != m_Variables.end() && varIt->second.AllocSize) {
          VarDecl* sizeVar = varIt->second.AllocSize;
          Expr* newBytes = AllocCallInfo::recognize(R).getCall()->getArg(1);
          // Capture both sizes in the forward pass. The reverse sweep must use
          // the sizes as they were at the realloc, but the operands may refer
          // to variables whose values differ by the time the sweep runs, so
          // neither can be re-evaluated there. oldBytes reads the shadow before
          // it advances; newBytes is stored once and reused for the update.
          Expr* oldBytes =
              StoreAndRef(BuildDeclRef(sizeVar), direction::forward, "_t",
                          /*forceDeclCreation=*/true);
          Expr* newBytesRef = StoreAndRef(Clone(newBytes), direction::forward,
                                          "_t", /*forceDeclCreation=*/true);
          addToCurrentBlock(
              BuildOp(BO_Assign, BuildDeclRef(sizeVar), Clone(newBytesRef)),
              direction::forward);
          auto buildReverseRealloc = [&](Expr* ptr, bool zeroTail) {
            Expr* zt = new (m_Context)
                CXXBoolLiteralExpr(zeroTail, m_Context.BoolTy, noLoc);
            llvm::SmallVector<Expr*, 4> args = {Clone(ptr), Clone(oldBytes),
                                                Clone(newBytesRef), zt};
            Expr* call = GetFunctionCall("reverse_realloc", "clad", args);
            // reverse_realloc returns void*; cast back to the pointer's type.
            TypeSourceInfo* TSI =
                m_Context.getTrivialTypeSourceInfo(ptr->getType(), noLoc);
            call = m_Sema.BuildCStyleCastExpr(noLoc, TSI, noLoc, call).get();
            return BuildOp(BO_Assign, Clone(ptr), call);
          };
          addToCurrentBlock(buildReverseRealloc(L, /*zeroTail=*/false),
                            direction::reverse);
          addToCurrentBlock(buildReverseRealloc(ResultRef, /*zeroTail=*/true),
                            direction::reverse);
        }
      }

      // Store the value of the LHS of the assignment in the forward pass
      // and restore it in the reverse pass. A store the forward sweep leaves
      // out changes nothing to restore.
      if (m_DiffReq.shouldBeRecorded(L) && !isReallocAssignment &&
          !m_DiffReq.isUnreadCall(BinOp)) {
        // In a loop a call-shaped LHS (`v[i]` through a user-defined
        // operator[] or at()) is restored by re-evaluating the lvalue rather
        // than through the call's cached result pointer, whose per-iteration
        // target the reverse sweep may already have destroyed. The accessor
        // therefore runs once more per stored assignment.
        bool callLValue = isa<CallExpr>(L->IgnoreParenImpCasts());
        // Clone: LCloned is also consumed by the forward reconstruction, so
        // the store/restore must not share it.
        Expr* storeE =
            (isInsideLoop() && callLValue) ? Clone(L) : CloneNode(LCloned);
        StmtDiff pushPop = StoreAndRestore(storeE);
        addToCurrentBlock(pushPop.getStmt(), direction::forward);
        addToCurrentBlock(pushPop.getStmt_dx(), direction::reverse);
        if (isInsideOMPBlock) {
          // The push/pop already went into the loop body above; the OpenMP
          // residual sweep emits them once more after the loop, so it needs
          // its own nodes -- reusing these objects would place one statement
          // under two parents.
          addToBlock(CloneNode(pushPop.getStmt()), m_OMPBlocks);
          addToBlock(CloneNode(pushPop.getStmt_dx()), m_OMPReverseBlocks);
        }
      }

      // A left side without an adjoint, which the activity analysis leaves a
      // local nothing varies, differentiates nothing; the assignment is
      // rebuilt from its visited sides rather than cloned, since a reference
      // promoted to a pointer is read through `*` only once it is visited.
      if (!ResultRef)
        return BuildOp(opCode, LCloned, Visit(R).getExpr());
      // We need to store values of derivative pointer variables in forward pass
      // and restore them in reverse pass (except across a realloc, see above).
      if (isPointerOp && !isReallocAssignment) {
        // Ldiff.getExpr_dx() is reused below (ResultRef, the derivative op);
        // clone it for the store/restore so the node is not shared.
        StmtDiff pushPop = StoreAndRestore(CloneNode(Ldiff.getExpr_dx()));
        addToCurrentBlock(pushPop.getStmt(), direction::forward);
        addToCurrentBlock(pushPop.getStmt_dx(), direction::reverse);
      }

      if (m_ExternalSource)
        m_ExternalSource->ActAfterCloningLHSOfAssignOp(LCloned, R, opCode);

      // Save old value for the derivative of LHS, to avoid problems with cases
      // like x = x.
      clang::Expr* oldValue = nullptr;

      // For pointer types, no need to store old derivatives.
      // ResultRef is returned as the adjoint and, for nested compound
      // assignments, reused as the next level's ResultRef; clone it for the
      // old-value store so the stores do not share the node.
      // A discrete assignment passes nothing on, so it needs no old value.
      if (indepSides)
        oldValue = CloneNode(ResultRef);
      else if (!isPointerOp && !isDiscreteAssign)
        oldValue = StoreAndRef(CloneNode(ResultRef), direction::reverse, "_r_d",
                               /*forceDeclCreation=*/true);
      if (opCode == BO_Assign) {
        // Add the statement `dl = 0;`
        Expr* zero = getZeroInit(ResultRef->getType());
        // `dl = 0` is a separate statement from `_r_d0 = dl`; give it its own
        // node so the two do not share ResultRef.
        Expr* assign_zero = BuildOp(BO_Assign, CloneNode(ResultRef), zero);
        if (!isPointerOp && !indepSides)
          addToCurrentBlock(assign_zero, direction::reverse);
        Rdiff = Visit(R, oldValue);
        if (indepSides)
          addToCurrentBlock(assign_zero, direction::reverse);
        valueForRevPass = Rdiff.getRevSweepAsExpr();
      } else if (opCode == BO_AddAssign) {
        Rdiff = Visit(R, oldValue);
        if (!isPointerOp)
          valueForRevPass = BuildOp(BO_Add, Rdiff.getRevSweepAsExpr(),
                                    Ldiff.getRevSweepAsExpr());
      } else if (opCode == BO_SubAssign) {
        Rdiff = Visit(R, BuildOp(UO_Minus, oldValue));
        if (!isPointerOp)
          valueForRevPass = BuildOp(BO_Sub, Ldiff.getRevSweepAsExpr(),
                                    BuildParens(Rdiff.getRevSweepAsExpr()));
      } else if (opCode == BO_MulAssign) {
        // Create a reference variable to keep the result of LHS, since it
        // must be used on 2 places: when storing to a global variable
        // accessible from the reverse pass, and when rebuilding the original
        // expression for the forward pass. This allows to avoid executing
        // same expression with side effects twice. E.g., on
        //   double r = (x *= y) *= z;
        // instead of:
        //   _t0 = (x *= y);
        //   double r = (x *= y) *= z;
        // which modifies x twice, we get:
        //   double & _ref0 = (x *= y);
        //   _t0 = _ref0;
        //   double r = _ref0 *= z;
        if (isInsideLoop())
          // Clone: LCloned is reused as the primal compound-assignment LHS.
          addToCurrentBlock(CloneNode(LCloned), direction::forward);
        // Add the statement `dl = 0;`
        Expr* zero = getZeroInit(ResultRef->getType());
        addToCurrentBlock(BuildOp(BO_Assign, CloneNode(ResultRef), zero),
                          direction::reverse);
        /// Capture all the emitted statements while visiting R
        /// and insert them after `dl += dl * R`
        beginBlock(direction::reverse);
        // LCloned is reused below as the LHS of the primal compound assignment
        // (via Ldiff); clone it here so the reverse-derivative product does not
        // share the node with it.
        Expr* dr = BuildOp(BO_Mul, CloneNode(LCloned), oldValue);
        Rdiff = Visit(R, dr);
        Stmts RBlock = EndBlockWithoutCreatingCS(direction::reverse);
        // Rdiff.getRevSweepAsExpr() aliases the forward expr returned below;
        // clone at each reverse-sweep use so they own distinct nodes. It can
        // also be an un-stored compound expr (`l *= a + b`), so parenthesize
        // it wherever it is embedded under a higher-precedence operator or
        // the printed derivative mis-associates.
        addToCurrentBlock(
            BuildOp(BO_AddAssign, CloneNode(ResultRef),
                    BuildOp(BO_Mul, CloneNode(oldValue),
                            BuildParens(CloneNode(Rdiff.getRevSweepAsExpr())))),
            direction::reverse);
        for (auto& S : RBlock)
          addToCurrentBlock(S, direction::reverse);
        valueForRevPass =
            BuildOp(BO_Mul, BuildParens(CloneNode(Rdiff.getRevSweepAsExpr())),
                    BuildParens(CloneNode(Ldiff.getRevSweepAsExpr())));
        std::tie(Ldiff, Rdiff) = std::make_pair(LCloned, Rdiff.getExpr());
      } else if (opCode == BO_DivAssign) {
        // Add the statement `dl = 0;`
        Expr* zero = getZeroInit(ResultRef->getType());
        addToCurrentBlock(BuildOp(BO_Assign, CloneNode(ResultRef), zero),
                          direction::reverse);
        auto RDelayed = DelayedGlobalStoreAndRef(R, /*prefix=*/"_t",
                                                 /*forceStore=*/true);
        StmtDiff& RResult = RDelayed.Result;
        Expr* RStored =
            StoreAndRef(RResult.getRevSweepAsExpr(), direction::reverse);
        addToCurrentBlock(
            BuildOp(BO_AddAssign, CloneNode(ResultRef),
                    BuildOp(BO_Div, oldValue, CloneNode(RStored))),
            direction::reverse);
        if (isInsideLoop())
          // Clone: LCloned is reused as the primal compound-assignment LHS.
          addToCurrentBlock(CloneNode(LCloned), direction::forward);
        // RStored may be the un-stored reverse-sweep expr itself (StoreAndRef
        // passes simple refs through), which is reused as the primal RHS via
        // RResult below; clone both factors so RxR shares nothing with it.
        Expr* RxR = BuildParens(
            BuildOp(BO_Mul, CloneNode(RStored), CloneNode(RStored)));
        // Clone LCloned (reused as the primal compound-assignment LHS below).
        Expr* dr = BuildOp(
            BO_Mul, CloneNode(oldValue),
            BuildOp(UO_Minus, BuildOp(BO_Div, CloneNode(LCloned), RxR)));
        dr = StoreAndRef(dr, direction::reverse);
        Rdiff = Visit(R, dr);
        RDelayed.Finalize(Rdiff.getExpr());
        // Parenthesize: either side can be a compound expr, which would
        // mis-associate under the division when the derivative is printed.
        valueForRevPass =
            BuildOp(BO_Div, BuildParens(Ldiff.getRevSweepAsExpr()),
                    BuildParens(Rdiff.getRevSweepAsExpr()));
        std::tie(Ldiff, Rdiff) = std::make_pair(LCloned, RResult);
      } else if (isDiscreteAssign) {
        // The overwritten value's adjoint is used up, and nothing flows to R:
        // `dl = 0;`, with R visited for its side effects only.
        Expr* zero = getZeroInit(ResultRef->getType());
        addToCurrentBlock(BuildOp(BO_Assign, CloneNode(ResultRef), zero),
                          direction::reverse);
        Rdiff = Visit(R);
        // Without a value of its own the reverse sweep would fall back to the
        // forward expression and assign a second time. Read the left side
        // instead, which holds the result there.
        valueForRevPass = CloneNode(LCloned);
      } else
        llvm_unreachable("unknown assignment opCode");
      if (m_ExternalSource)
        m_ExternalSource->ActBeforeFinalizingAssignOp(LCloned, ResultRef, R,
                                                      opCode);

      // Output statements from Visit(L).
      for (Stmt* S : Lblock)
        addToCurrentBlock(S, direction::reverse);
    } else if (opCode == BO_Comma) {
      auto* zero =
          ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context, 0);
      Rdiff = Visit(R, dfdx());
      Ldiff = Visit(L, zero);
      valueForRevPass = Rdiff.getRevSweepAsExpr();
      ResultRef = Rdiff.getExpr_dx();
    } else if (opCode == BO_LAnd) {
      VarDecl* condVar = GlobalStoreImpl(m_Context.BoolTy, "_cond",
                                         m_DiffReq.hasEarlyReturns()
                                             ? getZeroInit(m_Context.BoolTy)
                                             : nullptr);
      VarDecl* derivedCondVar = GlobalStoreImpl(
          m_Context.DoubleTy, "_d" + condVar->getNameAsString());
      addToBlock(BuildOp(BO_Assign, BuildDeclRef(derivedCondVar),
                         ConstantFolder::synthesizeLiteral(
                             m_Context.DoubleTy, m_Context, /*val=*/0)),
                 m_Globals);
      Expr* condVarRef = BuildDeclRef(condVar);
      // R itself, not a clone: TBR keys what it records on the original nodes,
      // and a write in R has to find its record.
      Expr* assignExpr = BuildOp(BO_Assign, condVarRef, R);
      m_Variables.emplace(condVar, AdjointInfo{derivedCondVar});
      auto* IfStmt = clad_compat::IfStmt_Create(
          /*Ctx=*/m_Context, /*IL=*/noLoc, /*IsConstexpr=*/false,
          /*Init=*/nullptr, /*Var=*/nullptr,
          /*Cond=*/L, /*LPL=*/noLoc, /*RPL=*/noLoc, /*Then=*/assignExpr,
          /*EL=*/noLoc,
          /*Else=*/nullptr);

      StmtDiff IfStmtDiff = VisitIfStmt(IfStmt);
      addToCurrentBlock(utils::unwrapIfSingleStmt(IfStmtDiff.getStmt()));
      addToCurrentBlock(utils::unwrapIfSingleStmt(IfStmtDiff.getStmt_dx()),
                        direction::reverse);
      auto* condDiffStored = IfStmtDiff.getRevSweepAsExpr();
      // condVarRef is also used in assignExpr above; clone here so they differ.
      // The reverse sweep restores condVar, and a loop assigns it again in
      // each iteration, so the value read back has to be stored.
      return GlobalStoreAndRef(
          BuildOp(BO_LAnd, condDiffStored, CloneNode(condVarRef)),
          m_Context.BoolTy, "_cond", /*force=*/true);
    } else if (opCode == BO_Rem) {
      return BuildOp(opCode, Visit(L).getExpr(), Visit(R).getExpr());
    } else {
      // We should not output any warning on visiting boolean conditions
      // FIXME: We should support boolean differentiation or ignore it
      // completely
      if (!BinOp->isComparisonOp() && !BinOp->isLogicalOp())
        unsupportedOpWarn(BinOp->getOperatorLoc());

      return BuildOp(opCode, Visit(L).getExpr(), Visit(R).getExpr());
    }
    Expr* op = BuildOp(opCode, Ldiff.getExpr(), Rdiff.getExpr());

    // For pointer types.
    if (isPointerOp) {
      if (opCode == BO_Add || opCode == BO_Sub) {
        Expr* derivedL = nullptr;
        Expr* derivedR = nullptr;
        ComputeEffectiveDOperands(Ldiff, Rdiff, derivedL, derivedR);
        if (derivedL == Ldiff.getExpr())
          derivedL = CloneNode(derivedL);
        if (derivedR == Rdiff.getExpr())
          derivedR = CloneNode(derivedR);
        if (opCode == BO_Sub)
          derivedR = BuildParens(derivedR);
        return StmtDiff(op, BuildOp(opCode, derivedL, derivedR),
                        valueForRevPass);
      }
      if (opCode == BO_Assign || opCode == BO_AddAssign ||
          opCode == BO_SubAssign) {
        Expr* derivedL = nullptr;
        Expr* derivedR = nullptr;
        ComputeEffectiveDOperands(Ldiff, Rdiff, derivedL, derivedR);
        // The adjoint of a nested assignment, as in `q = p = x + 1`, is the
        // left-hand side the inner assignment already wrote into, and this
        // assignment's own left-hand side is handed back as its result: both
        // already have parents.
        const auto* nestedAssign =
            dyn_cast<BinaryOperator>(R->IgnoreParenImpCasts());
        if (derivedR == Rdiff.getExpr() ||
            (derivedR && nestedAssign && nestedAssign->isAssignmentOp() &&
             derivedR == Rdiff.getExpr_dx()))
          derivedR = CloneNode(derivedR);
        if (derivedL && derivedL == ResultRef)
          derivedL = CloneNode(derivedL);
        addToCurrentBlock(BuildOp(opCode, derivedL, derivedR),
                          direction::forward);
        if (opCode == BO_Assign && derivedL && derivedR)
          if (Expr* memsetCall = CheckAndBuildCallToMemset(
                  derivedL, derivedR->IgnoreParenCasts()))
            addToCurrentBlock(memsetCall, direction::forward);
      }
    }
    return StmtDiff(op, ResultRef, valueForRevPass);
  }

  QualType ReverseModeVisitor::CloneType(QualType T) {
    QualType dT = VisitorBase::CloneType(T);
    return utils::replaceStdInitListWithCladArray(m_Sema, dT);
  }

  DeclDiff<VarDecl> ReverseModeVisitor::DifferentiateVarDecl(const VarDecl* VD,
                                                             bool keepLocal) {
    // Local declarations are promoted to the function global scope. This
    // procedure is done to make declarations visible in the reverse sweep.
    // The reverse_mode_forward_pass mode does not have a reverse pass so
    // declarations don't have to be moved to the function global scope.
    bool promoteToFnScope =
        !getCurrentScope()->isFunctionScope() &&
        m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass && !keepLocal;
    QualType VDType = VD->getType();
    // A function-scope declaration is not promoted, but with early returns
    // LambdaCaptures::orderCaptureDecls may still split it -- declaration
    // hoisted before the forward-sweep closure, initializer left behind as an
    // assignment -- so it needs the same reassignable type. Except when it is
    // a reference binding a temporary: the pointer that makes a reference
    // reassignable has no lvalue to point at (clad supports neither encoding
    // of one anyway).
    // A reference bound to an xvalue, as std::move(x) is, refers to x as one
    // bound to an lvalue does; only a prvalue gives it a temporary of its own.
    bool bindsTemporary =
        VDType->isReferenceType() &&
        (!VD->getInit() || VD->getInit()->IgnoreImplicit()->isPRValue());
    bool mayBeSplitForEarlyReturn =
        !promoteToFnScope && m_DiffReq.hasEarlyReturns() &&
        getCurrentScope()->isFunctionScope() &&
        m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass && !keepLocal &&
        !bindsTemporary;
    QualType VDCloneType = CloneType(VDType);
    // If the cloned declaration is moved to the function global scope, or may
    // be split for the early-return lambda, change its type to make it
    // reassignable. The split drops its own const, once it knows it happens;
    // the pointer has to be decided here, as it changes how uses are spelled.
    // A reference that owns its temporary is moved as the value it holds.
    if ((promoteToFnScope || mayBeSplitForEarlyReturn) &&
        VDCloneType->isReferenceType())
      VDCloneType =
          bindsTemporary
              ? VDCloneType.getNonReferenceType()
              : m_Context.getPointerType(VDCloneType.getNonReferenceType());
    if (promoteToFnScope)
      VDCloneType.removeLocalConst();
    // A variable-array type carries its size in a stored expression, so the
    // primal and adjoint declarations would otherwise share it. Re-clone the
    // type for such adjoints; other types keep the (possibly promoted)
    // VDCloneType so the reference/const handling above is preserved.
    QualType VDDerivedType =
        isa<VariableArrayType>(VDType)
            ? utils::getNonConstType(CloneType(VDType), m_Sema)
            : utils::getNonConstType(VDCloneType, m_Sema);

    // A reference bound to a temporary owns it, so its adjoint is a value of
    // its own, as for a variable.
    if (bindsTemporary)
      VDDerivedType = utils::getNonConstType(
          CloneType(VDType.getNonReferenceType()), m_Sema);
    bool isRefType = VDType->isReferenceType() && !bindsTemporary;
    // The adjoint is written through, so it is an lvalue reference even for a
    // T&& variable.
    if (isRefType && VDCloneType->isRValueReferenceType())
      VDDerivedType = m_Context.getLValueReferenceType(VDDerivedType);
    bool isPointerType = VDType->isPointerType();

    bool isConstructInit =
        VD->getInit() && isa<CXXConstructExpr>(VD->getInit()->IgnoreImplicit());
    const CXXRecordDecl* RD = VD->getType()->getAsCXXRecordDecl();
    bool isNonAggrClass = RD && !RD->isAggregate();
    bool isLambdaDS = llvm::isa_and_nonnull<LambdaExpr>(VD->getInit());
    // We initialize adjoints with original variables as part of
    // the strategy to maintain the structure of the original variable.
    // After that, we'll zero-initialize the adjoint. e.g.
    // ```
    // std::vector<...> v{x, y, z};
    // std::vector<...> _d_v{v}; // The length of the vector is preserved
    // clad::zero_init(_d_v);
    // ```
    // Also, if the original is initialized with a zero-constructor, it can be
    // used for the adjoint as well.
    bool shouldCopyInitialize =
        isConstructInit && isNonAggrClass &&
        cast<CXXConstructExpr>(VD->getInit()->IgnoreImplicit())->getNumArgs() &&
        utils::isCopyable(VDType->getAsCXXRecordDecl());

    // Temporarily initialize the object with `*nullptr` to avoid
    // a potential error because of non-existing default constructor.
    Expr* dummyInit = nullptr;
    // FIXME: We need to have a more general way of determining this.
    const auto* CAT = dyn_cast<ConstantArrayType>(VDDerivedType);
    // Nor can `{}` build every class, such as one with a reference member that
    // has no initializer of its own. One that can be copied is built from the
    // value instead.
    bool noDefaultCtor = RD && RD->hasDefinition() && utils::isCopyable(RD) &&
                         !utils::isValueInitializable(m_Sema, VDType);
    // VisitDeclStmt starts the adjoint from the value, as clad::zero_like.
    bool initFromValue = noDefaultCtor && !promoteToFnScope;
    if (shouldCopyInitialize || isRefType || noDefaultCtor ||
        (CAT && CAT->getElementType()->isRecordType())) {
      QualType dummyTy = VDDerivedType;
      if (CAT)
        dummyTy = CAT->getElementType();
      QualType ptrType = m_Context.getPointerType(
          dummyTy.getUnqualifiedType().getNonReferenceType());
      Expr* dummy = getZeroInit(ptrType);
      dummyInit = BuildOp(UO_Deref, dummy);
      if (CAT) {
        llvm::SmallVector<Expr*, 2> args(CAT->getSize().getZExtValue(),
                                         dummyInit);
        dummyInit = BuildInitList(args);
      }
    }

    StorageClass SC = isInsideOMPBlock ? SC_Static : SC_None;

    // Build the adjoint VarDecl
    VarDecl* VDDerived = nullptr;
    if (m_DiffReq.shouldHaveAdjoint(VD) &&
        !clad::utils::hasNonDifferentiableAttribute(VD)) {
      if (!isLambdaDS) {
        std::string Name = CloneName(VD);
        std::string CleanName = llvm::StringRef(Name).ltrim('_').str();
        VDDerived = BuildGlobalVarDecl(VDDerivedType, "_d_" + CleanName,
                                       dummyInit, false, nullptr, SC);
      }
    }

    // Differentiate the initializer
    StmtDiff initDiff;
    if (const Expr* init = VD->getInit()) {
      Expr* derivedE = nullptr;
      if (VDDerived && !isRefType && !isPointerType)
        derivedE = BuildDeclRef(VDDerived);
      else if (VDDerived && isa<CXXNewExpr>(init))
        derivedE =
            BuildOp(UnaryOperatorKind::UO_Deref, BuildDeclRef(VDDerived));
      llvm::SaveAndRestore<bool> saveTrackVarDecl(m_TrackVarDeclConstructor,
                                                  true);
      initDiff = Visit(init, derivedE);

      if (isLambdaDS) {
        QualType AutoQT = m_Context.getAutoDeductType();
        VDDerived = BuildGlobalVarDecl(
            AutoQT, "_d_" + VD->getNameAsString(), initDiff.getExpr_dx(), false,
            m_Context.getTrivialTypeSourceInfo(AutoQT, noLoc), SC);
      }
    }
    // If we are differentiating `VarDecl` corresponding to a local variable
    // inside a loop, then we need to reset it to 0 at each iteration.
    //
    // for example, if defined inside a loop,
    // ```
    // double localVar = i;
    // ```
    // this statement should get differentiated to,
    // ```
    // {
    //   *_d_i += _d_localVar;
    //   _d_localVar = 0;
    // }
    // Taped or recomputed, a loop body runs the statement once per iteration;
    // the range a range-for builds before it, which is neither, runs once.
    if (VDDerived && m_CurrentLoop &&
        (m_CurrentLoop->Tapes || m_CurrentLoop->Checkpointed) && !isRefType &&
        !isPointerType) {
      Stmt* assignToZero = nullptr;
      Expr* declRef = BuildDeclRef(VDDerived);
      if (isa<ArrayType>(VDDerivedType))
        assignToZero = GetCladZeroInit(declRef);
      else if (!isNonAggrClass)
        assignToZero = BuildOp(BinaryOperatorKind::BO_Assign, declRef,
                               getZeroInit(VDDerivedType));
      else {
        StmtDiff pushPop = StoreAndRestore(
            BuildDeclRef(VDDerived), /*prefix=*/"_t", /*moveToTape=*/true);
        addToCurrentBlock(pushPop.getStmt(), direction::forward);
        addToCurrentBlock(pushPop.getStmt_dx(), direction::reverse);
      }
      if (!keepLocal)
        addToCurrentBlock(assignToZero, direction::reverse);
    }

    // A reference adjoint aliases the referent's adjoint storage, so it needs
    // an lvalue to bind to; the literal 0 that e.g. `const double& r = 5.;`
    // derives to is not one. Drop the derivative to fall into the case below.
    if (isRefType && initDiff.getExpr_dx() &&
        !initDiff.getExpr_dx()->isLValue())
      initDiff.updateStmtDx(nullptr);

    // If adjoint is a reference or a const pointer and derived expression is
    // not available, then we should not create a derived variable for it.
    bool constPointer =
        isPointerType && VDType->getPointeeType().isConstQualified();
    if ((isRefType || constPointer) && !initDiff.getStmt_dx())
      VDDerived = nullptr;

    VarDecl* VDClone = nullptr;
    Expr* derivedVDE = nullptr;
    // FIXME: Sometimes, the derivative of `x` is not `_d_x` but `*_d_x`. We
    // should handle this in VisitDeclRefExpr
    Expr* valueDx = nullptr;
    if (VDDerived)
      derivedVDE = BuildDeclRef(VDDerived);

    // If a ref-type declaration is promoted to function global scope (or may
    // be split for the early-return lambda), it's replaced with a pointer and
    // should be initialized with the address of the cloned init. e.g.
    // double& ref = x;
    // ->
    // double* ref;
    // ref = &x;
    if (isRefType && (promoteToFnScope || mayBeSplitForEarlyReturn)) {
      // FIXME: Add extra parantheses if derived variable pointer is pointing to
      // a class type object.
      Expr* init = initDiff.getExpr();
      // An xvalue, as std::move(x) is, has no address to take; the same
      // object as an lvalue does.
      if (init->isXValue()) {
        QualType T =
            m_Context.getLValueReferenceType(VDType.getNonReferenceType());
        init = m_Sema
                   .BuildCXXNamedCast(noLoc, tok::kw_reinterpret_cast,
                                      m_Context.getTrivialTypeSourceInfo(T),
                                      init, SourceRange(), SourceRange())
                   .get();
      }
      initDiff = {BuildOp(UnaryOperatorKind::UO_AddrOf, init),
                  BuildOp(UnaryOperatorKind::UO_AddrOf, initDiff.getExpr_dx())};
      valueDx = BuildOp(UnaryOperatorKind::UO_Deref, derivedVDE);
      isPointerType = true;
    }

    TypeSourceInfo* VDCloneTSI = nullptr;
    if (isLambdaDS) {
      VDCloneType = m_Context.getAutoDeductType();
      VDCloneTSI = m_Context.getTrivialTypeSourceInfo(VDCloneType, noLoc);
    }

    VDClone = BuildVarDecl(VDCloneType, CreateCloneIdentifier(VD),
                           m_DerivativeFnScope, initDiff.getExpr(),
                           VD->isDirectInit(), VDCloneTSI, SC);

    // The choice of isDirectInit is mostly stylistic.
    bool isRealConstArray = false;
    if (const auto* arrType = dyn_cast<ConstantArrayType>(VDType))
      isRealConstArray = arrType->getElementType()->isRealType();
    bool isDirectInit = VD->isDirectInit() && (!RD || isNonAggrClass);
    if (VDDerivedType->isBuiltinType() || !VD->getInit() || isRealConstArray) {
      initDiff.updateStmtDx(getZeroInit(VDType));
      isDirectInit = false;
    } else if (Expr* size = getStdInitListSizeExpr(VD->getInit())) {
      initDiff.updateStmtDx(Clone(size));
      isConstructInit = true;
    }

    // A call that returns an object by value gives no adjoint to start from:
    // start at zero, as any other adjoint does, rather than with what an
    // implicit default constructor leaves.
    // Without an adjoint to start from, one `{}` cannot build starts from the
    // value; VisitDeclStmt declares it after the value.
    Expr* dx = initDiff.getExpr_dx();
    if (initFromValue && VDDerived &&
        (!dx || isa<InitListExpr>(dx->IgnoreImplicit()))) {
      if (Expr* zeroLike = GetCladZeroLike(BuildDeclRef(VDClone)))
        initDiff.updateStmtDx(zeroLike);
    }
    if (VDDerived && !isRefType && !isPointerType && !dummyInit &&
        !initDiff.getExpr_dx()) {
      initDiff.updateStmtDx(getZeroInit(VDDerivedType));
      isDirectInit = false;
    }

    // Update the initializer
    if (VDDerived)
      SetDeclInit(VDDerived, initDiff.getExpr_dx(), isDirectInit);

    // FIXME: Currently, we handle promoteToFnScope for objects in
    // VisitDeclStmts. For other types, we do it in DifferentiateVarDecl. We
    // should do it consistently at a central point.
    if (isPointerType && derivedVDE && promoteToFnScope) {
      Expr* assignDerivativeE = BuildOp(BinaryOperatorKind::BO_Assign,
                                        derivedVDE, initDiff.getExpr_dx());
      // The reverse sweep undoes each step of the adjoint pointer taken after
      // this declaration, so it enters the iteration with the pointer as the
      // iteration left it, and restores the previous value only here.
      if (isInsideLoop()) {
        StmtDiff pushPop = StoreAndRestore(derivedVDE);
        addToCurrentBlock(pushPop.getStmt(), direction::forward);
        addToCurrentBlock(pushPop.getStmt_dx(), direction::reverse);
      }
      addToCurrentBlock(assignDerivativeE, direction::forward);
      // An early return between this declaration and the assignment above
      // leaves the reverse sweep writing through the placeholder.
      Expr* placeholder =
          BuildDereferenceablePlaceholder(VDDerivedType, m_Globals);
      SetDeclInit(VDDerived,
                  placeholder ? placeholder : getZeroInit(VDDerivedType));
    }

    if (!valueDx)
      valueDx = derivedVDE;
    if (valueDx)
      m_Variables.emplace(VDClone, adjointInfoFrom(valueDx));

    // Register the primal clone so cloned references to VD rebind by explicit
    // map lookup instead of the scope-dependent name lookup in
    // ReferencesUpdater. Recording it even when the clone keeps VD's name (the
    // common case) makes the map authoritative and lets the fallback retire.
    // The clone's name may also differ from VD's -- it is renamed when it would
    // collide with a derivation-produced name, e.g. an original `_d_y` clashing
    // with the `_d_y` synthesized for `y` -- in which case the map is the only
    // way to resolve the reference at all.
    m_DeclReplacements[VD] = VDClone;

    return DeclDiff<VarDecl>(VDClone, VDDerived);
  }

  // TODO: 'shouldEmit' parameter should be removed after converting
  // Error estimation framework to callback style. Some more research
  // need to be done to
  StmtDiff ReverseModeVisitor::DifferentiateSingleStmt(const Stmt* S,
                                                       Expr* dfdS) {
    // Differentiate `L, R;` as `L; R;`, so that R's forward stores come after
    // L.
    llvm::SmallVector<const Stmt*, 2> Parts;
    utils::SplitCommaStmt(S, Parts);
    if (Parts.size() > 1) {
      StmtDiff Last;
      llvm::SmallVector<Stmt*, 2> Reverses;
      for (const Stmt* Part : Parts) {
        addToCurrentBlock(Last.getStmt(), direction::forward);
        Last = DifferentiateSingleStmt(Part,
                                       Part == Parts.back() ? dfdS : nullptr);
        Reverses.push_back(Last.getStmt_dx());
      }
      Stmts Reverse;
      for (Stmt* R : llvm::reverse(Reverses))
        utils::AppendIndividualStmts(Reverse, R);
      return StmtDiff(Last.getStmt(),
                      utils::unwrapIfSingleStmt(MakeCompoundStmt(Reverse)));
    }
    GeneratedCode::StatementScope Statement(m_Builder.getGeneratedCode(), S);
    if (m_ExternalSource)
      m_ExternalSource->ActOnStartOfDifferentiateSingleStmt();
    beginBlock(direction::reverse);
    StmtDiff SDiff = Visit(S, dfdS);

    if (m_ExternalSource)
      m_ExternalSource->ActBeforeFinalizingDifferentiateSingleStmt(direction::reverse);

    Stmt* stmtDx = SDiff.getStmt_dx();
    if (stmtDx) {
      // If the statement is a standalone call to a function with an adjoint, we
      // want to add its derived statement in the same block as the original
      // statement. For ex: memset(x, 0, 10) -> memset(_d_x, 0, 10)
      if (isa<CallExpr>(S) && clad_compat::isa_and_nonnull<CallExpr>(stmtDx))
        addToCurrentBlock(stmtDx, direction::forward);
      else if (!isa<Expr>(S))
        addToCurrentBlock(stmtDx, direction::reverse);
    }
    CompoundStmt* RCS = endBlock(direction::reverse);
    std::reverse(RCS->body_begin(), RCS->body_end());
    Stmt* ReverseResult = utils::unwrapIfSingleStmt(RCS);

    // Keep the if-condition used as a reverse-sweep gate so statements after
    // `if (c) return;` can skip their reverse on the iteration that returned.
    Stmt* revSweep = isa<IfStmt>(S) ? SDiff.getRevSweepStmt() : nullptr;
    // A call whose results nothing reads need not run: its reverse puts back
    // what it changed. A dead store is left out only as the plain assignment:
    // anything else records a value its reverse sweep reads back.
    Stmt* Forward = SDiff.getStmt();
    if (m_DiffReq.isUnreadCall(S)) {
      const auto* Assign = dyn_cast_or_null<BinaryOperator>(Forward);
      if (!isa<BinaryOperator>(S) ||
          (Assign && Assign->getOpcode() == BO_Assign))
        Forward = nullptr;
    }
    return StmtDiff(Forward, ReverseResult, revSweep);
  }

  std::pair<StmtDiff, StmtDiff>
  ReverseModeVisitor::DifferentiateSingleExpr(const clang::Expr* E,
                                              clang::Expr* dfdE) {
    beginBlock(direction::forward);
    beginBlock(direction::reverse);
    StmtDiff EDiff = Visit(E, dfdE);
    if (m_ExternalSource)
      m_ExternalSource->ActBeforeFinalizingDifferentiateSingleExpr(direction::reverse);
    CompoundStmt* RCS = endBlock(direction::reverse);
    Stmt* ForwardResult = endBlock(direction::forward);
    std::reverse(RCS->body_begin(), RCS->body_end());
    Stmt* ReverseResult = utils::unwrapIfSingleStmt(RCS);
    return {StmtDiff(ForwardResult, ReverseResult), EDiff};
  }

  std::pair<StmtDiff, StmtDiff> ReverseModeVisitor::DifferentiateSingleExpr(
      const clang::Expr* E, std::function<clang::Expr*()> dfdE) {
    beginBlock(direction::forward);
    beginBlock(direction::reverse);
    StmtDiff EDiff = Visit(E, std::move(dfdE));
    if (m_ExternalSource)
      m_ExternalSource->ActBeforeFinalizingDifferentiateSingleExpr(
          direction::reverse);
    CompoundStmt* RCS = endBlock(direction::reverse);
    Stmt* ForwardResult = endBlock(direction::forward);
    std::reverse(RCS->body_begin(), RCS->body_end());
    Stmt* ReverseResult = utils::unwrapIfSingleStmt(RCS);
    return {StmtDiff(ForwardResult, ReverseResult), EDiff};
  }

  StmtDiff ReverseModeVisitor::VisitDeclStmt(const DeclStmt* DS) {
    if (const auto* DD = dyn_cast_or_null<DecompositionDecl>(
            DS->isSingleDecl() ? DS->getSingleDecl() : nullptr)) {
      if (!CheckStructuredBinding(DD))
        return {};
      // The variable it decomposes, then one statement for each variable a
      // tuple-like type introduces for its bindings.
      StmtDiff Result = DifferentiateDeclStmt(DS);
      for (DeclStmt* Holding : BuildHoldingVarStmts(DD)) {
        addToCurrentBlock(Result.getStmt(), direction::forward);
        Result = DifferentiateDeclStmt(Holding);
      }
      return Result;
    }
    return DifferentiateDeclStmt(DS);
  }

  StmtDiff ReverseModeVisitor::DifferentiateDeclStmt(const DeclStmt* DS) {
    // Refuse an unsupported lambda before building any derivative for it.
    for (const Decl* D : DS->decls())
      if (const auto* VD = dyn_cast<VarDecl>(D))
        if (const LambdaExpr* LE = utils::getLambdaInit(VD))
          if (diagnoseUnsupportedLambda(LE))
            return {};

    llvm::SmallVector<Stmt*, 16> inits;
    llvm::SmallVector<Decl*, 4> decls;
    llvm::SmallVector<Decl*, 4> declsDiff;
    llvm::SmallVector<Decl*, 4> declsToZeroInit;
    llvm::SmallVector<Decl*, 4> declsFromValue;
    llvm::SmallVector<Stmt*, 4> memsetCalls;
    // reverse_mode_forward_pass does not have a reverse pass so declarations
    // don't have to be moved to the function global scope.
    bool promoteToFnScope =
        !getCurrentScope()->isFunctionScope() &&
        m_DiffReq.Mode != DiffMode::reverse_mode_forward_pass;
    // For each variable declaration v, create another declaration _d_v to
    // store derivatives for potential reassignments. E.g.
    // double y = x;
    // ->
    // double _d_y = _d_x; double y = x;
    for (auto* D : DS->decls()) {
      if (auto* VD = dyn_cast<VarDecl>(D)) {
        DeclDiff<VarDecl> VDDiff;

        VDDiff = DifferentiateVarDecl(VD);

        // Here, we move the declaration to the function global scope.
        // Initialization is replaced with an assignment operation at the same
        // place as the original declaration. This procedure is done to make the
        // declaration visible in the reverse sweep. The variable is stored
        // before the assignment in case its value is overwritten in a loop.
        // e.g.
        // while (cond) {
        //   double x = k * n;
        // ...
        // ->
        // double x;
        // clad::tape<double> _t0 = {};
        // while (cond) {
        //   clad::push(_t0, x), x = k * n;
        // ...
        if (promoteToFnScope) {
          auto* decl = VDDiff.getDecl();
          if (VD->getInit()) {
            auto* declRef = BuildDeclRef(decl);
            Expr* init = decl->getInit();
            const auto* CE = dyn_cast_or_null<CXXConstructExpr>(
                init ? init->IgnoreImplicit() : nullptr);
            if (!init ||
                (CE && !CE->getNumArgs() && !CE->isListInitialization()))
              init = getZeroInit(VD->getType());
            Expr* assignment = nullptr;
            if (isa<ArrayType>(VD->getType()))
              assignment = BuildArrayAssignment(declRef, init);
            else
              assignment = BuildOp(BO_Assign, declRef, init);
            if (isInsideLoop() && VD != m_UnsavedLoopIndex) {
              if (m_DiffReq.shouldBeRecorded(DS) && canRecomputeInLoop(VD)) {
                // Recomputed when the reverse pass enters the iteration,
                // instead of stored on a tape.
                m_LoopBlock.back().push_back(
                    BuildOp(BO_Assign, BuildDeclRef(decl), CloneNode(init)));
              } else if (m_DiffReq.shouldBeRecorded(DS)) {
                auto pushPop = StoreAndRestore(declRef, /*prefix=*/"_t",
                                               /*moveToTape=*/true);
                if (pushPop.getExpr() != declRef)
                  addToCurrentBlock(pushPop.getExpr_dx(), direction::reverse);
                assignment = BuildOp(BO_Comma, pushPop.getExpr(), assignment);
              }
            }
            inits.push_back(assignment);
            // Same care as for the adjoint in DifferentiateVarDecl: the
            // reverse sweep reads this clone (a promoted reference is spelled
            // as a pointer too) on a path taken before the assignment above.
            Expr* placeholder =
                BuildDereferenceablePlaceholder(decl->getType(), m_Globals);
            SetDeclInit(decl,
                        placeholder ? placeholder : getZeroInit(VD->getType()));
          }
        }

        decls.push_back(VDDiff.getDecl());
        VarDecl* VDDx = VDDiff.getDecl_dx();
        if (VDDx && VDDx->getInit() &&
            utils::namesVar(VDDx->getInit(), VDDiff.getDecl())) {
          // Its adjoint starts from the value, so it comes after it.
          declsFromValue.push_back(VDDx);
        } else if (VDDiff.getDecl_dx()) {
          const CXXRecordDecl* RD = VD->getType()->getAsCXXRecordDecl();
          bool isNonAggrClass = RD && !RD->isAggregate();
          if (isa<VariableArrayType>(VD->getType()) || isNonAggrClass)
            declsToZeroInit.push_back(VDDiff.getDecl_dx());
          else {
            VarDecl* VDDerived = VDDiff.getDecl_dx();
            declsDiff.push_back(VDDerived);
            // Without an initializer the adjoint is left for the reverse
            // sweep to read uninitialized, which is a wrong gradient rather
            // than a missing one. Refuse instead of answering.
            if (!VDDerived->getInit())
              diag(DiagnosticsEngine::Error, VD->getLocation(),
                   "derivative of the initializer of '%0' is not available; "
                   "the computed gradient would be incorrect")
                  << VD->getName();
            else if (Stmt* memsetCall = CheckAndBuildCallToMemset(
                         BuildDeclRef(VDDerived),
                         VDDerived->getInit()->IgnoreCasts()))
              memsetCalls.push_back(memsetCall);
            // Track this pointer's allocation size in bytes so an in-place
            // realloc of it can be undone in the reverse sweep. The shadow is
            // recorded on the pointer's adjoint entry, keyed like every other
            // m_Variables record by the primal clone.
            if (m_DiffReq.isInPlaceReallocated(VD))
              if (Expr* bytes = buildAllocByteSize(VDDerived->getInit())) {
                VarDecl* sizeVar = BuildVarDecl(
                    m_Context.getSizeType(),
                    "_" + VD->getNameAsString() + "_size", Clone(bytes));
                memsetCalls.push_back(BuildDeclStmt(sizeVar));
                m_Variables[VDDiff.getDecl()].AllocSize = sizeVar;
              }
          }
        }
      } else if (const auto* TND = dyn_cast<TypedefNameDecl>(D)) {
        // An alias carries no value and so no derivative, but the statements
        // after it go on naming the type by it. It lands at the top of the
        // derivative rather than where it stood, because the declarations that
        // use it are promoted there too, and an alias reads no variable that
        // would keep it from moving.
        AddToGlobalBlock(BuildDeclStmt(BuildTypedefNameDecl(TND)));
      } else if (isa<UsingDirectiveDecl>(D) || isa<UsingDecl>(D)) {
        // Keep it, so the derivative read back as source finds the same
        // names. At the top, like an alias: what uses it moves there too.
        AddToGlobalBlock(BuildDeclStmt(BuildUsing(D)));
      } else if (isa<StaticAssertDecl>(D)) {
        // Checked when the primal was compiled, and nothing to differentiate.
      } else {
        diagUnsupported(D);
      }
    }

    Stmt* DSClone = nullptr;
    if (!decls.empty())
      DSClone = BuildDeclStmt(decls);
    // A reverse-forward adjoint initializer can read the primal via zero_like.
    if (m_DiffReq.Mode == DiffMode::reverse_mode_forward_pass) {
      addToCurrentBlock(DSClone, direction::forward);
      DSClone = nullptr;
    }
    if (!declsDiff.empty()) {
      Stmt* DSDiff = BuildDeclStmt(declsDiff);
      Stmts& block =
          promoteToFnScope ? m_Globals : getCurrentBlock(direction::forward);
      addToBlock(DSDiff, block);
      if (isInsideOMPBlock) {
        for (auto* declDiff : declsDiff) {
          // If we are inside an OpenMP parallel region, mark the decl as
          // threadprivate
          MarkDeclThreadPrivate(cast<VarDecl>(declDiff));
        }
      }
      for (Stmt* memset : memsetCalls)
        addToBlock(memset, block);
    }

    // This part in necessary to replace local variables inside loops
    // with function globals and replace initializations with assignments.
    if (promoteToFnScope) {
      // FIXME: We only need to produce separate decl stmts
      // because arrays promoted to the function scope are
      // turned into clad::array. This is done because of
      // mixed declarations.
      // e.g.
      // double a, b[5];
      // ->
      // double a, b(5UL);
      // when it should be
      // double a;
      // clad::array<double> b(5UL);
      // If we remove the need for clad::array here,
      // just add DSClone to the block.
      for (Decl* decl : decls) {
        addToBlock(BuildDeclStmt(decl), m_Globals);
        // If we are inside an OpenMP parallel region, mark the decl as
        // threadprivate
        if (isInsideOMPBlock)
          MarkDeclThreadPrivate(cast<VarDecl>(decl));
      }
      Stmt* initAssignments = MakeCompoundStmt(inits);
      initAssignments = utils::unwrapIfSingleStmt(initAssignments);
      DSClone = initAssignments;
    }

    if (!declsToZeroInit.empty()) {
      addToCurrentBlock(DSClone, direction::forward);
      Stmts& block =
          promoteToFnScope ? m_Globals : getCurrentBlock(direction::forward);
      DSClone = nullptr;
      addToBlock(BuildDeclStmt(declsToZeroInit), block);
      for (Decl* decl : declsToZeroInit) {
        auto* vDecl = cast<VarDecl>(decl);
        if (Expr* init = vDecl->getInit()) {
          if (promoteToFnScope) {
            if (isInsideOMPBlock)
              MarkDeclThreadPrivate(vDecl);
            auto* declRef = BuildDeclRef(vDecl);
            auto* assignment = BuildOp(BO_Assign, declRef, init);
            addToCurrentBlock(assignment, direction::forward);
            SetDeclInit(vDecl, getZeroInit(vDecl->getType()),
                        /*DirectInit=*/true);
          }
        }
        if (const auto* VAT =
                dyn_cast<VariableArrayType>(cast<VarDecl>(decl)->getType())) {
          llvm::SmallVector<Expr*, 2> args{BuildDeclRef(vDecl),
                                           Clone(VAT->getSizeExpr())};
          Stmt* initCall = GetCladZeroInit(args);
          addToCurrentBlock(initCall, direction::forward);
        }
      }
    }

    if (!declsFromValue.empty()) {
      addToCurrentBlock(DSClone, direction::forward);
      DSClone = nullptr;
      addToCurrentBlock(BuildDeclStmt(declsFromValue), direction::forward);
    }

    if (m_ExternalSource) {
      declsDiff.append(declsToZeroInit.begin(), declsToZeroInit.end());
      declsDiff.append(declsFromValue.begin(), declsFromValue.end());
      m_ExternalSource->ActBeforeFinalizingVisitDeclStmt(decls, declsDiff);
    }

    return StmtDiff(DSClone);
  }

  StmtDiff
  ReverseModeVisitor::VisitImplicitCastExpr(const ImplicitCastExpr* ICE) {
    // Casts should be handled automatically when the result is used by
    // Sema::ActOn.../Build...
    StmtDiff result = Visit(ICE->getSubExpr(), dfdx());
    // In the forward pass, builtin-type derivatives are always zero.
    // We can replace rvalue builtin types with zeros for simplicity,
    // e.g., `double _d_x = 0.` looks simpler than `double _d_x = _d_y`.
    if (ICE->getType()->isBuiltinType() &&
        ICE->getCastKind() == CK_LValueToRValue)
      result.updateStmtDx(getZeroInit(ICE->getType()));
    return result;
  }

  StmtDiff ReverseModeVisitor::VisitGNUNullExpr(const clang::GNUNullExpr* E) {
    auto* Constant0 = ConstantFolder::synthesizeLiteral(m_Context.IntTy,
                                                        m_Context, /*val=*/0);
    // Clone so the derivative owns its copy rather than the primal's node.
    return StmtDiff(CloneNode(E), Constant0);
  }

  StmtDiff
  ReverseModeVisitor::VisitPredefinedExpr(const clang::PredefinedExpr* E) {
    auto* Constant0 = ConstantFolder::synthesizeLiteral(m_Context.IntTy,
                                                        m_Context, /*val=*/0);
    // Clone so the derivative owns its copy rather than the primal's node.
    return StmtDiff(CloneNode(E), Constant0);
  }

  StmtDiff
  ReverseModeVisitor::VisitSourceLocExpr(const clang::SourceLocExpr* E) {
    auto* Constant0 = ConstantFolder::synthesizeLiteral(m_Context.IntTy,
                                                        m_Context, /*val=*/0);
    return StmtDiff(CloneNode(E), Constant0);
  }

  StmtDiff ReverseModeVisitor::VisitCXXFunctionalCastExpr(
      const clang::CXXFunctionalCastExpr* FCE) {
    StmtDiff castExprDiff = Visit(FCE->getSubExpr(), dfdx());
    castExprDiff.updateStmt(m_Sema
                                .BuildCXXFunctionalCastExpr(
                                    FCE->getTypeInfoAsWritten(), FCE->getType(),
                                    FCE->getBeginLoc(), castExprDiff.getExpr(),
                                    FCE->getEndLoc())
                                .get());
    // Cast the derivative of a scalar too, as a C-style cast does: it
    // initializes an adjoint of the cast type, which may be an enumeration.
    Expr* dx = castExprDiff.getExpr_dx();
    if (dx && !FCE->getType()->isRecordType())
      castExprDiff.updateStmtDx(
          m_Sema
              .BuildCXXFunctionalCastExpr(FCE->getTypeInfoAsWritten(),
                                          FCE->getType(), FCE->getBeginLoc(),
                                          dx, FCE->getEndLoc())
              .get());
    return castExprDiff;
  }

  StmtDiff ReverseModeVisitor::VisitCStyleCastExpr(const CStyleCastExpr* CSCE) {
    StmtDiff subExprDiff = Visit(CSCE->getSubExpr(), dfdx());
    Expr* castExpr = m_Sema
                         .BuildCStyleCastExpr(
                             CSCE->getLParenLoc(), CSCE->getTypeInfoAsWritten(),
                             CSCE->getRParenLoc(), subExprDiff.getExpr())
                         .get();
    Expr* castExprDiff = subExprDiff.getExpr_dx();
    if (castExprDiff != nullptr)
      castExprDiff = m_Sema
                         .BuildCStyleCastExpr(
                             CSCE->getLParenLoc(), CSCE->getTypeInfoAsWritten(),
                             CSCE->getRParenLoc(), subExprDiff.getExpr_dx())
                         .get();
    return {castExpr, castExprDiff};
  }

  StmtDiff ReverseModeVisitor::VisitCXXNamedCastExpr(
      const clang::CXXNamedCastExpr* NCE) {
    StmtDiff subExprDiff = Visit(NCE->getSubExpr(), dfdx());

    // Reconstruct the cast
    TypeSourceInfo* TSI = NCE->getTypeInfoAsWritten();
    SourceLocation KWLoc = NCE->getOperatorLoc();
    SourceRange Brackets = NCE->getAngleBrackets();
    SourceRange Range = NCE->getSourceRange();
    tok::TokenKind CastKind = (tok::TokenKind)~0U;
    switch (NCE->getStmtClass()) {
    case Expr::CXXAddrspaceCastExprClass:
      CastKind = tok::kw_addrspace_cast;
      break;
    case Expr::CXXConstCastExprClass:
      CastKind = tok::kw_const_cast;
      break;
    case Expr::CXXDynamicCastExprClass:
      CastKind = tok::kw_dynamic_cast;
      break;
    case Expr::CXXReinterpretCastExprClass:
      CastKind = tok::kw_reinterpret_cast;
      break;
    case Expr::CXXStaticCastExprClass:
      CastKind = tok::kw_static_cast;
      break;
    default:
      assert(0 && "Unsupported cast kind!");
      break;
    }
    Expr* castExpr =
        m_Sema
            .BuildCXXNamedCast(KWLoc, CastKind, TSI, subExprDiff.getExpr(),
                               Brackets, Range)
            .get();
    subExprDiff.updateStmt(castExpr);
    // A cast to another class, as static_cast<D*> from a B*, gives the adjoint
    // that class too. It stays writable whatever the cast says about const or
    // value category.
    if (Expr* dx = subExprDiff.getExpr_dx()) {
      QualType T = NCE->getType();
      QualType dxT = dx->getType().getNonReferenceType();
      QualType adjT;
      if (T->isPointerType() && dxT->isPointerType()) {
        QualType pointee = T->getPointeeType().getUnqualifiedType();
        if (!clad_compat::hasSameUnqualifiedType(m_Context, pointee,
                                                 dxT->getPointeeType()))
          adjT = m_Context.getPointerType(pointee);
      } else if (NCE->isGLValue() && T->isRecordType() &&
                 !clad_compat::hasSameUnqualifiedType(m_Context, T, dxT)) {
        // An lvalue even for a cast to D&&: the adjoint is written through.
        adjT = m_Context.getLValueReferenceType(T.getUnqualifiedType());
      }
      if (!adjT.isNull())
        subExprDiff.updateStmtDx(
            m_Sema
                .BuildCXXNamedCast(KWLoc, CastKind,
                                   m_Context.getTrivialTypeSourceInfo(adjT), dx,
                                   Brackets, Range)
                .get());
    }

    return subExprDiff;
  }

  StmtDiff ReverseModeVisitor::VisitImplicitValueInitExpr(
      const ImplicitValueInitExpr* IVIE) {
    return {Clone(IVIE), Clone(IVIE)};
  }

  StmtDiff
  ReverseModeVisitor::VisitPseudoObjectExpr(const PseudoObjectExpr* POE) {
    // Used for CUDA Builtins
    return {Clone(POE), Clone(POE)};
  }

  StmtDiff
  ReverseModeVisitor::VisitCXXDefaultInitExpr(const CXXDefaultInitExpr* DIE) {
    return Visit(DIE->getExpr(), dfdx());
  }

  StmtDiff ReverseModeVisitor::VisitMemberExpr(const MemberExpr* ME) {
    const Expr* base = ME->getBase();
    const Expr* unwrappedBase = base->IgnoreParenImpCasts();
    while (true)
      if (const auto* MTE = dyn_cast<MaterializeTemporaryExpr>(unwrappedBase))
        unwrappedBase = MTE->getSubExpr()->IgnoreParenImpCasts();
      else if (const auto* BTE = dyn_cast<CXXBindTemporaryExpr>(unwrappedBase))
        unwrappedBase = BTE->getSubExpr()->IgnoreParenImpCasts();
      else if (const auto* EWC = dyn_cast<ExprWithCleanups>(unwrappedBase))
        unwrappedBase = EWC->getSubExpr()->IgnoreParenImpCasts();
      else
        break;

    auto* field = ME->getMemberDecl();
    assert(!isa<CXXMethodDecl>(field) &&
           "CXXMethodDecl nodes not supported yet!");
    llvm::StringRef fieldName = field->getName();
    bool nonDiffMember = clad::utils::hasNonDifferentiableAttribute(ME);

    if (!nonDiffMember && dfdx() && !base->isLValue() &&
        base->getType()->isRecordType() && isa<CallExpr>(unwrappedBase) &&
        !fieldName.empty()) {
      QualType dBaseTy =
          utils::getNonConstType(CloneType(base->getType()), m_Sema);
      VarDecl* dBaseDecl = BuildVarDecl(dBaseTy, "_r", getZeroInit(dBaseTy));
      addToCurrentBlock(BuildDeclStmt(dBaseDecl), direction::reverse);
      DeclRefExpr* dBaseRef = BuildDeclRef(dBaseDecl);
      Expr* derivedME = utils::BuildMemberExpr(m_Sema, getCurrentScope(),
                                               dBaseRef, fieldName);
      if (Expr* addAssign = BuildDiffIncrement(derivedME))
        addToCurrentBlock(addAssign, direction::reverse);

      // dBaseRef is used both in the member adjoint above and as the seed
      // passed to the base pullback; clone for the latter.
      auto baseDiff = Visit(base, CloneNode(dBaseRef));
      Expr* clonedME = baseDiff.getExpr();
      if (clonedME)
        clonedME = utils::BuildMemberExpr(m_Sema, getCurrentScope(), clonedME,
                                          fieldName);
      return {clonedME, derivedME};
    }

    auto baseDiff = Visit(base);
    Expr* clonedME = baseDiff.getExpr();
    if (clonedME && !fieldName.empty())
      clonedME = utils::BuildMemberExpr(m_Sema, getCurrentScope(), clonedME,
                                        fieldName);
    if (nonDiffMember) {
      auto* zero = ConstantFolder::synthesizeLiteral(ME->getType(), m_Context,
                                                     /*val=*/0);
      return {clonedME, zero};
    }
    if (!baseDiff.getExpr_dx() ||
        baseDiff.getExpr_dx()->getType()->isVoidType())
      return {clonedME, nullptr};
    Expr* derivedME = baseDiff.getExpr_dx();
    if (!fieldName.empty())
      derivedME = utils::BuildMemberExpr(m_Sema, getCurrentScope(),
                                         baseDiff.getExpr_dx(), fieldName);
    // A reference member of the adjoint refers to the adjoint of what the
    // original one refers to, which is never const, even when the member
    // only reads through it.
    QualType fieldTy = field->getType();
    if (fieldTy->isReferenceType() &&
        fieldTy.getNonReferenceType().isConstQualified()) {
      QualType writable = m_Context.getLValueReferenceType(
          fieldTy.getNonReferenceType().getUnqualifiedType());
      derivedME =
          m_Sema
              .BuildCXXNamedCast(noLoc, tok::kw_const_cast,
                                 m_Context.getTrivialTypeSourceInfo(writable),
                                 derivedME, noLoc, noLoc)
              .get();
    }
    if (dfdx() && clonedME->getType()->isRealType()) {
      // Clone the seed: sibling member accesses (e.g. this->x and this->y from
      // the same expression) are each visited with the same dfdx() node.
      Expr* addAssign = BuildOp(BinaryOperatorKind::BO_AddAssign, derivedME,
                                CloneNode(dfdx()));
      addToCurrentBlock(addAssign, direction::reverse);
    }
    return {clonedME, derivedME};
  }

  StmtDiff
  ReverseModeVisitor::VisitExprWithCleanups(const ExprWithCleanups* EWC) {
    // FIXME: We are unable to create cleanup objects currently, this can be
    // potentially problematic
    return Visit(EWC->getSubExpr(), dfdx());
  }

  bool ReverseModeVisitor::UsefulToStoreGlobal(Expr* E) {
    if (!E)
      return false;
    // Use stricter policy when inside loops: IsEvaluatable is also true for
    // arithmetical expressions consisting of constants, e.g. (1 + 2)*3. This
    // chech is more expensive, but it doesn't make sense to push such constants
    // into stack.
    if (isInsideLoop() && E->isEvaluatable(m_Context, Expr::SE_NoSideEffects))
      return false;
    Expr* B = E->IgnoreParenImpCasts();
    // FIXME: find a more general way to determine that or add more options.
    if (isa<FloatingLiteral>(B) || isa<IntegerLiteral>(B))
      return false;
    if (isa<UnaryOperator>(B)) {
      auto* UO = cast<UnaryOperator>(B);
      auto OpKind = UO->getOpcode();
      if (OpKind == UO_Plus || OpKind == UO_Minus)
        return UsefulToStoreGlobal(UO->getSubExpr());
      return true;
    }

    // FIXME: Attach checkpointing.
    if (isa<CallExpr>(B))
      return false;

    // Assume E is useful to store.
    return true;
  }

  VarDecl* ReverseModeVisitor::GlobalStoreImpl(QualType Type,
                                               llvm::StringRef prefix,
                                               Expr* init, StorageClass SC) {
    // Create identifier before going to topmost scope
    // to let Sema::LookupName see the whole scope.
    auto* identifier = CreateUniqueIdentifier(prefix);
    // Save current scope and temporarily go to topmost function scope.
    llvm::SaveAndRestore<Scope*> SaveScope(getCurrentScope());
    assert(m_DerivativeFnScope && "must be set");
    setCurrentScope(m_DerivativeFnScope);

    VarDecl* Var = BuildVarDecl(Type, identifier, init, false, nullptr, SC);

    // Add the declaration to the body of the gradient function.
    addToBlock(BuildDeclStmt(Var), m_Globals);
    return Var;
  }

  Expr* ReverseModeVisitor::GlobalStoreAndRef(clang::Expr* E,
                                              clang::QualType Type,
                                              llvm::StringRef prefix,
                                              bool force, bool zeroInit) {
    assert(E && "must be provided, otherwise use DelayedGlobalStoreAndRef");
    assert(!isa<ArrayType>(Type) && "Array types cannot be stored.");
    if (!force && !UsefulToStoreGlobal(E))
      return E;
    bool isValueAndAdjoint =
        Type->getAsCXXRecordDecl() &&
        Type->getAsCXXRecordDecl()->getName() == "ValueAndAdjoint";

    bool requiresTape =
        isInsideLoop() ||
        (m_DiffReq.hasEarlyReturns() &&
         (isValueAndAdjoint || utils::IsCladValueAndPushforwardType(Type)));

    if (requiresTape && m_DiffReq.Mode == DiffMode::reverse_mode_forward_pass)
      return StoreAndRef(E, Type, direction::forward, prefix,
                         /*forceDeclCreation=*/true);

    if (requiresTape) {
      CladTapeResult CladTape = MakeCladTapeFor(E, prefix, Type);
      addToCurrentBlock(CladTape.Push, direction::forward);
      addToCurrentBlock(CladTape.Pop, direction::reverse);

      return CladTape.Last();
    }

    VarDecl* VD = BuildGlobalVarDecl(Type, prefix);
    DeclStmt* decl = BuildDeclStmt(VD);
    Expr* Ref = BuildDeclRef(VD);
    // The merged decl+init form is only valid when the decl lands in the
    // function-body block: the returned Ref may be used from sibling or outer
    // blocks (e.g. a short-circuit condition rebuilt outside the scaffolding
    // block that evaluated it). In reverse_mode_forward_pass the Sema scope is
    // not a reliable proxy -- an `if` scaffold opens a control scope while the
    // store may still be requested for an outer-block consumer -- so require
    // the forward block stack to actually be at the function body.
    bool isFnScope = getCurrentScope()->isFunctionScope() ||
                     (m_DiffReq.Mode == DiffMode::reverse_mode_forward_pass &&
                      m_Blocks.size() == 1);
    if (isFnScope) {
      addToCurrentBlock(decl, direction::forward);
      SetDeclInit(VD, E);
    } else {
      // The decl is hoisted to the top but the store below stays in the
      // forward sweep. When the function has early returns, an exit can run
      // the master reverse without reaching the store; a caller that reads
      // this global there (a branch _cond flag) asks for zero-init so the
      // unreached case reads false -- the same zero-state clad already relies
      // on for adjoints and loop counters.
      if (zeroInit || m_DiffReq.hasEarlyReturns())
        SetDeclInit(VD, getZeroInit(Type));

      addToBlock(decl, m_Globals);
      // Use a fresh ref for the store-back LHS; Ref is returned to the caller
      // and reused in the reverse pass, so sharing it here parents it twice.
      Expr* Set = BuildOp(BO_Assign, BuildDeclRef(VD), E);
      addToCurrentBlock(Set, direction::forward);
    }

    return Ref;
  }

  Expr* ReverseModeVisitor::BuildArrayAssignment(Expr* output, Expr* input) {
    // Build `clad::move(_input, _output);`
    llvm::SmallVector<Expr*, 1> moveArgs = {input, output};
    return GetFunctionCall("move", "clad", moveArgs);
  }

  Expr* ReverseModeVisitor::GlobalStoreAndRef(clang::Expr* E,
                                              llvm::StringRef prefix,
                                              bool force, bool zeroInit) {
    assert(E && "cannot infer type");
    return GlobalStoreAndRef(
        E,
        utils::getNonConstType(clad_compat::stripPredefinedSugar(E->getType()),
                               m_Sema),
        prefix, force, zeroInit);
  }

  bool ReverseModeVisitor::canRecomputeInLoop(const VarDecl* VD) {
    if (!m_DiffReq.isRecomputableInLoop(VD))
      return false;
    // The initializer reads the index of an enclosing loop. Where the reverse
    // of the increment does not restore it, the loop's slots must.
    llvm::SmallVector<LoopScope*, 2> Slots;
    for (LoopScope* L = m_CurrentLoop; L; L = L->m_Enclosing) {
      const LoopFacts* F = L->Facts;
      if (!F || !F->IndVar || !F->Step ||
          !utils::namesVar(VD->getInit(), F->IndVar) ||
          m_DiffReq.shouldBeRecorded(F->Step->getSubExpr()))
        continue;
      if (!L->Index)
        return false;
      Slots.push_back(L);
    }
    for (LoopScope* L : Slots)
      L->UsesSlots = true;
    return true;
  }

  StmtDiff ReverseModeVisitor::StoreAndRestore(
      clang::Expr* E, llvm::StringRef prefix, bool moveToTape,
      llvm::SmallVectorImpl<clang::Stmt*>* restoreAgain) {
    assert(E && "must be provided");
    QualType Type = clad_compat::stripPredefinedSugar(E->getType());

    Stmt* Store = nullptr;
    Stmt* Restore = nullptr;
    Expr* Pop = nullptr;
    Expr* Ref = nullptr;
    if (isInsideLoop()) {
      Expr* clone = Clone(E);
      if (moveToTape && Type->isRecordType()) {
        llvm::SmallVector<Expr*, 1> args = {clone};
        clone = GetFunctionCall("move", "std", args);
      }
      auto CladTape = MakeCladTapeFor(clone, prefix, Type);
      Store = CladTape.Push;
      Pop = CladTape.Pop;
      Ref = CladTape.Last();
    } else {
      VarDecl* VD = BuildGlobalVarDecl(Type, prefix);
      DeclStmt* decl = BuildDeclStmt(VD);
      Ref = BuildDeclRef(VD);
      Pop = Clone(Ref);
      bool isFnScope = getCurrentScope()->isFunctionScope() ||
                       m_DiffReq.Mode == DiffMode::reverse_mode_forward_pass;
      if (isFnScope) {
        Store = decl;
        SetDeclInit(VD, E);
      } else {
        if (m_DiffReq.hasEarlyReturns())
          SetDeclInit(VD, getZeroInit(Type));
        addToBlock(decl, m_Globals);
        Store = BuildOp(BO_Assign, Ref, Clone(E));
      }
    }

    if (isa<ArrayType>(Type)) {
      Expr* moveCall = BuildArrayAssignment(Clone(E), Ref);
      addToCurrentBlock(moveCall, direction::reverse);
      Restore = Pop;
    } else if (E->isModifiableLvalue(m_Context) == Expr::MLV_Valid &&
               restoreAgain) {
      // Read the record twice and drop it after the second read.
      Restore = BuildOp(BO_Assign, Clone(E), Ref);
      restoreAgain->push_back(BuildOp(BO_Assign, Clone(E), Clone(Ref)));
      // A record kept in an array indexed by the loop has nothing to drop.
      if (isInsideLoop() && isa<CallExpr>(Pop))
        restoreAgain->push_back(Pop);
    } else if (E->isModifiableLvalue(m_Context) == Expr::MLV_Valid) {
      if (isInsideLoop() && Type->isRecordType() && !moveToTape) {
        // The restore must pair with the push: clad::pop moves the element
        // out of its slot, and a move-assign replaces a record's heap buffer,
        // dangling references handed out into it. Restore copy-pushed state
        // by copy from clad::back so E keeps its buffer; move-pushed state
        // must keep the move-assigning pop -- its buffer travels through the
        // tape and back, which keeps that iteration's cached pointers valid.
        Expr* assign = BuildOp(BO_Assign, Clone(E), Ref);
        Restore = MakeCompoundStmt({assign, Pop});
      } else
        Restore = BuildOp(BO_Assign, Clone(E), Pop);
    }

    return {Store, Restore};
  }

  void ReverseModeVisitor::DelayedStoreResult::Finalize(Expr* New) {
    // Placeholders are used when we have to use an expr before we have that.
    // For instance, this is necessary for multiplication and division when the
    // RHS and LHS need the derivatives of each other to be differentiated. We
    // need placeholders to break this loop.
    class PlaceholderReplacer
        : public RecursiveASTVisitor<PlaceholderReplacer> {
    public:
      const Expr* placeholder;
      ReverseModeVisitor& m_RMV;
      Sema& m_Sema;
      ASTContext& m_Context;
      Expr* newExpr{nullptr};
      bool used{false};
      PlaceholderReplacer(const Expr* Placeholder, ReverseModeVisitor& RMV)
          : placeholder(Placeholder), m_RMV(RMV), m_Sema(RMV.m_Sema),
            m_Context(RMV.m_Context) {}

      void Replace(ReverseModeVisitor& RMV, Expr* New, StmtDiff& Result) {
        newExpr = New;
        for (Stmt* S : RMV.getCurrentBlock(direction::forward))
          TraverseStmt(S);
        for (Stmt* S : RMV.getCurrentBlock(direction::reverse))
          TraverseStmt(S);
        // If New was already spliced into a placeholder occurrence above, the
        // forward reconstruction that consumes Result must not reuse the same
        // node -- hand it a distinct clone.
        Result = used ? RMV.CloneNode(New) : New;
      }

      // A de-sharing callsite may CloneNode the placeholder, producing a
      // structurally identical copy with a different address. Match by value so
      // both the original and its clones are replaced.
      bool matches(const Stmt* S) const {
        if (S == placeholder)
          return true;
        // APInt/APFloat comparisons assert on mismatched width/semantics, so
        // guard those before comparing values.
        if (const auto* F = dyn_cast_or_null<FloatingLiteral>(S)) {
          if (const auto* PF = dyn_cast<FloatingLiteral>(placeholder))
            return &F->getValue().getSemantics() ==
                       &PF->getValue().getSemantics() &&
                   F->getValue().bitwiseIsEqual(PF->getValue());
        } else if (const auto* I = dyn_cast_or_null<IntegerLiteral>(S)) {
          if (const auto* PI = dyn_cast<IntegerLiteral>(placeholder))
            return I->getValue().getBitWidth() ==
                       PI->getValue().getBitWidth() &&
                   I->getValue() == PI->getValue();
        }
        return false;
      }

      // We chose iteration rather than visiting because we only do this for
      // simple Expression subtrees and it is not worth it to implement an
      // entire visitor infrastructure for simple replacements.
      bool VisitExpr(Expr* E) {
        for (Stmt*& S : E->children())
          if (matches(S)) {
            // The placeholder may occur more than once (e.g. the stored operand
            // appears in both the derivative and the returned value). Give each
            // occurrence its own copy so the result stays a proper tree; the
            // finalized `newExpr` is fully built, so cloning it is safe.
            Expr* repl = used ? m_RMV.CloneNode(newExpr) : newExpr;
            used = true;
            // Since we are manually replacing the statement, implicit casts are
            // not generated automatically.
            ExprResult newExprRes{repl};
            // The placeholder was a value; an lvalue put in its place has to
            // be loaded, or a cast above it would apply to the lvalue.
            if (repl->isGLValue() && cast<Expr>(S)->isPRValue())
              newExprRes = m_Sema.DefaultLvalueConversion(repl);
            repl = newExprRes.get();
            QualType targetTy = cast<Expr>(S)->getType();
            CastKind kind = m_Sema.PrepareScalarCast(newExprRes, targetTy);
            // CK_NoOp casts trigger an assertion on debug Clang
            if (kind == CK_NoOp)
              S = repl;
            else
              S = m_Sema.ImpCastExprToType(repl, targetTy, kind).get();
          }
        return true;
      }
      PlaceholderReplacer(const PlaceholderReplacer&) = delete;
      PlaceholderReplacer(PlaceholderReplacer&&) = delete;
    };

    if (!needsUpdate)
      return;

    if (Placeholder) {
      PlaceholderReplacer repl(Placeholder, V);
      repl.Replace(V, New, Result);
      return;
    }

    if (isInsideLoop) {
      // The stored value is the last argument of a push onto a tape, and the
      // right-hand side of a store into an array slot.
      Expr* Value = V.m_Sema.DefaultLvalueConversion(New).get();
      if (auto* Store =
              dyn_cast<BinaryOperator>(Result.getExpr()->IgnoreParens())) {
        Store->setRHS(Value);
      } else {
        auto* Push = cast<CallExpr>(Result.getExpr());
        Push->setArg(Push->getNumArgs() - 1, Value);
      }
    } else if (isFnScope) {
      V.SetDeclInit(Declaration, New);
      V.addToCurrentBlock(V.BuildDeclStmt(Declaration), direction::forward);
    } else {
      // Build a fresh ref for the store-back LHS; Result.getExpr() is reused by
      // the forward reconstruction, so reusing it here would share a node.
      V.addToCurrentBlock(
          V.BuildOp(BO_Assign, V.BuildDeclRef(Declaration), New),
          direction::forward);
    }
  }

  ReverseModeVisitor::DelayedStoreResult
  ReverseModeVisitor::DelayedGlobalStoreAndRef(Expr* E, llvm::StringRef prefix,
                                               bool forceStore, bool isNeeded) {
    assert(E && "must be provided");
    if (!utils::UsefulToStore(E)) {
      StmtDiff Ediff = Visit(E);
      return DelayedStoreResult{*this, Ediff,
                                /*Declaration=*/nullptr,
                                /*isInsideLoop=*/false,
                                /*isFnScope=*/false};
    }
    if (!forceStore && (!isNeeded || utils::ShouldRecompute(E, m_Context))) {
      // A cheap, side-effect-free operand is recomputed inline rather than
      // stored. Return a sentinel placeholder now; Finalize splices in the
      // VISITED forward value at every occurrence -- so a stored condition
      // `_cond0` (not the raw operand) is used, preserving correctness. The
      // placeholder may be cloned by de-sharing callsites; PlaceholderReplacer
      // matches it structurally (by value) so clones are replaced too. Its
      // value is arbitrary but distinctive to aid debugging if one ever leaks,
      // but it must not be shared among placeholder: nested multiplications
      // keep the outer placeholder live while the inner one is finalized. The
      // base stays below 2^24 so that base + serial is exact in `float` too.
      constexpr unsigned placeholderBase = 0xBAD000;
      Expr* PH = ConstantFolder::synthesizeLiteral(E->getType(), m_Context,
                                                   /*val=*/placeholderBase +
                                                       m_PlaceholderCount++);
      return DelayedStoreResult{*this,
                                StmtDiff{PH, /*diff=*/nullptr, PH},
                                /*Declaration=*/nullptr,
                                /*isInsideLoop=*/false,
                                /*isFnScope=*/false,
                                /*pNeedsUpdate=*/true,
                                /*pPlaceholder=*/PH};
    }
    if (isInsideLoop()) {
      Expr* dummy = E;
      auto CladTape = MakeCladTapeFor(dummy);
      Expr* Push = CladTape.Push;
      // The store stands in for the value inside the expression being
      // rebuilt. A push is a call and binds as tightly as the value did; a
      // slot store is an assignment and binds looser than anything around
      // it, so it goes in parentheses.
      if (!CladTape.Indices.empty())
        Push = BuildParens(Push);
      Expr* Pop = CladTape.Pop;
      return DelayedStoreResult{*this,
                                StmtDiff{Push, nullptr, Pop},
                                /*Declaration=*/nullptr,
                                /*isInsideLoop=*/true,
                                /*isFnScope=*/false,
                                /*pNeedsUpdate=*/true};
    }
    bool isFnScope = getCurrentScope()->isFunctionScope() ||
                     m_DiffReq.Mode == DiffMode::reverse_mode_forward_pass;
    QualType VarType = utils::getNonConstType(E->getType(), m_Sema);
    VarDecl* VD = BuildGlobalVarDecl(VarType, prefix);
    if (!isFnScope && m_DiffReq.hasEarlyReturns())
      SetDeclInit(VD, getZeroInit(VarType));
    Expr* Ref = BuildDeclRef(VD);
    if (!isFnScope)
      addToBlock(BuildDeclStmt(VD), m_Globals);
    // Return reference to the declaration instead of original expression. The
    // forward rebuild (getExpr) and the reverse-sweep operand
    // (getRevSweepAsExpr) get separate DeclRefs so neither statement shares a
    // node with the other; Finalize's store-back builds its own ref too.
    return DelayedStoreResult{*this,
                              StmtDiff{Ref, nullptr, BuildDeclRef(VD)},
                              /*Declaration=*/VD,
                              /*isInsideLoop=*/false,
                              /*isFnScope=*/isFnScope,
                              /*pNeedsUpdate=*/true};
  }

  ReverseModeVisitor::LoopCounter::LoopCounter(ReverseModeVisitor& RMV,
                                               Expr* tripCount,
                                               QualType countType)
      : m_RMV(RMV), m_TripCount(tripCount) {
    ASTContext& C = m_RMV.m_Context;
    if (tripCount) {
      // The forward sweep never touches this counter, so it needs no reset
      // and -- unlike a counted one -- no tape when the loop is nested: the
      // reverse loop assigns it on entry, once per enclosing iteration.
      assert(!countType.isNull() && "a trip count comes with its type");
      VarDecl* VD = m_RMV.BuildGlobalVarDecl(countType, "_t");
      DeclStmt* decl = m_RMV.BuildDeclStmt(VD);
      // Declare it beside its loop, where a counted one sits. A loop below
      // function-body level is the exception: the reverse sweep runs in a
      // sibling block and could not name a declaration left in that one.
      if (m_RMV.getCurrentScope()->isFunctionScope())
        m_RMV.addToCurrentBlock(decl, direction::forward);
      else
        m_RMV.addToBlock(decl, m_RMV.m_Globals);
      m_Ref = m_RMV.BuildDeclRef(VD);
      return;
    }
    // The counter's reset lives in the forward sweep, which an early return
    // taken before the loop never reaches -- while the master reverse sweep
    // still runs. Zero-init makes the reverse loop a no-op there.
    m_Ref = m_RMV.GlobalStoreAndRef(
        m_RMV.getZeroInit(C.IntTy), clad_compat::getSizeType(C), "_t",
        /*force=*/true,
        /*zeroInit=*/m_RMV.m_DiffReq.hasEarlyReturns());
  }

  StmtDiff ReverseModeVisitor::VisitWhileStmt(const WhileStmt* WS) {
    beginBlock(direction::reverse);
    LoopCounter loopCounter(*this);

    // Scope for the whole while statement.
    ScopeRAII whileScope(*this, Scope::DeclScope | Scope::ControlScope |
                                    Scope::BreakScope | Scope::ContinueScope);

    LoopScope Loop(*this);
    Loop.Tapes = true;
    Loop.Facts = &m_DiffReq.getLoopFacts(WS);
    llvm::SaveAndRestore<Expr*> SaveCurrentBreakFlagExpr(
        m_CurrentBreakFlagExpr);
    m_CurrentBreakFlagExpr = nullptr;
    llvm::SaveAndRestore<llvm::SmallVector<Expr*, 4>> SaveLoopAdjointIterators(
        m_LoopAdjointIterators);
    m_LoopAdjointIterators.push_back(nullptr);

    Expr* condClone = (WS->getCond() ? Clone(WS->getCond()) : nullptr);
    const VarDecl* condVarDecl = WS->getConditionVariable();
    StmtDiff condVarRes;
    if (condVarDecl)
      condVarRes = DifferentiateSingleStmt(WS->getConditionVariableDeclStmt());

    // compute condition result object for the forward pass `while`
    // statement.
    Sema::ConditionResult condResult;
    if (condVarDecl) {
      if (condVarRes.getStmt()) {
        if (isa<DeclStmt>(condVarRes.getStmt())) {
          Decl* condVarClone =
              cast<DeclStmt>(condVarRes.getStmt())->getSingleDecl();
          condResult = m_Sema.ActOnConditionVariable(
              condVarClone, noLoc, Sema::ConditionKind::Boolean);
        } else {
          condVarRes.updateStmt(BuildParens(condVarRes.getExpr()));
          condResult = m_Sema.ActOnCondition(getCurrentScope(), noLoc,
                                             cast<Expr>(condVarRes.getStmt()),
                                             Sema::ConditionKind::Boolean);
        }
      }
    } else {
      condResult = m_Sema.ActOnCondition(getCurrentScope(), noLoc, condClone,
                                         Sema::ConditionKind::Boolean);
    }

    const Stmt* body = WS->getBody();
    StmtDiff bodyDiff =
        DifferentiateLoopBody(body, loopCounter, condVarRes.getStmt_dx(),
                              /*forLoopIncDiff=*/nullptr,
                              /*isForLoop=*/false, WS->getWhileLoc());
    // Create forward-pass `while` loop.
    Stmt* forwardWS =
        m_Sema
            .ActOnWhileStmt(/*WhileLoc=*/noLoc, /*LParenLoc=*/noLoc, condResult,
                            /*RParenLoc=*/noLoc, bodyDiff.getStmt())
            .get();

    // Create reverse-pass `while` loop.
    Sema::ConditionResult CounterCondition = loopCounter
                                                 .getCounterConditionResult();
    Stmt* reverseWS =
        m_Sema
            .ActOnWhileStmt(/*WhileLoc=*/noLoc, /*LParenLoc=*/noLoc,
                            CounterCondition,
                            /*RParenLoc=*/noLoc, bodyDiff.getStmt_dx())
            .get();
    addToCurrentBlock(reverseWS, direction::reverse);
    reverseWS = utils::unwrapIfSingleStmt(endBlock(direction::reverse));
    return {forwardWS, reverseWS};
  }

  StmtDiff ReverseModeVisitor::VisitDoStmt(const DoStmt* DS) {
    beginBlock(direction::reverse);
    LoopCounter loopCounter(*this);

    // Scope for the whole do-while statement.
    ScopeRAII doScope(*this, Scope::ContinueScope | Scope::BreakScope);

    LoopScope Loop(*this);
    Loop.Tapes = true;
    Loop.Facts = &m_DiffReq.getLoopFacts(DS);
    llvm::SaveAndRestore<Expr*> SaveCurrentBreakFlagExpr(
        m_CurrentBreakFlagExpr);
    m_CurrentBreakFlagExpr = nullptr;
    llvm::SaveAndRestore<llvm::SmallVector<Expr*, 4>> SaveLoopAdjointIterators(
        m_LoopAdjointIterators);
    m_LoopAdjointIterators.push_back(nullptr);

    Expr* clonedCond = (DS->getCond() ? Clone(DS->getCond()) : nullptr);

    const Stmt* body = DS->getBody();
    StmtDiff bodyDiff =
        DifferentiateLoopBody(body, loopCounter, /*condVarDiff=*/nullptr,
                              /*forLoopIncDiff=*/nullptr,
                              /*isForLoop=*/false, DS->getDoLoc());

    // Create forward-pass `do-while` statement.
    Stmt* forwardDS = m_Sema
                          .ActOnDoStmt(/*DoLoc=*/noLoc, bodyDiff.getStmt(),
                                       /*WhileLoc=*/noLoc,
                                       /*CondLParen=*/noLoc, clonedCond,
                                       /*CondRParen=*/noLoc)
                          .get();

    // create reverse-pass `do-while` statement.
    Expr*
        counterCondition = loopCounter.getCounterConditionResult().get().second;
    Stmt* reverseDS = m_Sema
                          .ActOnDoStmt(/*DoLoc=*/noLoc, bodyDiff.getStmt_dx(),
                                       /*WhileLoc=*/noLoc,
                                       /*CondLParen=*/noLoc, counterCondition,
                                       /*CondRParen=*/noLoc)
                          .get();
    addToCurrentBlock(reverseDS, direction::reverse);
    reverseDS = utils::unwrapIfSingleStmt(endBlock(direction::reverse));
    return {forwardDS, reverseDS};
  }

  // Basic idea used for differentiating switch statement is that in the reverse
  // pass, processing of the differentiated statments of the switch statement
  // body should start either from a `break` statement or from the last
  // statement of the switch statement body and always end at a switch
  // case/default statement.
  //
  // Therefore, here we keep track of which `break` was hit in the forward pass,
  // or if we no `break` statement was hit at all in a variable or clad tape.
  // This information is further used by an auxilliary switch statement in the
  // reverse pass to jump the execution to the correct point (that is,
  // differentiated statement of the statement just before the `break` statement
  // that was hit in the forward pass)
  StmtDiff ReverseModeVisitor::VisitSwitchStmt(const SwitchStmt* SS) {
    // Scope and blocks for the compound statement that encloses the switch
    // statement in both the forward and the reverse pass. Block is required
    // for handling condition variable and switch-init statement.
    ScopeRAII switchScope(*this, Scope::DeclScope);
    beginBlock(direction::forward);
    beginBlock(direction::reverse);

    // Handles switch init statement
    if (SS->getInit()) {
      StmtDiff switchInitDiff = DifferentiateSingleStmt(SS->getInit());
      addToCurrentBlock(switchInitDiff.getStmt(), direction::forward);
      addToCurrentBlock(switchInitDiff.getStmt_dx(), direction::reverse);
    }

    // Handles condition variable
    if (SS->getConditionVariable()) {
      StmtDiff condVarDiff =
          DifferentiateSingleStmt(SS->getConditionVariableDeclStmt());
      addToCurrentBlock(condVarDiff.getStmt(), direction::forward);
      addToCurrentBlock(condVarDiff.getStmt_dx(), direction::reverse);
    }

    StmtDiff condDiff;
    StmtDiff condExprDiff;
    std::tie(condDiff, condExprDiff) = DifferentiateSingleExpr(SS->getCond());
    for (Stmt* S : cast<CompoundStmt>(condDiff.getStmt())->body())
      addToCurrentBlock(S, direction::forward);
    addToCurrentBlock(condDiff.getStmt_dx(), direction::reverse);
    // condExprDiff.getExpr() may share nodes with the forward statements added
    // above; clone it for the stored condition reference.
    Expr* condExpr =
        GlobalStoreAndRef(CloneNode(condExprDiff.getExpr()), "_cond",
                          /*force=*/false, m_DiffReq.hasEarlyReturns());

    auto* activeBreakContHandler = PushBreakContStmtHandler(
        /*forSwitchStmt=*/true);
    activeBreakContHandler->BeginCFSwitchStmtScope();
    auto* SSData = PushSwitchStmtInfo();

    SSData->switchStmtCond = condExpr;

    // scope for the switch statement body.
    ScopeRAII switchBodyScope(*this, Scope::DeclScope);

    const Stmt* body = SS->getBody();
    StmtDiff bodyDiff = nullptr;
    if (isa<CompoundStmt>(body))
      bodyDiff = Visit(body);
    else
      bodyDiff = DifferentiateSingleStmt(body);

    // Each switch case statement of the original function gets transformed to
    // an if condition in the reverse pass. The if condition decides at runtime
    // whether the processing of the differentiated statements of the switch
    // statement body should stop or continue. This is based on the fact that
    // processing of statements of switch statement body always starts at a case
    // statement. For example,
    // ```
    // case 3:
    // ```
    // gets transformed to,
    //
    // ```
    // if (3 == _cond)
    //   break;
    // ```
    //
    // This kind of if expression cannot by easily formed for the default
    // statement, thus, we instead compare value of the switch condition with
    // the values of all the case statements to determine if the default
    // statement was selected in the forward pass.
    // Therefore,
    //
    // ```
    // default:
    // ```
    //
    // will get transformed to something like,
    //
    // ```
    // if (_cond != 1 && _cond != 2 && _cond != 3)
    //   break;
    // ```
    if (SSData->defaultIfBreakExpr) {
      Expr* breakCond = nullptr;
      for (auto* SC : SSData->cases) {
        if (auto* CS = dyn_cast<CaseStmt>(SC)) {
          if (breakCond) {
            breakCond = BuildOp(BinaryOperatorKind::BO_LAnd, breakCond,
                                BuildOp(BinaryOperatorKind::BO_NE,
                                        CloneNode(SSData->switchStmtCond),
                                        CloneNode(CS->getLHS())));
          } else {
            breakCond = BuildOp(BinaryOperatorKind::BO_NE,
                                CloneNode(SSData->switchStmtCond),
                                CloneNode(CS->getLHS()));
          }
        }
      }
      if (!breakCond)
        breakCond = m_Sema.ActOnCXXBoolLiteral(noLoc, tok::kw_true).get();
      SSData->defaultIfBreakExpr->setCond(breakCond);
    }

    activeBreakContHandler->EndCFSwitchStmtScope();

    // If switch statement contains no cases, then, no statement of the switch
    // statement body will be processed in both the forward and the reverse
    // pass. Thus, we do not need to add them in the differentiated function.
    if (!(SSData->cases.empty())) {
      // The forward sweep is a clone of the original switch: control flow is
      // recorded implicitly by the stored condition, so no tape is needed.
      Sema::ConditionResult condRes =
          m_Sema.ActOnCondition(getCurrentScope(), noLoc, CloneNode(condExpr),
                                Sema::ConditionKind::Switch);
      SwitchStmt* forwardSS =
          m_Sema
              .ActOnStartOfSwitchStmt(/*SwitchLoc=*/noLoc,
                                      /*LParenLoc=*/noLoc, nullptr, condRes,
                                      /*RParenLoc=*/noLoc)
              .getAs<SwitchStmt>();
      for (auto* SC : SSData->cases)
        forwardSS->addSwitchCase(SC);
      forwardSS =
          m_Sema.ActOnFinishSwitchStmt(noLoc, forwardSS, bodyDiff.getStmt())
              .getAs<SwitchStmt>();

      // The reverse sweep re-switches on the stored condition. Each
      // fall-through group's adjoint replay is entered through the original
      // case values (the per-case `if (v == _cond) break` guards emitted by
      // VisitCaseStmt peel off the cases that did not run). The trailing group
      // is closed by the switch end rather than a break, so label it here; it
      // is the topmost group in the bottom-up reverse block.
      Stmt* revBody = bodyDiff.getStmt_dx();
      if (SSData->groupStart < SSData->cases.size()) {
        Stmt* finalEntry = CloseReverseSwitchCaseGroup(*SSData);
        revBody =
            utils::PrependAndCreateCompoundStmt(m_Context, revBody, finalEntry);
      }
      Sema::ConditionResult revCondRes =
          m_Sema.ActOnCondition(getCurrentScope(), noLoc, CloneNode(condExpr),
                                Sema::ConditionKind::Switch);
      SwitchStmt* reverseSS =
          m_Sema
              .ActOnStartOfSwitchStmt(/*SwitchLoc=*/noLoc,
                                      /*LParenLoc=*/noLoc, nullptr, revCondRes,
                                      /*RParenLoc=*/noLoc)
              .getAs<SwitchStmt>();
      for (auto* SC : SSData->reverseEntryCases)
        reverseSS->addSwitchCase(SC);
      reverseSS = m_Sema.ActOnFinishSwitchStmt(noLoc, reverseSS, revBody)
                      .getAs<SwitchStmt>();

      addToCurrentBlock(forwardSS, direction::forward);
      addToCurrentBlock(reverseSS, direction::reverse);
    }

    PopBreakContStmtHandler();
    PopSwitchStmtInfo();
    return {endBlock(direction::forward), endBlock(direction::reverse)};
  }

  StmtDiff ReverseModeVisitor::VisitCaseStmt(const CaseStmt* CS) {
    beginBlock(direction::forward);
    beginBlock(direction::reverse);
    SwitchStmtInfo* SSData = GetActiveSwitchStmtInfo();

    Expr* lhsClone = (CS->getLHS() ? Clone(CS->getLHS()) : nullptr);
    Expr* rhsClone = (CS->getRHS() ? Clone(CS->getRHS()) : nullptr);

    auto* newSC = CaseStmt::Create(m_Sema.getASTContext(), lhsClone, rhsClone,
                                   noLoc, noLoc, noLoc);

    // newSC->getLHS() is the case label already owned by the forward CaseStmt,
    // and switchStmtCond is reused by every case; clone both so the reverse
    // `if (label == _cond)` does not share nodes with the forward switch.
    Expr* ifCond =
        BuildOp(BinaryOperatorKind::BO_EQ, CloneNode(newSC->getLHS()),
                CloneNode(SSData->switchStmtCond));
    Stmt* ifThen =
        clad_compat::ActOnBreakStmt(m_Sema, noLoc, getCurrentScope()).get();
    Stmt* ifBreakExpr = clad_compat::IfStmt_Create(
        m_Context, noLoc, false, nullptr, nullptr, ifCond, noLoc, noLoc, ifThen,
        noLoc, nullptr);
    SSData->cases.push_back(newSC);
    addToCurrentBlock(ifBreakExpr, direction::reverse);
    addToCurrentBlock(newSC, direction::forward);
    DifferentiateSwitchCaseBody(newSC, CS->getSubStmt());
    return {endBlock(direction::forward), endBlock(direction::reverse)};
  }

  StmtDiff ReverseModeVisitor::VisitDefaultStmt(const DefaultStmt* DS) {
    beginBlock(direction::reverse);
    beginBlock(direction::forward);
    auto* SSData = GetActiveSwitchStmtInfo();
    auto* newDefaultStmt =
        new (m_Sema.getASTContext()) DefaultStmt(noLoc, noLoc, nullptr);
    Stmt* ifThen =
        clad_compat::ActOnBreakStmt(m_Sema, noLoc, getCurrentScope()).get();
    Stmt* ifBreakExpr = clad_compat::IfStmt_Create(
        m_Context, noLoc, false, nullptr, nullptr, nullptr, noLoc, noLoc,
        ifThen, noLoc, nullptr);
    SSData->cases.push_back(newDefaultStmt);
    SSData->defaultIfBreakExpr = cast<IfStmt>(ifBreakExpr);
    addToCurrentBlock(ifBreakExpr, direction::reverse);
    addToCurrentBlock(newDefaultStmt, direction::forward);
    DifferentiateSwitchCaseBody(newDefaultStmt, DS->getSubStmt());
    return {endBlock(direction::forward), endBlock(direction::reverse)};
  }

  void ReverseModeVisitor::DifferentiateSwitchCaseBody(SwitchCase* SC,
                                                       const Stmt* Sub) {
    // What the statement needs before it, such as storing the value an
    // assignment overwrites, is added to the current block as it is built.
    beginBlock(direction::forward);
    StmtDiff diff = DifferentiateSingleStmt(Sub);
    addToCurrentBlock(diff.getStmt(), direction::forward);
    CompoundStmt* forward = endBlock(direction::forward);
    llvm::SmallVector<Stmt*, 4> body(forward->body());
    // A declaration moved out of a loop leaves nothing behind for the label.
    if (body.empty())
      body.push_back(m_Sema.ActOnNullStmt(noLoc).get());
    utils::SetSwitchCaseSubStmt(SC, body.front());
    for (Stmt* S : llvm::drop_begin(body))
      addToCurrentBlock(S, direction::forward);
    addToCurrentBlock(diff.getStmt_dx(), direction::reverse);
  }

  Stmt*
  ReverseModeVisitor::CloseReverseSwitchCaseGroup(SwitchStmtInfo& SSData) {
    // Build `case v1: case v2: ... [default:] ;` for the still-open group's
    // original labels, innermost first. The order of the labels is irrelevant
    // (they all fall into the same reverse replay); the shared null
    // substatement lets the group's adjoints follow as siblings in the switch
    // body.
    Stmt* inner = m_Sema.ActOnNullStmt(noLoc).get();
    for (std::size_t i = SSData.groupStart, e = SSData.cases.size(); i != e;
         ++i) {
      SwitchCase* rev = nullptr;
      if (isa<DefaultStmt>(SSData.cases[i])) {
        rev = new (m_Context) DefaultStmt(noLoc, noLoc, inner);
      } else {
        auto* fwd = cast<CaseStmt>(SSData.cases[i]);
        // Clone the range high end too, matching the forward case, so a GNU
        // `case a ... b:` keeps its extent in the reverse switch.
        Expr* rhs = fwd->getRHS() ? CloneNode(fwd->getRHS()) : nullptr;
        auto* caseStmt = CaseStmt::Create(m_Context, CloneNode(fwd->getLHS()),
                                          rhs, noLoc, noLoc, noLoc);
        caseStmt->setSubStmt(inner);
        rev = caseStmt;
      }
      SSData.reverseEntryCases.push_back(rev);
      inner = rev;
    }
    SSData.groupStart = SSData.cases.size();
    return inner;
  }

  StmtDiff ReverseModeVisitor::DifferentiateLoopBody(
      const Stmt* body, LoopCounter& loopCounter, Stmt* condVarDiff,
      Stmt* forLoopIncDiff, bool isForLoop, SourceLocation loopLoc) {
    // If the user marked this loop with a checkpointing pragma,
    // we should avoid using tapes inside it in favor of recomputations.
    assert(m_CurrentLoop && "a loop body is differentiated inside its loop");
    llvm::SaveAndRestore<bool> SavedTapes(m_CurrentLoop->Tapes);
    llvm::SaveAndRestore<bool> SavedCP(m_CurrentLoop->Checkpointed);
    if (!loopLoc.isValid())
      loopLoc = body->getBeginLoc();
    bool shouldCheckpoint = m_DiffReq.isCheckpointedLoop(loopLoc);
    // A value one iteration hands the next is not there to recompute from.
    // Refuse, rather than produce a gradient that is wrong without a trace,
    // and keep the tape so that generation goes on.
    const DeclRefExpr* Carried =
        m_CurrentLoop->Facts ? m_CurrentLoop->Facts->CarriedRead : nullptr;
    if (shouldCheckpoint && Carried) {
      std::string Name = Carried->getDecl()->getNameAsString();
      diag(DiagnosticsEngine::Error, loopLoc,
           "'#pragma clad checkpoint loop' recomputes each iteration of "
           "this loop from the values before it, but '%0' carries a value "
           "from one iteration into the next; the gradient would be wrong")
          << Name;
      diag(DiagnosticsEngine::Note, Carried->getBeginLoc(),
           "'%0' is read here before the iteration assigns it")
          << Name;
      shouldCheckpoint = false;
    }
    if (shouldCheckpoint) {
      m_CurrentLoop->Tapes = false;
      m_CurrentLoop->Checkpointed = true;
    }
    Expr* counterIncrement = loopCounter.getCounterIncrement();
    auto* activeBreakContHandler = PushBreakContStmtHandler();
    activeBreakContHandler->m_LoopBody = body;
    activeBreakContHandler->BeginCFSwitchStmtScope();
    m_LoopBlock.emplace_back();
    // differentiate loop body and add loop increment expression
    // in the forward block.
    StmtDiff bodyDiff = nullptr;
    beginBlock(direction::forward);
    if (isa<CompoundStmt>(body)) {
      bodyDiff = Visit(body);
      for (Stmt* S : cast<CompoundStmt>(bodyDiff.getStmt())->body())
        addToCurrentBlock(S);
    } else {
      // for forward-pass loop statement body
      ScopeRAII bodyScope(*this, Scope::DeclScope);
      if (m_ExternalSource)
        m_ExternalSource->ActBeforeDifferentiatingSingleStmtLoopBody();
      bodyDiff = DifferentiateSingleStmt(body, /*dfdS=*/nullptr);
      addToCurrentBlock(bodyDiff.getStmt());
      if (m_ExternalSource)
        m_ExternalSource->ActAfterProcessingSingleStmtBodyInVisitForLoop();

      Stmt* reverseBlock = utils::unwrapIfSingleStmt(bodyDiff.getStmt_dx());
      bodyDiff.updateStmtDx(reverseBlock);
    }
    bodyDiff.updateStmt(endBlock(direction::forward));
    Stmts revLoopBlock = m_LoopBlock.back();
    utils::AppendIndividualStmts(revLoopBlock, bodyDiff.getStmt_dx());
    if (!revLoopBlock.empty())
      bodyDiff.updateStmtDx(MakeCompoundStmt(revLoopBlock));
    m_LoopBlock.pop_back();

    activeBreakContHandler->EndCFSwitchStmtScope();
    activeBreakContHandler->UpdateForwAndRevBlocks(bodyDiff);
    PopBreakContStmtHandler();

    Expr* revCounter = loopCounter.getCounterConditionResult().get().second;
    if (m_CurrentBreakFlagExpr) {
      VarDecl* numRevIterations = BuildVarDecl(
          clad_compat::getSizeType(m_Context), "_numRevIterations", revCounter);
      loopCounter.setNumRevIterations(numRevIterations);
    }

    if (shouldCheckpoint) {
      // Repeat all forward-pass operations in the reverse pass. The statements
      // are still owned by the forward loop body, so clone each one to give the
      // recomputation region its own subtree instead of sharing nodes.
      for (Stmt* S :
           llvm::reverse(cast<CompoundStmt>(bodyDiff.getStmt())->body()))
        bodyDiff.updateStmtDx(utils::PrependAndCreateCompoundStmt(
            m_Context, bodyDiff.getStmt_dx(), CloneNode(S)));
    }
    // Increment statement in the for-loop is executed for every case
    if (forLoopIncDiff) {
      Stmt* forLoopIncDiffExpr = forLoopIncDiff;
      if (m_CurrentBreakFlagExpr) {
        // revCounter also initializes the _numRevIterations variable above;
        // clone it here so the DeclStmt init and this comparison do not share.
        m_CurrentBreakFlagExpr =
            BuildOp(BinaryOperatorKind::BO_LOr,
                    BuildOp(BinaryOperatorKind::BO_NE, CloneNode(revCounter),
                            BuildDeclRef(loopCounter.getNumRevIterations())),
                    BuildParens(CloneNode(m_CurrentBreakFlagExpr)));
        forLoopIncDiffExpr = clad_compat::IfStmt_Create(
            m_Context, noLoc, false, nullptr, nullptr, m_CurrentBreakFlagExpr,
            noLoc, noLoc, forLoopIncDiff, noLoc, nullptr);
      }
      if (bodyDiff.getStmt_dx()) {
        bodyDiff.updateStmtDx(utils::PrependAndCreateCompoundStmt(
            m_Context, bodyDiff.getStmt_dx(), forLoopIncDiffExpr));
      } else {
        bodyDiff.updateStmtDx(forLoopIncDiffExpr);
      }
    }

    Expr* counterDecrement = loopCounter.getCounterDecrement();

    // Create reverse pass loop body statements by arranging various
    // differentiated statements in the correct order.
    // Order used:
    //
    // 1) `for` loop increment differentiation statements
    // 2) loop body differentiation statements
    // 3) condition variable differentiation statements
    // 4) counter decrement expression
    beginBlock(direction::reverse);
    // `for` loops have counter decrement expression in the
    // loop iteration-expression.
    if (!isForLoop)
      addToCurrentBlock(counterDecrement, direction::reverse);
    addToCurrentBlock(condVarDiff, direction::reverse);
    addToCurrentBlock(bodyDiff.getStmt_dx(), direction::reverse);
    bodyDiff = {bodyDiff.getStmt(),
                utils::unwrapIfSingleStmt(endBlock(direction::reverse))};
    // Null when the reverse sweep recomputes the iteration count instead of
    // reading one the forward sweep kept.
    if (counterIncrement)
      bodyDiff.updateStmt(utils::PrependAndCreateCompoundStmt(
          m_Context, bodyDiff.getStmt(), counterIncrement));
    return bodyDiff;
  }

  StmtDiff ReverseModeVisitor::VisitContinueStmt(const ContinueStmt* CS) {
    beginBlock(direction::forward);
    Stmt* newCS =
        clad_compat::ActOnContinueStmt(m_Sema, noLoc, getCurrentScope()).get();
    auto* activeBreakContHandler = GetActiveBreakContStmtHandler();
    // FIXME: The loop would have to record this as one of its own control-flow
    // cases, but the case label would sit inside the reverse of the switch,
    // which it then belongs to, so the loop's reverse never dispatches to it.
    if (activeBreakContHandler->m_IsInvokedBySwitchStmt) {
      diag(DiagnosticsEngine::Error, CS->getBeginLoc(),
           "reverse-mode differentiation of a 'continue' inside a 'switch' is "
           "not supported yet");
      addToCurrentBlock(newCS);
      return {endBlock(direction::forward), nullptr};
    }
    Stmt* CFCaseStmt = activeBreakContHandler->GetNextCFCaseStmt();
    Stmt* pushExprToCurrentCase = activeBreakContHandler
                                      ->CreateCFTapePushExprToCurrentCase();
    addToCurrentBlock(pushExprToCurrentCase);
    addToCurrentBlock(newCS);
    return {endBlock(direction::forward), CFCaseStmt};
  }

  StmtDiff ReverseModeVisitor::VisitBreakStmt(const BreakStmt* BS) {
    beginBlock(direction::forward);
    Stmt* newBS =
        clad_compat::ActOnBreakStmt(m_Sema, noLoc, getCurrentScope()).get();
    auto* activeBreakContHandler = GetActiveBreakContStmtHandler();
    // A break in a source-level switch only closes the current fall-through
    // group (VisitSwitchStmt turns each group into a reverse-switch entry).
    // Unlike the loop path below, it records nothing on a control-flow tape.
    if (activeBreakContHandler->m_IsInvokedBySwitchStmt) {
      addToCurrentBlock(newBS);
      Stmt* revEntry = CloseReverseSwitchCaseGroup(*GetActiveSwitchStmtInfo());
      return {endBlock(direction::forward), revEntry};
    }
    Stmt* CFCaseStmt = activeBreakContHandler->GetNextCFCaseStmt();
    Stmt* pushExprToCurrentCase = activeBreakContHandler
                                      ->CreateCFTapePushExprToCurrentCase();
    if (isInsideLoop()) {
      Expr* tapeBackExprForCurrentCase =
          activeBreakContHandler->CreateCFTapeBackExprForCurrentCase();
      if (m_CurrentBreakFlagExpr) {
        m_CurrentBreakFlagExpr =
            BuildOp(BinaryOperatorKind::BO_LAnd, m_CurrentBreakFlagExpr,
                    tapeBackExprForCurrentCase);
      } else {
        m_CurrentBreakFlagExpr = tapeBackExprForCurrentCase;
      }
    }
    addToCurrentBlock(pushExprToCurrentCase);
    if (Expr* It = m_LoopAdjointIterators.back())
      addToCurrentBlock(BuildOp(UO_PreInc, CloneNode(It)));
    addToCurrentBlock(newBS);
    return {endBlock(direction::forward), CFCaseStmt};
  }

  Expr* ReverseModeVisitor::BreakContStmtHandler::CreateSizeTLiteralExpr(
      std::size_t value) {
    ASTContext& C = m_RMV.m_Context;
    auto* literalExpr = ConstantFolder::synthesizeLiteral(
        clad_compat::getSizeType(C), C, value);
    return literalExpr;
  }

  void ReverseModeVisitor::BreakContStmtHandler::InitializeCFTape() {
    assert(!m_ControlFlowTape && "InitializeCFTape() should not be called if "
                                 "m_ControlFlowTape is already initialized");

    auto* zeroLiteral = CreateSizeTLiteralExpr(0);
    // Pushes onto it are built from Ref below, so it has to be a tape.
    m_ControlFlowTape.reset(new CladTapeResult(m_RMV.MakeCladTapeFor(
        zeroLiteral, "_t", /*type=*/{}, /*AllowSlots=*/false)));
  }

  Expr* ReverseModeVisitor::BreakContStmtHandler::CreateCFTapePushExpr(
      std::size_t value) {
    Expr* pushDRE = m_RMV.GetCladTapePushDRE();
    Expr* callArgs[] = {m_RMV.CloneNode(m_ControlFlowTape->Ref),
                        CreateSizeTLiteralExpr(value)};
    return m_RMV.BuildCallExpr(pushDRE, callArgs);
  }

  void
  ReverseModeVisitor::BreakContStmtHandler::BeginCFSwitchStmtScope() const {
    m_RMV.beginScope(Scope::SwitchScope | Scope::ControlScope |
                     Scope::BreakScope | Scope::DeclScope);
  }

  void ReverseModeVisitor::BreakContStmtHandler::EndCFSwitchStmtScope() const {
    m_RMV.endScope();
  }

  CaseStmt* ReverseModeVisitor::BreakContStmtHandler::GetNextCFCaseStmt() {
    ++m_CaseCounter;
    auto* counterLiteral = CreateSizeTLiteralExpr(m_CaseCounter);
    CaseStmt* CS = CaseStmt::Create(m_RMV.m_Context, counterLiteral, nullptr,
                                    noLoc, noLoc, noLoc);

    // Initialise switch case statements with null statement because it is
    // necessary for switch case statements to have a substatement but it
    // is possible that there are no statements after the corresponding
    // break/continue statement. It's also easier to just set null statement
    // as substatement instead of keeping track of switch cases and
    // corresponding next statements.
    CS->setSubStmt(m_RMV.m_Sema.ActOnNullStmt(noLoc).get());

    m_SwitchCases.push_back(CS);
    return CS;
  }

  Expr* ReverseModeVisitor::BreakContStmtHandler::
      CreateCFTapeBackExprForCurrentCase() {
    return m_RMV.BuildOp(
        BinaryOperatorKind::BO_NE, m_ControlFlowTape->Last(),
        ConstantFolder::synthesizeLiteral(m_RMV.m_Context.IntTy,
                                          m_RMV.m_Context, m_CaseCounter));
  }

  Stmt* ReverseModeVisitor::BreakContStmtHandler::
      CreateCFTapePushExprToCurrentCase() {
    if (!m_ControlFlowTape)
      InitializeCFTape();
    return CreateCFTapePushExpr(m_CaseCounter);
  }

  void ReverseModeVisitor::BreakContStmtHandler::UpdateForwAndRevBlocks(
      StmtDiff& bodyDiff) {
    // Only loops reach here; a loop with no break/continue needs no
    // control-flow switch in its reverse body.
    if (m_SwitchCases.empty())
      return;

    // Add case statement in the beginning of the reverse block
    // and corresponding push expression for this case statement
    // at the end of the forward block to cover the case when no
    // `break`/`continue` statements are hit.
    auto* lastSC = GetNextCFCaseStmt();
    auto* pushExprToCurrentCase = CreateCFTapePushExprToCurrentCase();

    Stmt* forwBlock = nullptr;
    Stmt* revBlock = nullptr;

    forwBlock = utils::AppendAndCreateCompoundStmt(m_RMV.m_Context,
                                                   bodyDiff.getStmt(),
                                                   pushExprToCurrentCase);
    revBlock = utils::PrependAndCreateCompoundStmt(m_RMV.m_Context,
                                                   bodyDiff.getStmt_dx(),
                                                   lastSC);

    bodyDiff = {forwBlock, revBlock};

    auto condResult = m_RMV.m_Sema.ActOnCondition(m_RMV.getCurrentScope(),
                                                  noLoc, m_ControlFlowTape->Pop,
                                                  Sema::ConditionKind::Switch);
    auto* CFSS =
        m_RMV.m_Sema
            .ActOnStartOfSwitchStmt(/*SwitchLoc=*/noLoc,
                                    /*LParenLoc=*/noLoc, nullptr, condResult,
                                    /*RParenLoc=*/noLoc)
            .getAs<SwitchStmt>();
    // Registers all the switch cases
    for (auto* SC : m_SwitchCases)
      CFSS->addSwitchCase(SC);
    m_RMV.m_Sema.ActOnFinishSwitchStmt(noLoc, CFSS, bodyDiff.getStmt_dx());

    bodyDiff = {bodyDiff.getStmt(), CFSS};
  }

  void ReverseModeVisitor::AddExternalSource(ExternalRMVSource& source) {
    if (!m_ExternalSource)
      m_ExternalSource = std::make_unique<MultiplexExternalRMVSource>();
    source.InitialiseRMV(*this);
    m_ExternalSource->AddSource(source);
  }

  StmtDiff ReverseModeVisitor::VisitCXXThisExpr(const CXXThisExpr* CTE) {
    Expr* clonedCTE = nullptr;
    if (getSelf()) {
      // A free derivative of a member uses `self` where the member used `this`.
      clonedCTE = BuildSelfRef();
    } else if (!isa<CXXConstructorDecl>(m_DiffReq.Function)) {
      clonedCTE = Clone(CTE);
    } else {
      // In constructor pullbacks, `this` is not taken as a parameter
      // and is built in the pullback body. Perform a lookup.
      IdentifierInfo* name = &m_Context.Idents.get("_this");
      LookupResult R(m_Sema, DeclarationName(name), noLoc,
                     Sema::LookupOrdinaryName);
      m_Sema.LookupName(R, getCurrentScope(), /*AllowBuiltinCreation*/ false);
      assert(!R.empty() && "_this was not found.");
      auto* thisDecl = cast<VarDecl>(R.getFoundDecl());
      clonedCTE = BuildDeclRef(thisDecl);
    }
    // m_ThisExprDerivative is a single cached `_d_this` ref; hand out a fresh
    // clone so distinct member accesses do not share the same base node.
    return {clonedCTE, cloneThisExprDerivative()};
  }

  StmtDiff ReverseModeVisitor::VisitCXXTemporaryObjectExpr(
      const clang::CXXTemporaryObjectExpr* TOE) {
    // Without arguments, as in a default `std::allocator<T>()` argument, or
    // without an adjoint, the temporary passes nothing back.
    if (!TOE->getNumArgs() || !dfdx())
      return Clone(TOE);
    return VisitCXXConstructExpr(TOE);
  }

  StmtDiff ReverseModeVisitor::VisitCXXBindTemporaryExpr(
      const clang::CXXBindTemporaryExpr* BTE) {
    return Visit(BTE->getSubExpr(), dfdx());
  }

  StmtDiff ReverseModeVisitor::VisitCXXNewExpr(const clang::CXXNewExpr* CNE) {
    llvm::SmallVector<Expr*, 1> placementArgs;
    llvm::SmallVector<StmtDiff, 1> placementArgDiffs;
    for (const Expr* arg : CNE->placement_arguments()) {
      placementArgDiffs.push_back(Visit(arg));
      placementArgs.push_back(placementArgDiffs.back().getExpr());
    }
    llvm::SmallVector<Expr*, 1> derivedPlacementArgs =
        BuildDerivedPlacementArgs(CNE, placementArgDiffs);

    // Placing a scalar is assigning it, `*(T*)p = init`: the old value is
    // restored for the reverse pass, and the derivative is taken from the
    // adjoint of the storage, which also holds any adjoint of the result.
    Expr* initDfdx = dfdx();
    QualType allocTy = CNE->getAllocatedType();
    if (!derivedPlacementArgs.empty() &&
        CNE->getOperatorNew()->isReservedGlobalPlacementOperator() &&
        !CNE->isArray() && allocTy->isRealType()) {
      TypeSourceInfo* ptrTSI = m_Context.getTrivialTypeSourceInfo(
          m_Context.getPointerType(allocTy.getUnqualifiedType()));
      auto deref = [&](Expr* E) {
        return BuildOp(
            UO_Deref,
            m_Sema.BuildCStyleCastExpr(noLoc, ptrTSI, noLoc, Clone(E)).get());
      };
      // The storage is read for the save, used by the placement and written
      // by the restore: an address like `p++` must be computed once.
      if (placementArgs.front()->HasSideEffects(m_Context))
        placementArgs.front() =
            GlobalStoreAndRef(placementArgs.front(), "_t", /*force=*/true);
      StmtDiff pushPop = StoreAndRestore(deref(placementArgs.front()));
      addToCurrentBlock(pushPop.getStmt(), direction::forward);
      addToCurrentBlock(pushPop.getStmt_dx(), direction::reverse);
      Expr* storage = deref(derivedPlacementArgs.front());
      initDfdx = StoreAndRef(Clone(storage), direction::reverse, "_r_d",
                             /*forceDeclCreation=*/true);
      addToCurrentBlock(
          BuildOp(BO_Assign, storage, getZeroInit(storage->getType())),
          direction::reverse);
    }

    StmtDiff initializerDiff;
    if (CNE->hasInitializer())
      initializerDiff = Visit(CNE->getInitializer(), initDfdx);

    Expr* clonedArraySizeE = nullptr;
    Expr* derivedArraySizeE = nullptr;
    if (CNE->getArraySize()) {
      clonedArraySizeE =
          Visit(clad_compat::ArraySize_GetValue(CNE->getArraySize())).getExpr();
      // Array size is a non-differentiable expression, thus the original value
      // should be used in both the cloned and the derived statements.
      derivedArraySizeE = Clone(clonedArraySizeE);
    }
    Expr* clonedNewE = utils::BuildCXXNewExpr(
        m_Sema, CNE->getAllocatedType(), clonedArraySizeE,
        initializerDiff.getExpr(), CNE->getAllocatedTypeSourceInfo(),
        placementArgs);
    Expr* diffInit = initializerDiff.getExpr_dx();
    if (!diffInit) {
      // we should initialize it implicitly using ParenListExpr.
      diffInit = m_Sema.ActOnParenListExpr(noLoc, noLoc, {}).get();
    }
    Expr* derivedNewE = utils::BuildCXXNewExpr(
        m_Sema, CNE->getAllocatedType(), derivedArraySizeE, diffInit,
        CNE->getAllocatedTypeSourceInfo(), derivedPlacementArgs);
    return {clonedNewE, derivedNewE};
  }

  using VarSet = llvm::SmallPtrSetImpl<const VarDecl*>;
  static bool holdsOnlyOwnAllocations(const VarDecl* VD, const Stmt* Body,
                                      ASTContext& C, VarSet& Seen);

  static bool isOwnAllocation(const Expr* E, const Stmt* Body, ASTContext& C,
                              VarSet& Seen) {
    E = E->IgnoreParenImpCasts();
    if (const auto* CO = dyn_cast<ConditionalOperator>(E))
      return isOwnAllocation(CO->getTrueExpr(), Body, C, Seen) &&
             isOwnAllocation(CO->getFalseExpr(), Body, C, Seen);
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E))
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
        return holdsOnlyOwnAllocations(VD, Body, C, Seen);
    return isa<CXXNewExpr>(E) ||
           E->isNullPointerConstant(C, Expr::NPC_ValueDependentIsNotNull);
  }

  static bool onlyOwnAllocationsReach(const VarDecl* VD, const Stmt* S,
                                      const Stmt* Body, ASTContext& C,
                                      VarSet& Seen) {
    auto isVD = [VD](const Expr* E) {
      const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParens());
      return DRE && DRE->getDecl() == VD;
    };
    if (const auto* ICE = dyn_cast<ImplicitCastExpr>(S))
      if (ICE->getCastKind() == CK_LValueToRValue && isVD(ICE->getSubExpr()))
        return true;
    if (const auto* BO = dyn_cast<BinaryOperator>(S))
      if (BO->getOpcode() == BO_Assign && isVD(BO->getLHS()))
        return isOwnAllocation(BO->getRHS(), Body, C, Seen) &&
               onlyOwnAllocationsReach(VD, BO->getRHS(), Body, C, Seen);
    if (const auto* DRE = dyn_cast<DeclRefExpr>(S))
      return DRE->getDecl() != VD;
    return llvm::all_of(S->children(), [&](const Stmt* Child) {
      return !Child || onlyOwnAllocationsReach(VD, Child, Body, C, Seen);
    });
  }

  static bool holdsOnlyOwnAllocations(const VarDecl* VD, const Stmt* Body,
                                      ASTContext& C, VarSet& Seen) {
    // Revisiting a variable adds no value it could hold.
    if (!Seen.insert(VD).second)
      return true;
    if (isa<ParmVarDecl>(VD) || !VD->hasLocalStorage())
      return false;
    if (VD->getInit() && !isOwnAllocation(VD->getInit(), Body, C, Seen))
      return false;
    return onlyOwnAllocationsReach(VD, Body, Body, C, Seen);
  }

  StmtDiff
  ReverseModeVisitor::VisitCXXDeleteExpr(const clang::CXXDeleteExpr* CDE) {
    const Expr* arg = CDE->getArgument();
    StmtDiff argDiff = Visit(arg);
    // The pointer variable's own slot is judged, not what it points to: judged
    // as a pointer value, every local `T* p = new T[n]` would count as storage
    // owned elsewhere and its delete would be dropped. What the slot may hold
    // is checked below.
    if (!utils::designatesLocallyOwnedStorage(arg))
      return {nullptr, nullptr};
    if (const auto* DRE = dyn_cast<DeclRefExpr>(arg->IgnoreParenImpCasts()))
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
        llvm::SmallPtrSet<const VarDecl*, 4> Seen;
        if (!holdsOnlyOwnAllocations(VD, m_DiffReq->getBody(), m_Context, Seen))
          return {nullptr, nullptr};
      }
    // The delete runs after the whole reverse sweep, which puts back what
    // the pointer held before each assignment to it: where the body assigns
    // it, keep the value it is deleted with.
    Expr* ptr = argDiff.getExpr();
    Expr* dPtr = argDiff.getExpr_dx();
    const auto* ptrRef = dyn_cast<DeclRefExpr>(arg->IgnoreParenImpCasts());
    const auto* ptrVD = ptrRef ? dyn_cast<VarDecl>(ptrRef->getDecl()) : nullptr;
    if (ptrVD && !isInsideLoop() && m_DiffReq.writesVariable(ptrVD)) {
      ptr = GlobalStoreAndRef(ptr, "_t", /*force=*/true);
      if (dPtr)
        dPtr = GlobalStoreAndRef(dPtr, "_t", /*force=*/true);
    }
    Expr* clonedDeleteE = m_Sema
                              .ActOnCXXDelete(noLoc, CDE->isGlobalDelete(),
                                              CDE->isArrayForm(), ptr)
                              .get();
    // An inactive pointer has no adjoint to delete.
    Stmts Deletes{clonedDeleteE};
    if (Expr* dx = dPtr)
      Deletes.push_back(m_Sema
                            .ActOnCXXDelete(noLoc, CDE->isGlobalDelete(),
                                            CDE->isArrayForm(), dx)
                            .get());
    CompoundStmt* CS = MakeCompoundStmt(Deletes);
    m_DeallocExprs.push_back(CS);
    return {nullptr, nullptr};
  }

  static Expr* BuildConstructorCall(Sema& S, const CXXConstructExpr* callsite,
                                    llvm::SmallVectorImpl<clang::Expr*>& args,
                                    bool isDeclInit) {
    // `T(a, b)` and `T{a}` build a temporary wherever they appear.
    if (const auto* TOE = dyn_cast<CXXTemporaryObjectExpr>(callsite)) {
      llvm::SmallVector<Expr*, 4> exprs(args.begin(), args.end());
      if (TOE->isListInitialization())
        exprs = {S.ActOnInitList(noLoc, args, noLoc).get()};
      return S
          .ActOnCXXTypeConstructExpr(OpaquePtr<QualType>::make(TOE->getType()),
                                     noLoc, exprs, noLoc,
                                     TOE->isListInitialization())
          .get();
    }
    unsigned NArgs = callsite->getNumArgs();
    if (NArgs == 1)
      return args[0];
    if (callsite->isListInitialization() || !isDeclInit)
      return S.ActOnInitList(noLoc, args, noLoc).get();
    // ParenList is empty -- default initialisation.
    // Passing empty parenList here will silently cause 'most vexing
    // parse' issue.
    if (!NArgs)
      return nullptr;
    return S.ActOnParenListExpr(noLoc, noLoc, args).get();
  }

  StmtDiff
  ReverseModeVisitor::VisitCXXConstructExpr(const CXXConstructExpr* CE) {
    CXXConstructorDecl* CD = CE->getConstructor();
    llvm::SmallVector<Expr*, 4> primalArgs;
    llvm::SmallVector<Expr*, 4> adjointArgs;
    llvm::SmallVector<Expr*, 4> reverseForwAdjointArgs;
    // It is used to store '_r0' temporary gradient variables that are used for
    // differentiating non-reference args.
    llvm::SmallVector<Stmt*, 4> prePullbackCallStmts;

    // Insertion point is required because we need to insert pullback call
    // before the statements inserted by 'Visit(arg, ...)' calls for arguments.
    std::size_t insertionPoint = getCurrentBlock(direction::reverse).size();

    // FIXME: consider moving non-diff analysis to DiffPlanner.
    bool nonDiff = clad::utils::hasNonDifferentiableAttribute(CE);

    // If the result does not depend on the result of the call, just clone
    // the call and visit arguments (since they may contain side-effects like
    // f(x = y))
    // If the callee function takes arguments by reference then it can affect
    // derivatives even if there is no `dfdx()` and thus we should call the
    // derived function.
    if (!nonDiff && !dfdx())
      nonDiff = true;

    // If all arguments are constant literals, then this does not contribute to
    // the gradient.
    if (!nonDiff && !m_DiffReq.touchesActiveGlobal(CE)) {
      nonDiff = true;
      for (const Expr* arg : CE->arguments()) {
        if (m_DiffReq.isVaried(arg)) {
          nonDiff = false;
          break;
        }
      }
    }

    DiffRequest forwPassReq;
    forwPassReq.Function = CD;
    forwPassReq.Mode = DiffMode::reverse_mode_forward_pass;
    forwPassReq.BaseFunctionName = "constructor";
    FunctionDecl* constrForw = FindDerivedFunction(forwPassReq);
    bool elideReverseForw =
        constrForw && utils::hasElidableReverseForwAttribute(constrForw);

    const CXXRecordDecl* RD = CD->getParent();
    const bool threadLike = utils::isStdThreadLike(RD);
    const FunctionDecl* threadCallableFD = nullptr;
    if (threadLike && CE->getNumArgs() >= 1) {
      QualType arg0Ty =
          CE->getArg(0)->getType().getNonReferenceType().getUnqualifiedType();
      // Move/copy of an existing thread is not a worker launch.
      if (!utils::isStdThreadLike(arg0Ty->getAsCXXRecordDecl())) {
        threadCallableFD = utils::resolveThreadCallable(m_Sema, CE->getArg(0));
        if (!threadCallableFD) {
          // Unresolvable callable (overloads, std::function, ...); do not skip.
          SourceLocation L = CE->getArg(0)->getBeginLoc();
          diag(DiagnosticsEngine::Error, L,
               "failed to resolve callable of type %0 passed to std::thread; "
               "reverse-mode differentiation of this thread constructor is not "
               "supported")
              << CE->getArg(0)->getType();
          return StmtDiff(Clone(CE), getZeroInit(CE->getType()));
        }
        if (isLambdaCallOperator(threadCallableFD)) {
          // Differentiating a lambda passed to std::thread is not supported
          // yet.
          SourceLocation L = CE->getArg(0)->getBeginLoc();
          diag(DiagnosticsEngine::Error, L,
               "reverse-mode differentiation of std::thread with a lambda "
               "callable is not supported yet");
          return StmtDiff(Clone(CE), getZeroInit(CE->getType()));
        }
      }
    }

    for (std::size_t i = 0, e = CE->getNumArgs(); i != e; ++i) {
      const Expr* arg = CE->getArg(i);
      const ParmVarDecl* PVD = CD->getParamDecl(i);
      // Prefer the worker parameter type over std::thread's Args&& packing.
      if (threadCallableFD && i >= 1 &&
          i - 1 < threadCallableFD->getNumParams())
        PVD = threadCallableFD->getParamDecl(i - 1);
      // Free-function callables need no object adjoint; functors do (for
      // operator_call_pullback's _d_this).
      const bool argNonDiff =
          nonDiff ||
          (threadCallableFD && i == 0 && !isa<CXXMethodDecl>(threadCallableFD));
      StmtDiff argDiff = DifferentiateCallArg(arg, PVD, prePullbackCallStmts,
                                              /*isNonDiff=*/argNonDiff);
      if (!argDiff.getExpr())
        continue;
      adjointArgs.push_back(argDiff.getExpr_dx());
      primalArgs.push_back(argDiff.getExpr());
      // Clone: Visit(arg) may already parent the same node in the reverse
      // block (e.g. ref_reverse_forw's adjoint used by ref_pullback).
      if (elideReverseForw && PVD->getType()->isIntegerType())
        reverseForwAdjointArgs.push_back(CloneNode(argDiff.getExpr()));
      else
        reverseForwAdjointArgs.push_back(
            CloneNode(argDiff.getRevSweepAsExpr()));
    }
    Expr* functorAdjoint = nullptr;
    // Pass nullptr for the callable adjoint so nullptr_t reverse_forw
    // overloads are selected.
    if (threadCallableFD && !reverseForwAdjointArgs.empty()) {
      functorAdjoint = reverseForwAdjointArgs[0];
      reverseForwAdjointArgs[0] = m_Sema.ActOnCXXNullPtrLiteral(noLoc).get();
    }

    auto unwrapRefWrapper = [&](Expr* E, QualType workerTy) -> Expr* {
      if (utils::isStdReferenceWrapper(E->getType()) &&
          !utils::isStdReferenceWrapper(workerTy)) {
        Expr* getME =
            utils::BuildMemberExpr(m_Sema, getCurrentScope(), E, "get");
        return m_Sema.ActOnCallExpr(getCurrentScope(), getME, noLoc, {}, noLoc)
            .get();
      }
      return E;
    };

    // As for a call, a worker none of whose arguments is varied is not
    // differentiated.
    bool workerActive =
        threadCallableFD &&
        (isa<CXXMethodDecl>(threadCallableFD) ||
         llvm::any_of(llvm::drop_begin(CE->arguments()),
                      [this](const Expr* A) { return m_DiffReq.isVaried(A); }));
    // The worker runs its reverse_forw on the thread, with a restore_tracker
    // of its own, and its pullback runs between two restore()s of it, as for a
    // call. The caller cannot tape what the worker writes while it runs.
    Expr* workerForwCall = nullptr;
    Expr* workerTracker = nullptr;
    Expr* workerTrackerPop = nullptr;
    Expr* functorPop = nullptr;
    // A reverse_forw records what it writes in its caller's tracker, which the
    // thread would write while this thread does. The call counts as
    // non-differentiable there, since nothing reads its adjoint.
    if (workerActive && m_RestoreTracker) {
      diag(DiagnosticsEngine::Error, CE->getArg(0)->getBeginLoc(),
           "reverse-mode differentiation of std::thread is not supported in a "
           "function whose writes clad records for its caller");
      return StmtDiff(Clone(CE), getZeroInit(CE->getType()));
    }
    if (!nonDiff && workerActive) {
      SourceLocation L = CE->getArg(0)->getBeginLoc();
      const auto* workerMD = dyn_cast<CXXMethodDecl>(threadCallableFD);
      bool isFunctor = workerMD && workerMD->isInstance();
      DiffRequest workerForwReq;
      workerForwReq.Function = threadCallableFD;
      workerForwReq.Mode = DiffMode::reverse_mode_forward_pass;
      workerForwReq.BaseFunctionName =
          utils::ComputeEffectiveFnName(threadCallableFD);
      FunctionDecl* workerForwFD = FindDerivedFunction(workerForwReq);
      QualType trackerType = utils::GetRestoreTrackerType(m_Sema);
      bool takesTracker =
          workerForwFD && !workerForwFD->parameters().empty() &&
          clad_compat::hasSameUnqualifiedType(
              m_Context,
              utils::GetValueType(workerForwFD->parameters().back()->getType()),
              trackerType);
      std::size_t numWorkerArgs = primalArgs.size() - 1;
      if (isFunctor && !workerMD->isConst()) {
        // The thread runs on its own copy of the functor, which is gone by
        // the time a tracker could put back what it wrote into it.
        diag(DiagnosticsEngine::Error, L,
             "reverse-mode differentiation of std::thread requires the call "
             "operator of %0 to be const")
            << workerMD->getParent();
        return StmtDiff(Clone(CE), getZeroInit(CE->getType()));
      }
      if (!takesTracker || workerForwFD->getNumParams() !=
                               (2 * (numWorkerArgs + isFunctor)) + 1) {
        diag(DiagnosticsEngine::Error, L,
             "cannot record what the callable passed to std::thread writes; "
             "its gradient would be wrong");
        return StmtDiff(Clone(CE), getZeroInit(CE->getType()));
      }
      if (isInsideLoop()) {
        // A tracker per iteration: the tape does not move its elements, so
        // the thread can hold the one it is given.
        Expr* freshTracker =
            utils::BuildDefaultConstructExpr(m_Sema, trackerType);
        auto CladTape =
            MakeCladTapeFor(freshTracker, /*prefix=*/"_tracker", trackerType);
        addToCurrentBlock(CladTape.Push, direction::forward);
        workerTracker = CladTape.Last();
        workerTrackerPop = CladTape.Pop;
      } else {
        VarDecl* trackerDecl = GlobalStoreImpl(
            trackerType, /*prefix=*/"_tracker", getZeroInit(trackerType));
        addToCurrentBlock(
            BuildCallExprToMemFn(BuildDeclRef(trackerDecl), "clear", {}, L));
        workerTracker = BuildDeclRef(trackerDecl);
      }
      // A temporary functor is kept where the reverse sweep can reach it: the
      // pullback needs it as this, after the thread has destroyed its copy.
      if (isFunctor && !primalArgs[0]->isLValue()) {
        QualType functorTy = utils::getNonConstType(
            primalArgs[0]->getType().getNonReferenceType(), m_Sema);
        if (!utils::isCopyable(functorTy->getAsCXXRecordDecl())) {
          diag(DiagnosticsEngine::Error, L,
               "reverse-mode differentiation of std::thread requires a "
               "temporary callable of type %0 to be copyable")
              << functorTy;
          return StmtDiff(Clone(CE), getZeroInit(CE->getType()));
        }
        if (isInsideLoop()) {
          auto CladTape =
              MakeCladTapeFor(primalArgs[0], /*prefix=*/"_t", functorTy);
          addToCurrentBlock(CladTape.Push, direction::forward);
          primalArgs[0] = CladTape.Last();
          functorPop = CladTape.Pop;
        } else {
          primalArgs[0] = GlobalStoreAndRef(primalArgs[0], functorTy,
                                            /*prefix=*/"_t",
                                            /*force=*/true);
        }
      }
      // The arguments a direct call of the reverse_forw takes; the helper
      // hands them to the thread.
      llvm::SmallVector<Expr*, 8> forwArgs{BuildDeclRef(workerForwFD)};
      if (isFunctor)
        forwArgs.push_back(CloneNode(primalArgs[0]));
      for (std::size_t i = 1; i <= numWorkerArgs; ++i)
        forwArgs.push_back(
            unwrapRefWrapper(CloneNode(primalArgs[i]),
                             threadCallableFD->getParamDecl(i - 1)->getType()));
      if (isFunctor) {
        QualType functorTy = utils::getNonConstType(
            primalArgs[0]->getType().getNonReferenceType(), m_Sema);
        Expr* dSelf = functorAdjoint;
        if (!dSelf || !dSelf->isLValue() ||
            !m_Context.hasSameUnqualifiedType(dSelf->getType(), functorTy)) {
          VarDecl* dSelfDecl = GlobalStoreImpl(functorTy, /*prefix=*/"_d_w",
                                               getZeroInit(functorTy));
          dSelf = BuildDeclRef(dSelfDecl);
        } else {
          dSelf = CloneNode(dSelf);
        }
        forwArgs.push_back(BuildOp(UO_AddrOf, dSelf));
      }
      for (std::size_t i = 1; i <= numWorkerArgs; ++i) {
        QualType paramTy =
            workerForwFD->getParamDecl(forwArgs.size() - 1)->getType();
        Expr* dArg =
            unwrapRefWrapper(CloneNode(reverseForwAdjointArgs[i]),
                             threadCallableFD->getParamDecl(i - 1)->getType());
        forwArgs.push_back(castAwayAdjointConst(m_Sema, dArg, paramTy));
      }
      forwArgs.push_back(CloneNode(workerTracker));
      workerForwCall = m_Builder.BuildCallToCustomDerivativeOrNumericalDiff(
          isFunctor ? "thread_functor_reverse_forw"
                    : "thread_worker_reverse_forw",
          forwArgs, getCurrentScope(), CE);
      if (!workerForwCall) {
        diag(DiagnosticsEngine::Error, L,
             "cannot run the reverse_forw of the callable passed to "
             "std::thread on the thread");
        return StmtDiff(Clone(CE), getZeroInit(CE->getType()));
      }
    }

    if (!nonDiff) {
      // Try to create a pullback constructor call
      llvm::SmallVector<Expr*, 4> pullbackArgs;
      Expr* dThisE = BuildOp(UnaryOperatorKind::UO_AddrOf, dfdx(),
                             m_DiffReq->getLocation());
      // primalArgs are also consumed by the reverse-forward and forward
      // constructor calls below; clone so each call owns its argument nodes.
      for (Expr* primalArg : primalArgs)
        pullbackArgs.push_back(CloneNode(primalArg));
      pullbackArgs.push_back(dThisE);
      // adjointArgs alias the reverse-forward construction's arguments; clone
      // so the pullback call and that construction own distinct nodes.
      for (Expr* adjointArg : adjointArgs)
        pullbackArgs.push_back(CloneNode(adjointArg));

      Expr* pullbackCall = nullptr;
      Stmts& curRevBlock = getCurrentBlock(direction::reverse);
      Stmts::iterator it = std::begin(curRevBlock) + insertionPoint;
      curRevBlock.insert(it, prePullbackCallStmts.begin(),
                         prePullbackCallStmts.end());
      it += prePullbackCallStmts.size();

      // FIXME: No call context corresponds to second derivatives used in
      // hessians, which aren't scheduled statically yet.
      if (!m_DiffReq.CallContext) {
        std::string customPullbackName = "constructor_pullback";
        pullbackCall = m_Builder.BuildCallToCustomDerivativeOrNumericalDiff(
            customPullbackName, pullbackArgs, getCurrentScope(), CE);
      }

      if (!pullbackCall) {
        DiffRequest pullbackRequest{};
        pullbackRequest.Function = CD;

        pullbackRequest.BaseFunctionName = "constructor";
        pullbackRequest.Mode = DiffMode::pullback;
        pullbackRequest.EnableTBRAnalysis = m_DiffReq.EnableTBRAnalysis;
        pullbackRequest.EnableVariedAnalysis = m_DiffReq.EnableVariedAnalysis;
        pullbackRequest.EnableLoopAnalysis = m_DiffReq.EnableLoopAnalysis;
        pullbackRequest.inheritFallbacksFrom(m_DiffReq);
        for (size_t i = 0, e = CD->getNumParams(); i < e; ++i)
          if (adjointArgs[i])
            pullbackRequest.DVI.push_back(CD->getParamDecl(i));

        FunctionDecl* pullbackFD = FindDerivedFunction(pullbackRequest);

        if (pullbackFD) {
          pullbackCall =
              m_Sema
                  .ActOnCallExpr(getCurrentScope(), BuildDeclRef(pullbackFD),
                                 m_DiffReq->getLocation(), pullbackArgs,
                                 m_DiffReq->getLocation())
                  .get();
        }
      }
      if (pullbackCall)
        curRevBlock.insert(it, pullbackCall);

      // Insert the worker's pullback in this constructor's reverse sweep
      // (after the forward-pass join).
      if (workerForwCall) {
        DiffRequest workerPullbackReq{};
        workerPullbackReq.Function = threadCallableFD;
        workerPullbackReq.Mode = DiffMode::pullback;
        workerPullbackReq.BaseFunctionName =
            utils::ComputeEffectiveFnName(threadCallableFD);
        workerPullbackReq.inheritAnalysesFrom(m_DiffReq);
        // CE args are [callable, arg0, ...]; worker params map to arg0+.
        for (size_t i = 0, e = threadCallableFD->getNumParams(); i < e; ++i)
          if (i + 1 < adjointArgs.size() && adjointArgs[i + 1])
            workerPullbackReq.DVI.push_back(threadCallableFD->getParamDecl(i));

        // The planner plans it as a call to the callable.
        FunctionDecl* workerPullbackFD = FindDerivedFunction(workerPullbackReq);
        if (!workerPullbackFD)
          diag(DiagnosticsEngine::Error, CE->getArg(0)->getBeginLoc(),
               "failed to differentiate the callable passed to std::thread");
        if (workerPullbackFD) {
          llvm::SmallVector<Expr*, 8> workerPullbackArgs;
          const auto* threadCallableMD =
              dyn_cast<CXXMethodDecl>(threadCallableFD);
          const bool threadCallableIsMethod =
              threadCallableMD && threadCallableMD->isInstance();
          // BuildCallExprToFunction takes the object of an instance method as
          // arg[0] and passes its address as self.
          if (threadCallableIsMethod)
            workerPullbackArgs.push_back(CloneNode(primalArgs[0]));

          for (size_t i = 1, e = primalArgs.size(); i < e; ++i) {
            Expr* primal = CloneNode(primalArgs[i]);
            // thread(f, std::ref(x)) stores a reference_wrapper while f may
            // take T&; unwrap so the worker pullback sees T / T*.
            if (i - 1 < threadCallableFD->getNumParams()) {
              QualType workerTy =
                  threadCallableFD->getParamDecl(i - 1)->getType();
              primal = unwrapRefWrapper(primal, workerTy);
            }
            workerPullbackArgs.push_back(primal);
          }
          // void / pointer / ref returns: no separate dfdx seed (same as
          // VisitCallExpr).
          QualType retTy = threadCallableFD->getReturnType();
          if (!(utils::isNonConstReferenceType(retTy) ||
                retTy->isPointerType() || retTy->isVoidType())) {
            workerPullbackArgs.push_back(getZeroInit(retTy));
          }
          // operator_call_pullback(self, args..., dfdx?, _d_this, _d_args...)
          Stmt* dThisDeclStmt = nullptr;
          if (threadCallableIsMethod) {
            Expr* dThis = nullptr;
            if (adjointArgs[0]) {
              dThis = CloneNode(adjointArgs[0]);
            } else {
              QualType dThisTy = utils::getNonConstType(
                  primalArgs[0]->getType().getNonReferenceType(), m_Sema);
              VarDecl* dThisDecl =
                  BuildVarDecl(dThisTy, "_r", getZeroInit(dThisTy));
              dThisDeclStmt = BuildDeclStmt(dThisDecl);
              dThis = BuildOp(UO_AddrOf, BuildDeclRef(dThisDecl));
            }
            workerPullbackArgs.push_back(dThis);
          }
          for (size_t i = 1, e = adjointArgs.size(); i < e; ++i) {
            if (!adjointArgs[i])
              continue;
            Expr* adjoint = CloneNode(adjointArgs[i]);
            if (i - 1 < threadCallableFD->getNumParams()) {
              QualType workerTy =
                  threadCallableFD->getParamDecl(i - 1)->getType();
              if (!utils::isStdReferenceWrapper(workerTy)) {
                QualType adjTy = adjoint->getType();
                if ((adjTy->isPointerType() &&
                     utils::isStdReferenceWrapper(adjTy->getPointeeType())) ||
                    utils::isStdReferenceWrapper(adjTy)) {
                  Expr* getME = utils::BuildMemberExpr(
                      m_Sema, getCurrentScope(), adjoint, "get");
                  ExprResult getCall = m_Sema.ActOnCallExpr(
                      getCurrentScope(), getME, noLoc, {}, noLoc);
                  adjoint = BuildOp(UO_AddrOf, getCall.get());
                }
              }
            }
            // std::cref gives the adjoint of a const T& as a const T*.
            if (workerPullbackArgs.size() < workerPullbackFD->getNumParams())
              adjoint = castAwayAdjointConst(
                  m_Sema, adjoint,
                  workerPullbackFD->getParamDecl(workerPullbackArgs.size())
                      ->getType());
            workerPullbackArgs.push_back(adjoint);
          }

          Expr* workerPullbackCall =
              BuildCallExprToFunction(workerPullbackFD, workerPullbackArgs);
          if (workerPullbackCall) {
            Stmts::iterator workerIt =
                std::next(std::begin(curRevBlock),
                          static_cast<Stmts::difference_type>(
                              insertionPoint + prePullbackCallStmts.size()));
            if (pullbackCall)
              workerIt = std::next(workerIt);
            auto restoreWorkerState = [&]() {
              workerIt = std::next(curRevBlock.insert(
                  workerIt, BuildCallExprToMemFn(CloneNode(workerTracker),
                                                 "restore", {}, noLoc)));
            };
            restoreWorkerState();
            if (dThisDeclStmt)
              workerIt = std::next(curRevBlock.insert(workerIt, dThisDeclStmt));
            workerIt =
                std::next(curRevBlock.insert(workerIt, workerPullbackCall));
            restoreWorkerState();
            if (workerTrackerPop)
              workerIt =
                  std::next(curRevBlock.insert(workerIt, workerTrackerPop));
            if (functorPop)
              curRevBlock.insert(workerIt, functorPop);
          }
        }
      }
    }

    // Create the constructor call in the forward-pass, or creates
    // 'constructor_reverse_forw' call if possible.

    // This works as follows:
    //
    // primal code:
    // ```
    // SomeClass c(u, v);
    // ```
    //
    // adjoint code:
    // ```
    // // forward-pass
    // clad::ValueAndAdjoint<SomeClass, SomeClass> _t0 =
    //   constructor_reverse_forw(clad::Tag<SomeClass>{},
    //   u, v,
    //     _d_u, _d_v);
    // SomeClass _d_c = _t0.adjoint;
    // SomeClass c = _t0.value;
    // ```
    if (constrForw && !elideReverseForw) {
      llvm::SmallVector<Expr*, 4> clonedPrimalArgs;
      for (Expr* primalArg : primalArgs)
        clonedPrimalArgs.push_back(CloneNode(primalArg));
      reverseForwAdjointArgs.insert(reverseForwAdjointArgs.begin(),
                                    clonedPrimalArgs.begin(),
                                    clonedPrimalArgs.end());
      reverseForwAdjointArgs.insert(
          reverseForwAdjointArgs.begin(),
          utils::GetCladTagExpr(m_Sema,
                                clad_compat::getRecordType(m_Context, RD)));
      // Resolve thread reverse_forw against concrete args (e.g. std::ref),
      // not only the constructor signature FindDerivedFunction saw.
      Expr* customReverseForwFnCall = workerForwCall;
      if (threadLike && !customReverseForwFnCall)
        customReverseForwFnCall =
            m_Builder.BuildCallToCustomDerivativeOrNumericalDiff(
                "constructor_reverse_forw", reverseForwAdjointArgs,
                getCurrentScope(), CE);
      if (!customReverseForwFnCall)
        customReverseForwFnCall =
            BuildCallExprToFunction(constrForw, reverseForwAdjointArgs);
      if (RD->isAggregate()) {
        SourceLocation L = CE->getBeginLoc();
        diag(DiagnosticsEngine::Warning, L,
             "%0 is aggregate type and its constructor does not require "
             "user-defined forward sweep function %1")
            << RD << constrForw << L;
        SourceLocation NoteL = constrForw->getNameInfo().getLoc();
        diag(DiagnosticsEngine::Note, NoteL, "%0 is defined here")
            << constrForw << NoteL;
      }
      Expr* callRes = nullptr;
      if (isInsideLoop() || m_DiffReq.hasEarlyReturns()) {
        callRes = GlobalStoreAndRef(customReverseForwFnCall, /*prefix=*/"_t",
                                    /*force=*/true);
      } else {
        callRes = StoreAndRef(customReverseForwFnCall);
      }
      Expr* val =
          utils::BuildResultMember(m_Sema, getCurrentScope(), callRes, "value");
      // Clone the base so `_t0.value` and `_t0.adjoint` own distinct nodes.
      Expr* adjoint = utils::BuildMemberExpr(m_Sema, getCurrentScope(),
                                             CloneNode(callRes), "adjoint");
      if (!utils::isCopyable(RD)) {
        val = utils::BuildStaticCastToRValue(m_Sema, val);
        adjoint = utils::BuildStaticCastToRValue(m_Sema, adjoint);
      }
      return {val, adjoint};
    }
    // A non-differentiable (marked) library-type constructor is scheduled
    // without a reverse-forward propagator (see DiffPlanner), so `constrForw`
    // is legitimately null here even for a non-elidable constructor; fall
    // through to the plain construction clone.
    assert(
        (elideReverseForw ||
         utils::isNonDifferentiableType(m_Sema, CD->getParent()) ||
         utils::constructorReverseForwIsElidable(CD, m_Sema.getASTContext())) &&
        "No reverse_forw for a non-elidable constructor.");

    // Aggregate constructors are always element-wise initializers.
    if (RD->isAggregate() && CD->isDefaultConstructor())
      return {nullptr, getZeroInit(clad_compat::getRecordType(m_Context, RD))};

    // `CXXConstructExpr` node will be created automatically by passing these
    // initialiser to higher level `ActOn`/`Build` Sema functions. For leaf
    // arguments primalArgs and reverseForwAdjointArgs alias the same nodes;
    // clone the forward-call arguments so callClone and callDiff stay distinct.
    llvm::SmallVector<Expr*, 4> clonedPrimalArgs;
    for (Expr* primalArg : primalArgs)
      clonedPrimalArgs.push_back(CloneNode(primalArg));
    llvm::SmallVector<Expr*, 4> clonedRevForwArgs;
    for (Expr* arg : reverseForwAdjointArgs)
      clonedRevForwArgs.push_back(CloneNode(arg));
    Expr* callClone = BuildConstructorCall(m_Sema, CE, clonedPrimalArgs,
                                           m_TrackVarDeclConstructor);
    Expr* callDiff = BuildConstructorCall(m_Sema, CE, clonedRevForwArgs,
                                          m_TrackVarDeclConstructor);
    // An adjoint starts at zero, and `T x;` leaves the members of a class
    // with a defaulted default constructor indeterminate: value-initialize
    // it. An array keeps `T x[N];`, since copy-list-initializing its elements
    // is ill-formed for an explicit default constructor.
    if (!callDiff && !CE->getNumArgs() && !CE->getType()->isArrayType())
      callDiff = m_Sema.ActOnInitList(noLoc, {}, noLoc).get();
    return {callClone, callDiff};
  }

  StmtDiff ReverseModeVisitor::VisitMaterializeTemporaryExpr(
      const clang::MaterializeTemporaryExpr* MTE) {
    // `MaterializeTemporaryExpr` node will be created automatically if it is
    // required by `ActOn`/`Build` Sema functions.
    StmtDiff MTEDiff = Visit(MTE->getSubExpr(), dfdx());
    return MTEDiff;
  }

  StmtDiff ReverseModeVisitor::VisitSubstNonTypeTemplateParmExpr(
      const clang::SubstNonTypeTemplateParmExpr* NTTP) {
    return Visit(NTTP->getReplacement());
  }

  StmtDiff ReverseModeVisitor::VisitUnaryExprOrTypeTraitExpr(
      const clang::UnaryExprOrTypeTraitExpr* UE) {
    return {Clone(UE), Clone(UE)};
  }

  StmtDiff
  ReverseModeVisitor::VisitTypeTraitExpr(const clang::TypeTraitExpr* TTE) {
    // A property of types, a constant.
    return {Clone(TTE), getZeroInit(TTE->getType())};
  }

  static bool needsDThis(const FunctionDecl* FD) {
    if (const auto* MD = dyn_cast<CXXMethodDecl>(FD)) {
      const CXXRecordDecl* RD = MD->getParent();
      if (MD->isInstance() && !RD->isLambda())
        return true;
    }
    return false;
  }

  void
  ReverseModeVisitor::BuildParams(llvm::SmallVectorImpl<ParmVarDecl*>& params,
                                  const LambdaExpr* LE) {
    const FunctionDecl* FD = m_DiffReq.Function;
    if (LE)
      FD = LE->getCallOperator();

    for (ParmVarDecl* PVD : FD->parameters()) {
      IdentifierInfo* PVDII = PVD->getIdentifier();
      // Implicitly created special member functions have no parameter names.
      if (!PVD->getDeclName())
        PVDII = CreateUniqueIdentifier("arg");

      auto* newPVD = CloneParmVarDecl(PVD, PVDII,
                                      /*pushOnScopeChains=*/true,
                                      /*cloneDefaultArg=*/false);

      // Register the primal parameter's replacement so cloned references to it
      // rebind by explicit map lookup instead of the scope-dependent name
      // lookup in ReferencesUpdater (a nameless param has no name to look up,
      // which is why this used to be its only case).
      m_DeclReplacements[PVD] = newPVD;

      params.push_back(newPVD);
    }

    bool HasRet = false;
    QualType dRetTy =
        utils::GetSignatureReturnType(m_Sema, FD).getNonReferenceType();
    dRetTy = utils::getNonConstType(dRetTy, m_Sema);
    if ((m_DiffReq.Mode == DiffMode::pullback || LE) && !dRetTy->isVoidType() &&
        !dRetTy->isPointerType() &&
        !utils::isNonConstReferenceType(FD->getReturnType())) {
      auto paramNameExists = [&params](llvm::StringRef name) {
        for (ParmVarDecl* PVD : params)
          if (PVD->getName() == name)
            return true;
        return false;
      };

      // Make sure that we have no other parameter with the same name.
      // FIXME: This is to avoid changing a lot of tests which for some reason
      // add d_y when passing the return type value. We should probably not pick
      // a more appropriate name.
      std::string identifier = "y";
      for (unsigned idx = 0;; ++idx) {
        if (idx)
          identifier += std::to_string(idx - 1);
        if (!paramNameExists(identifier))
          break;
      }
      IdentifierInfo* II = &m_Context.Idents.get("_d_" + identifier);
      ParmVarDecl* retPVD =
          utils::BuildParmVarDecl(m_Sema, m_Derivative, II, dRetTy);
      m_Sema.PushOnScopeChains(retPVD, getCurrentScope(),
                               /*AddToContext=*/false);

      params.push_back(retPVD);
      m_Pullback.push_back(BuildDeclRef(retPVD));
      HasRet = true;
    }

    bool HasThis = needsDThis(FD);
    // If we are differentiating an instance member function then create a
    // parameter for representing derivative of `this` pointer with respect to
    // the independent parameter.
    if (HasThis) {
      IdentifierInfo* dThisII = &m_Context.Idents.get("_d_this");
      const auto* MD = cast<CXXMethodDecl>(FD);
      QualType thisTy = utils::GetParameterDerivativeType(
          m_Sema, m_DiffReq.Mode, MD->getThisType());

      auto* dPVD =
          utils::BuildParmVarDecl(m_Sema, m_Sema.CurContext, dThisII, thisTy);
      m_Sema.PushOnScopeChains(dPVD, getCurrentScope(), /*AddToContext=*/false);
      params.push_back(dPVD);
      // FIXME: Replace m_ThisExprDerivative in favor of lookups of _d_this.
      m_ThisExprDerivative = BuildDeclRef(dPVD);
    }

    const auto* FnType = cast<FunctionProtoType>(m_Derivative->getType());
    if (LE)
      FnType = cast<FunctionProtoType>(GetLambdaDerivativeType(LE));

    // The derivative's type starts with its template tags, which are added
    // to params last.
    for (size_t i = 0, s = params.size(),
                p = s + (LE ? 0 : getNumTemplateTags() + m_DiffReq.takesSelf());
         i < s - HasThis - HasRet; ++i) {
      const ParmVarDecl* oPVD = FD->getParamDecl(i);

      if (clad::utils::hasNonDifferentiableAttribute(oPVD))
        continue;
      // FIXME: We can't use std::find(DVI.begin(), DVI.end()) because the
      // operator== considers params and intervals as different entities and
      // breaks the hessian tests. We should implement more robust checks in
      // DiffInputVarInfo to check if this is a variable we differentiate wrt.
      bool IsSelected = false;
      for (const DiffInputVarInfo& VarInfo : m_DiffReq.DVI) {
        if (utils::IsSameParam(VarInfo.param, oPVD)) {
          IsSelected = true;
          break;
        }
      }

      const ParmVarDecl* PVD = params[i];
      if (!LE && !IsSelected) {
        m_NonIndepParams.push_back(PVD);
        continue;
      }
      llvm::StringRef Name = PVD->getName();
      std::string CleanName = Name.ltrim('_').str();
      IdentifierInfo* II = CreateUniqueIdentifier("_d_" + CleanName);
      QualType dPVDTy = FnType->getParamType(p++);
      auto* dPVD = utils::BuildParmVarDecl(m_Sema, m_Derivative, II, dPVDTy,
                                           PVD->getStorageClass());
      m_Sema.PushOnScopeChains(dPVD, getCurrentScope(), /*AddToContext=*/false);
      // Ensure that parameters passed by value are always dereferenced on use.
      // For example d_x in f(float x, float *d_x) should be used as (*d_x) to
      // matching the type of the input x from the original function.
      if (utils::isArrayOrPointerType(oPVD->getType())) {
        m_Variables[PVD] = {dPVD};
      } else {
        // A record pointee is parenthesized so member accesses bind to `(*d)`.
        AdjointInfo::WrapKind wrap = dPVDTy->getPointeeType()->isRecordType()
                                         ? AdjointInfo::ParenDeref
                                         : AdjointInfo::Deref;
        m_Variables[PVD] = {dPVD, wrap};
      }

      params.push_back(dPVD);
    }

    if (LE && LE->capture_size()) {
      for (const LambdaCapture& Capture : LE->captures()) {
        auto* capVD = cast<VarDecl>(Capture.getCapturedVar());
        QualType valTy = utils::getNonConstType(
            capVD->getType().getNonReferenceType(), m_Sema);
        auto* valPVD = utils::BuildParmVarDecl(
            m_Sema, m_Derivative,
            CreateUniqueIdentifier(capVD->getNameAsString()), valTy);
        m_Sema.PushOnScopeChains(valPVD, getCurrentScope(),
                                 /*AddToContext=*/false);
        params.push_back(valPVD);
        m_DeclReplacements[capVD] = valPVD;
        auto* adjPVD = utils::BuildParmVarDecl(
            m_Sema, m_Derivative,
            CreateUniqueIdentifier("_d_" + capVD->getNameAsString()),
            m_Context.getPointerType(valTy));
        m_Sema.PushOnScopeChains(adjPVD, getCurrentScope(),
                                 /*AddToContext=*/false);
        params.push_back(adjPVD);
        AdjointInfo::WrapKind wrap = valTy->isRecordType()
                                         ? AdjointInfo::ParenDeref
                                         : AdjointInfo::Deref;
        m_Variables[valPVD] = {adjPVD, wrap};
      }
    }
  }
  void ReverseModeVisitor::MarkDeclThreadPrivate(VarDecl* decl) {
    auto* Init = decl->getInit();
    // set to null to pass CheckOMPThreadPrivateDecl
    decl->setInit(nullptr);
    auto* declRef = BuildDeclRef(decl);
    llvm::SmallVector<Expr*, 1> Vars{declRef};
    auto* TPDecl =
        CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).CheckOMPThreadPrivateDecl(
            decl->getLocation(), Vars);
    decl->setInit(Init);
    // Add the threadprivate declaration to the current context
    m_Sema.CurContext->addDecl(TPDecl);
    // Create a DeclStmt and add it to the global block for proper AST
    // structure
    Stmt* TPStmt = BuildDeclStmt(TPDecl);
    AddToGlobalBlock(TPStmt);
  }
} // end namespace clad
