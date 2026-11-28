#include "clad/Differentiator/DiffPlanner.h"
#include "clad/Differentiator/AccessCheckVisitor.h"

#include "AccessAnalysis.h"
#include "LoopAnalyzer.h"
#include "llvm/Support/FileSystem.h"

#include "clad/Differentiator/DiffMode.h"

#include "ActivityAnalyzer.h"
#include "TBRAnalyzer.h"
#include "UsefulAnalyzer.h"

#include "LivenessAnalyzer.h"
#include "LoopAnalyzer.h"
#include "clad/Differentiator/CladConfig.h"

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DerivativeBuilder.h"
#include "clad/Differentiator/DerivedFnCollector.h"
#include "clad/Differentiator/Options.h"
#include "clad/Differentiator/ParseDiffArgsTypes.h"
#include "clad/Differentiator/Timers.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/ASTLambda.h"
#include "clang/AST/Attr.h"
#include "clang/AST/CXXInheritance.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/DeclTemplate.h"
#include "clang/AST/DeclarationName.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/ExprObjC.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/ParentMap.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/AST/Type.h"
#include "clang/AST/TypeLoc.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Analysis/CFG.h"
#include "clang/Basic/DiagnosticSema.h"
#include "clang/Basic/IdentifierTable.h"
#include "clang/Basic/LLVM.h" // isa, dyn_cast
#include "clang/Basic/Lambda.h"
#include "clang/Basic/OperatorKinds.h"
#include "clang/Basic/PartialDiagnostic.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/SourceManager.h"
#include "clang/Basic/Specifiers.h"
#include "clang/Basic/Version.h"
#include "clang/Sema/Lookup.h"
#include "clang/Sema/Sema.h"
#include "clang/Sema/SemaDiagnostic.h"
#include "clang/Sema/TemplateDeduction.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace clang;

namespace clad {
static ParamSet layerModifiedParams(const FunctionDecl* FD);
/// Updates \c DR with the target function to differentiate.
///
/// \param[in,out] DR - The DiffRequest being updated.
/// \param[in] call A clad differentiation function call expression
/// \param[in] SemaRef Reference to Sema
static bool findTargetFunction(DiffRequest& DR, CallExpr* call, Sema& SemaRef) {
  struct Finder : RecursiveASTVisitor<Finder> {
    Sema& m_SemaRef;
    DiffRequest& m_DR;
    SourceLocation m_BeginLoc;
    Finder(Sema& SemaRef, DiffRequest& DR, SourceLocation beginLoc)
        : m_SemaRef(SemaRef), m_DR(DR), m_BeginLoc(beginLoc) {}

    // Required for visiting lambda declarations.
    bool shouldVisitImplicitCode() const { return true; }
    bool VisitExplicitCastExpr(ExplicitCastExpr* CastE) {
      if (CastE->getCastKind() != CK_ReinterpretMemberPointer)
        return true;

      // Handle the cases where the user has forced overload resolution via an
      // explicit cast: clad::differentiate(static_cast<...>(f))
      assert(!m_DR.Function && "Function already set!");
      TraverseStmt(CastE->getSubExpr());

      // We will need to update the selected function.
      if (const auto* MPTy = CastE->getType()->getAs<MemberPointerType>()) {
        CXXRecordDecl* SelectedCXXRD = MPTy->getMostRecentCXXRecordDecl();
        ASTContext& C = m_SemaRef.getASTContext();
        QualType MPPointeeTy = MPTy->getPointeeType();
        const FunctionDecl* FD = m_DR.Function;

        if (C.hasSameType(FD->getType(), MPPointeeTy))
          return false; // Type match we are done.

        // We need to find the right function that we should differentiate.
        auto BestMatch = [&C, &FD, &MPPointeeTy](const CXXRecordDecl* RD) {
          for (NamedDecl* ND : RD->lookup(FD->getDeclName())) {
            if (FD == ND)
              continue;
            auto* NewFD = cast<FunctionDecl>(ND);
            // FIXME: Call Sema::IsOverload to ensure both decls are compatible.
            if (C.hasSameType(NewFD->getType(), MPPointeeTy)) {
              FD = NewFD;
              return false; // exit
            }
          }
          return true;
        };

        if (BestMatch(SelectedCXXRD)) {
          CXXBasePaths Paths(/*FindAmbiguities=*/false, /*RecordPaths=*/false,
                             /* DetectVirtual=*/false);
          auto BestMatchInBase = [&BestMatch](const CXXBaseSpecifier* Specifier,
                                              CXXBasePath& Path) {
            const auto* Base = Specifier->getType()->getAsCXXRecordDecl();
            return !BestMatch(Base);
          };
          SelectedCXXRD->lookupInBases(BestMatchInBase, Paths);
        }

        assert(m_DR.Function != FD && "Could not find the overload");
        m_DR.Function = FD;
      }

      return false; // we traversed the subexpression already, stop.
    }

    bool VisitDeclRefExpr(DeclRefExpr* DRE) {
      if (auto VD = dyn_cast<VarDecl>(DRE->getDecl())) {
        QualType VarTy = VD->getType();
        // If variable is of class type, set the result to the overloaded call
        // operator method of the class type.
        if (auto* CXXRD = VarTy->getAsCXXRecordDecl())
          TraverseDecl(CXXRD);
        else
          TraverseStmt(VD->getInit());
      } else if (auto* FD = dyn_cast<FunctionDecl>(DRE->getDecl()))
        m_DR.Function = FD;
      return false;
    }

    bool VisitCXXRecordDecl(CXXRecordDecl* RD) {
      auto callOperatorDeclName =
          m_SemaRef.getASTContext().DeclarationNames.getCXXOperatorName(
              OverloadedOperatorKind::OO_Call);
      LookupResult R(m_SemaRef, callOperatorDeclName, noLoc,
                     Sema::LookupNameKind::LookupMemberName);
      // We do not want diagnostics that would fire because of this lookup.
      R.suppressDiagnostics();
      m_SemaRef.LookupQualifiedName(R, RD);

      // Emit error diagnostics
      if (R.empty()) {
        utils::diag(m_SemaRef, DiagnosticsEngine::Error, m_BeginLoc,
                    "%0 has no defined operator()")
            << RD << m_BeginLoc;
        return false;
      }

      if (!R.isSingleResult()) {
        utils::diag(m_SemaRef, DiagnosticsEngine::Error, m_BeginLoc,
                    "%0 has multiple definitions of operator(); "
                    "multiple definitions of call operators are not supported")
            << RD << m_BeginLoc;

        // Emit diagnostics for candidate functions
        for (auto oper = R.begin(), operEnd = R.end(); oper != operEnd;
             ++oper) {
          auto candidateFn = cast<CXXMethodDecl>(oper.getDecl());
          m_SemaRef.NoteOverloadCandidate(candidateFn,
                                          cast<FunctionDecl>(candidateFn));
        }
        return false;
      }

      NamedDecl* FoundDecl = R.getFoundDecl();
      AccessSpecifier FoundDeclAccess = FoundDecl->getAccess();
      if (FoundDeclAccess != AccessSpecifier::AS_public) {
        // Compute access specifier name so that it can be used in
        // diagnostic message.
        const char* callOperatorAS =
            (FoundDeclAccess == AccessSpecifier::AS_private ? "private"
                                                            : "protected");
        utils::diag(m_SemaRef, DiagnosticsEngine::Error, m_BeginLoc,
                    "%0 contains %1 call operator; differentiation of "
                    "non-public call operators is not supported")
            << RD << callOperatorAS << m_BeginLoc;

        // Compute if the access specifier of the found operator is implicit.
        bool isImplicit = true;
        for (auto decl : RD->decls()) {
          if (decl == FoundDecl)
            break;
          if (isa<AccessSpecDecl>(decl)) {
            isImplicit = false;
            break;
          }
        }
        // Emit diagnostics for the found call operator
        m_SemaRef.Diag(FoundDecl->getBeginLoc(), diag::note_access_natural)
            << (unsigned)(FoundDeclAccess == AccessSpecifier::AS_protected)
            << isImplicit;

        return false;
      }

      auto* CallOperator = cast<CXXMethodDecl>(FoundDecl);
      m_DR.Function = CallOperator;
      m_DR.Functor = CallOperator->getParent();
      // Mark the declaration as used to instantiate templates, etc.
      bool OdrUse = !CallOperator->isVirtual() ||
                    CallOperator->getDevirtualizedMethod(
                        /*Base=*/nullptr, m_SemaRef.getLangOpts().AppleKext);
      m_SemaRef.MarkAnyDeclReferenced(m_BeginLoc, CallOperator, OdrUse);
      return false;
    }
  } finder(SemaRef, DR, call->getArg(0)->getBeginLoc());
  finder.TraverseStmt(call->getArg(0));

  assert(cast<NamespaceDecl>(call->getDirectCallee()->getDeclContext())
                 ->getName() == "clad" &&
         "Should be called for clad:: special functions!");
  return finder.m_DR.Function;
}
static QualType GetDerivedFunctionType(const CallExpr* CE) {
  const auto* CXXRD = CE->getType()->getAsCXXRecordDecl();
  const auto* Spec = cast<ClassTemplateSpecializationDecl>(CXXRD);
  assert(Spec && "Called with the wrong expression!");
  const TemplateArgument& TemplArg = Spec->getTemplateArgs().get(/*Idx=*/0);
  return TemplArg.getAsType();
}

  void DiffRequest::updateCall(FunctionDecl* FD, FunctionDecl* OverloadedFD,
                               Sema& SemaRef) {
    assert(isa<CallExpr>(this->CallContext) &&
           "Trying to update an unsupported expression");
    auto* call = cast<CallExpr>(this->CallContext);

    assert(FD && "Trying to update with null FunctionDecl");

    ASTContext& C = SemaRef.getASTContext();

    FunctionDecl* replacementFD = OverloadedFD ? OverloadedFD : FD;

    clad_compat::llvm_Optional<unsigned> codeArgIdx;
    clad_compat::llvm_Optional<unsigned> derivedFnArgIdx;
    for (unsigned i = 0, e = call->getNumArgs(); i < e; ++i) {
      if (const auto* ArgExpr = dyn_cast<CXXDefaultArgExpr>(call->getArg(i))) {
        std::string argName = ArgExpr->getParam()->getNameAsString();
        if (argName == "derivedFn")
          derivedFnArgIdx = i;
        else if (argName == "code")
          codeArgIdx = i;
      }
    }

    if (!derivedFnArgIdx)
      return;

    // Index of "CUDAkernel" parameter:
    if (call->getNumArgs() > 4) {
      auto kernelArgIdx = call->getNumArgs() - 1;
      auto* cudaKernelFlag =
          SemaRef
              .ActOnCXXBoolLiteral(noLoc,
                                   replacementFD->hasAttr<CUDAGlobalAttr>()
                                       ? tok::kw_true
                                       : tok::kw_false)
              .get();
      call->setArg(kernelArgIdx, cudaKernelFlag);
    }

    ExprValueKind VK = VK_LValue;
    // We have a DeclRefExpr pointing to a member declaration, which is an
    // lvalue. However, due to an inconsistency of the expression classfication
    // in clang we need to change it to an r-value to avoid an assertion when
    // building a unary op. See llvm/llvm-project#53958.
    if (const auto* MD = dyn_cast<CXXMethodDecl>(replacementFD))
      if (MD->isInstance())
        VK = CLAD_COMPAT_ExprValueKind_R_or_PR_Value;
    CXXScopeSpec CSS;
    utils::BuildNNS(SemaRef, replacementFD->getDeclContext(), CSS,
                    /*addGlobalNS=*/true);
    Expr* Arg = SemaRef.BuildDeclRefExpr(
        replacementFD, replacementFD->getType(), VK, noLoc, &CSS);
    // Add the "&" operator
    Arg = SemaRef
              .BuildUnaryOp(/*Scope=*/nullptr, noLoc,
                            UnaryOperatorKind::UO_AddrOf, Arg)
              .get();
    // Take into account if the user selected an overload by a cast expr.
    if (isa<ExplicitCastExpr>(call->getArg(0))) {
      QualType Ty = GetDerivedFunctionType(call);
      TypeSourceInfo* TSI = C.getTrivialTypeSourceInfo(Ty, noLoc);
      Arg = SemaRef.BuildCStyleCastExpr(noLoc, TSI, noLoc, Arg).get();
    }
    call->setArg(*derivedFnArgIdx, Arg);

    // Update the code parameter if it was found. Use the context's
    // PrintingPolicy so DeclRefExpr / NestedNameSpecifier print the same
    // as the rest of the translation unit -- a fresh PrintingPolicy
    // built from a default-LangOptions object yields stricter defaults
    // on LLVM 22 (notably for unwritten-scope decisions), which then
    // makes locals print qualified as `::name` even though their DRE
    // carries no qualifier.
    clang::PrintingPolicy Policy = C.getPrintingPolicy();
    Policy.Bool = true;

    std::string s;
    llvm::raw_string_ostream Out(s);
    FD->print(Out, Policy);
    Out.flush();

    StringLiteral* SL = utils::CreateStringLiteral(C, Out.str());
    QualType CodeArgTy = call->getArg(*codeArgIdx)->getType();
    Expr* CodeArg =
        SemaRef.ImpCastExprToType(SL, CodeArgTy, CK_ArrayToPointerDecay).get();
    call->setArg(*codeArgIdx, CodeArg);
  }

  DiffCollector::DiffCollector(DiffInterval& Interval,
                               const CheckpointPragmas& Pragmas,
                               clad::DynamicGraph<DiffRequest>& requestGraph,
                               clang::Sema& S, Options& opts,
                               OwnedAnalysisContexts& AllAnalysisDC)
      : m_Interval(Interval), m_CheckpointPragmas(Pragmas),
        m_DiffRequestGraph(requestGraph), m_AllAnalysisDC(AllAnalysisDC),
        m_Sema(S), m_Options(opts),
        m_Access(std::make_unique<AccessAnalysis>()) {}

  DiffCollector::~DiffCollector() = default;

  void DiffCollector::Walk(DeclGroupRef DGR) {
    if (m_Interval.empty())
      return;

    // A lookup issued mid-traversal (LookupCustomDerivativeDecl, analyses)
    // can make the ASTReader deserialize pending module decls and hand them
    // to the consumers, re-entering Walk while the active traversal -- and
    // possibly a top-most request -- is still on the stack. Traversing them
    // now would interleave collector state; park them until the active walk
    // is done. (Deserialized decls lie outside the clad-activation interval,
    // so the deferred traversal is a no-op for them beyond bookkeeping.)
    if (m_TraversalInFlight) {
      m_DeferredDGRs.push_back(DGR);
      return;
    }
    llvm::SaveAndRestore<bool> InFlight(m_TraversalInFlight, true);

    assert(!m_TopMostReq && "Traversal already in flight!");

    for (Decl* D : DGR)
      TraverseDecl(D);

    // Drain groups delivered during this walk (which may itself deliver
    // more, growing the vector mid-loop -- hence indexed, not range-based).
    // NOLINTNEXTLINE(modernize-loop-convert)
    for (size_t i = 0; i < m_DeferredDGRs.size(); ++i) {
      DeclGroupRef Deferred = m_DeferredDGRs[i];
      for (Decl* D : Deferred)
        TraverseDecl(D);
    }
    m_DeferredDGRs.clear();
    giveSummariesToPlanned();
    dropUnneededTrackers();
  }

  void DiffCollector::dropUnneededTrackers() {
    // Whether FD leaves its callers nothing to put back at Sites: all it
    // writes, other than its locals, is in parameters it puts back
    // (restoredParams), it writes no global, and each site passes those
    // parameters arguments that do not overlap (CallSite::PutBack).
    auto putsBackEverywhere = [](const FunctionDecl* FD,
                                 llvm::ArrayRef<const TrackerSite*> Sites) {
      const FunctionDecl* Def = FD->getDefinition();
      if (!Def || !Def->hasBody())
        return false;
      if (const auto* MD = dyn_cast<CXXMethodDecl>(FD))
        if (MD->isInstance() && !MD->isConst())
          return false;
      AccessAnalysis& A = AccessAnalysis::forContext(Def->getASTContext());
      const std::set<const ParmVarDecl*>& R = A.restoredParamsOf(Def);
      if (R.empty())
        return false;
      const AccessSummary& S = A.get(Def);
      if (!S.GlobalWrites.empty() || S.WritesUnknown)
        return false;
      for (const auto& [L, Rg] : S.Write) {
        if (Rg.Empty)
          continue;
        bool Own = L.K == Loc::Var && L.VD && L.VD->hasLocalStorage() &&
                   L.VD->getDeclContext() == Def;
        bool Restored =
            L.K == Loc::Pointee && L.VD && R.count(dyn_cast<ParmVarDecl>(L.VD));
        if (!Own && !Restored)
          return false;
      }
      for (const TrackerSite* Site : Sites) {
        const FunctionDecl* Caller = Site->Caller->getDefinition();
        if (!Caller || !Caller->hasBody())
          return false;
        const AccessSummary& CS = A.get(Caller);
        auto It = llvm::find_if(
            CS.Calls, [&](const CallSite& C) { return C.Call == Site->Call; });
        if (It == CS.Calls.end())
          return false;
        unsigned Shift =
            isa<CXXOperatorCallExpr>(Site->Call) && isa<CXXMethodDecl>(FD);
        for (const ParmVarDecl* P : R)
          if (!llvm::is_contained(It->PutBack,
                                  P->getFunctionScopeIndex() + Shift))
            return false;
      }
      return true;
    };
    // Nothing new since the last decision.
    if (m_TrackerSites.size() == m_TrackerSitesSeen)
      return;
    m_TrackerSitesSeen = m_TrackerSites.size();
    std::map<const FunctionDecl*, std::vector<const TrackerSite*>> ByCallee;
    for (const TrackerSite& S : m_TrackerSites)
      ByCallee[S.Callee].push_back(&S);
    for (const auto& Entry : ByCallee) {
      const FunctionDecl* FD = Entry.first;
      const FunctionDecl* Def = FD->getDefinition();
      bool NoState = Def && Def->hasBody();
      if (const auto* MD = dyn_cast<CXXMethodDecl>(FD))
        NoState &= !(MD->isInstance() && !MD->isConst());
      const AccessSummary* S = nullptr;
      if (NoState) {
        S = &AccessAnalysis::forContext(Def->getASTContext()).get(Def);
        NoState = !S->HasUnknown && !S->Recursive;
      }
      // The parameters the callee writes through.
      llvm::SmallVector<unsigned, 4> Written;
      for (unsigned I = 0, N = NoState ? Def->getNumParams() : 0; I != N; ++I) {
        const ParmVarDecl* P = Def->getParamDecl(I);
        QualType T = P->getType();
        if ((!T->isPointerType() && !T->isReferenceType()) ||
            T->getPointeeType().isConstQualified())
          continue;
        for (bool Elems : {false, true}) {
          Loc L{Loc::Pointee, P, Elems};
          auto W = S->Write.find(L);
          if (W == S->Write.end() || W->second.Empty)
            continue;
          // The pullback replays the callee from what it read on entry.
          auto In = S->In.find(L);
          if (In != S->In.end() && In->second.mayOverlap(W->second))
            NoState = false;
          Written.push_back(I);
        }
      }
      for (const TrackerSite* Site : Entry.second) {
        if (!NoState)
          break;
        if (AccessAnalysis::forContext(FD->getASTContext())
                .callOverwritesWhatItReads(Site->Caller, Site->Call)) {
          NoState = false;
          break;
        }
        unsigned Shift =
            isa<CXXOperatorCallExpr>(Site->Call) && isa<CXXMethodDecl>(FD);
        bool Found = false;
        for (const DiffRequest& N : m_DiffRequestGraph.getNodes()) {
          if (N.Function != Site->Caller || N.Mode != Site->CallerMode)
            continue;
          Found = true;
          if (!N.hasRecordedAnswers()) {
            NoState = false;
            break;
          }
          for (unsigned I : Written)
            if (I + Shift >= Site->Call->getNumArgs() ||
                N.shouldBeRecorded(Site->Call->getArg(I + Shift)))
              NoState = false;
        }
        // A caller not in the graph cannot be asked.
        if (!Found)
          NoState = false;
      }
      NoState = NoState || putsBackEverywhere(FD, Entry.second);
      for (DiffRequest& N : m_DiffRequestGraph.getNodes())
        if (N.Function == FD && N.Mode == DiffMode::reverse_mode_forward_pass)
          N.UseRestoreTracker = !NoState;
    }
  }

  /// The variable an lvalue stores into: `g`, `g.v`, `g[i]`.
  static const DeclRefExpr* assignedVar(const Expr* E) {
    while (true) {
      E = E->IgnoreParenImpCasts();
      if (const auto* ME = dyn_cast<MemberExpr>(E)) {
        if (ME->isArrow())
          return nullptr;
        E = ME->getBase();
      } else if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E)) {
        // `p[i]` stores through a pointer, not into p.
        E = ASE->getBase()->IgnoreParenImpCasts();
        if (!E->getType()->isArrayType())
          return nullptr;
      } else {
        break;
      }
    }
    return dyn_cast<DeclRefExpr>(E);
  }

  /// Adds to \p Written the variables of \p Vars that \p S may write, or a
  /// part of: assigns or increments, calls a non-const member function of,
  /// passes to a non-const reference parameter, or takes the address of.
  static void collectWrites(const Stmt* S,
                            const llvm::SmallPtrSetImpl<const VarDecl*>& Vars,
                            llvm::SmallPtrSetImpl<const VarDecl*>& Written) {
    auto mark = [&](const Expr* E) {
      const DeclRefExpr* DRE = assignedVar(E);
      const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
      if (VD && Vars.contains(VD))
        Written.insert(VD);
    };
    if (const auto* BO = dyn_cast<BinaryOperator>(S)) {
      if (BO->isAssignmentOp())
        mark(BO->getLHS());
    } else if (const auto* UO = dyn_cast<UnaryOperator>(S)) {
      if (UO->isIncrementDecrementOp() || UO->getOpcode() == UO_AddrOf)
        mark(UO->getSubExpr());
    } else if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(S)) {
      const CXXMethodDecl* MD = MCE->getMethodDecl();
      if (MD && !MD->isConst() && !MD->isStatic())
        mark(MCE->getImplicitObjectArgument());
    } else if (const auto* OCE = dyn_cast<CXXOperatorCallExpr>(S)) {
      // `r = other`.
      if (OCE->isAssignmentOp())
        mark(OCE->getArg(0));
    }
    if (const auto* CE = dyn_cast<CallExpr>(S))
      if (const FunctionDecl* FD = CE->getDirectCallee())
        for (unsigned I = 0, N = std::min(CE->getNumArgs(), FD->getNumParams());
             I < N; ++I)
          if (utils::isNonConstReferenceType(FD->getParamDecl(I)->getType()))
            mark(CE->getArg(I));
    // A child may be absent, an omitted part of the statement.
    for (const Stmt* Child : S->children())
      if (Child)
        collectWrites(Child, Vars, Written);
  }

  bool DiffCollector::TraverseLambdaExpr(LambdaExpr* LE) {
    if (!m_ParentReq)
      return RecursiveASTVisitor<DiffCollector>::TraverseLambdaExpr(LE);
    llvm::SmallPtrSet<const VarDecl*, 4> ByRef;
    for (const LambdaCapture& Cap : LE->captures())
      if (Cap.capturesVariable() && Cap.getCaptureKind() == LCK_ByRef)
        ByRef.insert(cast<VarDecl>(Cap.getCapturedVar()));
    llvm::SmallPtrSet<const VarDecl*, 4> Written;
    if (!ByRef.empty())
      collectWrites(LE->getCallOperator()->getBody(), ByRef, Written);
    std::vector<const VarDecl*> Writes;
    for (const LambdaCapture& Cap : LE->captures())
      if (Cap.capturesVariable() &&
          Written.contains(cast<VarDecl>(Cap.getCapturedVar())))
        Writes.push_back(cast<VarDecl>(Cap.getCapturedVar()));
    if (!Writes.empty())
      m_ParentReq->LambdaCaptureWrites[LE] = std::move(Writes);
    // Create a nested request
    DiffRequest LambdaReq = *m_ParentReq;

    LambdaReq.Function = LE->getCallOperator();
    LambdaReq.Functor = LE->getLambdaClass();
    llvm::SaveAndRestore<DiffRequest*> Saved(m_ParentReq, &LambdaReq);
    RecursiveASTVisitor<DiffCollector>::TraverseLambdaExpr(LE);

    return true;
  }

  /// Whether TBR takes the body of the callback lambda \p LE for that of a
  /// loop, which it can only do for a body without control flow of its own.
  static bool tbrTakesCallbackBody(const LambdaExpr* LE) {
    return !utils::HasControlFlow(LE->getCallOperator()->getBody());
  }

  /// Whether \p S calls a function with a callback lambda TBR does not take
  /// for the body of a loop: TBR of a function doing so is not known.
  static bool hidesFromTBR(const Stmt* S) {
    if (!S)
      return false;
    if (const auto* CE = dyn_cast<CallExpr>(S))
      if (const LambdaExpr* LE = utils::GetCallbackLambda(CE))
        if (!tbrTakesCallbackBody(LE))
          return true;
    return llvm::any_of(S->children(),
                        [](const Stmt* C) { return hidesFromTBR(C); });
  }

  bool DiffCollector::TraverseCallExpr(CallExpr* E) {
    const LambdaExpr* LE = m_ParentReq ? utils::GetCallbackLambda(E) : nullptr;
    if (!LE)
      return RecursiveASTVisitor<DiffCollector>::TraverseCallExpr(E);
    // The call is differentiated with the lambda's body, which belongs to the
    // function that makes it, as the body of a loop does: plan the body under
    // that function's request. The callee needs no derivative, and the other
    // arguments hold no floating-point value. Only TBR looks into the body,
    // which it takes for that of a loop as long as the body has no control
    // flow of its own; the function does without the other analyses.
    bool TBR = m_ParentReq->EnableTBRAnalysis;
#define CLAD_ANALYSIS(Id, Name, Legacy, Default, FirstBit, Desc)             \
    m_ParentReq->Enable##Id##Analysis = false;
#include "clad/Differentiator/Analyses.def"
    m_ParentReq->EnableTBRAnalysis = TBR && tbrTakesCallbackBody(LE);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    auto* Lambda = const_cast<LambdaExpr*>(LE);
    return RecursiveASTVisitor<DiffCollector>::TraverseLambdaExpr(Lambda);
  }

  bool DiffCollector::TraverseFunctionDeclOnce(const DiffRequest& request) {
    llvm::SaveAndRestore<bool> Saved(m_IsTraversingTopLevelDecl, false);
    // An equal request walked for another call is walked again if more of
    // its parameters vary here: the requests of what it calls are seeded
    // from them. Varied sets only grow, so this ends.
    auto Walked = llvm::find(m_Traversed, request);
    if (Walked != m_Traversed.end()) {
      const std::set<const VarDecl*>& Seen = Walked->getVariedDecls();
      if (llvm::all_of(
              request.Function->parameters(), [&](const ParmVarDecl* PVD) {
                return !request.getVariedDecls().count(PVD) || Seen.count(PVD);
              }))
        return true;
      Walked->mergeAnalyses(request);
    }
    const FunctionDecl* FD = request.Function;
    bool walked = llvm::any_of(
        m_Traversed, [FD](const DiffRequest& R) { return R.Function == FD; });
    m_Traversed.push_back(request);
    // The first walk of the function reported what is wrong with its body.
    DiagnosticsEngine& Diags = m_Sema.getDiagnostics();
    bool suppressed = Diags.getSuppressAllDiagnostics();
    Diags.setSuppressAllDiagnostics(suppressed || walked);
    TimedAnalysisRegion R(FD->getNameAsString());
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    bool result = TraverseDecl(const_cast<FunctionDecl*>(FD));
    Diags.setSuppressAllDiagnostics(suppressed);
    return result;
  }

  static Expr* getOverloadExpr(Sema& S, DeclContext* DC, DiffRequest& R,
                               bool* foundAnyDecl, bool quiet);

  /// Whether \p D is declared in namespace clad, as the helpers clad's own
  /// headers define, which a user has nothing to change in.
  static bool isInCladNamespace(const Decl* D) {
    for (const DeclContext* DC = D->getDeclContext(); DC; DC = DC->getParent())
      if (const auto* NS = dyn_cast<NamespaceDecl>(DC))
        if (NS->getName() == "clad" &&
            NS->getParent()->getRedeclContext()->isTranslationUnit())
          return true;
    return false;
  }

  /// Whether \p FD is declared in clad::custom_derivatives, as a derivative
  /// the user provides, which may be defined in another translation unit.
  static bool isCustomDerivativeDecl(const FunctionDecl* FD) {
    for (const DeclContext* DC = FD->getDeclContext(); DC;
         DC = DC->getParent()) {
      const auto* NS = dyn_cast<NamespaceDecl>(DC);
      const auto* Parent =
          NS ? dyn_cast<NamespaceDecl>(NS->getParent()) : nullptr;
      if (Parent && NS->getName() == "custom_derivatives" &&
          Parent->getName() == "clad")
        return true;
    }
    return false;
  }

  void DiffCollector::PlanAsTopMost(DiffRequest& request) {
    // A derivative calls templates, such as custom derivatives, that are not
    // instantiated yet; their bodies are walked here.
    m_Sema.PerformPendingInstantiations();
    // Nothing ran the varied or useful analysis for it.
    request.EnableVariedAnalysis = false;
    request.EnableUsefulAnalysis = false;
    request.Nested = true;
    const FunctionDecl* Def =
        request.Function ? request.Function->getDefinition() : nullptr;
    // A function with no definition, such as a custom derivative only declared
    // here, may have its own derivative declared next to it: use that one.
    if (!Def && request.Function && !request.CustomDerivative) {
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      auto* DC = const_cast<DeclContext*>(request.Function->getDeclContext());
      request.CustomDerivative =
          getOverloadExpr(m_Sema, DC, request, /*foundAnyDecl=*/nullptr,
                          /*quiet=*/true);
    }
    if (Def && Def->hasBody()) {
      // Give the request the analysis context TBR needs: DiffRequest runs TBR
      // lazily out of shouldBeRecorded(). Only the reverse-mode family
      // consults it. TBRAnalyzer matches request.Function's parameters
      // against the decls the CFG refers to, so the two must be the same
      // FunctionDecl, and shouldBeRecorded() refuses a lambda call operator.
      bool usesTBR = request.Mode == DiffMode::reverse ||
                     request.Mode == DiffMode::pullback ||
                     request.Mode == DiffMode::jacobian ||
                     request.Mode == DiffMode::reverse_mode_forward_pass;
      if (usesTBR && request.EnableTBRAnalysis && !request.m_AnalysisDC &&
          request.Function == Def && !isLambdaCallOperator(Def)) {
        // One context per function: an equal request is planned again for
        // every call that asks for it.
        AnalysisDeclContext*& ADC = m_NestedAnalysisDC[Def];
        if (!ADC) {
          clang::CFG::BuildOptions Options;
          m_AllAnalysisDC.push_back(std::make_unique<AnalysisDeclContext>(
              /*AnalysisDeclContextManager=*/nullptr, Def, Options));
          ADC = m_AllAnalysisDC.back().get();
        }
        request.m_AnalysisDC = ADC;
      }
      // Its callees are planned as a top-level request's are; a pullback's as
      // a gradient's.
      DiffRequest Top = request;
      if (Top.Mode == DiffMode::pullback)
        Top.Mode = DiffMode::reverse;
      llvm::SaveAndRestore<const DiffRequest*> SavedTop(m_TopMostReq, &Top);
      llvm::SaveAndRestore<DiffRequest*> SavedParent(m_ParentReq, &request);
      llvm::SaveAndRestore<bool> SavedGlobals(m_PlansGlobalAdjoints, false);
      // Not a top-level declaration: what it calls must not end it.
      llvm::SaveAndRestore<bool> SavedTU(m_IsTraversingTopLevelDecl, false);
      TraverseStmt(Def->getBody());
    }
    // TBR runs lazily, given the context built above.
    request.EnableTBRAnalysis =
        request.EnableTBRAnalysis && request.m_AnalysisDC != nullptr;
    m_DiffRequestGraph.addNode(request, /*isSource=*/true);
    giveSummariesToPlanned();
  }

  /// The reverse_forw request of a call whose pullback request is \p Pullback.
  static DiffRequest forwPassRequestFor(const DiffRequest& Pullback) {
    DiffRequest Forw;
    Forw.Function = Pullback.Function;
    Forw.BaseFunctionName = Pullback.BaseFunctionName;
    Forw.Mode = DiffMode::reverse_mode_forward_pass;
    Forw.CallContext = Pullback.CallContext;
    Forw.UseRestoreTracker = utils::shouldUseRestoreTracker(Pullback.Function);
    Forw.EnableLoopAnalysis = Pullback.EnableLoopAnalysis;
    return Forw;
  }

  /// Whether the pullback of a call, \p Pullback, needs nothing from the
  /// call's forward sweep beyond its arguments, given its reverse_forw
  /// \p Forw: neither hands it a pullback_state, and it shapes no adjoint
  /// buffer. Custom derivatives must have been looked up.
  static bool isReplayableCall(const DiffRequest& Pullback,
                               const DiffRequest& Forw) {
    return Pullback.PullbackStateParam.isNull() &&
           Forw.PullbackStateParam.isNull() &&
           !utils::allocatesIntoRecordParam(Pullback.Function);
  }

  void DiffCollector::giveCalleeSummaries(DiffRequest& R,
                                          const FunctionDecl* Def) {
    R.CalleeSummariesGiven = true;
    ParamInfo& Modified = R.getModifiedParams();
    ParamInfo& Used = R.getUsedParams();
    // Its own entry, also under the declaration TBR knows it by, in the
    // parameters of that declaration.
    Modified[Def] = layerModifiedParams(Def);
    if (R.Function && R.Function != Def)
      Modified[R.Function] = layerModifiedParams(R.Function);
    const AccessSummary& S =
        AccessAnalysis::forContext(Def->getASTContext()).get(Def);
    for (const CallSite& CS : S.Calls) {
      const FunctionDecl* Callee = CS.Callee;
      if (!Callee || Callee == Def)
        continue;
      const FunctionDecl* CD = Callee->getDefinition();
      if (CD && CD->hasBody())
        Modified[Callee] = layerModifiedParams(Callee);
      if (Used.count(Callee))
        continue;
      AnalysisMiss Why = AnalysisMiss::None;
      std::optional<ParamSet> Reads = calleePullbackReads(Callee, CS.Call, Why);
      // Why TBR of R then takes every argument of the call as read. A call
      // with no argument has none to take, and one that does not return, as
      // __assert_fail, has no reverse sweep to keep them for.
      if (!Reads && Why != AnalysisMiss::None && CS.Call->getNumArgs() &&
          !Callee->isNoReturn())
        R.recordMiss(Why, CS.Call->getBeginLoc());
      if (Reads)
        Used[Callee] = *Reads;
      else
        R.NoSummaryWhy[Callee] = Why;
    }
  }

  ParamSet DiffCollector::analyzeTBR(DiffRequest& R, const FunctionDecl* FD) {
    const FunctionDecl* Def = FD->getDefinition();
    giveCalleeSummaries(R, Def);
    // As the caller knows the function, when that is another declaration.
    R.getModifiedParams()[FD] = layerModifiedParams(FD);
    TBRAnalyzer Analyzer(R.m_AnalysisDC, R.getToBeRecorded(),
                         &R.getModifiedParams(), &R.getUsedParams());
    Analyzer.Analyze(R);
    ParamSet& Reads = R.getUsedParams()[R.Function];
    // The pullback re-runs the function from the caller's values. It reads
    // nothing of a pointee the function writes before it reads it, so the
    // caller need not restore that pointee.
    const AccessSummary& S =
        AccessAnalysis::forContext(Def->getASTContext()).get(Def);
    for (unsigned I = 0, E = Def->getNumParams(); I != E && !S.Recursive; ++I) {
      const ParmVarDecl* DP = Def->getParamDecl(I);
      if (DP->getType()->isPointerType() && S.pointee(S.In, DP).Empty)
        Reads.erase(R.Function->getParamDecl(I));
    }
    // In FD's own parameters, which the TBR of its callers asks about.
    ParamSet Out;
    for (const ParmVarDecl* P : Reads)
      Out.insert(P && P->getFunctionScopeIndex() < FD->getNumParams()
                     ? FD->getParamDecl(P->getFunctionScopeIndex())
                     : P);
    m_UsedSummaries[FD] = Out;
    return Out;
  }

  void DiffCollector::giveSummariesToPlanned() {
    // Working out a summary can instantiate a custom pullback, which clad
    // plans as it is defined, and that planning comes back here. Summaries
    // worked out then would see the ones in progress as call cycles: note
    // the request, and go over the graph again once this pass is done.
    if (m_GivingSummaries) {
      m_SummariesAskedAgain = true;
      return;
    }
    llvm::SaveAndRestore<bool> Giving(m_GivingSummaries, true);
    m_SummariesAskedAgain = true;
    while (m_SummariesAskedAgain) {
      m_SummariesAskedAgain = false;
      giveSummariesOnce();
    }
  }

  void DiffCollector::giveSummariesOnce() {
    for (DiffRequest& N : m_DiffRequestGraph.getNodes()) {
      if (N.CalleeSummariesGiven || N.HasTbrAnalysisRun() ||
          !N.EnableTBRAnalysis || !N.Function ||
          (N.Mode != DiffMode::reverse && N.Mode != DiffMode::pullback &&
           N.Mode != DiffMode::jacobian &&
           N.Mode != DiffMode::reverse_mode_forward_pass))
        continue;
      const FunctionDecl* Def = N.Function->getDefinition();
      if (!Def || !Def->hasBody())
        continue;
      giveCalleeSummaries(N, Def);
    }
  }

  std::optional<ParamSet>
  DiffCollector::calleePullbackReads(const FunctionDecl* Callee,
                                     const CallExpr* Call, AnalysisMiss& Why) {
    auto Known = m_UsedSummaries.find(Callee);
    if (Known != m_UsedSummaries.end())
      return Known->second;
    const FunctionDecl* Def = Callee->getDefinition();
    if (!Def || !Def->hasBody()) {
      Why = AnalysisMiss::CalleeHasNoBody;
      return std::nullopt;
    }
    if (isa<CXXMethodDecl>(Callee)) {
      Why = AnalysisMiss::CalleeIsMethod;
      return std::nullopt;
    }
    // The walk leaves TBR off for such a body, and so does the summary.
    if (hidesFromTBR(Def->getBody())) {
      Why = AnalysisMiss::CalleeHidesFromTBR;
      return std::nullopt;
    }
    if (!m_SummariesInProgress.insert(Callee).second) {
      Why = AnalysisMiss::CalleeOnCallCycle;
      return std::nullopt;
    }
    // Worked out with Callee marked in progress, against a call cycle.
    auto Compute = [&]() -> std::optional<ParamSet> {
      DiffRequest R;
      R.Function = Def;
      R.Mode = DiffMode::pullback;
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      R.CallContext = const_cast<CallExpr*>(Call);
      R.BaseFunctionName = utils::ComputeEffectiveFnName(Def);
      R.UpdateDiffParamsInfo(m_Sema);
      // The pullback of any call: of every parameter, as the walk plans it,
      // not of the ones a caller happens to pass adjoints for. A custom
      // pullback is looked up with that signature.
      if (R.DVI.empty())
        for (const ParmVarDecl* P : Def->parameters())
          if (!utils::hasNonDifferentiableAttribute(P))
            R.DVI.push_back(P);
      // A custom pullback reads what its body reads of the parameters it shares
      // with the callee. One declared that does not match is not known.
      bool Declared = false;
      bool Custom = LookupCustomDerivativeDecl(R, &Declared);
      if (!Custom && Declared) {
        Why = AnalysisMiss::CustomPullbackNotMatched;
        return std::nullopt;
      }
      if (Custom) {
        const auto* DRE = dyn_cast_or_null<DeclRefExpr>(
            R.CustomDerivative ? R.CustomDerivative->IgnoreImplicit()
                               : nullptr);
        // The function lookup matched, for an overload set.
        const FunctionDecl* Custom =
            DRE ? dyn_cast<FunctionDecl>(DRE->getDecl())
                : R.CustomDerivativeMatch;
        // A custom pullback is often a template, as clad's own for std::max,
        // whose specialization is defined only once something instantiates
        // it: the call clad builds would, so instantiate it here, with what
        // it calls in turn.
        if (Custom && !Custom->getDefinition() &&
            Custom->isTemplateInstantiation())
          m_Sema.InstantiateFunctionDefinition(
              // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
              Call->getBeginLoc(), const_cast<FunctionDecl*>(Custom),
              /*Recursive=*/true);
        const FunctionDecl* CustomDef =
            Custom ? Custom->getDefinition() : nullptr;
        if (!CustomDef || !CustomDef->hasBody()) {
          Why = AnalysisMiss::CustomPullbackHasNoBody;
          return std::nullopt;
        }
        const AccessSummary& S =
            AccessAnalysis::forContext(CustomDef->getASTContext())
                .get(CustomDef);
        if (S.HasUnknown || S.Recursive || S.CallsIndirectly ||
            S.CallsBodiless) {
          Why = AnalysisMiss::CustomPullbackCallsUnseen;
          return std::nullopt;
        }
        ParamSet Reads;
        for (unsigned I = 0, N = std::min(Callee->getNumParams(),
                                          CustomDef->getNumParams());
             I != N; ++I) {
          const ParmVarDecl* P = CustomDef->getParamDecl(I);
          if (llvm::any_of(S.Read, [P](const auto& Rd) {
                return Rd.first.VD == P && !Rd.second.Empty;
              }))
            Reads.insert(Callee->getParamDecl(I));
        }
        m_UsedSummaries[Callee] = Reads;
        return Reads;
      }
      // Clad generates the pullback: TBR of the callee's body says what it
      // reads, as the static walk works it out for a planned callee.
      clang::CFG::BuildOptions Options;
      m_AllAnalysisDC.push_back(std::make_unique<AnalysisDeclContext>(
          /*AnalysisDeclContextManager=*/nullptr, Def, Options));
      R.m_AnalysisDC = m_AllAnalysisDC.back().get();
      R.CustomDerivative = nullptr;
      R.EnableTBRAnalysis = true;
      return analyzeTBR(R, Callee);
    };
    std::optional<ParamSet> Out = Compute();
    m_SummariesInProgress.erase(Callee);
    return Out;
  }

  /// Whether \p Loc lies where clad was switched on. Anything reporting on a
  /// call clad would have collected reads this, so that it agrees with the
  /// collector about which calls those are.
  static bool isInCladInterval(const SourceManager& SM,
                               const DiffInterval& Interval,
                               SourceLocation Loc) {
    for (size_t i = 0, e = Interval.size(); i < e; ++i) {
      SourceLocation B = Interval[i].getBegin();
      SourceLocation E = Interval[i].getEnd();
      assert((i == e - 1 || E.isValid()) && "Unexpected open interval");
      assert(E.isInvalid() || SM.isBeforeInTranslationUnit(B, E));
      if (E.isValid() &&
          clad_compat::SourceManager_isPointWithin(SM, Loc, B, E))
        return true;
      if (E.isInvalid() && SM.isBeforeInTranslationUnit(B, Loc))
        return true;
    }
    return false;
  }

  bool DiffCollector::isInInterval(SourceLocation Loc) const {
    return isInCladInterval(m_Sema.getSourceManager(), m_Interval, Loc);
  }

  const ReturnStmt* DiffRequest::getTailReturn() const {
    const FunctionDecl* Def = Function ? Function->getDefinition() : nullptr;
    if (!Def || !Def->hasBody())
      return nullptr;
    const Stmt* Body = Def->getBody();
    // The tail return is the body's last statement, when that is a return.
    if (const auto* CS = dyn_cast<CompoundStmt>(Body))
      return CS->body_empty() ? nullptr
                              : dyn_cast<ReturnStmt>(*CS->body_rbegin());
    return dyn_cast<ReturnStmt>(Body);
  }

  /// Whether \p S has a `break` or `continue` of the loop whose body it is:
  /// not one of a nested loop, nor a `break` of a switch inside it.
  static bool loopBodyHasBreakOrContinue(const Stmt* S,
                                         bool insideSwitch = false) {
    if (isa<ContinueStmt>(S))
      return true;
    if (isa<BreakStmt>(S))
      return !insideSwitch;
    if (isa<ForStmt>(S) || isa<WhileStmt>(S) || isa<DoStmt>(S) ||
        isa<CXXForRangeStmt>(S))
      return false;
    // A child may be absent, an omitted part of the statement.
    if (isa<SwitchStmt>(S)) {
      for (const Stmt* C : S->children())
        if (C && loopBodyHasBreakOrContinue(C, /*insideSwitch=*/true))
          return true;
      return false;
    }
    for (const Stmt* C : S->children())
      if (C && loopBodyHasBreakOrContinue(C, insideSwitch))
        return true;
    return false;
  }

  bool DiffRequest::hasBreakOrContinue(const Stmt* LoopBody) const {
    auto [It, Inserted] = m_BreakOrContinueInfo.try_emplace(LoopBody, false);
    if (Inserted)
      It->second = loopBodyHasBreakOrContinue(LoopBody);
    return It->second;
  }

  bool DiffRequest::hasEarlyReturns() const {
    if (m_EarlyReturnInfo.HasAnalysisRun)
      return m_EarlyReturnInfo.HasEarlyReturns;
    const FunctionDecl* Def = Function ? Function->getDefinition() : nullptr;
    if (!Def || !Def->hasBody())
      return false;
    // An early-return body has a return that is not the tail return. Returns
    // inside a nested lambda belong to that lambda's own function, so do not
    // descend into one.
    struct Finder : RecursiveASTVisitor<Finder> {
      const ReturnStmt* Tail = nullptr;
      bool Found = false;
      static bool TraverseLambdaExpr(LambdaExpr*) { return true; }
      bool VisitReturnStmt(ReturnStmt* RS) {
        if (RS != Tail)
          Found = true;
        return !Found; // stop at the first early return
      }
    } F;
    F.Tail = getTailReturn();
    F.TraverseStmt(Def->getBody());
    m_EarlyReturnInfo = {F.Found, /*HasAnalysisRun=*/true};
    return F.Found;
  }

  llvm::SmallVector<const ParmVarDecl*, 2>
  DiffRequest::getOutputParams() const {
    llvm::SmallVector<const ParmVarDecl*, 2> outputParams;
    if (Function && utils::CanReturnOutputTangent(Function))
      utils::CollectOutputParams(Function, outputParams);
    return outputParams;
  }

  const ParmVarDecl* DiffRequest::getOutputTangentParam() const {
    // Every other mode either keeps the primal's return type or has somewhere
    // of its own to put an output parameter's tangent, as a pushforward does.
    if (Mode != DiffMode::forward)
      return nullptr;
    llvm::SmallVector<const ParmVarDecl*, 2> outputParams = getOutputParams();
    if (outputParams.size() != 1)
      return nullptr;
    return outputParams.front();
  }

  void DiffRequest::printCallEdges(llvm::raw_ostream& OS) const {
    const FunctionDecl* Def = Function ? Function->getDefinition() : nullptr;
    if (!Def || !Def->hasBody())
      return;
    AccessAnalysis& A = AccessAnalysis::forContext(Def->getASTContext());
    const AccessSummary& S = A.get(Def);
    for (const CallSite& CS : S.Calls) {
      if (!CS.Callee)
        continue;
      OS << "call-edge: " << Def->getNameAsString() << " -> "
         << CS.Callee->getNameAsString()
         << ": state=" << (A.callNeedsState(CS) ? "needed" : "none")
         << " dead=" << (A.callIsDead(CS) ? "yes" : "no") << "\n";
    }
    // The def-use graph: each read, and the writes it may see.
    SourceManager& SM = Def->getASTContext().getSourceManager();
    auto where = [&](const Stmt* S) {
      PresumedLoc PL = S ? SM.getPresumedLoc(S->getBeginLoc()) : PresumedLoc();
      return PL.isValid() ? std::to_string(PL.getLine()) + ":" +
                                std::to_string(PL.getColumn())
                          : std::string("?");
    };
    for (const AccessEvent& Ev : S.Events) {
      if (Ev.Write)
        continue;
      OS << "def-use: " << Def->getNameAsString() << " " << where(Ev.At) << " ";
      Ev.L.print(OS);
      OS << " <-";
      // In the order the writes happen.
      llvm::SmallVector<unsigned, 4> Defs(Ev.Defs.begin(), Ev.Defs.end());
      llvm::sort(Defs);
      for (unsigned D : Defs)
        OS << " " << where(S.Events[D].At);
      if (Ev.FromEntry)
        OS << " entry";
      OS << "\n";
    }
  }

  const FunctionLoopFacts& DiffRequest::getLoopFacts() const {
    // Re-run for another function: a copied request keeps the facts of the one
    // it was made for, and ProcessDiffRequest re-points a request at the
    // definition of what it was planned for.
    if (!m_LoopFacts || m_LoopFacts->Fn != Function) {
      auto Facts = std::make_shared<FunctionLoopFacts>();
      Facts->Fn = Function;
      // Switched off, the facts stay empty, which every reader already has to
      // handle: it is what a function whose loops prove nothing looks like.
      if (Function && EnableLoopAnalysis) {
        analyzeLoops(*this, *Facts);
        if (CheckAnalysisReasons)
          fileUnexplainedLoopFacts(*Facts);
      }
      m_LoopFacts = std::move(Facts);
    }
    return *m_LoopFacts;
  }

  void
  DiffRequest::fileUnexplainedLoopFacts(const FunctionLoopFacts& Facts) const {
    const FunctionDecl* Def = Function->getDefinition();
    if (!Def || !Def->hasBody())
      return;
    // A for loop is the one each fact is about: one the analysis has no
    // facts for, or facts it could not finish, without the miss that
    // stopped it, is kept the conservative way for no reason it names.
    llvm::SmallVector<const ForStmt*, 8> Loops;
    std::function<void(const Stmt*)> find = [&](const Stmt* S) {
      if (!S)
        return;
      if (const auto* FS = dyn_cast<ForStmt>(S))
        Loops.push_back(FS);
      for (const Stmt* Child : S->children())
        find(Child);
    };
    find(Def->getBody());
    for (const ForStmt* FS : Loops) {
      auto It = Facts.Loops.find(FS);
      const LoopFacts* L = It == Facts.Loops.end() ? nullptr : &It->second;
      bool Unexplained =
          !L || (!*L || !L->BoundsAreStable
                     ? L->Why == AnalysisMiss::None
                     : L->Count < 0 && L->ArrayWhy == AnalysisMiss::None);
      if (Unexplained)
        recordUnexplained(AnalysisId::Loop, FS->getForLoc(), FS);
    }
    for (const WrittenExtent& W : Facts.Extents)
      if (!W.isProven() && W.Why == AnalysisMiss::None)
        recordUnexplained(AnalysisId::Loop, W.RefusedAt.isValid()
                                                ? W.RefusedAt
                                                : Def->getLocation());
  }

  const LoopFacts& DiffRequest::getLoopFacts(const clang::Stmt* S) const {
    static const LoopFacts None;
    const auto& Loops = getLoopFacts().Loops;
    auto it = Loops.find(S);
    return it == Loops.end() ? None : it->second;
  }

  void DiffRequest::recordMiss(AnalysisMiss M, SourceLocation At,
                               const Stmt* S) const {
    if (!m_Misses)
      m_Misses = std::make_shared<AnalysisMisses>();
    AnalysisMissRecord R{M, At, S};
    if (!llvm::is_contained(m_Misses->Records, R))
      m_Misses->Records.push_back(R);
  }

  void DiffRequest::recordUnexplained(AnalysisId A, SourceLocation At,
                                      const Stmt* S) const {
    if (!m_Misses)
      m_Misses = std::make_shared<AnalysisMisses>();
    for (const UnexplainedRecord& U : m_Misses->Unexplained)
      if (U.A == A && U.At == At)
        return;
    m_Misses->Unexplained.push_back({A, At, S});
  }

  llvm::ArrayRef<UnexplainedRecord> DiffRequest::getUnexplained() const {
    if (!m_Misses)
      return {};
    return m_Misses->Unexplained;
  }

  llvm::ArrayRef<AnalysisMissRecord> DiffRequest::getAnalysisMisses() const {
    if (!m_Misses)
      return {};
    return m_Misses->Records;
  }

  llvm::ArrayRef<WrittenExtent> DiffRequest::getWrittenExtents() const {
    return getLoopFacts().Extents;
  }

  namespace {
  /// Finds the statement that follows a pragma, and whether it is a loop.
  class AttachedLoopStmtFinder
      : public RecursiveASTVisitor<AttachedLoopStmtFinder> {
    SourceLocation m_PragmaLoc;
    const SourceManager& m_SM;
    Stmt* m_AttachedStmt = nullptr;
    SourceLocation m_AttachedLoopLoc;

  public:
    AttachedLoopStmtFinder(SourceLocation pragmaLoc, const SourceManager& SM)
        : m_PragmaLoc(pragmaLoc), m_SM(SM) {}

    bool VisitStmt(Stmt* S) {
      SourceLocation beginLoc = S->getBeginLoc();
      if (!beginLoc.isValid() ||
          !m_SM.isBeforeInTranslationUnit(m_PragmaLoc, beginLoc))
        return true;

      if (!m_AttachedStmt || m_SM.isBeforeInTranslationUnit(
                                 beginLoc, m_AttachedStmt->getBeginLoc())) {
        m_AttachedStmt = S;
        m_AttachedLoopLoc = {};
        if (isa<ForStmt>(S) || isa<WhileStmt>(S) || isa<DoStmt>(S))
          m_AttachedLoopLoc = beginLoc;
      }
      return true;
    }

    [[nodiscard]] SourceLocation getAttachedLoopLoc() const {
      return m_AttachedLoopLoc;
    }
  };
  } // namespace

  void DiffRequest::addLoopCheckpoints(const CheckpointPragmas& Pragmas) {
    SourceRange range = Function->getSourceRange();
    if (Pragmas.empty() || range.isInvalid())
      return;
    const SourceManager& SM = Function->getASTContext().getSourceManager();
    auto it = Pragmas.upper_bound(range.getBegin());
    for (; it != Pragmas.end() &&
           SM.isBeforeInTranslationUnit(*it, range.getEnd());
         ++it) {
      AttachedLoopStmtFinder finder(*it, SM);
      finder.TraverseStmt(Function->getBody());
      m_CladLoopCheckpoints.emplace(*it, finder.getAttachedLoopLoc());
    }
  }

  bool DiffRequest::isCheckpointedLoop(SourceLocation LoopLoc) const {
    if (LoopLoc.isInvalid())
      return false;
    const SourceManager& SM = Function->getASTContext().getSourceManager();
    LoopLoc = SM.getExpansionLoc(LoopLoc);
    for (const auto& Entry : m_CladLoopCheckpoints)
      if (Entry.second.isValid() && SM.getExpansionLoc(Entry.second) == LoopLoc)
        return true;
    return false;
  }

  bool DiffRequest::writesVariable(const VarDecl* VD) const {
    // A reference names storage this walk does not follow, and static or
    // external storage is reachable from inside a callee. Neither can be
    // ruled out by looking at the body alone.
    if (VD->getType()->isReferenceType() || !VD->hasLocalStorage())
      return true;
    const FunctionDecl* Def = Function ? Function->getDefinition() : nullptr;
    if (!Def || !Def->hasBody())
      return true;
    if (!m_WrittenVarInfo.HasAnalysisRun) {
      const AccessSummary& S =
          AccessAnalysis::forContext(Def->getASTContext()).get(Def);
      m_WrittenVarInfo.Written = S.WrittenVars;
      m_WrittenVarInfo.HasAnalysisRun = true;
    }
    return m_WrittenVarInfo.Written.count(VD) != 0;
  }

  bool DiffRequest::readsOnlyUnwrittenParams(const Expr* E) const {
    E = E->IgnoreParens();
    if (isa<IntegerLiteral, FloatingLiteral, CXXBoolLiteralExpr,
            CXXNullPtrLiteralExpr>(E))
      return true;
    if (const auto* CE = dyn_cast<CastExpr>(E)) {
      if (CE->getCastKind() != CK_LValueToRValue)
        return readsOnlyUnwrittenParams(CE->getSubExpr());
      const auto* DRE = dyn_cast<DeclRefExpr>(CE->getSubExpr()->IgnoreParens());
      const auto* PVD = DRE ? dyn_cast<ParmVarDecl>(DRE->getDecl()) : nullptr;
      return PVD && !writesVariable(PVD);
    }
    if (const auto* UO = dyn_cast<UnaryOperator>(E))
      return (UO->getOpcode() == UO_LNot || UO->getOpcode() == UO_Minus) &&
             readsOnlyUnwrittenParams(UO->getSubExpr());
    if (const auto* BO = dyn_cast<BinaryOperator>(E))
      return (BO->isComparisonOp() || BO->isLogicalOp() || BO->isAdditiveOp() ||
              BO->isMultiplicativeOp()) &&
             readsOnlyUnwrittenParams(BO->getLHS()) &&
             readsOnlyUnwrittenParams(BO->getRHS());
    return false;
  }

  bool DiffRequest::calleePutsBack(const Expr* Arg) const {
    const FunctionDecl* Def = Function->getDefinition();
    if (!Def || !Def->hasBody())
      return false;
    const AccessSummary& S =
        AccessAnalysis::forContext(Def->getASTContext()).get(Def);
    for (const CallSite& CS : S.Calls)
      for (unsigned I : CS.PutBack)
        if (CS.Call->getArg(I) == Arg)
          return true;
    return false;
  }

  /// `p[i] = e` or `*p = e` with p a __restrict pointer parameter to
  /// non-const, and neither i nor e calling a function or having a side
  /// effect: the forward sweep has nothing else to do for it, no operand to
  /// store. The lvalue it writes, and p in \p P.
  static const Expr* outputStore(const Stmt* S, const ASTContext& C,
                                 const ParmVarDecl*& P, bool AnyPointer = false,
                                 bool AnyValue = false) {
    const auto* BO = dyn_cast<BinaryOperator>(S);
    if (!BO || BO->getOpcode() != BO_Assign)
      return nullptr;
    const Expr* Target = BO->getLHS()->IgnoreParens();
    const Expr* Base = nullptr;
    const Expr* Idx = nullptr;
    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(Target)) {
      Base = ASE->getBase();
      Idx = ASE->getIdx();
    } else if (const auto* UO = dyn_cast<UnaryOperator>(Target);
               UO && UO->getOpcode() == UO_Deref) {
      Base = UO->getSubExpr();
    }
    if (!Base)
      return nullptr;
    const auto* DRE = dyn_cast<DeclRefExpr>(Base->IgnoreParenImpCasts());
    P = DRE ? dyn_cast<ParmVarDecl>(DRE->getDecl()) : nullptr;
    // Restrict: nothing else the function reads through reaches it.
    if (!P || !P->getType()->isPointerType() ||
        (!AnyPointer && !P->getType().isRestrictQualified()) ||
        P->getType()->getPointeeType().isConstQualified())
      return nullptr;
    if (!AnyValue)
      for (const Expr* E : {static_cast<const Expr*>(BO->getRHS()), Idx})
        if (E && (E->HasSideEffects(C) || utils::ContainsFunctionCalls(E)))
          return nullptr;
    return Target;
  }

  bool DiffRequest::isDeadOutputStore(const Stmt* S) const {
    // Error estimation reads the values in the reverse sweep.
    if (Mode != DiffMode::pullback || EnableErrorEstimation)
      return false;
    if (!m_DeadStoreInfo.HasAnalysisRun) {
      m_DeadStoreInfo.HasAnalysisRun = true;
      findDeadOutputStores();
    }
    return m_DeadStoreInfo.Dead.count(S) != 0;
  }

  void DiffRequest::findDeadOutputStores() const {
    m_DeadStoreInfo.Dead = deadOutputStores(DeadStoreLift::None);
    if ((!RemarkLivenessAnalysis && !CheckAnalysisReasons) ||
        isInCladNamespace(Function))
      return;
    // A store kept only for one thing the search could not show: named
    // with the first such thing that, lifted, finds it dead.
    std::set<const Stmt*> Said;
    for (auto [Lift, Why] :
         {std::pair{DeadStoreLift::Restrict, AnalysisMiss::OutputNotRestrict},
          std::pair{DeadStoreLift::Effects,
                    AnalysisMiss::OutputStoreHasEffects},
          std::pair{DeadStoreLift::Unplaced,
                    AnalysisMiss::OutputFunctionUnplaced}})
      for (const Stmt* S : deadOutputStores(Lift))
        if (!m_DeadStoreInfo.Dead.count(S) && Said.insert(S).second)
          recordMiss(Why, S->getBeginLoc(), S);
  }

  std::set<const Stmt*>
  DiffRequest::deadOutputStores(DeadStoreLift Lift) const {
    const FunctionDecl* Def = Function->getDefinition();
    if (!Def || !Def->hasBody())
      return {};
    const ASTContext& C = Def->getASTContext();
    AccessAnalysis& A = AccessAnalysis::forContext(C);
    const AccessSummary& Sum = A.get(Def);
    if ((Sum.HasUnknown || Sum.Recursive) && Lift != DeadStoreLift::Unplaced)
      return {};
    const std::set<const ParmVarDecl*>& Restored = A.restoredParamsOf(Def);
    // The candidates, and the write events of each.
    std::map<const Stmt*, llvm::SmallVector<unsigned, 2>> Writes;
    std::function<void(const Stmt*)> collect = [&](const Stmt* S) {
      if (!S)
        return;
      const ParmVarDecl* P = nullptr;
      if (const Expr* Target =
              outputStore(S, C, P, Lift == DeadStoreLift::Restrict,
                          Lift == DeadStoreLift::Effects)) {
        // A caller relies on the pullback putting those back
        // (CallSite::PutBack); TBR may store the old value.
        if (!Restored.count(P) && !shouldBeRecorded(S) &&
            !shouldBeRecorded(Target)) {
          auto& Ws = Writes[S];
          for (unsigned I = 0, N = Sum.Events.size(); I != N; ++I) {
            const AccessEvent& E = Sum.Events[I];
            const auto* At = dyn_cast_or_null<Expr>(E.At);
            if (E.Write && At && At->IgnoreParens() == Target)
              Ws.push_back(I);
          }
          if (Ws.empty())
            Writes.erase(S);
        }
      }
      for (const Stmt* Child : S->children())
        collect(Child);
    };
    collect(Def->getBody());
    if (Writes.empty())
      return {};
    // The candidate whose right side reads at \p At as a term of a sum or a
    // difference, whose reverse needs no value of it.
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    ParentMap PM(const_cast<Stmt*>(Def->getBody()));
    auto linearIn = [&](const Stmt* At) -> const Stmt* {
      const Stmt* Child = At;
      for (const Stmt* Par = PM.getParent(At); Par;
           Child = Par, Par = PM.getParent(Par)) {
        if (isa<ParenExpr>(Par) || isa<ImplicitCastExpr>(Par))
          continue;
        if (const auto* UO = dyn_cast<UnaryOperator>(Par))
          if (UO->getOpcode() == UO_Minus || UO->getOpcode() == UO_Plus)
            continue;
        if (const auto* BO = dyn_cast<BinaryOperator>(Par)) {
          if (BO->getOpcode() == BO_Add || BO->getOpcode() == BO_Sub)
            continue;
          if (BO->getOpcode() == BO_Assign && BO->getRHS() == Child &&
              Writes.count(BO))
            return BO;
        }
        return nullptr;
      }
      return nullptr;
    };
    // To a fixpoint: a candidate stays dead while every read of its writes
    // is a term of a dead candidate's right side.
    std::set<const Stmt*> Dead;
    for (const auto& W : Writes)
      Dead.insert(W.first);
    bool Changed = true;
    while (Changed) {
      Changed = false;
      for (auto It = Dead.begin(); It != Dead.end();) {
        const llvm::SmallVector<unsigned, 2>& Ws = Writes[*It];
        bool Read = llvm::any_of(Sum.Events, [&](const AccessEvent& E) {
          if (E.Write || llvm::none_of(E.Defs, [&](unsigned D) {
                return llvm::is_contained(Ws, D);
              }))
            return false;
          const Stmt* In = E.At ? linearIn(E.At) : nullptr;
          return !In || !Dead.count(In);
        });
        if (Read) {
          It = Dead.erase(It);
          Changed = true;
        } else {
          ++It;
        }
      }
    }
    return Dead;
  }

  bool DiffRequest::isRecomputableInLoop(const VarDecl* VD) const {
    if (!m_RecomputeInfo.HasAnalysisRun) {
      findRecomputableLocals(*this, m_RecomputeInfo.Locals,
                             RemarkLoopAnalysis || CheckAnalysisReasons
                                 ? &m_RecomputeInfo.Why
                                 : nullptr);
      m_RecomputeInfo.HasAnalysisRun = true;
    }
    return m_RecomputeInfo.Locals.contains(VD);
  }

  AnalysisMiss DiffRequest::whyNotRecomputed(const VarDecl* VD) const {
    if (isRecomputableInLoop(VD))
      return AnalysisMiss::None;
    return m_RecomputeInfo.Why.lookup(VD);
  }

  bool DiffRequest::writesOnlyLocals() const {
    if (m_WrittenVarInfo.OnlyLocals)
      return *m_WrittenVarInfo.OnlyLocals;
    // What the access layer finds the function, and what it calls, writes:
    // the function's own locals and blocks it allocates, nothing else.
    const FunctionDecl* Def = Function ? Function->getDefinition() : nullptr;
    bool Only = Def && Def->hasBody();
    if (Only) {
      const AccessSummary& S =
          AccessAnalysis::forContext(Def->getASTContext()).get(Def);
      Only = !S.HasUnknown && !S.WritesUnknown && !S.CallsIndirectly &&
             !S.CallsBodiless && S.GlobalWrites.empty() &&
             llvm::all_of(S.Write, [&](const auto& W) {
               const Loc& L = W.first;
               if (W.second.Empty || L.K == Loc::Heap)
                 return true;
               return L.K == Loc::Var && L.VD && L.VD->isLocalVarDecl() &&
                      !L.VD->getType()->isReferenceType();
             });
    }
    m_WrittenVarInfo.OnlyLocals = Only;
    return Only;
  }

  /// Collects the calls in \p Body that write their arguments and whose value
  /// is an operand of another expression.
  static void findCallsInExpressions(const Stmt* Body,
                                     std::set<const Stmt*>& Calls) {
    class Finder : public RecursiveASTVisitor<Finder> {
      std::set<const Stmt*>& m_Calls;

      static bool writesArguments(const CallExpr* CE) {
        const FunctionDecl* FD = CE->getDirectCallee();
        return FD && llvm::any_of(FD->parameters(), [](const ParmVarDecl* P) {
                 QualType T = P->getType();
                 return (T->isLValueReferenceType() &&
                         !T.getNonReferenceType().isConstQualified()) ||
                        (T->isPointerType() &&
                         !T->getPointeeType().isConstQualified());
               });
      }

    public:
      explicit Finder(std::set<const Stmt*>& Calls) : m_Calls(Calls) {}
      bool VisitExpr(Expr* E) {
        // What computes nothing is not the expression around an operand.
        if (isa<ImplicitCastExpr, ParenExpr, FullExpr, MaterializeTemporaryExpr,
                CXXBindTemporaryExpr>(E))
          return true;
        const Expr* RHS = nullptr;
        if (const auto* BO = dyn_cast<BinaryOperator>(E))
          if (BO->isAssignmentOp())
            RHS = BO->getRHS()->IgnoreImplicit()->IgnoreParens();
        for (const Stmt* Child : E->children()) {
          const auto* Op = dyn_cast_or_null<Expr>(Child);
          if (!Op)
            continue;
          Op = Op->IgnoreImplicit()->IgnoreParens();
          const auto* CE = dyn_cast<CallExpr>(Op);
          if (CE && CE != RHS && !isa<CXXOperatorCallExpr>(CE) &&
              CE->isPRValue() && !CE->getType()->isVoidType() &&
              writesArguments(CE))
            m_Calls.insert(CE);
        }
        return true;
      }
    } F(Calls);
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    F.TraverseStmt(const_cast<Stmt*>(Body));
  }

  bool DiffRequest::isCallInExpression(const CallExpr* CE) const {
    if (!m_CallInExpressionInfo.HasAnalysisRun) {
      const FunctionDecl* Def = Function ? Function->getDefinition() : nullptr;
      if (Def && Def->hasBody())
        findCallsInExpressions(Def->getBody(), m_CallInExpressionInfo.Calls);
      m_CallInExpressionInfo.HasAnalysisRun = true;
    }
    return m_CallInExpressionInfo.Calls.count(CE) != 0;
  }

  bool DiffRequest::isUnreadCall(const Stmt* S) const {
    // Only a sweep that goes on into its own reverse can leave work out: a
    // reverse_forw hands its results to its caller, a jacobian its output.
    if (!EnableLivenessAnalysis ||
        (Mode != DiffMode::reverse && Mode != DiffMode::pullback))
      return false;
    if (!m_UnreadCallInfo.HasAnalysisRun) {
      findUnreadCalls(*this, m_UnreadCallInfo.Unread);
      m_UnreadCallInfo.HasAnalysisRun = true;
    }
    return m_UnreadCallInfo.Unread.count(S) != 0;
  }

  namespace {
  /// Propagates "the tangent of this pointer may be null" along the pointer
  /// initializations and assignments of a function body, to a fixpoint. Runs on
  /// the primal, so that the classification does not depend on the order in
  /// which the derivative code is generated: a read may precede the assignment
  /// that makes the tangent null, as it does across loop iterations.
  class MaybeNullPointerPropagator
      : public RecursiveASTVisitor<MaybeNullPointerPropagator> {
    std::set<const VarDecl*>* m_MaybeNull;
    bool m_Changed = false;

    /// Whether \p E reads a pointer whose tangent may be null. Pointer
    /// arithmetic and casts keep such a tangent null, so the whole expression
    /// is searched.
    bool readsMaybeNull(const Expr* E) const {
      if (!E)
        return false;
      if (const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts()))
        if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
          if (m_MaybeNull->count(VD) != 0)
            return true;
      for (const Stmt* child : E->children())
        if (const auto* childExpr = dyn_cast_or_null<Expr>(child))
          if (readsMaybeNull(childExpr))
            return true;
      return false;
    }

    void taint(const VarDecl* VD) {
      if (VD && VD->getType()->isPointerType() &&
          m_MaybeNull->insert(VD).second)
        m_Changed = true;
    }

  public:
    explicit MaybeNullPointerPropagator(std::set<const VarDecl*>& maybeNull)
        : m_MaybeNull(&maybeNull) {}

    bool VisitVarDecl(VarDecl* VD) {
      // A pointer clad has no tangent for is given a null one.
      if (VD->getType()->isPointerType() &&
          (!VD->getInit() || readsMaybeNull(VD->getInit())))
        taint(VD);
      return true;
    }

    bool VisitBinaryOperator(BinaryOperator* BO) {
      if (BO->getOpcode() != BO_Assign || !BO->getType()->isPointerType() ||
          !readsMaybeNull(BO->getRHS()))
        return true;
      const auto* DRE =
          dyn_cast<DeclRefExpr>(BO->getLHS()->IgnoreParenImpCasts());
      if (DRE)
        taint(dyn_cast<VarDecl>(DRE->getDecl()));
      return true;
    }

    void runToFixpoint(Stmt* Body) {
      m_Changed = true;
      while (m_Changed) {
        m_Changed = false;
        TraverseStmt(Body);
      }
    }
  };
  } // namespace

  bool DiffRequest::mayHaveNullTangent(const VarDecl* VD) const {
    if (!VD || !VD->getType()->isPointerType())
      return false;
    if (!m_NullTangentInfo.HasAnalysisRun) {
      m_NullTangentInfo.HasAnalysisRun = true;
      const FunctionDecl* Def = Function ? Function->getDefinition() : nullptr;
      if (Def && Def->hasBody()) {
        std::set<const VarDecl*>& MaybeNull = m_NullTangentInfo.MaybeNullPtrs;
        // Clad has no tangent buffer to pass for a const-qualified pointer
        // parameter; the pointers of the body derived from one inherit that.
        for (const ParmVarDecl* PVD : Def->parameters()) {
          QualType T = PVD->getType();
          if (T->isPointerType() && T->getPointeeType().isConstQualified())
            MaybeNull.insert(PVD);
        }
        MaybeNullPointerPropagator(MaybeNull).runToFixpoint(Def->getBody());
      }
    }
    return m_NullTangentInfo.MaybeNullPtrs.count(VD) != 0;
  }

  DiffRequest DiffRequest::pushforwardRequestForHessian(Sema& semaRef) const {
    DiffRequest pushforwardRequest = *this;
    pushforwardRequest.Mode = DiffMode::pushforward;
    pushforwardRequest.Args = nullptr;
    pushforwardRequest.CallUpdateRequired = false;
    pushforwardRequest.UseHessianVectorProducts = false;
    pushforwardRequest.UpdateDiffParamsInfo(semaRef);
    return pushforwardRequest;
  }

  void DiffRequest::forEachHessianDirection(
      Sema& S, llvm::function_ref<void(DiffRequest&, bool FirstRow)> Fn) const {
    DiffRequest forwRequest = *this;
    forwRequest.Mode = DiffMode::forward;
    forwRequest.CallUpdateRequired = false;
    if (Mode == DiffMode::hessian_diagonal)
      forwRequest.RequestedDerivativeOrder = 2;
    for (const auto& dParam : DVI) {
      const auto* PVD = cast<ParmVarDecl>(dParam.param);
      auto indexInterval = dParam.paramIndexInterval;
      bool perIndex = utils::isArrayOrPointerType(PVD->getType());
      std::size_t start = perIndex ? indexInterval.Start : 0;
      std::size_t finish = perIndex ? indexInterval.Finish : 1;
      for (std::size_t i = start; i < finish; ++i) {
        // FIXME: We shouldn't synthesize Args strings.
        std::string independentArgString = PVD->getNameAsString();
        if (perIndex)
          independentArgString += "[" + std::to_string(i) + "]";
        forwRequest.Args =
            utils::CreateStringLiteral(S.getASTContext(), independentArgString);
        forwRequest.UpdateDiffParamsInfo(S);
        if (perIndex && !forwRequest.DVI.empty())
          forwRequest.DVI.back().TotalCapacity = indexInterval.Finish;
        Fn(forwRequest, i == start);
      }
    }
  }

  DiffRequest
  DiffRequest::hessianReversePass(const FunctionDecl* FirstDerivative) const {
    DiffRequest pass{};
    pass.Function = FirstDerivative;
    pass.BaseFunctionName = FirstDerivative->getNameAsString();
    pass.EnableTBRAnalysis = EnableTBRAnalysis;
    pass.EnableLoopAnalysis = EnableLoopAnalysis;
    pass.inheritFallbacksFrom(*this);
    // The user's checkpointing pragmas address the reverse pass.
    pass.m_CladLoopCheckpoints = m_CladLoopCheckpoints;
    // A custom derivative defined in another translation unit has its own
    // derivative declared here, to be defined along with it.
    pass.DeclarationOnly = !FirstDerivative->getDefinition() &&
                           isCustomDerivativeDecl(FirstDerivative);
    if (!UseHessianVectorProducts) {
      // The gradient of the forward derivative in one direction.
      pass.Mode = DiffMode::reverse;
      pass.Args = Args;
      return pass;
    }
    // The pullback of the pushforward, with adjoints for the parameters the
    // hessian was requested for, in parameter order: those are the rows the
    // wrapper fills in.
    pass.Mode = DiffMode::pullback;
    pass.EnableVariedAnalysis = EnableVariedAnalysis;
    std::string subsetSuffix;
    for (unsigned i = 0, e = Function->getNumParams(); i != e; ++i) {
      const ParmVarDecl* PVD = Function->getParamDecl(i);
      bool requested = !Args || llvm::any_of(DVI, [PVD](const auto& dParam) {
        return dParam.param == PVD;
      });
      if (requested) {
        pass.DVI.push_back(FirstDerivative->getParamDecl(i));
        subsetSuffix += "_" + std::to_string(i);
      }
    }
    // A pullback w.r.t. a subset of the parameters is its own function: two
    // subsets of equal size would otherwise produce two inline definitions
    // with one signature and different bodies.
    if (pass.DVI.size() != Function->getNumParams())
      pass.BaseFunctionName += subsetSuffix;
    return pass;
  }

  void DiffRequest::UpdateDiffParamsInfo(Sema& semaRef) {
    // Diff info for pullbacks is generated automatically,
    // its parameters are not provided by the user.
    if (Mode == DiffMode::pullback)
      return;

    DVI.clear();
    auto& C = semaRef.getASTContext();
    const Expr* diffArgs = Args;
    const FunctionDecl* FD = Function;
    // On this stage, templated functions are not yet fully instantiated.
    // Uninstantiated functions lack much information like we need: they don't
    // have bodies and information about defition. Therefore, we have to force
    // the instantiation.
    semaRef.PerformPendingInstantiations();
    // A function defined elsewhere, such as a custom derivative only declared
    // here, takes the parameters its declaration names.
    if (!DeclarationOnly && FD->getDefinition())
      FD = FD->getDefinition();
    if (!diffArgs || !FD) {
      return;
    }
    DiffParams params{};
    auto E = diffArgs->IgnoreParenImpCasts();
    // Case 1)
    SourceLocation dArgsL = diffArgs->getBeginLoc();
    if (auto SL = dyn_cast<StringLiteral>(E)) {
      IndexIntervalTable indexes{};
      llvm::StringRef string = SL->getString().trim();
      if (string.empty()) {
        utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                    "no parameters were provided")
            << dArgsL;
        return;
      }
      // Split the string by ',' characters, trim whitespaces.
      llvm::SmallVector<llvm::StringRef, 16> diffParamsSpec{};
      do {
        llvm::StringRef pInfo{};
        std::tie(pInfo, string) = string.split(',');
        diffParamsSpec.push_back(pInfo.trim());
      } while (!string.empty());
      // Stores parameters and field declarations to be used as candidates for
      // independent arguments.
      // If we are differentiating a call operator that have no parameters,
      // then candidates for independent argument are member variables of the
      // class that defines the call operator.
      // Otherwise, candidates are parameters of the function that we are
      // differentiating.
      llvm::SmallVector<std::pair<llvm::StringRef, ValueDecl*>, 16>
          candidates{};

      // find and store candidate parameters.
      if (FD->param_empty() && Functor) {
        for (FieldDecl* fieldDecl : Functor->fields())
          candidates.emplace_back(fieldDecl->getName(), fieldDecl);
      } else {
        for (auto PVD : FD->parameters())
          candidates.emplace_back(PVD->getName(), PVD);
      }

      auto computeParamName = [](llvm::StringRef diffSpec) {
        std::size_t idx = diffSpec.find_first_of(".[");
        return diffSpec.substr(0, idx);
      };

      // Ensure that diff params are always considered in the same order.
      // This is required to uniquely identify differentiation requests.
      std::sort(
          diffParamsSpec.begin(), diffParamsSpec.end(),
          [&candidates, &computeParamName](llvm::StringRef a,
                                           llvm::StringRef b) {
            auto a_it = std::find_if(
                candidates.begin(), candidates.end(),
                [a, &computeParamName](
                    const std::pair<llvm::StringRef, ValueDecl*>& candidate) {
                  return candidate.first == computeParamName(a);
                });
            auto b_it = std::find_if(
                candidates.begin(), candidates.end(),
                [b, &computeParamName](
                    const std::pair<llvm::StringRef, ValueDecl*>& candidate) {
                  return candidate.first == computeParamName(b);
                });
            return a_it < b_it;
          });

      for (const auto& diffSpec : diffParamsSpec) {
        DiffInputVarInfo dVarInfo;

        dVarInfo.source = diffSpec.str();
        // Check if diffSpec represents an index of an independent variable.
        if ('0' <= diffSpec[0] && diffSpec[0] <= '9') {
          unsigned idx = std::stoi(dVarInfo.source);
          // Fail if the specified index is invalid.
          if (idx >= FD->getNumParams()) {
            utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                        "invalid argument index %0 of %1 argument(s)")
                << idx << FD->getNumParams() << dArgsL;
            return;
          }
          dVarInfo.param = FD->getParamDecl(idx);
          DVI.push_back(dVarInfo);
          continue;
        }
        llvm::StringRef pName = computeParamName(diffSpec);
        auto it = std::find_if(std::begin(candidates), std::end(candidates),
                               [&pName](
                                   const std::pair<llvm::StringRef, ValueDecl*>&
                                       p) { return p.first == pName; });

        if (it == std::end(candidates)) {
          // Fail if the function has no parameter with specified name.
          utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                      "requested parameter name '%0' was not found among "
                      "function parameters")
              << pName << dArgsL;
          return;
        }

        auto f_it = std::find_if(std::begin(DVI), std::end(DVI),
                                 [&it](const DiffInputVarInfo& dVarInfo) {
                                   return dVarInfo.param == it->second;
                                 });

        if (f_it != DVI.end()) {
          utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                      "requested parameter %0 was specified multiple times")
              << it->second << dArgsL;
          return;
        }

        dVarInfo.param = it->second;
        
        std::size_t lSqBracketIdx = diffSpec.find("[");
        if (lSqBracketIdx != llvm::StringRef::npos) {
          llvm::StringRef interval(diffSpec.slice(lSqBracketIdx + 1, diffSpec.find(']')));
          llvm::StringRef firstStr, lastStr;
          std::tie(firstStr, lastStr) = interval.split(':');

          static constexpr unsigned Radix = 10;
          if (lastStr.empty()) {
            // The string is not a range just a single index
            size_t index;
            if (firstStr.getAsInteger(Radix, index)) {
              utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                          "could not parse index '%0'")
                  << diffSpec << dArgsL;
              return;
            }
            dVarInfo.paramIndexInterval = IndexInterval(index);
            dVarInfo.TotalCapacity = index + 1;
          } else {
            size_t first, last;
            if (firstStr.getAsInteger(Radix, first) ||
                lastStr.getAsInteger(Radix, last)) {
              utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                          "could not parse range '%0'")
                  << diffSpec << dArgsL;
              return;
            }
            if (first >= last) {
              utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                          "range specified in '%0' is in incorrect format")
                  << diffSpec << dArgsL;
              return;
            }
            dVarInfo.paramIndexInterval = IndexInterval(first, last);
            dVarInfo.TotalCapacity = last + 1;
          }
        } else {
          dVarInfo.paramIndexInterval = IndexInterval();
        }

        std::size_t dotIdx = diffSpec.find(".");
        dotIdx += (dotIdx != StringRef::npos);
        StringRef fieldsSpec = diffSpec.substr(dotIdx);
        while (!fieldsSpec.empty()) {
          StringRef fieldName;
          std::tie(fieldName, fieldsSpec) = fieldsSpec.split('.');
          dVarInfo.fields.push_back(fieldName.str());
        }

        // A parameter passed by reference names its fields as one passed by
        // value does, so the fields are looked up in the class referred to.
        QualType paramTy = dVarInfo.param->getType().getNonReferenceType();
        if (!paramTy->isRecordType() && !dVarInfo.fields.empty()) {
          utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                      "fields can only be provided for class type parameters; "
                      "field information is incorrectly specified in '%0' "
                      "for non-class type parameter '%1'")
              << diffSpec << pName << dArgsL;
          return;
        }

        if (!dVarInfo.fields.empty()) {
          RecordDecl* RD = paramTy->getAsCXXRecordDecl();
          llvm::SmallVector<llvm::StringRef, 4> ref(dVarInfo.fields.begin(),
                                                    dVarInfo.fields.end());
          bool isValid = utils::IsValidMemExprPath(semaRef, RD, ref);
          if (!isValid) {
            utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                        "path specified by fields in '%0' is invalid")
                << diffSpec << dArgsL;
            return;
          }
        }

        DVI.push_back(dVarInfo);
      }
      return;
    }
    // Case 2)
    // Check if the provided literal can be evaluated as an integral value.
    llvm::APSInt intValue;
    Expr::EvalResult res;
    Expr::SideEffectsKind AllowSideEffects =
        Expr::SideEffectsKind::SE_NoSideEffects;
    if (E->EvaluateAsInt(res, C, AllowSideEffects)) {
      intValue = res.Val.getInt();
      DiffInputVarInfo dVarInfo;
      auto idx = intValue.getExtValue();
      // If we are differentiating a call operator that have no parameters, then
      // we need to search for independent parameters in fields of the
      // class that defines the call operator instead.
      if (FD->param_empty() && Functor) {
        int totalFields = std::distance(Functor->field_begin(),
                                        Functor->field_end());
        // Fail if the specified index is invalid.
        if ((idx < 0) || idx >= totalFields) {
          utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                      "invalid member variable index %0 of %1 member "
                      "variable(s)")
              << std::to_string(idx) << totalFields << dArgsL;
          return;
        }
        dVarInfo.param = *std::next(Functor->field_begin(), idx);
      } else {
        // Fail if the specified index is invalid.
        if ((idx < 0) || (idx >= FD->getNumParams())) {
          utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                      "invalid argument index %0 of %1 argument(s)")
              << std::to_string(idx) << FD->getNumParams() << dArgsL;
          return;
        }
        dVarInfo.param = FD->getParamDecl(idx);
      }
      // Returns a single parameter.
      DVI.push_back(dVarInfo);
      return;
    }
    // Case 3)
    // Treat the default (unspecified) argument as a special case, as if all
    // function's arguments were requested.
    if (isa<CXXDefaultArgExpr>(E)) {
      std::copy(FD->param_begin(), FD->param_end(), std::back_inserter(params));
      
      // If the function has no parameters, then we cannot differentiate it."
      // and if the DiffMode is Jacobian, we must have atleast 2 parameters.
      if (params.empty()) {
        SourceLocation L = CallContext->getBeginLoc();
        utils::diag(semaRef, DiagnosticsEngine::Error, L,
                    "attempted to differentiate function with no parameters")
            << L;
        return;
      }

      // insert an empty index for each parameter.
      for (unsigned i=0; i<params.size(); ++i) {
        DiffInputVarInfo dVarInfo(params[i], IndexInterval());
        DVI.push_back(dVarInfo);
      }
      return;
    }
    // Fail if the argument is not a string or numeric literal.
    utils::diag(semaRef, DiagnosticsEngine::Error, dArgsL,
                "failed to parse the parameters, must be string or "
                "numeric literal");
    return;
  }

  void DiffRequest::print(llvm::raw_ostream& Out) const {
    const NamedDecl* ND = nullptr;
    if (Function)
      ND = Function;
    else
      ND = Global;
    if (!ND) {
      Out << "<- INVALID ->";
      return;
    }
    Out << '<';
    PrintingPolicy P(ND->getASTContext().getLangOpts());
    P.TerseOutput = true;
    P.FullyQualifiedName = true;
    ND->print(Out, P, /*Indentation=*/0, /*PrintInstantiation=*/true);
    Out << ">[name=" << BaseFunctionName << ", "
        << "order=" << CurrentDerivativeOrder << ", "
        << "mode=" << DiffModeToString(Mode) << ", "
        << "args='";
    if (Args)
      Args->printPretty(Out, /*Helper=*/nullptr, P);
    else
      for (unsigned i = 0, e = DVI.size(); i < e; i++) {
        DVI[i].print(Out);
        if (i != e - 1)
          Out << ',';
      }
    Out << "'";
    if (EnableTBRAnalysis)
      Out << ", tbr";
    Out << ']';
    Out.flush();
  }

  bool DiffRequest::shouldBeRecorded(const Stmt* S) const {
    if (!EnableTBRAnalysis)
      return true;
    // TBR analyzes a function, not a lambda's call operator, which may
    // overwrite its parameters and captures as a function does: record.
    if (isLambdaCallOperator(Function))
      return true;

    if (!m_TbrRunInfo.HasAnalysisRun && !isLambdaCallOperator(Function) &&
        Function->isDefined() && m_AnalysisDC) {
      // The planner gives every request it plans what the derivatives of its
      // callees read and write, before anything asks this; without them TBR
      // would take every call to read and write all its arguments.
      assert(CalleeSummariesGiven &&
             "TBR runs before the planner gave the "
             "callee summaries (giveSummariesToPlanned)");
      TimedAnalysisRegion R("TBR " + BaseFunctionName);
      TBRAnalyzer analyzer(m_AnalysisDC, getToBeRecorded(),
                           &getModifiedParams(), &getUsedParams());
      analyzer.Analyze(*this);
    }
    auto found = m_TbrRunInfo.ToBeRecorded.find(S);
    return found != m_TbrRunInfo.ToBeRecorded.end();
  }

  bool DiffRequest::shouldHaveAdjointForw(const VarDecl* VD) const {
    if (!EnableUsefulAnalysis)
      return true;
    auto found = m_UsefulRunInfo.UsefulDecls.find(VD);
    return found != m_UsefulRunInfo.UsefulDecls.end();
  }

  bool DiffRequest::shouldHaveAdjoint(const clang::Stmt* S) const {
    if (!EnableVariedAnalysis)
      return true;
    auto found = m_ActivityRunInfo.VariedS.find(S);
    return found != m_ActivityRunInfo.VariedS.end();
  }
  bool DiffRequest::shouldHaveAdjoint(const clang::VarDecl* VD) const {
    if (!EnableVariedAnalysis)
      return true;
    return getVariedDecls().find(VD) != getVariedDecls().end();
  }
  /// Whether nothing \p R differentiates flows into the value of \p E.
  static bool isDerivativeFree(const DiffRequest& R, const Expr* E,
                               unsigned Depth) {
    // Deep enough for a few locals defined from one another.
    if (Depth > 8)
      return false;
    E = E->IgnoreParens();
    if (R.isInactiveLocal(E) || (!E->isValueDependent() &&
                                 E->isEvaluatable(R.Function->getASTContext())))
      return true;
    if (const auto* CE = dyn_cast<CastExpr>(E))
      return isDerivativeFree(R, CE->getSubExpr(), Depth + 1);
    if (const auto* UO = dyn_cast<UnaryOperator>(E))
      return UO->getOpcode() == UO_Minus &&
             isDerivativeFree(R, UO->getSubExpr(), Depth + 1);
    if (const auto* BO = dyn_cast<BinaryOperator>(E))
      return (BO->isAdditiveOp() || BO->isMultiplicativeOp()) &&
             isDerivativeFree(R, BO->getLHS(), Depth + 1) &&
             isDerivativeFree(R, BO->getRHS(), Depth + 1);
    const auto* DRE = dyn_cast<DeclRefExpr>(E);
    const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
    if (!VD || VD->getDeclContext() != R.Function ||
        VD->getType()->isReferenceType() || VD->getType()->isPointerType())
      return false;
    // A gradient differentiates the parameters it was asked for, and no
    // other. A pullback is asked for by its callers, and its parameters
    // vary as theirs do.
    // The parameters asked for may be spelled on another declaration of the
    // function, as a lambda's are: compare positions.
    if (const auto* PVD = dyn_cast<ParmVarDecl>(VD))
      return R.Mode == DiffMode::reverse &&
             llvm::none_of(R.DVI, [PVD](const DiffInputVarInfo& I) {
               const auto* P = dyn_cast_or_null<ParmVarDecl>(I.param);
               return !P || P->getFunctionScopeIndex() ==
                                PVD->getFunctionScopeIndex();
             });
    // A local never written after it is initialized from what has none.
    return VD->hasLocalStorage() && VD->getInit() && !R.writesVariable(VD) &&
           isDerivativeFree(R, VD->getInit(), Depth + 1);
  }

  bool DiffRequest::carriesNoDerivative(const Expr* E) const {
    // An integer factor is an index or a count as often as a factor: the
    // reverse sweep reads the other one to address memory whatever it is
    // multiplied by.
    return isInactiveLocal(E) || (E->getType()->isRealFloatingType() &&
                                  isDerivativeFree(*this, E, /*Depth=*/0));
  }

  bool DiffRequest::isInactiveLocal(const Expr* E) const {
    const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
    const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
    return VD && EnableVariedAnalysis && VD->hasLocalStorage() &&
           !isa<ParmVarDecl>(VD) && !VD->getType()->isReferenceType() &&
           !shouldHaveAdjoint(VD);
  }
  bool DiffRequest::shouldHavePushforward(const CallExpr* CE) const {
    auto found = m_ActivityRunInfo.VariedCalls.find(CE);
    return found == m_ActivityRunInfo.VariedCalls.end() || found->second;
  }

  FunctionDecl* DiffRequest::getDefaultAdjoint(Sema& S, const CallExpr* CE,
                                               bool nonDiff) const {
    // A reverse_forw must supply an adjoint the caller can accumulate into,
    // even when a constant factory contributes nothing to the input gradient.
    if (nonDiff && Mode != DiffMode::reverse_mode_forward_pass)
      return nullptr;
    QualType returnType = CE->getDirectCallee()->getReturnType();
    if (!returnType->isRecordType() || !utils::isMemoryType(returnType))
      return nullptr;

    // Both StoreAndRef and GlobalStoreAndRef strip const from the stored value.
    QualType storedType = utils::getNonConstType(returnType, S);
    OpaqueValueExpr value(CE->getExprLoc(), storedType, VK_LValue);
    return utils::LookupCladZeroLike(S, &value);
  }

  bool DiffRequest::isVaried(const Expr* E) const {
    // FIXME: We should consider removing pullback requests from the
    // diff graph.
    class VariedChecker : public RecursiveASTVisitor<VariedChecker> {
      const DiffRequest& m_Request;

    public:
      VariedChecker(const DiffRequest& DR) : m_Request(DR) {}
      // The default expression is not exposed through children().
      bool VisitCXXDefaultArgExpr(CXXDefaultArgExpr* E) {
        return TraverseStmt(E->getExpr());
      }
      bool VisitCXXDefaultInitExpr(CXXDefaultInitExpr* E) {
        return TraverseStmt(E->getExpr());
      }
      bool TraverseInitListExpr(InitListExpr* E) {
        // Default member initializers only appear in the semantic form.
        InitListExpr* semantic = E->getSemanticForm();
        return TraverseSynOrSemInitListExpr(semantic ? semantic : E);
      }
      bool isVariedE(const clang::Expr* E) {
        // The call-activity pre-pass also fills the varied set, and its
        // conservative markings (an argument handed to a non-const pointer
        // parameter is varied no matter what it is) must only feed
        // shouldHavePushforward. Without the opt-in analysis, keep answering
        // from the expression alone, as before the pre-pass existed.
        if (m_Request.EnableVariedAnalysis &&
            m_Request.getVariedStmt().find(E) !=
                m_Request.getVariedStmt().end())
          return true;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
        return !TraverseStmt(const_cast<clang::Expr*>(E));
      }
      bool VisitDeclRefExpr(const clang::DeclRefExpr* DRE) {
        if (!isa<VarDecl>(DRE->getDecl()))
          return true;
        if (m_Request.shouldHaveAdjoint(dyn_cast<VarDecl>(DRE->getDecl())))
          return false;
        return true;
      }
      // The sub-stmt of OpaqueValueExpr is not visited automatically
      bool VisitOpaqueValueExpr(const clang::OpaqueValueExpr* OVE) {
        return TraverseStmt(OVE->getSourceExpr());
      }
      // FIXME: This is a temporary measure until we add support for
      // `this` in varied analysis.
      bool VisitCXXThisExpr(const clang::CXXThisExpr* TE) { return false; }
    } analyzer(*this);
    return analyzer.isVariedE(E);
  }

  std::string DiffRequest::ComputeDerivativeName() const {
    if (Mode != DiffMode::forward && Mode != DiffMode::reverse &&
        Mode != DiffMode::vector_forward_mode) {
      std::string name = BaseFunctionName + "_" + DiffModeToString(Mode);
      for (auto index : CUDAGlobalArgsIndexes)
        name += "_" + std::to_string(index);

      return name;
    }

    if (DVI.empty())
      return "<no independent variable specified>";

    // FIXME: Harmonize names accross modes. We have darg0 but dvec_0 and _grad.
    std::string argInfo;
    for (const DiffInputVarInfo& dParamInfo : DVI) {
      // If we differentiate w.r.t all arguments we do not need to specify them.
      if (DVI.size() == Function->getNumParams() && Mode != DiffMode::forward)
        break;

      const ValueDecl* IndP = dParamInfo.param;
      // If we are differentiating a call operator, that has no parameters,
      // then the specified independent argument is a member variable of the
      // class defining the call operator.
      // Thus, we need to find index of the member variable instead.
      unsigned idx = ~0U;
      if (Function->param_empty() && Functor) {
        auto it = std::find(Functor->field_begin(), Functor->field_end(), IndP);
        idx = std::distance(Functor->field_begin(), it);
      } else {
        const auto* it =
            std::find(Function->param_begin(), Function->param_end(), IndP);
        idx = std::distance(Function->param_begin(), it);
      }
      argInfo += ((Mode == DiffMode::forward) ? "" : "_") + std::to_string(idx);

      if (dParamInfo.paramIndexInterval.isValid()) {
        assert(utils::isArrayOrPointerType(IndP->getType()) && "Not array?");
        // FIXME: What about ranges [Start;Finish)?
        argInfo += "_" + std::to_string(dParamInfo.paramIndexInterval.Start);
      }

      for (const std::string& field : dParamInfo.fields)
        argInfo += "_" + field;
    }

    if (Mode == DiffMode::vector_forward_mode) {
      if (DVI.size() != Function->getNumParams())
        return BaseFunctionName + "_dvec" + argInfo;
      return BaseFunctionName + "_dvec";
    }

    if (Mode == DiffMode::reverse) {
      if (DVI.size() != Function->getNumParams())
        return BaseFunctionName + "_grad" + argInfo;
      if (use_enzyme)
        return BaseFunctionName + "_grad" + "_enzyme";
      return BaseFunctionName + "_grad";
    }

    std::string s;
    if (CurrentDerivativeOrder > 1)
      s = std::to_string(CurrentDerivativeOrder);

    return BaseFunctionName + "_d" + s + "arg" + argInfo;
  }

  bool DiffRequest::isFreeMemberDerivative() const {
    const auto* MD = dyn_cast<CXXMethodDecl>(Function);
    if (!MD || !MD->isInstance() || isa<CXXDestructorDecl>(MD) ||
        isa<CXXConversionDecl>(MD) || !utils::TakesTemplateTags(Mode))
      return false;
    // A free function must be able to name the class, so lambdas, local
    // classes and unnamed classes keep member derivatives.
    const CXXRecordDecl* RD = MD->getParent();
    if (RD->isLambda() || RD->isLocalClass() ||
        (!RD->getIdentifier() && !RD->getTypedefNameForAnonDecl()))
      return false;
    // clad never adds a derivative of these modes to such a class, so a
    // declaration with this name there was written by the user.
    ASTContext& C = MD->getASTContext();
    return RD->lookup(&C.Idents.get(ComputeDerivativeName())).empty();
  }

  bool DiffRequest::takesSelf() const {
    return isFreeMemberDerivative() && !isa<CXXConstructorDecl>(Function);
  }

  DeclContext* DiffRequest::getDerivativeDeclContext() const {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    auto* DC = const_cast<DeclContext*>(Function->getDeclContext());
    if (isFreeMemberDerivative())
      while (!DC->isFileContext())
        DC = DC->getParent();
    return DC;
  }

  bool DiffRequest::restoresCallWrites(const CallExpr* CE) const {
    const FunctionDecl* FD = CE->getDirectCallee();
    assert(FD && "Reverse mode asks only about a call to a known function");
    ParamInfo& modified = getModifiedParams();
    auto found = modified.find(FD);
    if (found == modified.end() || found->second.empty())
      return false;
    // A method operator takes its object as the first argument.
    std::size_t skip = isa<CXXOperatorCallExpr>(CE) && isa<CXXMethodDecl>(FD);
    const ASTContext& C = FD->getASTContext();
    return llvm::all_of(found->second, [&](const ParmVarDecl* PVD) {
      if (!PVD)
        return false;
      QualType T = PVD->getType();
      std::size_t argIdx = skip + PVD->getFunctionScopeIndex();
      return T->isLValueReferenceType() &&
             !T.getNonReferenceType().isConstQualified() &&
             !T.getNonReferenceType()->isArrayType() &&
             utils::reachesNoOtherMemory(C, T.getNonReferenceType()) &&
             argIdx < CE->getNumArgs() && shouldBeRecorded(CE->getArg(argIdx));
    });
  }

  bool DiffRequest::writesThroughValueParam(const FunctionDecl* FD) const {
    auto throughValue = [](const ParmVarDecl* PVD) {
      QualType T = PVD ? PVD->getType() : QualType();
      return PVD && !T->isReferenceType() && !T->isPointerType() &&
             utils::isMemoryType(T);
    };
    ParamInfo& modified = getModifiedParams();
    auto found = modified.find(FD);
    if (found != modified.end())
      return llvm::any_of(found->second, throughValue);
    return llvm::any_of(FD->parameters(), throughValue);
  }

  /// Whether \p D is the parameter \p PVD. The same parameter of another
  /// declaration of the function, as the definition clad gives a derivative
  /// declared in the source, is another ParmVarDecl: compare positions.
  static bool isSameParam(const ValueDecl* D, const ParmVarDecl* PVD) {
    if (D == PVD)
      return true;
    const auto* P = dyn_cast_or_null<ParmVarDecl>(D);
    if (!P || !PVD)
      return false;
    const auto* F = dyn_cast<FunctionDecl>(P->getDeclContext());
    const auto* G = dyn_cast<FunctionDecl>(PVD->getDeclContext());
    return F && G && F->getCanonicalDecl() == G->getCanonicalDecl() &&
           P->getFunctionScopeIndex() == PVD->getFunctionScopeIndex();
  }

  bool DiffRequest::hasAdjoint(const ParmVarDecl* PVD) const {
    // A gradient of every parameter keeps no list of them.
    if (Mode == DiffMode::reverse && !Args)
      return true;
    // A parameter passed by value has a local adjoint, unless activity
    // analysis planned the pullback without it.
    QualType T = PVD->getType();
    if (!utils::isArrayOrPointerType(T) && !T->isReferenceType() &&
        !(Mode == DiffMode::pullback && EnableVariedAnalysis))
      return true;
    return llvm::any_of(DVI, [PVD](const DiffInputVarInfo& dParam) {
      return isSameParam(dParam.param, PVD);
    });
  }

  bool DiffRequest::HasIndependentParameter(const ParmVarDecl* PVD) const {
    // FIXME: We store the original function's params in DVI and here we need to
    // compare with the cloned ones by name. We can compare the pointers instead
    // of strings if we built the function cloning in the DiffRequest.
    for (const DiffInputVarInfo& dParam : DVI) {
      if (PVD->getName() == dParam.param->getNameAsString())
        return true;

      // FIXME: Gross hack to handle shouldUseCudaAtomicOps...
      std::string pName = "_d_" + dParam.param->getNameAsString();
      if (pName == PVD->getName())
        return true;
    }
    return false;
  }

  ///\returns true on error.
  static bool ProcessInvocationArgs(Sema& S, SourceLocation BeginLoc,
                                    const Options& ReqOpts,
                                    const FunctionDecl* FD,
                                    DiffRequest& request) {
    const AnnotateAttr* A = FD->getAttr<AnnotateAttr>();
    std::string Annotation = A->getAnnotation().str();
    // Error estimation returns before the analyses are seeded below, so this
    // one is set here too: every mode's loops are the same loops, error
    // estimation's included.
    request.EnableLoopAnalysis = ReqOpts.EnableLoopAnalysis;
    request.CheckTBR = ReqOpts.CheckTBR;
    request.CheckAnalysisReasons = ReqOpts.CheckAnalysisReasons;
#define CLAD_ANALYSIS(Id, Name, Legacy, Default, FirstBit, Desc)             \
    request.Remark##Id##Analysis = ReqOpts.Remark##Id##Analysis;
#include "clad/Differentiator/Analyses.def"
    // So is every fallback: error estimation can reach a call clad cannot
    // differentiate too.
#define CLAD_FALLBACK(Id, Opt, Flag, Default, FirstBit, Desc)                \
    request.Enable##Id##Fallback = ReqOpts.Enable##Id##Fallback;
#include "clad/Differentiator/Analyses.def"
    request.FallbacksSeeded = true;
    if (Annotation == "A") {
      // The checked clone is not a derivative: no options, no analyses.
      request.Mode = DiffMode::access_check;
      return false;
    }
    if (Annotation == "E") {
      // Error estimation has no options yet.
      request.Mode = DiffMode::reverse;
      request.EnableErrorEstimation = true;
      return false;
    }

    if (Annotation == "D")
      request.Mode = DiffMode::forward;
    else if (Annotation == "H")
      request.Mode = DiffMode::hessian;
    else if (Annotation == "J")
      request.Mode = DiffMode::jacobian;
    else if (Annotation == "G")
      request.Mode = DiffMode::reverse;
    else
      llvm_unreachable("unknown mode");
      // What the command line settled on for the translation unit, which the
      // clad::opts pairs below may still override for this one request.
#define CLAD_ANALYSIS(Id, Name, Legacy, Default, FirstBit, Desc)             \
    request.Enable##Id##Analysis = ReqOpts.Enable##Id##Analysis;
#include "clad/Differentiator/Analyses.def"
    // TBR has nothing to do where there is no reverse sweep. A request that
    // asks for it there is an error below; the command line asking for it
    // everywhere is not, so it is dropped rather than diagnosed.
    if (request.Mode != DiffMode::reverse && request.Mode != DiffMode::hessian)
      request.EnableTBRAnalysis = false;
    request.EmitPortingHints = ReqOpts.EmitPortingHints;

    const TemplateArgumentList* TAL = FD->getTemplateSpecializationArgs();
    assert(TAL && "Call must have specialization args!");

    // bitmask_opts is a template pack of unsigned integers, so we need to
    // do bitwise or of all the values to get the final value.
    unsigned bitmasked_opts_value = 0;
    const auto template_arg = TAL->get(0);
    if (template_arg.getKind() == TemplateArgument::Pack)
      for (const auto& arg : TAL->get(0).pack_elements())
        bitmasked_opts_value |= arg.getAsIntegral().getExtValue();

        // What the request asks of each analysis, over the
        // whole-translation-unit answer it already carries. Generated from the
        // same table the command line is: an analysis that can be switched for
        // the translation unit can be switched for one request.
#define CLAD_ANALYSIS(Id, Name, Legacy, Default, FirstBit, Desc)             \
    const bool enable_##Legacy##_in_req =                                      \
        clad::HasOption(bitmasked_opts_value, clad::opts::enable_##Legacy);    \
    const bool disable_##Legacy##_in_req =                                     \
        clad::HasOption(bitmasked_opts_value, clad::opts::disable_##Legacy);   \
    if (enable_##Legacy##_in_req && disable_##Legacy##_in_req) {               \
      utils::diag(S, DiagnosticsEngine::Error, BeginLoc,                       \
                  "both clad::opts::enable_" #Legacy                           \
                  " and clad::opts::disable_" #Legacy " are specified")        \
          << BeginLoc;                                                         \
      return true;                                                             \
    }                                                                          \
    if (enable_##Legacy##_in_req || disable_##Legacy##_in_req)                 \
      request.Enable##Id##Analysis = enable_##Legacy##_in_req;
#include "clad/Differentiator/Analyses.def"

        // And of each fallback, the same way.
#define CLAD_FALLBACK(Id, Opt, Flag, Default, FirstBit, Desc)                \
    {                                                                          \
      const bool Enable =                                                      \
          clad::HasOption(bitmasked_opts_value, clad::opts::enable_##Opt);     \
      const bool Disable =                                                     \
          clad::HasOption(bitmasked_opts_value, clad::opts::disable_##Opt);    \
      if (Enable && Disable) {                                                 \
        utils::diag(S, DiagnosticsEngine::Error, BeginLoc,                     \
                    "both clad::opts::enable_" #Opt                            \
                    " and clad::opts::disable_" #Opt " are specified")         \
            << BeginLoc;                                                       \
        return true;                                                           \
      }                                                                        \
      if (Enable || Disable)                                                   \
        request.Enable##Id##Fallback = Enable;                                 \
    }
#include "clad/Differentiator/Analyses.def"

    if (enable_tbr_in_req && request.Mode == DiffMode::forward) {
      utils::diag(S, DiagnosticsEngine::Error, BeginLoc,
                  "tbr analysis is not meant for forward mode AD")
          << BeginLoc;
      return true;
    }

    // reverse vector mode is not yet supported.
    if (request.Mode == DiffMode::reverse &&
        clad::HasOption(bitmasked_opts_value, clad::opts::vector_mode)) {
      utils::diag(S, DiagnosticsEngine::Error, BeginLoc,
                  "reverse vector mode is not yet supported")
          << BeginLoc;
      return true;
    }

    // Check for clad::hessian<diagonal_only>.
    if (clad::HasOption(bitmasked_opts_value, clad::opts::diagonal_only)) {
      if (request.Mode == DiffMode::hessian) {
        request.Mode = DiffMode::hessian_diagonal;
        return false;
      }
      utils::diag(S, DiagnosticsEngine::Error, BeginLoc,
                  "diagonal only option is only valid for hessian mode");
      return true;
    }

    if (clad::HasOption(bitmasked_opts_value, clad::opts::use_enzyme))
      request.use_enzyme = true;

    if (request.Mode == DiffMode::forward) {
      // Check for clad::differentiate<N>.
      if (unsigned order = clad::GetDerivativeOrder(bitmasked_opts_value))
        request.RequestedDerivativeOrder = order;

      // Check for clad::differentiate<vector_mode>.
      if (clad::HasOption(bitmasked_opts_value, clad::opts::vector_mode)) {
        request.Mode = DiffMode::vector_forward_mode;

        // Currently only first order derivative is supported.
        if (request.RequestedDerivativeOrder != 1) {
          utils::diag(S, DiagnosticsEngine::Error, BeginLoc,
                      "only first order derivative is supported for now "
                      "in vector forward mode")
              << BeginLoc;
          return true;
        }

        // We don't yet support enzyme with vector mode.
        if (request.use_enzyme) {
          utils::diag(S, DiagnosticsEngine::Error, BeginLoc,
                      "enzyme's vector mode is not yet supported")
              << BeginLoc;
          return true;
        }
      }
    }

    return false;
  }

  /// Whether \p S contains a call forward mode may skip differentiating: a
  /// plain call that is not an operator or member call (see
  /// BaseForwardModeVisitor::VisitCallExpr). Missing one is safe -- the
  /// visitor then differentiates through everything.
  static bool hasPushforwardCandidate(const Stmt* S) {
    llvm::SmallVector<const Stmt*, 32> workList{S};
    while (!workList.empty()) {
      const Stmt* cur = workList.pop_back_val();
      if (!cur)
        continue;
      if (isa<CallExpr>(cur) && !isa<CXXOperatorCallExpr>(cur) &&
          !isa<CXXMemberCallExpr>(cur))
        return true;
      for (const Stmt* child : cur->children())
        workList.push_back(child);
    }
    return false;
  }

  /// Whether the planner has to work out which calls of \p request contribute
  /// to its derivative: only a forward-mode request differentiates along a
  /// single known direction, and a body without a candidate call has nothing
  /// to decide.
  static bool needsCallActivity(const DiffRequest& request) {
    return request.Mode == DiffMode::forward && request->isDefined() &&
           hasPushforwardCandidate(request->getBody());
  }

  /// Seeds the varied set with the parameters \p request differentiates with
  /// respect to. A FieldDecl (a functor differentiated w.r.t. a field) cannot
  /// be seeded; the analyzer covers it by treating everything reached through
  /// `this` as varied.
  static void seedVariedDirection(DiffRequest& request) {
    for (const DiffInputVarInfo& dParam : request.DVI)
      if (const auto* VD = dyn_cast_or_null<VarDecl>(dParam.param))
        request.addVariedDecl(VD);
  }

  /// Runs varied analysis for \p request over \p AnalysisDC, which has to
  /// describe request.Function.
  static void runVariedAnalysis(DiffRequest& request,
                                AnalysisDeclContext* AnalysisDC) {
    TimedAnalysisRegion R("VA " + request.BaseFunctionName);
    VariedAnalyzer analyzer(AnalysisDC, request, request.getVariedStmt());
    analyzer.Analyze();
  }

  /// Runs varied analysis for one direction of \p request over \p AnalysisDC.
  /// A hessian reuses one forward request for row after row, so what the
  /// previous direction concluded is dropped first.
  static void analyzeDirection(DiffRequest& request,
                               AnalysisDeclContext* AnalysisDC) {
    request.resetActivityInfo();
    if (!AnalysisDC || !needsCallActivity(request))
      return;
    seedVariedDirection(request);
    runVariedAnalysis(request, AnalysisDC);
  }

  /// The declaration whose memory \p E points or refers to: `x` for `&x[i]`
  /// or `x + 2`.
  static const ValueDecl* pointedToDecl(const Expr* E) {
    E = E->IgnoreParenImpCasts();
    if (const auto* UO = dyn_cast<UnaryOperator>(E))
      if (UO->getOpcode() == UO_AddrOf || UO->getOpcode() == UO_Deref)
        return pointedToDecl(UO->getSubExpr());
    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E))
      return pointedToDecl(ASE->getBase());
    if (const auto* BO = dyn_cast<BinaryOperator>(E))
      if (BO->isAdditiveOp())
        return pointedToDecl(BO->getLHS()->getType()->isPointerType()
                                 ? BO->getLHS()
                                 : BO->getRHS());
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E))
      return DRE->getDecl();
    return nullptr;
  }

  /// Whether reverse mode has no adjoint for what \p E points or refers to in
  /// \p Caller, whose globals have adjoints only if \p GlobalsHaveAdjoints.
  static bool hasNoAdjoint(const Expr* E, const DiffRequest& Caller,
                           bool GlobalsHaveAdjoints, unsigned Depth = 0) {
    E = E->IgnoreParenImpCasts();
    // A local that starts null has no adjoint; a null argument is passed on
    // as its own adjoint. clad writes a null tangent as nullptr of the
    // pointer's type.
    if (Depth && (isa<CXXNullPtrLiteralExpr>(E) ||
                  E->isNullPointerConstant(Caller->getASTContext(),
                                           Expr::NPC_ValueDependentIsNotNull)))
      return true;
    if (const auto* CO = dyn_cast<ConditionalOperator>(E))
      return hasNoAdjoint(CO->getTrueExpr(), Caller, GlobalsHaveAdjoints,
                          Depth) &&
             hasNoAdjoint(CO->getFalseExpr(), Caller, GlobalsHaveAdjoints,
                          Depth);
    const ValueDecl* D = pointedToDecl(E);
    if (isa_and_nonnull<FunctionDecl>(D))
      return true;
    if (const auto* PVD = dyn_cast_or_null<ParmVarDecl>(D))
      return !Caller.hasAdjoint(PVD);
    const auto* VD = dyn_cast_or_null<VarDecl>(D);
    // A global has no adjoint in a request planned inside another one, such
    // as the reverse pass a hessian runs over a pushforward. For example,
    // `&gFunc` passed as the object of a member's derivative has none there.
    if (VD && !VD->hasLocalStorage() && !GlobalsHaveAdjoints)
      return true;
    if (!VD || !VD->hasLocalStorage() || VD->getType()->isReferenceType())
      return false;
    if (!Caller.shouldHaveAdjoint(VD))
      return true;
    // A local pointer has the adjoint of what it starts pointing to, unless
    // the function points it elsewhere, as `cudaMalloc(&p, n)` does.
    if (!VD->getType()->isPointerType() || !VD->getInit() || Depth >= 4 ||
        !hasNoAdjoint(VD->getInit(), Caller, GlobalsHaveAdjoints, Depth + 1))
      return false;
    llvm::SmallPtrSet<const VarDecl*, 1> Vars{VD};
    llvm::SmallPtrSet<const VarDecl*, 1> Written;
    if (const Stmt* Body = Caller.Function->getBody())
      collectWrites(Body, Vars, Written);
    return Written.empty();
  }

  /// Whether the argument of the call \p E for its parameter \p i is passed
  /// by reference or pointer, and reverse mode has no adjoint to pass for it.
  static bool passesNoAdjoint(const CallExpr* E, std::size_t i,
                              const DiffRequest& Caller,
                              bool GlobalsHaveAdjoints) {
    const auto* MD = dyn_cast<CXXMethodDecl>(E->getDirectCallee());
    if (isa<CXXOperatorCallExpr>(E) && MD && MD->isInstance())
      ++i;
    if (i >= E->getNumArgs() || !utils::IsReferenceOrPointerArg(E->getArg(i)))
      return false;
    return hasNoAdjoint(E->getArg(i), Caller, GlobalsHaveAdjoints);
  }

  /// The assignments, increments and decrements in \p E, outermost first, in
  /// the order it reads them.
  static llvm::SmallVector<const Expr*, 2> writesIn(const Expr* E) {
    class Finder : public RecursiveASTVisitor<Finder> {
    public:
      llvm::SmallVector<const Expr*, 2> Writes;
      bool TraverseBinaryOperator(BinaryOperator* BO) {
        if (BO->getOpcode() != BO_Assign)
          return RecursiveASTVisitor::TraverseBinaryOperator(BO);
        Writes.push_back(BO);
        return true;
      }
      // `+=` and its kind are not traversed as a BinaryOperator.
      bool TraverseCompoundAssignOperator(CompoundAssignOperator* CAO) {
        Writes.push_back(CAO);
        return true;
      }
      bool TraverseUnaryOperator(UnaryOperator* UO) {
        if (!UO->isIncrementDecrementOp())
          return RecursiveASTVisitor::TraverseUnaryOperator(UO);
        Writes.push_back(UO);
        return true;
      }
    } F;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    F.TraverseStmt(const_cast<Expr*>(E));
    return F.Writes;
  }

  /// Whether the index \p Idx writes nothing, or steps an integer variable
  /// once, as `i++`, `--i`, `i = e` and `i += e` do: reverse mode then has the
  /// index from before the write.
  static bool isIndexStep(const Expr* Idx) {
    Idx = Idx->IgnoreParenImpCasts();
    if (writesIn(Idx).empty())
      return true;
    const Expr* Target = nullptr;
    const Expr* Value = nullptr;
    if (const auto* UO = dyn_cast<UnaryOperator>(Idx)) {
      if (UO->isIncrementDecrementOp())
        Target = UO->getSubExpr();
    } else if (const auto* BO = dyn_cast<BinaryOperator>(Idx)) {
      if (BO->getOpcode() == BO_Assign || BO->getOpcode() == BO_AddAssign) {
        Target = BO->getLHS();
        Value = BO->getRHS();
      }
    }
    const auto* DRE =
        Target ? dyn_cast<DeclRefExpr>(Target->IgnoreParens()) : nullptr;
    return DRE && DRE->getType()->isIntegerType() &&
           (!Value || writesIn(Value).empty());
  }

  /// Whether every write in the lvalue \p E steps one of its array indices,
  /// as in `a[i++]`: reverse mode then has its address from before them.
  static bool writesOnlyIndices(const Expr* E) {
    E = E->IgnoreParenImpCasts();
    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E))
      return isIndexStep(ASE->getIdx()) && writesOnlyIndices(ASE->getBase());
    if (const auto* ME = dyn_cast<MemberExpr>(E))
      return writesOnlyIndices(ME->getBase());
    return writesIn(E).empty();
  }

  static bool allArgumentsAreLiterals(const CallExpr::arg_range& args,
                                      const DiffRequest* request) {
    return std::none_of(args.begin(), args.end(), [&request](const Expr* A) {
      return request->isVaried(A);
    });
  }

  /// Whether the custom derivative \p E refers to, a function or every
  /// function in an overload set, is an elidable reverse_forw.
  static bool isElidableReverseForw(const Expr* E) {
    auto elidable = [](const NamedDecl* D) {
      D = D->getUnderlyingDecl();
      if (const auto* FTD = dyn_cast<FunctionTemplateDecl>(D))
        D = FTD->getTemplatedDecl();
      return utils::hasElidableReverseForwAttribute(D);
    };
    const auto* DRE = dyn_cast_or_null<DeclRefExpr>(E);
    const auto* OE = dyn_cast_or_null<OverloadExpr>(E);
    return DRE ? elidable(DRE->getDecl())
               : OE && OE->getNumDecls() && llvm::all_of(OE->decls(), elidable);
  }

  static Expr* getOverloadExpr(Sema& S, DeclContext* DC, DiffRequest& R,
                               bool* foundAnyDecl = nullptr,
                               bool quiet = false) {
    if (foundAnyDecl)
      *foundAnyDecl = false;
    // Error estimation only uses forward mode derivatives if they are
    // user-prodived to handle builtin derivatives. If found, we have to change
    // the mode of the request.
    if (R.EnableErrorEstimation && R.Mode == DiffMode::pullback &&
        utils::canUsePushforwardInRevMode(
            R.Function, dyn_cast_or_null<CallExpr>(R.CallContext))) {
      R.Mode = DiffMode::pushforward;
      R.EnableErrorEstimation = false;
      if (Expr* overload = getOverloadExpr(S, DC, R, foundAnyDecl, quiet)) {
        R.DVI.clear();
        return overload;
      }
      R.Mode = DiffMode::pullback;
      R.EnableErrorEstimation = true;
    }
    llvm::SmallVector<const ValueDecl*, 4> diffParams{};
    for (const DiffInputVarInfo& VarInfo : R.DVI)
      diffParams.push_back(VarInfo.param);
    QualType dTy = utils::GetDerivativeType(S, R.Function, R.Mode, diffParams,
                                            /*forCustomDerv=*/true,
                                            /*shouldUseRestoreTracker=*/false);
    // We disable diagnostics for methods and operators because they often have
    // ideantical names: `constructor_pullback`, `operator_star_pushforward`,
    // etc. If we turn it on, every such operator will trigger diagnostics
    // because of our STL and Kokkos custom derivatives.
    // FIXME: Add a way to silence the diagnostics.
    bool enableDiagnostics = !quiet && !isa<CXXMethodDecl>(R.Function) &&
                             !R->isOverloadedOperator() &&
                             R.BaseFunctionName != "forward" &&
                             !R.EnableErrorEstimation;

    ASTContext& C = S.getASTContext();
    // A request clad makes itself, such as a hessian's reverse pass, has no
    // call to point at.
    SourceLocation Loc =
        R.CallContext ? R.CallContext->getBeginLoc() : utils::GetValidSLoc(S);
    auto LookupPropagator = [&C, &S, &DC](const std::string& Name) {
      IdentifierInfo* II = &C.Idents.get(Name);
      DeclarationNameInfo DNInfo(II, utils::GetValidSLoc(S));
      LookupResult Found(S, DNInfo, Sema::LookupOrdinaryName);
      S.LookupQualifiedName(Found, DC);
      return Found;
    };

    std::string Name = R.ComputeDerivativeName();
    LookupResult Found = LookupPropagator(Name);
    // This is a hack to reuse the builtin derivatives for vector mode.
    if (Found.empty() && R.Mode == DiffMode::vector_pushforward)
      Found = LookupPropagator(R.BaseFunctionName + "_pushforward");

    if (Found.empty())
      return nullptr; // Nothing found.

    if (foundAnyDecl)
      *foundAnyDecl = true;

    // A custom reverse_forw / pullback carries a trailing pullback_state<S>
    // clad does not synthesize. Extend the expected signature with it before
    // matching, or the declaration is rejected and the diagnostic omits the
    // state the pullback must accept. S comes from the reverse_forw: the
    // candidate itself, or -- for a pullback request -- its paired
    // reverse_forw.
    auto findStateParam = [](const LookupResult& LR) -> QualType {
      for (const NamedDecl* ND : LR)
        // getAsFunction sees through a FunctionTemplateDecl to its templated
        // FunctionDecl -- a templated reverse_forw (e.g. the thrust
        // derivatives) declares the state param there. The payload itself must
        // still be non-dependent for GetPullbackStatePayload to recognize it.
        if (const FunctionDecl* FD = ND->getUnderlyingDecl()->getAsFunction())
          for (const ParmVarDecl* PVD : FD->parameters()) {
            QualType PT = PVD->getType();
            if (PT->isLValueReferenceType() &&
                !utils::GetPullbackStatePayload(PT.getNonReferenceType())
                     .isNull())
              return PT.getNonReferenceType();
          }
      return {};
    };
    // A payload that owns storage -- a clad::tape, say -- has no copy
    // constructor, so a pullback carrying one must take the carrier by
    // reference. Whichever form the candidate declares is the one to expect.
    auto pullbackTakesStateByRef = [](const LookupResult& LR) {
      for (const NamedDecl* ND : LR)
        if (const FunctionDecl* FD = ND->getUnderlyingDecl()->getAsFunction())
          for (const ParmVarDecl* PVD : FD->parameters()) {
            QualType PT = PVD->getType();
            if (!utils::GetPullbackStatePayload(PT.getNonReferenceType())
                     .isNull())
              return PT->isLValueReferenceType();
          }
      return false;
    };
    QualType stateParam;
    if (R.Mode == DiffMode::reverse_mode_forward_pass)
      stateParam = findStateParam(Found);
    else if (R.Mode == DiffMode::pullback)
      stateParam = findStateParam(
          LookupPropagator(R.BaseFunctionName + "_reverse_forw"));
    if (!stateParam.isNull())
      if (const auto* FPT = dTy->getAs<FunctionProtoType>()) {
        // The reverse_forw always takes the state by reference: it is an
        // out-param it fills during the forward sweep.
        QualType stateArg = (R.Mode == DiffMode::reverse_mode_forward_pass ||
                             pullbackTakesStateByRef(Found))
                                ? C.getLValueReferenceType(stateParam)
                                : stateParam;
        llvm::SmallVector<QualType, 8> params(FPT->param_types().begin(),
                                              FPT->param_types().end());
        params.push_back(stateArg);
        dTy = C.getFunctionType(FPT->getReturnType(), params,
                                FPT->getExtProtoInfo());
        // Remember it so Derive appends a matching argument when it builds the
        // overload call for this custom derivative.
        R.PullbackStateParam = stateArg;
      }

    TemplateSpecCandidateSet FailedCandidates(Loc,
                                              /*ForTakingAddress=*/false);
    if (Expr* overload = utils::MatchOverloadType(
            S, dTy, Found, FailedCandidates, &R.CustomDerivativeMatch))
      return overload;

    // For an original that returns `const T&`, the expected pushforward
    // returns ValueAndPushforward<const T&, const T&>. With two reference
    // members that struct is neither default-constructible nor assignable,
    // which breaks differentiating the generated code again at higher
    // orders (issue #1872), so the min/max builtins return
    // ValueAndPushforward<T, T> instead. Accept them by retrying the lookup
    // with the expectation relaxed the same way. Retrying only after the
    // exact match fails keeps genuinely reference-returning pushforwards
    // (e.g. the STL builtins for operator[], at, front, back) matching as
    // before.
    if (const auto* FPT = dTy->getAs<FunctionProtoType>()) {
      auto* CTSD = dyn_cast_or_null<ClassTemplateSpecializationDecl>(
          FPT->getReturnType()->getAsCXXRecordDecl());
      TemplateDecl* VPDecl =
          utils::LookupTemplateDeclInCladNamespace(S, "ValueAndPushforward");
      if (CTSD && CTSD->getSpecializedTemplate() == VPDecl) {
        const auto& tArgs = CTSD->getTemplateArgs();
        QualType valueTy = tArgs[0].getAsType();
        QualType pushforwardTy = tArgs[1].getAsType();
        if (valueTy->isLValueReferenceType() &&
            valueTy.getNonReferenceType().isConstQualified() &&
            C.hasSameType(valueTy, pushforwardTy)) {
          QualType relaxedTy =
              valueTy.getNonReferenceType().getUnqualifiedType();
          QualType relaxedRetTy =
              utils::InstantiateTemplate(S, VPDecl, {relaxedTy, relaxedTy});
          QualType relaxedDTy = C.getFunctionType(
              relaxedRetTy, FPT->getParamTypes(), FPT->getExtProtoInfo());
          TemplateSpecCandidateSet RelaxedCandidates(
              Loc, /*ForTakingAddress=*/false);
          if (Expr* overload = utils::MatchOverloadType(
                  S, relaxedDTy, Found, RelaxedCandidates,
                  &R.CustomDerivativeMatch))
            return overload;
        }
      }
    }

    if (!enableDiagnostics)
      return nullptr;

    // We did not match the found candidates. Warn and offer the user hints.
    auto errId = S.Diags.getCustomDiagID(
        DiagnosticsEngine::Error,
        "user-defined derivative for %0 was provided but not used; "
        "expected signature %1 does not match");
    S.Diag(Loc, errId) << R.Function << dTy;
    FailedCandidates.NoteCandidates(S, Loc);
    utils::DiagnoseSignatureMismatch(S, dTy, Found);

    return nullptr;
  }

  void DiffCollector::noteElementAccesses(DiffRequest& request) {
    std::function<void(const Stmt*)> walk = [&](const Stmt* S) {
      if (!S)
        return;
      const auto* OCE = dyn_cast<CXXOperatorCallExpr>(S);
      const auto* MD =
          OCE && OCE->getOperator() == OO_Subscript
              ? dyn_cast_or_null<CXXMethodDecl>(OCE->getDirectCallee())
              : nullptr;
      if (MD) {
        auto Known = m_ElidedAccessors.find(MD);
        if (Known == m_ElidedAccessors.end()) {
          DiffRequest Forw;
          Forw.Function = MD;
          Forw.BaseFunctionName = utils::ComputeEffectiveFnName(MD);
          Forw.Mode = DiffMode::reverse_mode_forward_pass;
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          Forw.CallContext = const_cast<CXXOperatorCallExpr*>(OCE);
          bool Elided = LookupCustomDerivativeDecl(Forw) &&
                        isElidableReverseForw(Forw.CustomDerivative);
          Known = m_ElidedAccessors.insert({MD, Elided}).first;
        }
        if (Known->second)
          request.ElementAccesses.insert(OCE);
      }
      const auto* MCE = dyn_cast<CXXMemberCallExpr>(S);
      const CXXRecordDecl* RD = MCE ? MCE->getRecordDecl() : nullptr;
      if (RD && RD->hasDefinition()) {
        auto [It, New] = m_Contiguous.try_emplace(RD, false);
        if (New)
          It->second = utils::isClassifiedContiguous(m_Sema, RD);
        if (It->second)
          request.ContiguousContainers.insert(RD);
      }
      for (const Stmt* Child : S->children())
        walk(Child);
    };
    walk(request->getBody());
  }

  bool DiffCollector::LookupCustomDerivativeDecl(DiffRequest& request,
                                                 bool* foundAnyDecl) {
    if (foundAnyDecl)
      *foundAnyDecl = false;
    NamespaceDecl* cladNS =
        utils::LookupNSD(m_Sema, "clad", /*shouldExist=*/true);
    NamespaceDecl* customDerNS = utils::LookupNSD(
        m_Sema, "custom_derivatives", /*shouldExist=*/false, cladNS);
    if (!customDerNS)
      return false;
    if (request.Mode == DiffMode::unknown)
      return true;

    const Expr* callSite = request.CallContext;
    assert(callSite && "Called lookup without CallContext");

    const Decl* fnDecl = nullptr;
    // Check if the callSite is not associated with a shadow declaration.
    if (request.Mode == DiffMode::pushforward ||
        request.Mode == DiffMode::pullback ||
        request.Mode == DiffMode::vector_pushforward) {
      if (const auto* ME = dyn_cast<CXXMemberCallExpr>(callSite)) {
        fnDecl = ME->getMethodDecl();
      } else if (const auto* CE = dyn_cast<CallExpr>(callSite)) {
        const Expr* Callee = CE->getCallee()->IgnoreParenCasts();
        if (const auto* DRE = dyn_cast<DeclRefExpr>(Callee))
          fnDecl = DRE->getFoundDecl();
        else if (const auto* MemberE = dyn_cast<MemberExpr>(Callee))
          fnDecl = MemberE->getFoundDecl().getDecl();
      } else if (const auto* CtorExpr = dyn_cast<CXXConstructExpr>(callSite)) {
        fnDecl = CtorExpr->getConstructor();
      }
      // A synthesized request -- the pushforward of a hessian assembled from
      // vector products -- carries the clad::hessian call as its context. Its
      // callee is clad's own template, not the function being differentiated,
      // and must not anchor the namespace lookup.
      bool anchorsRequestFn = false;
      if (const auto* ND = dyn_cast_or_null<NamedDecl>(fnDecl)) {
        const Decl* underlying = ND->getUnderlyingDecl();
        if (const auto* FTD = dyn_cast<FunctionTemplateDecl>(underlying))
          underlying = FTD->getTemplatedDecl();
        if (const auto* UFD = dyn_cast<FunctionDecl>(underlying)) {
          const FunctionDecl* pattern =
              request.Function->getTemplateInstantiationPattern();
          anchorsRequestFn =
              UFD->getCanonicalDecl() == request.Function->getCanonicalDecl() ||
              (pattern &&
               UFD->getCanonicalDecl() == pattern->getCanonicalDecl());
        }
      }
      if (!anchorsRequestFn)
        fnDecl = request.Function;
    } else
      fnDecl = request.Function;
    assert(request.Mode != DiffMode::unknown &&
           "Called lookup without specified DiffMode");

    auto LookupOverload = [this, fnDecl, &request,
                           quiet = foundAnyDecl != nullptr](NamespaceDecl* NSD,
                                                            bool* foundDecl) {
      DeclContext* DC = NSD;
      if (isa<CXXMethodDecl>(request.Function))
        DC = utils::LookupNSD(m_Sema, "class_functions",
                              /*shouldExist=*/false, DC);
      else
        DC = utils::FindDeclContext(
            m_Sema, DC, utils::GetCustomDerivativeLookupContext(fnDecl));
      if (!DC)
        return static_cast<Expr*>(nullptr);
      return getOverloadExpr(m_Sema, DC, request, foundDecl, quiet);
    };

    // Look for the user overrides namespace nested inside custom_derivatives
    NamespaceDecl* overridesNS = utils::LookupNSD(
        m_Sema, "overrides", /*shouldExist=*/false, customDerNS);

    // clad::custom_derivatives::overrides (user overrides, higher priority).
    bool foundOverridesDecl = false;
    if (overridesNS) {
      if (Expr* overload = LookupOverload(overridesNS, &foundOverridesDecl)) {
        // Overload found. Mark the request as custom derivative overrides and
        // save the set of overloads to process later.
        request.CustomDerivative = overload;
        return true;
      }
      // Overrides declaration found but signature mismatch; do not fall back to
      // builtin.
      if (foundOverridesDecl) {
        if (foundAnyDecl)
          *foundAnyDecl = true;
        return false;
      }
    }

    // clad::custom_derivatives (builtins, fallback).
    if (Expr* overload = LookupOverload(customDerNS, foundAnyDecl)) {
      // Overload found. Mark the request as custom derivative and save
      // the set of overloads to process later.
      request.CustomDerivative = overload;
      return true;
    }

    return false;
  }

  bool DiffCollector::TraverseDecl(Decl* D) {
    const FunctionDecl* Enclosing = m_EnclosingFD;
    if (const auto* FD = dyn_cast_or_null<FunctionDecl>(D))
      Enclosing = FD;
    llvm::SaveAndRestore<const FunctionDecl*> Saved(m_EnclosingFD, Enclosing);
    return RecursiveASTVisitor::TraverseDecl(D);
  }

  /// Whether \p E calls a clad entry point. They are annotated with the first
  /// letter of the mode they ask for.
  static bool isCladEntryPointCall(const CallExpr* E) {
    const FunctionDecl* FD = E->getDirectCallee();
    if (!FD)
      return false;
    const auto* A = FD->getAttr<AnnotateAttr>();
    if (!A)
      return false;
    llvm::StringRef Mode = A->getAnnotation();
    return Mode == "D" || Mode == "G" || Mode == "H" || Mode == "J" ||
           Mode == "E" || Mode == "A";
  }

  /// Finds the first clad entry-point call in a statement.
  class CladCallFinder : public RecursiveASTVisitor<CladCallFinder> {
  public:
    const CallExpr* Found = nullptr;
    bool VisitCallExpr(CallExpr* E) {
      if (!isCladEntryPointCall(E))
        return true;
      Found = E;
      return false;
    }
  };

  /// Reports variables whose initialiser the compiler works out before clad
  /// is handed the declaration, so that clad never gets to put the derivative
  /// into the call.
  class ConstantInitChecker : public RecursiveASTVisitor<ConstantInitChecker> {
    Sema& m_Sema;
    const DiffInterval& m_Interval;

  public:
    ConstantInitChecker(Sema& S, const DiffInterval& Interval)
        : m_Sema(S), m_Interval(Interval) {}

    bool VisitVarDecl(VarDecl* VD) {
      // Only a variable the language requires to be initialised by a constant
      // expression is beyond help. An ordinary one is worked out again after
      // clad has rewritten the call, and comes out right.
      if (!VD->isConstexpr() && !VD->hasAttr<ConstInitAttr>())
        return true;
      Expr* Init = VD->getInit();
      if (!Init)
        return true;
      CladCallFinder Finder;
      Finder.TraverseStmt(Init);
      if (!Finder.Found)
        return true;
      // Say nothing where clad is switched off: DiffCollector skips such a
      // call, so the derivative is missing for that reason and not for the
      // one below. The same location the collector tests.
      if (!isInCladInterval(m_Sema.getSourceManager(), m_Interval,
                            Finder.Found->getEndLoc()))
        return true;
      utils::diag(m_Sema, DiagnosticsEngine::Warning,
                  Finder.Found->getBeginLoc(),
                  "clad cannot put the derivative into this call: the compiler "
                  "works out the initialiser of '%0' before clad is handed the "
                  "declaration")
          << VD->getName() << Finder.Found->getSourceRange();
      utils::diag(m_Sema, DiagnosticsEngine::Note, Finder.Found->getBeginLoc(),
                  "call clad from a constexpr function, keep the result in an "
                  "ordinary variable there, and evaluate that function here");
      return true;
    }
  };

  void DiagnoseConstantInitRequests(Sema& S, const DiffInterval& Interval,
                                    DeclGroupRef DGR) {
    ConstantInitChecker Checker(S, Interval);
    for (Decl* D : DGR)
      Checker.TraverseDecl(D);
  }

  bool DiffCollector::TraverseCUDAKernelCallExpr(CUDAKernelCallExpr* KCE) {
    return WalkUpFromCUDAKernelCallExpr(KCE) &&
           TraverseStmt(KCE->getCallee()) &&
           llvm::all_of(KCE->arguments(),
                        [this](Expr* arg) { return TraverseStmt(arg); });
  }

  bool DiffCollector::VisitCallExpr(CallExpr* E) {
    // Check if we should look into this.
    DiffRequest request;

    FunctionDecl* FD = E->getDirectCallee();
    if (!FD || utils::isNoOpDestructorCall(E))
      return true;

    bool nonDiff = false;
    bool hasNoMemoryInputForPointerOrRefReturn = false;
    // FIXME: We might want to support nested calls to differentiate/gradient
    // inside differentiated functions.
    if (!m_TopMostReq) {
      // FIXME: Generated code does not usually have valid source locations.
      // In that case we should ask the enclosing ast nodes for a source
      // location and check if it is within range.
      SourceLocation endLoc = E->getEndLoc();
      // We need to find our 'special' diff annotated such:
      // clad::differentiate(...) __attribute__((annotate("D")))
      // TODO: why not check for its name? clad::differentiate/gradient?
      if (!isCladEntryPointCall(E))
        return true;

      if (endLoc.isInvalid() || !isInInterval(endLoc)) {
        if (endLoc.isValid())
          utils::diag(m_Sema, DiagnosticsEngine::Warning, E->getBeginLoc(),
                      "clad differentiation call is disabled by "
                      "'#pragma clad OFF'");
        return true;
      }

      // A call to clad::differentiate or clad::gradient was not found.
      if (!findTargetFunction(request, E, m_Sema))
        return true;

      request.VerboseDiags = true;
      // The root of the differentiation request graph should update the
      // CladFunction object with the generated call.
      request.CallUpdateRequired = true;
      request.CallContext = E;
      request.ImmediateContext = m_EnclosingFD;

      if (ProcessInvocationArgs(m_Sema, endLoc, m_Options, FD, request))
        return true;

      // The Jacobian ABI has no return-derivative slot. Reject non-void
      // primals before scheduling or resolving custom derivatives.
      if (request.Mode == DiffMode::jacobian &&
          !request.Function->getReturnType()->isVoidType()) {
        const FunctionDecl* PrimalFD = request.Function;
        utils::diag(
            m_Sema, DiagnosticsEngine::Error,
            request.CallContext->getBeginLoc(),
            "jacobian mode currently requires function %0 to return void; "
            "provide differentiable outputs through pointer, reference, or "
            "array parameters")
            << PrimalFD;
        SourceLocation NoteLoc =
            PrimalFD->getReturnTypeSourceRange().getBegin();
        if (NoteLoc.isInvalid())
          NoteLoc = PrimalFD->getLocation();
        utils::diag(m_Sema, DiagnosticsEngine::Note, NoteLoc,
                    "%0 declared here with return type %1")
            << PrimalFD << PrimalFD->getReturnType();
        return true;
      }

      request.Args = E->getArg(1);
      request.UpdateDiffParamsInfo(m_Sema);

      // A void-returning function's derivative returns the tangent of the one
      // parameter it writes through. With several such parameters there is no
      // one tangent to return, and picking one would be a guess, so say so
      // rather than hand back a derivative whose result cannot be read.
      // Differentiating a wrapper that returns the wanted output remains the
      // way to ask for it.
      if (request.Mode == DiffMode::forward) {
        llvm::SmallVector<const ParmVarDecl*, 2> outputParams =
            request.getOutputParams();
        if (outputParams.size() > 1) {
          // Point at the differentiation that asked for this, not at the
          // function: nothing is wrong with the function, and it may live in
          // a header the user does not own. The parameters it writes through
          // get a note, so the reason is still reachable from the message.
          SourceLocation outLoc = request.Args->getBeginLoc();
          utils::diag(m_Sema, DiagnosticsEngine::Error, outLoc,
                      "attempted to differentiate '%0', which returns void and "
                      "writes through %1 parameters; forward mode returns a "
                      "single tangent, so differentiate a wrapper returning "
                      "the output you need")
              << request.Function->getNameAsString()
              << static_cast<unsigned>(outputParams.size()) << outLoc;
          for (const ParmVarDecl* PVD : outputParams)
            utils::diag(m_Sema, DiagnosticsEngine::Note, PVD->getLocation(),
                        "'%0' is written through here")
                << PVD->getNameAsString() << PVD->getLocation();
          return true;
        }
      }
      if (request.Mode == DiffMode::reverse && request.EnableVariedAnalysis &&
          request.Args)
        seedVariedDirection(request);

      if (request.Function->hasAttr<CUDAGlobalAttr>())
        for (size_t i = 0, e = request.Function->getNumParams(); i < e; ++i)
          request.CUDAGlobalArgsIndexes.push_back(i);
      m_TopMostReq = &request;
    } else {
      // A checked clone calls the checked clones of its callees: each is
      // planned, what it calls first, before the clone that calls it.
      if (m_TopMostReq->Mode == DiffMode::access_check) {
        const FunctionDecl* Callee = E->getDirectCallee();
        if (Callee &&
            Callee->getCanonicalDecl() !=
                m_TopMostReq->Function->getCanonicalDecl() &&
            isCheckableCallee(Callee, m_Sema.getSourceManager())) {
          DiffRequest Checked;
          Checked.Function = Callee;
          Checked.Mode = DiffMode::access_check;
          Checked.BaseFunctionName = utils::ComputeEffectiveFnName(Callee);
          Checked.VerboseDiags = false;
          llvm::SaveAndRestore<DiffRequest*> SavedParent(m_ParentReq, &Checked);
          TraverseFunctionDeclOnce(Checked);
          m_DiffRequestGraph.addNode(Checked, /*isSource=*/true);
        }
        return true;
      }
      // If the function contains annotation of non_differentiable, then Clad
      // should not produce any derivative expression for that function call,
      // and the function call in the primal should be used as it is.
      if (clad::utils::hasNonDifferentiableAttribute(E))
        nonDiff = true;

      // A call whose object is a marked non-differentiable type -- a stream
      // operation (`os << x`) or a std::streambuf method -- is opaque. Do not
      // schedule a derivative for it or recurse into its body; otherwise clad
      // descends into the whole non-differentiable I/O machinery
      // (sentry/streambuf/scope_guard/char_traits). The primal call is emitted
      // as-is in the derivative.
      if (clad::utils::callOperatesOnNonDifferentiableType(m_Sema, E))
        return true;

      // A byte copy of floating-point data is differentiated as the
      // element-wise copy it stands for.
      if (CallExpr* typed = utils::BuildTypedByteCopy(m_Sema, E))
        return VisitCallExpr(typed);
      if (diagnoseByteCopy(E))
        return true;

      request.VerboseDiags = false;
      request.inheritAnalysesFrom(*m_TopMostReq);
      request.EmitPortingHints = m_TopMostReq->EmitPortingHints;
      request.EnableErrorEstimation = m_TopMostReq->EnableErrorEstimation;
      request.CheckTBR = m_TopMostReq->CheckTBR;
      request.CheckAnalysisReasons = m_TopMostReq->CheckAnalysisReasons;
      request.CallContext = E;
      // Planned under a derivative planned after clad generated its function,
      // it is planned so too.
      request.Nested = m_TopMostReq->Nested;

      const auto* MD = dyn_cast<CXXMethodDecl>(FD);
      if (MD) {
        // Reverse mode differentiates a lambda's body where it is called. A
        // pushforward, even one a gradient uses, needs one planned for it.
        if (isLambdaCallOperator(MD) &&
            m_TopMostReq->Mode == DiffMode::reverse &&
            m_ParentReq->Mode != DiffMode::pushforward) {
          request.EnableVariedAnalysis = false;
          return true;
        }
        // Captured lambda pushforward is built directly
        if (isLambdaCallOperator(MD) && !MD->getParent()->field_empty() &&
            (m_TopMostReq->Mode == DiffMode::forward ||
             m_TopMostReq->Mode == DiffMode::vector_forward_mode))
          return true;
        const CXXRecordDecl* CD = MD->getParent();
        if (clad::utils::hasNonDifferentiableAttribute(CD))
          nonDiff = true;
      }

      QualType returnType = FD->getReturnType();
      bool hasPointerOrRefReturn = utils::isNonConstReferenceType(returnType) ||
                                   returnType->isPointerType();
      // Such a call moves a derivative through a global, whatever its
      // arguments.
      bool touchesGlobal = touchesActiveGlobal(E, FD);
      // Don't build propagators for calls that do not contribute in
      // differentiable way to the result.
      if (!(MD && MD->isInstance()) && !hasPointerOrRefReturn &&
          !touchesGlobal &&
          allArgumentsAreLiterals(E->arguments(), m_ParentReq))
        nonDiff = true;
      // In reverse mode, calls without memory parameters normally have no
      // adjoint destination for a pointer or reference return. Defer the final
      // decision for instance calls until custom derivatives are known because
      // their implicit object can carry the adjoint.
      hasNoMemoryInputForPointerOrRefReturn =
          !utils::hasMemoryTypeParams(FD) && hasPointerOrRefReturn &&
          m_TopMostReq->Mode == DiffMode::reverse;
      // Skip reverse-mode scheduling for integral-return helper calls that
      // cannot accumulate through memory arguments. Keep this narrow to avoid
      // suppressing diagnostics on variadic/non-helper calls.
      const bool HasPointerOrReferenceParam = std::any_of(
          FD->parameters().begin(), FD->parameters().end(),
          [](const ParmVarDecl* PVD) {
            QualType ParamType = PVD->getType();
            return ParamType->isPointerType() || ParamType->isReferenceType();
          });
      if (m_TopMostReq->Mode == DiffMode::reverse && !FD->isVariadic() &&
          HasPointerOrReferenceParam && !utils::hasMemoryTypeParams(FD) &&
          returnType->isIntegralOrEnumerationType())
        nonDiff = true;

      if (nonDiff && m_TopMostReq->Mode != DiffMode::reverse)
        return true;

      request.Function = FD;
      request.CallContext = E;
      // A pushforward has no way to hand an adjoint to a global.
      bool canUsePushforwardInRevMode =
          m_TopMostReq->Mode == DiffMode::reverse &&
          !request.EnableErrorEstimation && !touchesGlobal &&
          utils::canUsePushforwardInRevMode(FD, E);

      std::string FDName = FD->getNameAsString();
#if CLANG_VERSION_MAJOR < 16
      if (clang::AnalysisDeclContext::isInStdNamespace(FD) &&
          (FDName == "move" || FDName == "forward"))
        return true;
#endif
      // FIXME: hessians require second derivatives, i.e. apart from the
      // pushforward, we also need to schedule pushforward_pullback.
      if (m_ParentReq->CustomDerivative ||
          m_ParentReq->Mode == DiffMode::unknown)
        request.Mode = DiffMode::unknown;
      // A pushforward calls pushforwards, whatever the top-most request is: a
      // gradient differentiates a real function of one real argument through
      // its pushforward, and every callee of that pushforward needs one too.
      else if (m_TopMostReq->Mode == DiffMode::forward ||
               m_TopMostReq->Mode == DiffMode::hessian ||
               m_ParentReq->Mode == DiffMode::pushforward ||
               canUsePushforwardInRevMode)
        request.Mode = DiffMode::pushforward;
      else if (m_TopMostReq->Mode == DiffMode::reverse)
        request.Mode = DiffMode::pullback;
      else if (m_TopMostReq->Mode == DiffMode::vector_forward_mode ||
               m_TopMostReq->Mode == DiffMode::jacobian ||
               m_TopMostReq->Mode == DiffMode::vector_pushforward) {
        request.Mode = DiffMode::vector_pushforward;
      } else {
        assert(0 && "unexpected mode.");
        return true;
      }

      // FIXME: Use CLAD_ELIDABLE_REVERSE_FORW
      if (request.Mode == DiffMode::pullback &&
          (FDName == "cudaMemcpy" || FDName == "begin" || FDName == "end"))
        return true;

      if (request.Mode != DiffMode::pushforward &&
          request.Mode != DiffMode::vector_pushforward) {
        // CUDA device function call in global kernel gradient
        bool useCUDA = !m_TopMostReq->CUDAGlobalArgsIndexes.empty();
        bool droppedNoAdjoint = false;
        auto planParams = [&](DiffRequest& R, bool dropNoAdjoint) {
          R.DVI.clear();
          R.CUDAGlobalArgsIndexes.clear();
          for (size_t i = 0, e = FD->getNumParams(); i < e; ++i) {
            const auto* paramDecl = FD->getParamDecl(i);
            if (clad::utils::hasNonDifferentiableAttribute(paramDecl))
              continue;

            // Reverse mode asks for the pullback without a parameter it has
            // no adjoint to pass for. Plan that pullback, not one it never
            // calls.
            if (dropNoAdjoint &&
                passesNoAdjoint(E, i, *m_ParentReq, m_PlansGlobalAdjoints)) {
              droppedNoAdjoint = true;
              continue;
            }

            // If a parameter is non-differentiable, don't include
            // it in the DVI to avoid dynamic partial derivatives.
            const ParmVarDecl* PVD = nullptr;
            Expr* ArgE = E->getArg(i)->IgnoreParens()->IgnoreParenCasts();
            if (const auto* DRE = dyn_cast<DeclRefExpr>(ArgE))
              PVD = dyn_cast<ParmVarDecl>(DRE->getDecl());
            // The planner walks the function itself, so its parameters are
            // the ones in DVI: no name matching, which would take the tangent
            // `_d_x` of a pushforward for the adjoint of `x`.
            bool IsDifferentiableArg =
                !PVD || llvm::any_of(m_ParentReq->DVI,
                                     [PVD](const DiffInputVarInfo& dParam) {
                                       return isSameParam(dParam.param, PVD);
                                     });

            if (!utils::isArrayOrPointerType(paramDecl->getType()) ||
                IsDifferentiableArg)
              R.DVI.push_back(paramDecl);
            // FIXME: If we cannot deduce whether the argument is
            // differentiable, we should still add it to CUDAGlobalArgsIndexes.
            // i.e. remove `&& PVD`.
            // We know we should use atomic ops here
            if (useCUDA && PVD && IsDifferentiableArg)
              R.CUDAGlobalArgsIndexes.push_back(i);
          }
        };
        planParams(request, /*dropNoAdjoint=*/true);
        // A user's pullback takes every parameter. Where there is one, plan it,
        // and reverse mode passes a zero adjoint for what activity analysis
        // leaves without one: every call then uses the user's derivative. A
        // pullback whose signature is wrong is then reported against the one
        // the user has to write.
        if (droppedNoAdjoint) {
          DiffRequest full = request;
          planParams(full, /*dropNoAdjoint=*/false);
          full.BaseFunctionName = utils::ComputeEffectiveFnName(FD);
          bool declared = false;
          if (LookupCustomDerivativeDecl(full, &declared) || declared)
            planParams(request, /*dropNoAdjoint=*/false);
        }
      }

      // Warn if we find pullbacks.
      if (canUsePushforwardInRevMode &&
          m_TopMostReq->Mode == DiffMode::reverse) {
        DiffRequest R = request;
        R.BaseFunctionName = utils::ComputeEffectiveFnName(R.Function);
        R.Mode = DiffMode::pullback;
        // The request was planned as a pushforward and names no parameters,
        // which asks for a pullback without the adjoint of the argument. Look
        // first for the one a user writes, which takes it: otherwise a pullback
        // that is merely unused is reported as one with the wrong signature,
        // an error. Then for one without the adjoint, which is as unused, and
        // report what matches neither against the pullback a user has to write.
        DiffRequest Full = R;
        Full.DVI.clear();
        for (const ParmVarDecl* PVD : Full.Function->parameters())
          if (!utils::hasNonDifferentiableAttribute(PVD))
            Full.DVI.push_back(PVD);
        bool declared = false;
        bool found = false;
        if (LookupCustomDerivativeDecl(Full, &declared)) {
          R = Full;
          found = true;
        } else if (declared) {
          found = LookupCustomDerivativeDecl(R, &declared);
          if (!found)
            LookupCustomDerivativeDecl(Full);
        }
        if (found) {
          utils::diag(
              m_Sema, DiagnosticsEngine::Warning, R.CallContext->getBeginLoc(),
              "unused function '%0_pullback'; '%0' is a real-domain, "
              "single-argument function and only pushforward is required")
              << R.Function->getName() << R.CallContext->getSourceRange();
          // Collect the unused decls.
          llvm::SmallVector<const NamedDecl*, 2> UnusedDecls;
          if (const auto* OvE = dyn_cast<OverloadExpr>(R.CustomDerivative)) {
            UnusedDecls.append(OvE->decls_begin(), OvE->decls_end());
          } else {
            const auto* DRE = cast<DeclRefExpr>(R.CustomDerivative);
            const auto* UnusedD = cast<FunctionDecl>(DRE->getDecl());
            UnusedDecls.push_back(UnusedD);
          }
          unsigned noteId = m_Sema.Diags.getCustomDiagID(
              DiagnosticsEngine::Note, "%0 is unused");
          for (const NamedDecl* UnusedD : UnusedDecls) {
            SourceLocation L = UnusedD->getLocation();
            m_Sema.Diag(L, noteId) << UnusedD << L;
          }
        }
      }
    }

    if (request.BaseFunctionName.empty())
      request.BaseFunctionName =
          utils::ComputeEffectiveFnName(request.Function);

    // FIXME: Here we copy all varied declarations down to the pullback, has to
    // be removed once AA and TBR are completely reworked, with better
    // branch-merging.
    if (m_ParentReq)
      for (const auto& decl : m_ParentReq->getVariedDecls())
        request.addVariedDecl(decl);

    llvm::SaveAndRestore<DiffRequest*> Saved(m_ParentReq, &request);
    if (request.Function->getDefinition())
      request.Function = request.Function->getDefinition();
    // TBR may run below, before the request is processed.
    request.addLoopCheckpoints(m_CheckpointPragmas);

    // Functions with side-effects require TBR.
    bool isNonConstMethod = false;
    if (const auto* MD = dyn_cast<CXXMethodDecl>(FD))
      isNonConstMethod = MD && MD->isInstance() && !MD->isConst();
    else if (const auto* OCE = dyn_cast<CXXOperatorCallExpr>(E))
      isNonConstMethod =
          utils::isNonConstReferenceType(OCE->getArg(0)->getType());
    bool requestTBR =
        request.EnableTBRAnalysis &&
        (request.Mode == DiffMode::pullback || isNonConstMethod) &&
        utils::hasMemoryTypeParams(request.Function) && request->isDefined() &&
        E->getDirectCallee();
    bool shouldUseRestoreTracker =
        utils::shouldUseRestoreTracker(request.Function);
    // Literal-only calls like log(2) are non-differentiable, so their
    // pushforward is never called. Builtin pushforwards use floating-point
    // types, so log<int> reports a type mismatch.
    bool hasCustomPullback =
        (!nonDiff || request.Mode != DiffMode::pushforward) &&
        LookupCustomDerivativeDecl(request);
    // A function of values with no body, as sqrt, that a reverse sweep calls
    // the pushforward of: the pushforward reads every argument, and the
    // reverse needs each of them. Said as what TBR takes the call to read,
    // which it would otherwise assume without knowing.
    if (request.Mode == DiffMode::pushforward && !request->isDefined() &&
        request.EnableTBRAnalysis && E->getNumArgs())
      if (DiffRequest* Parent = Saved.get())
        if ((Parent->Mode == DiffMode::reverse ||
             Parent->Mode == DiffMode::pullback) &&
            llvm::none_of(FD->parameters(), [](const ParmVarDecl* P) {
              return P->getType()->isPointerType() ||
                     P->getType()->isReferenceType();
            })) {
          ParamSet All(FD->param_begin(), FD->param_end());
          Parent->addFunctionUsedParams(FD, All);
        }
    // Share one request between early classification and final scheduling.
    DiffRequest forwPassRequest;
    if (request.Mode == DiffMode::pullback)
      forwPassRequest = forwPassRequestFor(request);

    if (hasNoMemoryInputForPointerOrRefReturn) {
      const auto* calledMethod = dyn_cast<CXXMethodDecl>(FD);
      bool isRefReturningInstanceCall =
          request.Mode == DiffMode::pullback && calledMethod &&
          calledMethod->isInstance() &&
          utils::isNonConstReferenceType(request->getReturnType());
      bool hasCustomReverseForw = false;
      if (isRefReturningInstanceCall)
        hasCustomReverseForw = LookupCustomDerivativeDecl(forwPassRequest);

      // A reverse_forw still needs a matching pullback. Preserve the existing
      // forward-only contract only when a custom reverse_forw has no custom
      // pullback, as with smart-pointer and reference-wrapper helpers.
      if (!isRefReturningInstanceCall ||
          (hasCustomReverseForw && !hasCustomPullback))
        nonDiff = true;
    }

    // Whether a hessian is built from reverse passes over the first-order
    // derivatives planned below.
    bool hasReversePasses = false;
    // Enzyme differentiates the emitted IR, so the only thing clad produces
    // for such a request is the __enzyme_autodiff call. Analysing the body and
    // recursing into the call graph would schedule pullbacks nothing consumes,
    // and would fail on callees clad cannot differentiate but Enzyme can. The
    // request itself is still scheduled below.
    if (!request.use_enzyme &&
        (!(hasCustomPullback || nonDiff) || requestTBR)) {
      clang::CFG::BuildOptions Options;
      std::unique_ptr<AnalysisDeclContext> AnalysisDC =
          std::make_unique<AnalysisDeclContext>(
              /*AnalysisDeclContextManager=*/nullptr, request.Function,
              Options);

      if (needsCallActivity(request)) {
        seedVariedDirection(request);
        runVariedAnalysis(request, AnalysisDC.get());
      } else if (request.EnableVariedAnalysis && request->isDefined()) {
        // The opt-in analysis; requests it seeds are seeded by the collector.
        runVariedAnalysis(request, AnalysisDC.get());
      } else if (request.EnableVariedAnalysis) {
        // A function clad defines itself, such as a derivative asked for
        // elsewhere, has no body yet to find what varies in: leave it all
        // varied, as without the analysis.
        request.EnableVariedAnalysis = false;
      }

      if (m_TopMostReq->EnableUsefulAnalysis && request->isDefined()) {
        TimedAnalysisRegion R("UA " + request.BaseFunctionName);
        UsefulAnalyzer analyzer(AnalysisDC.get(), request.getUsefulDecls(),
                                &request);
        analyzer.Analyze(request.Function);
      } else if (m_TopMostReq->EnableUsefulAnalysis) {
        // As for varied analysis: no body yet, nothing to find useful in.
        request.EnableUsefulAnalysis = false;
      }

      m_AllAnalysisDC.push_back(std::move(AnalysisDC));
      request.m_AnalysisDC = m_AllAnalysisDC.back().get();
      noteElementAccesses(request);

      //  Recurse into call graph. With a custom derivative the body is walked
      // for TBR alone and never differentiated.
      llvm::SaveAndRestore<bool> SavedReplaced(m_BodyIsReplaced,
                                               hasCustomPullback || nonDiff);
      TraverseFunctionDeclOnce(request);
      crossCheckAccess(request);

      if (requestTBR) {
        TimedAnalysisRegion R("TBR " + request.BaseFunctionName);
        analyzeTBR(request, FD);
        if (request.getModifiedParams()[FD].empty())
          shouldUseRestoreTracker = false;
      }

      if (request.Mode == DiffMode::hessian ||
          request.Mode == DiffMode::hessian_diagonal) {
        // A hessian assembled from hessian-vector products needs one
        // pushforward of the function, whose direction is a run-time
        // argument. Schedule it here so that it is derived, and not merely
        // declared, by the time HessianModeVisitor asks for its pullback: a
        // pullback of a function whose body does not exist yet comes out
        // empty. The decision is recorded on the request: the visitor
        // consumes it and does not decide again, so the two sides cannot
        // disagree.
        request.UseHessianVectorProducts =
            request.Mode == DiffMode::hessian &&
            utils::canUseHessianVectorProducts(request.Function);

        // A pointer parameter outside the requested set would get a null
        // tangent, which forward mode only reads as zero through a const
        // pointee. Derive per direction instead, which diagnoses the
        // dependent non-const pointer rather than dereferencing null at run
        // time.
        if (request.UseHessianVectorProducts && request.Args)
          for (const ParmVarDecl* PVD : request.Function->parameters()) {
            QualType T = PVD->getType();
            if (!utils::isArrayOrPointerType(T) ||
                utils::GetValueType(T).isConstQualified())
              continue;
            bool requested = std::any_of(request.DVI.begin(), request.DVI.end(),
                                         [PVD](const DiffInputVarInfo& dVar) {
                                           return dVar.param == PVD;
                                         });
            if (!requested) {
              request.UseHessianVectorProducts = false;
              break;
            }
          }

        // Build the per-direction forward requests up front: deriving per
        // direction consumes them, and the vector-product scheme must first
        // know that none of them resolves to a custom forward derivative,
        // which only the per-direction scheme honors.
        llvm::SmallVector<DiffRequest, 8> forwRequests;
        bool hasCustomForwardDerivative = false;
        request.forEachHessianDirection(m_Sema, [&](DiffRequest& forwRequest,
                                                    bool FirstRow) {
          // Every row of an array parameter seeds the same VarDecl, so the
          // first row's analysis holds for all of them.
          if (FirstRow)
            analyzeDirection(forwRequest, request.m_AnalysisDC);
          // The request is reused across directions and the lookup only
          // writes on success; without this reset a direction with a
          // custom derivative leaks it into every direction after it.
          forwRequest.CustomDerivative = nullptr;
          hasCustomForwardDerivative |= LookupCustomDerivativeDecl(forwRequest);
          forwRequests.push_back(forwRequest);
        });
        if (hasCustomForwardDerivative)
          request.UseHessianVectorProducts = false;

        if (request.UseHessianVectorProducts) {
          DiffRequest pushforwardRequest =
              request.pushforwardRequestForHessian(m_Sema);
          // A custom pushforward is free to take any signature, and the
          // wrapper builds its calls by position; derive per direction
          // instead.
          if (LookupCustomDerivativeDecl(pushforwardRequest)) {
            request.UseHessianVectorProducts = false;
          } else {
            m_DiffRequestGraph.addNode(pushforwardRequest, /*isSource=*/true);
            hasReversePasses = true;
          }
        }

        if (!request.UseHessianVectorProducts) {
          for (DiffRequest& fr : forwRequests)
            m_DiffRequestGraph.addNode(fr, /*isSource=*/true);
          // A diagonal has no reverse passes, but its second derivatives are
          // planned only once the first exist: it waits for them all the same.
          hasReversePasses = true;
        }
      }
    }

    if (request.Mode == DiffMode::pullback) {
      // TBR can prove that no state needs restoring, so refresh this before
      // scheduling the request.
      forwPassRequest.UseRestoreTracker = shouldUseRestoreTracker;
      QualType returnType = request->getReturnType();
      bool hasCustomReverseForw = LookupCustomDerivativeDecl(forwPassRequest);

      if (hasCustomReverseForw ||
          (!hasCustomPullback &&
           (utils::returnsAdjoint(returnType) || shouldUseRestoreTracker ||
            utils::allocatesIntoRecordParam(request.Function)))) {
        if (forwPassRequest.UseRestoreTracker && !hasCustomReverseForw &&
            request.EnableAccessAnalysis && Saved.get()) {
          TrackerSite Site{request.Function, E, Saved.get()->Function,
                           Saved.get()->Mode};
          if (llvm::none_of(m_TrackerSites, [&](const TrackerSite& T) {
                return T.Callee == Site.Callee && T.Call == Site.Call &&
                       T.Caller == Site.Caller &&
                       T.CallerMode == Site.CallerMode;
              }))
            m_TrackerSites.push_back(Site);
        }
        m_DiffRequestGraph.addNode(forwPassRequest, /*isSource=*/true);
      }
      if (!nonDiff && Saved.get() && isReplayableCall(request, forwPassRequest))
        Saved.get()->ReplayableCalls.insert(E);
      // A custom pullback without a custom reverse_forw does not restore the
      // memory the call wrote.
      if (!nonDiff && Saved.get() && hasCustomPullback && !hasCustomReverseForw)
        Saved.get()->NonReplayingCalls.insert(E);
    }

    // The call, the stores around it and its pullback each use an argument.
    // One that writes something is evaluated once: record its writes for the
    // caller, and say so where reverse mode cannot keep it from before them.
    if (!nonDiff && Saved.get() &&
        (Saved.get()->Mode == DiffMode::reverse ||
         Saved.get()->Mode == DiffMode::pullback ||
         Saved.get()->Mode == DiffMode::jacobian)) {
      const FunctionDecl* Callee = request.Function;
      std::size_t skip =
          isa<CXXOperatorCallExpr>(E) && isa<CXXMethodDecl>(Callee);
      for (std::size_t i = skip, e = E->getNumArgs();
           i < e && i - skip < Callee->getNumParams(); ++i) {
        const Expr* Arg = E->getArg(i);
        llvm::SmallVector<const Expr*, 2> Writes = writesIn(Arg);
        if (Writes.empty())
          continue;
        QualType T = Callee->getParamDecl(i - skip)->getType();
        if (T->isReferenceType() && Arg->isGLValue() && writesOnlyIndices(Arg))
          Saved.get()->ArgWrites[Arg] = std::move(Writes);
        else if (!T->isReferenceType() && Arg->getType()->isScalarType())
          Saved.get()->ArgWrites[Arg] = {};
        else
          utils::diag(m_Sema, DiagnosticsEngine::Warning, Arg->getBeginLoc(),
                      "clad evaluates this argument more than once, and "
                      "repeats what it writes each time")
              << Arg->getSourceRange();
      }
    }

    // The pullback replays the globals the call assigns: the caller puts them
    // back around it, in the order they are declared. Only those something
    // reads: the callee, or the caller. A custom pullback replays nothing.
    if (!nonDiff && !hasCustomPullback && request.Mode == DiffMode::pullback &&
        Saved.get()) {
      const GlobalAccess& Callee = getReachableGlobalAccess(request.Function);
      const GlobalAccess& Caller =
          getReachableGlobalAccess(Saved.get()->Function);
      std::vector<const VarDecl*> Globals;
      for (const VarDecl* VD : Callee.AnyWrites)
        if (Callee.AnyReads.count(VD) || Caller.AnyReads.count(VD))
          Globals.push_back(VD);
      llvm::sort(Globals, [](const VarDecl* L, const VarDecl* R) {
        return L->getLocation() < R->getLocation();
      });
      if (!Globals.empty())
        Saved.get()->CalleeGlobalWrites[E] = std::move(Globals);
    }

    if (!nonDiff && request.Mode != DiffMode::unknown) {
      // A custom derivative defined in another translation unit has its
      // derivative declared here, to be defined along with it.
      if (!request->isDefined() && isCustomDerivativeDecl(request.Function))
        request.DeclarationOnly = true;
      // A request equal to one planned for another call shares its
      // derivative, which has to be right for this call too.
      std::pair<DiffRequest*, bool> Planned =
          m_DiffRequestGraph.findNode(request);
      if (Planned.first && !Planned.second)
        Planned.first->mergeAnalyses(request);
      // A hessian waits for its reverse passes, which an entry after its
      // first-order derivatives plans once they exist. A derivative declared
      // in the source is planned by an entry too, once clad has defined it.
      bool definedLater = request.CallUpdateRequired && !request->isDefined();
      DiffRequest entry = request;
      entry.DefersPlanning = true;
      if ((hasReversePasses || definedLater) &&
          !m_DiffRequestGraph.addNode(entry, /*isSource=*/true).first) {
        if (hasReversePasses)
          m_DiffRequestGraph.addEdge(entry, request);
      } else {
        m_DiffRequestGraph.addNode(request, /*isSource=*/true);
      }
    }

    if (m_IsTraversingTopLevelDecl) {
      m_TopMostReq = nullptr;
      m_Traversed.clear();
    }

    return true;
  }

  bool DiffCollector::diagnoseByteCopy(const CallExpr* E) {
    QualType copied = utils::GetByteCopiedFloatingType(E);
    if (copied.isNull() || !m_ParentReq || m_BodyIsReplaced)
      return false;
    // A defaulted assignment copies an array member this way; point at the
    // assignment that called it.
    const auto* MD = dyn_cast<CXXMethodDecl>(m_ParentReq->Function);
    bool defaultedAssign =
        MD && MD->isDefaulted() &&
        (MD->isCopyAssignmentOperator() || MD->isMoveAssignmentOperator());
    const Expr* site = defaultedAssign && m_ParentReq->CallContext
                           ? m_ParentReq->CallContext
                           : E;
    SourceLocation L = site->getBeginLoc();
    if (defaultedAssign) {
      DiffMode mode = m_ParentReq->Mode;
      bool forward = mode == DiffMode::forward ||
                     mode == DiffMode::pushforward ||
                     mode == DiffMode::vector_forward_mode ||
                     mode == DiffMode::vector_pushforward;
      utils::diag(m_Sema, DiagnosticsEngine::Error, L,
                  "cannot differentiate the defaulted %select{copy|move}0 "
                  "assignment of %1: it copies %2 with %3, which has no "
                  "derivative")
          << MD->isMoveAssignmentOperator() << MD->getParent() << copied
          << E->getDirectCallee();
      utils::diag(m_Sema, DiagnosticsEngine::Note, L,
                  "provide custom %select{'operator_equal_reverse_forw' and "
                  "'operator_equal_pullback'|'operator_equal_pushforward'}0 "
                  "for %1")
          << forward << MD->getParent();
      return true;
    }
    utils::diag(m_Sema, DiagnosticsEngine::Error, L,
                "cannot differentiate %0 copying %1, which holds "
                "floating-point values; its derivative would be zero")
        << E->getDirectCallee() << copied;
    utils::diag(m_Sema, DiagnosticsEngine::Note, L,
                "copy the values with assignments, which clad can "
                "differentiate");
    return true;
  }

  bool DiffCollector::VisitBinaryOperator(BinaryOperator* BO) {
    // Runs while TraverseFunctionDeclOnce walks a request's body, with
    // m_ParentReq pointing at that request (still local, added to the graph
    // only after the walk) -- so this eagerly records into the very request
    // reverse mode will consume. Outside a request body m_ParentReq is null.
    if (m_ParentReq && BO->getOpcode() == BO_Assign)
      if (const VarDecl* p = DiffRequest::AllocCallInfo::recognize(BO->getRHS())
                                 .getInPlaceReallocPtr(BO->getLHS()))
        m_ParentReq->InPlaceReallocPtrs.insert(p);
    return true;
  }

  /// Whether reverse mode can carry a derivative through a global of type
  /// \p T: a floating-point scalar, or a plain struct made only of those.
  /// Pointers, references and integers (counters, flags) cannot, and neither
  /// can an array yet: reverse mode does not compile a global array's adjoint.
  static bool isFloatingAggregate(QualType T) {
    T = T.getCanonicalType();
    if (T->isRealFloatingType())
      return true;
    if (const auto* RD = T->getAsCXXRecordDecl()) {
      if (!RD->hasDefinition() || !RD->isAggregate() || RD->getNumBases())
        return false;
      return !RD->field_empty() &&
             std::all_of(RD->field_begin(), RD->field_end(),
                         [](const FieldDecl* F) {
                           return isFloatingAggregate(F->getType());
                         });
    }
    return false;
  }

  /// The parameters of \p FD whose memory a call can change for its caller,
  /// from the access layer, in the form TBR's modified set takes: a pointer
  /// or reference whose pointee is written, a parameter through whose stored
  /// pointers memory is written, and null for a write to the object.
  static ParamSet layerModifiedParams(const FunctionDecl* FD) {
    ParamSet Out;
    const FunctionDecl* Def = FD->getDefinition();
    if (!Def || !Def->hasBody())
      return Out;
    const AccessSummary& S =
        AccessAnalysis::forContext(Def->getASTContext()).get(Def);
    for (unsigned I = 0, E = Def->getNumParams(); I != E; ++I) {
      const ParmVarDecl* P = Def->getParamDecl(I);
      QualType T = P->getType();
      bool Written = false;
      if (T->isPointerType() || T->isReferenceType())
        Written = !S.pointee(S.Write, P).Empty ||
                  S.Write.count(Loc{Loc::Pointee, P, /*Elems=*/true});
      if (!T->isArithmeticType())
        Written = Written || S.Write.count(Loc{Loc::Reach, P});
      if (Written)
        Out.insert(FD->getParamDecl(I));
    }
    // An unattributed write is already spread over the parameters' pointees
    // and what they reach: what a caller can see of it.
    if (S.Recursive || S.Write.count(Loc{Loc::Pointee, nullptr}) ||
        S.Write.count(Loc{Loc::Reach, nullptr}))
      Out.insert(nullptr);
    return Out;
  }

  void DiffCollector::crossCheckAccess(const DiffRequest& R) {
    if (!llvm::sys::fs::exists("/tmp/clad-access-check.on"))
      return;
    const FunctionDecl* Def =
        R.Function ? R.Function->getDefinition() : nullptr;
    if (!Def || !Def->hasBody() || isLambdaCallOperator(Def) ||
        Def->isDependentContext() || !m_AccessChecked.insert(Def).second)
      return;
    std::error_code EC;
    llvm::raw_fd_ostream OS("/tmp/clad-access-check.log", EC,
                            llvm::sys::fs::OF_Append);
    if (EC)
      return;
    const AccessSummary& S = m_Access->get(Def);
    std::string Name = Def->getQualifiedNameAsString();
    std::string Where = Def->getLocation().printToString(
        Def->getASTContext().getSourceManager());
    auto report = [&](llvm::StringRef Kind, llvm::StringRef What) {
      OS << "CHECK " << Kind << " fn=" << Name << " at=" << Where << " " << What
         << "\n";
    };

    // 4. Call edges.
    for (const CallSite& CS : S.Calls) {
      if (!CS.Callee)
        continue;
      std::string Callee = CS.Callee->getQualifiedNameAsString();
      bool State = m_Access->callNeedsState(CS);
      bool Dead = m_Access->callIsDead(CS);
      report("CALL", "callee=" + Callee +
                         " needs-state=" + (State ? "yes" : "no") +
                         " dead=" + (Dead ? "yes" : "no") +
                         " writes=" + std::to_string(CS.Writes.size()));
    }
    if (llvm::sys::fs::exists("/tmp/clad-access-dump.on")) {
      OS << "SUMMARY fn=" << Name << "\n";
      S.print(OS);
    }
  }

  /// A global the analyses track: a non-const floating-point aggregate.
  static bool isTrackedGlobal(const VarDecl* VD) {
    return VD->isFileVarDecl() && !VD->getType().isConstQualified() &&
           isFloatingAggregate(VD->getType());
  }
  /// A global the caller can copy aside and assign back: not an array, an
  /// atomic, or memory that lives on a device.
  static bool isCopyableGlobal(const VarDecl* VD) {
    return (VD->isFileVarDecl() || VD->isStaticDataMember()) &&
           !VD->getType().isConstQualified() && !VD->getType()->isArrayType() &&
           VD->getType().isTriviallyCopyableType(VD->getASTContext()) &&
           !VD->hasAttr<CUDADeviceAttr>() && !VD->hasAttr<CUDASharedAttr>() &&
           !VD->hasAttr<CUDAConstantAttr>();
  }
  /// A global pointer or reference that may alias a tracked global.
  static bool isIndirectGlobal(const VarDecl* VD) {
    return VD->isFileVarDecl() &&
           (VD->getType()->isPointerType() ||
            VD->getType()->isReferenceType()) &&
           VD->getType()->getPointeeType()->isRealFloatingType();
  }

  /// Sorts the globals of an access summary into the sets of a
  /// GlobalAccess.
  template <typename Access>
  static void sortGlobals(const std::set<const VarDecl*>& Reads,
                          const std::set<const VarDecl*>& Writes, Access& A) {
    for (const VarDecl* VD : Writes) {
      if (isTrackedGlobal(VD))
        A.Writes.insert(VD);
      if (isCopyableGlobal(VD))
        A.AnyWrites.insert(VD);
    }
    for (const VarDecl* VD : Reads) {
      if (isTrackedGlobal(VD))
        A.Reads.insert(VD);
      if (isCopyableGlobal(VD))
        A.AnyReads.insert(VD);
      if (isIndirectGlobal(VD))
        A.IndirectReads.insert(VD);
    }
  }

  /// The globals \p FD reads and writes, sorted into an \p Access, and its
  /// callees: those of its own body, or with \p Reachable those of the
  /// functions it calls too, which the access summary already includes.
  template <typename Access>
  static Access collectGlobalAccess(const FunctionDecl* FD, bool Reachable) {
    Access A;
    if (const FunctionDecl* Def = FD->getDefinition()) {
      const AccessSummary& S =
          AccessAnalysis::forContext(Def->getASTContext()).get(Def);
      if (Reachable)
        sortGlobals(S.GlobalReads, S.GlobalWrites, A);
      else
        sortGlobals(S.OwnGlobalReads, S.OwnGlobalWrites, A);
      A.Callees = S.Callees;
    }
    return A;
  }

  const DiffCollector::GlobalAccess&
  DiffCollector::getGlobalAccess(const FunctionDecl* FD) {
    auto found = m_GlobalAccess.find(FD);
    if (found != m_GlobalAccess.end())
      return found->second;
    return m_GlobalAccess[FD] =
               collectGlobalAccess<GlobalAccess>(FD, /*Reachable=*/false);
  }

  const DiffCollector::GlobalAccess&
  DiffCollector::getReachableGlobalAccess(const FunctionDecl* Callee) {
    auto found = m_ReachableGlobalAccess.find(Callee);
    if (found != m_ReachableGlobalAccess.end())
      return found->second;
    return m_ReachableGlobalAccess[Callee] =
               collectGlobalAccess<GlobalAccess>(Callee, /*Reachable=*/true);
  }

  bool DiffCollector::touchesActiveGlobal(const Expr* E,
                                          const FunctionDecl* Callee) {
    // Only reverse mode gives a global an adjoint; see VisitDeclRefExpr.
    if (!m_TopMostReq || !m_ParentReq ||
        (m_ParentReq->Mode != DiffMode::reverse &&
         m_ParentReq->Mode != DiffMode::pullback))
      return false;
    // A global is active when the differentiated function, anything it
    // calls, or the caller assigns it, as in `set_g(x); return read_g();`.
    const GlobalAccess& Top = getReachableGlobalAccess(m_TopMostReq->Function);
    const GlobalAccess& Parent = getGlobalAccess(m_ParentReq->Function);
    auto isActive = [&](const VarDecl* VD) {
      return Top.Writes.count(VD) || Parent.Writes.count(VD);
    };
    auto isReadByCaller = [&](const VarDecl* VD) {
      return Top.Reads.count(VD) || Parent.Reads.count(VD);
    };
    // A callee assigning a global the caller reads sends, or kills, the
    // derivative the caller reads.
    const GlobalAccess& Callees = getReachableGlobalAccess(Callee);
    if (std::any_of(Callees.Reads.begin(), Callees.Reads.end(), isActive) ||
        std::any_of(Callees.Writes.begin(), Callees.Writes.end(),
                    isReadByCaller)) {
      m_ParentReq->ActiveGlobalCalls.insert(E);
      return true;
    }

    // A global pointer or reference may alias an active global.
    if (!Callees.IndirectReads.empty() &&
        (!Top.Writes.empty() || !Parent.Writes.empty()))
      utils::diag(m_Sema, DiagnosticsEngine::Warning, E->getBeginLoc(),
                  "%0 reads the global %1 through a pointer or reference; "
                  "clad does not differentiate through it")
          << Callee << *Callees.IndirectReads.begin();
    return false;
  }

  bool DiffCollector::VisitDeclRefExpr(DeclRefExpr* DRE) {
    // m_TopMostReq is dereferenced below; it is null outside a request.
    if (!m_ParentReq || !m_TopMostReq || !m_PlansGlobalAdjoints)
      return true;
    // FIXME: Add support for globals in other modes.
    if (m_ParentReq->Mode != DiffMode::reverse &&
        m_ParentReq->Mode != DiffMode::pullback)
      return true;

    // FIXME: In some cases, custom overloads are not found by DiffPlanner and
    // clad starts traversing builtin functions. This leads to some unnecessary
    // global adjoints being built and produces warnings in files where it's
    // impossible to expect them by tests. Because of this, global adjoints
    // are only created in the same file as the differentiated function for now.
    const clang::SourceManager& SM = m_Sema.getASTContext().getSourceManager();
    SourceLocation parentLoc = (*m_ParentReq)->getLocation();
    SourceLocation topMostLoc = (*m_TopMostReq)->getLocation();
    if (SM.getFileID(parentLoc) != SM.getFileID(topMostLoc))
      return true;

    if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
      if (VD->isFileVarDecl() && !VD->getType().isConstQualified()) {
        DiffRequest request;
        request.DeclarationOnly = true;
        request.Global = VD;
        m_DiffRequestGraph.addNode(request, /*isSource=*/true);
      }
    }
    return true;
  }

  bool DiffCollector::VisitCXXConstructExpr(CXXConstructExpr* E) {
    // Don't visit CXXConstructExpr in outside differentiated functions.
    if (!m_TopMostReq)
      return true;

    // FIXME: add support for the forward mode
    if ((m_ParentReq->Mode != DiffMode::reverse) &&
        (m_ParentReq->Mode != DiffMode::pullback))
      return true;

    // FIXME: This only happens to perform nested TBR.
    // Constructors are not yet suported
    if (m_ParentReq->CustomDerivative)
      return true;

    CXXConstructorDecl* CD = E->getConstructor();
    DiffRequest forwPassRequest;
    forwPassRequest.Function = CD;
    forwPassRequest.BaseFunctionName = "constructor";
    forwPassRequest.Mode = DiffMode::reverse_mode_forward_pass;
    forwPassRequest.CallContext = E;
    forwPassRequest.EmitPortingHints = m_TopMostReq->EmitPortingHints;
    forwPassRequest.EnableLoopAnalysis = m_TopMostReq->EnableLoopAnalysis;
    QualType recordTy = CD->getThisType()->getPointeeType();
    bool elideRevForw =
        utils::constructorReverseForwIsElidable(CD, m_Sema.getASTContext());
    // Cloning the body of a non-differentiable constructor yields an ill-formed
    // reverse-forward propagator: e.g. std::string's char-pointer constructor
    // (reached through a Kokkos::View label) delegates to a private member
    // (this->__init(...)), but the propagator is a static function with no
    // `this`, so CodeGen crashes. Build a propagator for a marked type only
    // when the user supplied a custom derivative, never by cloning the library
    // body.
    bool cloneBodyUnsafe =
        utils::isNonDifferentiableType(m_Sema, CD->getParent());
    bool hasCustomRevForw = LookupCustomDerivativeDecl(forwPassRequest);
    if (hasCustomRevForw || (!elideRevForw && !cloneBodyUnsafe)) {
      // A reverse_forw clad clones builds the bases and members in place,
      // each with the reverse_forw of its constructor where it cannot be
      // elided either. Requests run in the order they are added, so those go
      // first, the innermost first.
      llvm::SmallVector<DiffRequest, 4> Subs;
      llvm::SmallVector<const CXXConstructorDecl*, 4> Worklist;
      if (!hasCustomRevForw)
        Worklist.push_back(CD);
      llvm::SmallPtrSet<const CXXConstructorDecl*, 4> Seen{CD};
      while (!Worklist.empty()) {
        const CXXConstructorDecl* Ctor = Worklist.pop_back_val();
        for (const CXXCtorInitializer* Init : Ctor->inits()) {
          const auto* InitCE = dyn_cast_or_null<CXXConstructExpr>(
              Init->getInit() ? Init->getInit()->IgnoreImplicit() : nullptr);
          const CXXConstructorDecl* Sub =
              InitCE ? InitCE->getConstructor() : nullptr;
          if (!Sub || !Seen.insert(Sub).second ||
              utils::constructorReverseForwIsElidable(Sub,
                                                      m_Sema.getASTContext()) ||
              utils::isNonDifferentiableType(m_Sema, Sub->getParent()))
            continue;
          DiffRequest SubReq = forwPassRequest;
          SubReq.Function = Sub;
          // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
          SubReq.CallContext = const_cast<CXXConstructExpr*>(InitCE);
          // A custom one is called as it is; it builds nothing more.
          if (LookupCustomDerivativeDecl(SubReq))
            continue;
          Subs.push_back(SubReq);
          Worklist.push_back(Sub);
        }
      }
      for (const DiffRequest& SubReq : llvm::reverse(Subs))
        m_DiffRequestGraph.addNode(SubReq, /*isSource=*/true);
      m_DiffRequestGraph.addNode(forwPassRequest, /*isSource=*/true);
    }

    // Don't build propagators for calls that do not contribute in
    // differentiable way to the result.
    if (!touchesActiveGlobal(E, CD) &&
        allArgumentsAreLiterals(E->arguments(), m_ParentReq))
      return true;

    if (clad::utils::hasNonDifferentiableAttribute(CD->getParent()))
      return true;

    DiffRequest request;
    request.Function = CD;
    request.Mode = DiffMode::pullback;
    request.VerboseDiags = false;
    request.inheritAnalysesFrom(*m_TopMostReq);
    request.EmitPortingHints = m_TopMostReq->EmitPortingHints;

    for (const auto* paramDecl : CD->parameters())
      request.DVI.push_back(paramDecl);

    request.BaseFunctionName = "constructor";
    request.CallContext = E;

    if (m_ParentReq)
      for (const auto& decl : m_ParentReq->getVariedDecls())
        request.addVariedDecl(decl);

    llvm::SaveAndRestore<DiffRequest*> Saved(m_ParentReq, &request);
    if (request.Function->getDefinition())
      request.Function = request.Function->getDefinition();

    if (m_Sema.isStdInitializerList(recordTy, /*elemType=*/nullptr))
      return true;

    if (!LookupCustomDerivativeDecl(request)) {
      clang::CFG::BuildOptions Options;
      std::unique_ptr<AnalysisDeclContext> AnalysisDC =
          std::make_unique<AnalysisDeclContext>(
              /*AnalysisDeclContextManager=*/nullptr, request.Function,
              Options);
      if (request.EnableVariedAnalysis) {
        TimedAnalysisRegion R("VA " + request.BaseFunctionName);
        VariedAnalyzer analyzer(AnalysisDC.get(), request,
                                request.getVariedStmt());
        analyzer.Analyze();
      }
      // FIXME: Add proper support for objects in VA and UA.
      m_AllAnalysisDC.push_back(std::move(AnalysisDC));
      request.m_AnalysisDC = m_AllAnalysisDC.back().get();
      noteElementAccesses(request);

      // Recurse into call graph.
      TraverseFunctionDeclOnce(request);
    }
    m_DiffRequestGraph.addNode(request, /*isSource=*/true);

    return true;
  }
  } // namespace clad
