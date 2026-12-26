#include "ActivityAnalyzer.h"
#include "AnalysisBase.h"

#include "clad/Differentiator/CladUtils.h"

#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/AST/Type.h"
#include "clang/Basic/LLVM.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"

#include <cstddef>
#include <memory>
#include <set>
#include <utility>

using namespace clang;

namespace clad {

void VariedAnalyzer::Analyze() {
  m_BlockData.resize(m_AnalysisDC->getCFG()->size());
  // Set current block ID to the ID of entry the block.

  CFGBlock& entry = m_AnalysisDC->getCFG()->getEntry();
  m_CurBlockID = entry.getBlockID();

  m_BlockData[m_CurBlockID] = std::make_unique<VarsData>();

  const auto* MD = dyn_cast<CXXMethodDecl>(m_DiffReq.Function);
  if (MD && !MD->isStatic()) {
    VarData& thisData = getCurBlockVarsData()[nullptr];
    thisData = VarData(MD->getThisType(), /*forceInit=*/true);
    if (!isa<CXXConstructorDecl>(m_DiffReq.Function))
      setIsRequired(&thisData);
  }

  for (const auto* i : m_DiffReq.getVariedDecls()) {
    addVar(i, /*forceInit=*/true);
    setIsRequired(getVarDataFromDecl(i));
  }

  if (const auto* CD = dyn_cast<CXXConstructorDecl>(m_DiffReq.Function))
    for (auto* CI : CD->inits())
      TraverseStmt(CI->getInit());

  auto paramsRef = m_DiffReq.Function->parameters();
  // If parameter was not marked as varied, add it's VarData and mark
  // non-varied.
  for (const auto& par : paramsRef) {
    if (m_DiffReq.getVariedDecls().find(par) ==
        m_DiffReq.getVariedDecls().end()) {
      addVar(par, /*forceInit=*/true);
      setIsRequired(getVarDataFromDecl(par), /*isReq=*/false);
    }
  }

  // Add the entry block to the queue.
  m_CFGQueue.insert(m_CurBlockID);
  // Visit CFG blocks in the queue until it's empty.
  while (!m_CFGQueue.empty()) {
    auto IDIter = std::prev(m_CFGQueue.end());
    m_CurBlockID = *IDIter;
    m_CFGQueue.erase(IDIter);
    CFGBlock& nextBlock = *getCFGBlockByID(m_AnalysisDC, m_CurBlockID);
    AnalyzeCFGBlock(nextBlock);
  }
}

bool VariedAnalyzer::TraverseCXXDefaultArgExpr(CXXDefaultArgExpr* E) {
  // RecursiveASTVisitor skips the underlying default expression unless
  // shouldVisitImplicitCode() is enabled.
  return TraverseStmt(E->getExpr());
}

bool VariedAnalyzer::TraverseCXXDefaultInitExpr(CXXDefaultInitExpr* E) {
  // RecursiveASTVisitor skips the underlying default initializer unless
  // shouldVisitImplicitCode() is enabled.
  return TraverseStmt(E->getExpr());
}

void VariedAnalyzer::TraverseAllStmtInsideBlock(const CFGBlock& block) {
  for (const clang::CFGElement& Element : block) {
    if (Element.getKind() == clang::CFGElement::Statement) {
      const clang::Stmt* S = Element.castAs<clang::CFGStmt>().getStmt();
      // The const_cast is inevitable, since there is no
      // ConstRecusiveASTVisitor.
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
      TraverseStmt(const_cast<clang::Stmt*>(S));
    }
  }
}
void VariedAnalyzer::AnalyzeCFGBlock(const CFGBlock& block) {
  // A block whose only predecessor is a non-empty block is reached only from
  // that block (empty blocks are skipped over below), so it gets all of its
  // incoming state through m_Prev and is never the target of merge(). When a
  // loop queues it again, what the previous pass stored in it would shadow the
  // updated state of its predecessors: a variable it writes would keep reading
  // as not varied. Start each pass over such a block from an empty VarsData.
  if (block.pred_size() == 1) {
    const CFGBlock* pred = *block.pred_begin();
    if (pred && !pred->empty())
      getCurBlockVarsData().clear();
  }

  // Visit all the statements inside the block.
  TraverseAllStmtInsideBlock(block);

  for (clang::CFGBlock::AdjacentBlock succ : block.succs()) {
    if (!succ)
      continue;
    while (succ->empty() && succ->succ_size() == 1)
      succ = *succ->succ_begin();
    auto& succData = m_BlockData[succ->getBlockID()];

    // Create VarsData for the succ branch if it hasn't been done previously.
    // If the successor doesn't have a VarsData, assign it and attach the
    // current block as previous.
    if (!succData) {
      succData = std::make_unique<VarsData>();
      succData->m_Prev = m_BlockData[block.getBlockID()].get();
    }
    if (succData->m_Prev == m_BlockData[block.getBlockID()].get()) {
      m_CFGQueue.insert(succ->getBlockID());
    } else {
      if (const Stmt* TS = succ->getTerminatorStmt())
        if (isa<CXXForRangeStmt>(TS) || isa<ForStmt>(TS) ||
            isa<WhileStmt>(TS) || isa<DoStmt>(TS))
          TraverseAllStmtInsideBlock(*succ);
      if (merge(succData.get(), m_BlockData[block.getBlockID()].get()))
        m_CFGQueue.insert(succ->getBlockID());
    }
  }
}

void VariedAnalyzer::addVariedDeclWithAliases(const VarDecl* VD) {
  llvm::SmallVector<const VarDecl*, 4> worklist{VD};
  // What has been queued already. Two pointers initialised from the same
  // variable reconverge on it, so a declaration can be reached by more than
  // one path; admitting each one once is what bounds the walk.
  llvm::SmallPtrSet<const VarDecl*, 4> seen{VD};
  while (!worklist.empty()) {
    const VarDecl* cur = worklist.pop_back_val();
    m_DiffReq.addVariedDecl(cur);
    // setIsRequired already walks a REF_TYPE's targets to set their varied
    // bit; this walks the same edges to reach the request's varied-decl set,
    // which is what decides whether a declaration is given an adjoint.
    auto Reached = m_ReachedThrough.find(cur);
    if (Reached != m_ReachedThrough.end())
      for (const VarDecl* target : Reached->second)
        if (seen.insert(target).second)
          worklist.push_back(target);
    const VarData* data = getVarDataFromDecl(cur);
    if (data && data->m_Type == VarData::REF_TYPE)
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
      for (const VarDecl* target : *data->m_Val.m_RefData)
        if (target && seen.insert(target).second)
          worklist.push_back(target);
  }
}

void VariedAnalyzer::markVaried(const VarDecl* VD) {
  VarsData& curBranch = getCurBlockVarsData();
  if (curBranch.find(VD) == curBranch.end()) {
    if (VarData* data = getVarDataFromDecl(VD))
      curBranch[VD] = data->copy();
    else
      addVar(VD, /*forceInit=*/true);
  }
  setIsRequired(getVarDataFromDecl(VD));
  addVariedDeclWithAliases(VD);
}

void VariedAnalyzer::setVaried(const clang::Expr* E, bool isVaried) {
  llvm::SmallVector<ProfileID, 2> IDSequence;
  const VarDecl* VD = nullptr;
  bool sequenceFound = getIDSequence(E, VD, IDSequence);
  std::set<const clang::VarDecl*> vars;
  if (sequenceFound)
    vars.insert(VD);
  else if (isVaried)
    getDependencySet(E, vars);
  // Make sure the current branch has a copy of VarDecl for VD
  auto& curBranch = getCurBlockVarsData();
  for (const VarDecl* iterVD : vars) {
    if (isVaried || sequenceFound) {
      if (curBranch.find(iterVD) == curBranch.end()) {
        if (VarData* data = getVarDataFromDecl(iterVD))
          curBranch[iterVD] = data->copy();
        else
          // If this variable was not found in predecessors, add it.
          addVar(iterVD);
      }

      VarData* data = getVarDataFromDecl(iterVD);
      setIsRequired(data, isVaried, IDSequence);
    }
  }
}

bool VariedAnalyzer::TraverseBinaryOperator(BinaryOperator* BinOp) {
  Expr* L = BinOp->getLHS();
  Expr* R = BinOp->getRHS();
  const auto opCode = BinOp->getOpcode();
  if (BinOp->isAssignmentOp()) {
    m_Varied = false;
    TraverseStmt(R);
    m_Marking = true;
    TraverseStmt(L);
    m_Marking = false;
    // `p = a` and `b.p = a` make p and b reach a, as an initializer does:
    // writing through them then writes a. What they reached before, they
    // may still.
    const Expr* Root = L->IgnoreParenImpCasts();
    while (const auto* ME = dyn_cast<MemberExpr>(Root))
      Root = ME->getBase()->IgnoreParenImpCasts();
    const auto* RootRef = dyn_cast<DeclRefExpr>(Root);
    const auto* RootVD =
        RootRef ? dyn_cast<VarDecl>(RootRef->getDecl()) : nullptr;
    QualType LTy = L->getType();
    if (opCode == BO_Assign && RootVD &&
        (LTy->isPointerType() || LTy->isArrayType())) {
      std::set<const VarDecl*> Named;
      getDependencySet(R, Named);
      for (const VarDecl* N : Named)
        if (N && N != RootVD &&
            (N->getType()->isArrayType() || N->getType()->isPointerType()))
          m_ReachedThrough[RootVD].insert(N);
    }
  } else if (opCode == BO_Add || opCode == BO_Sub || opCode == BO_Mul ||
             opCode == BO_Div) {
    TraverseStmt(L);
    TraverseStmt(R);
  }
  return false;
}

bool VariedAnalyzer::TraverseCompoundAssignOperator(
    clang::CompoundAssignOperator* CAO) {
  VariedAnalyzer::TraverseBinaryOperator(CAO);
  return false;
}

bool VariedAnalyzer::TraverseConditionalOperator(ConditionalOperator* CO) {
  TraverseStmt(CO->getCond());
  TraverseStmt(CO->getTrueExpr());
  TraverseStmt(CO->getFalseExpr());
  return false;
}
bool VariedAnalyzer::TraverseCXXOperatorCallExpr(
    clang::CXXOperatorCallExpr* CE) {
  FunctionDecl* FD = CE->getDirectCallee();
  const auto* MD = dyn_cast<CXXMethodDecl>(FD);
  bool isMethodOperatorCall = MD && isa<CXXOperatorCallExpr>(CE);
  Expr* baseOriginalE = CE->getArg(0);
  bool hasVariedArg = false;
  bool variedBefore = m_Varied;

  for (std::size_t i = static_cast<std::size_t>(isMethodOperatorCall),
                   e = CE->getNumArgs();
       i != e; ++i) {
    Expr* arg = CE->getArg(i);
    const auto* PVD =
        FD->getParamDecl(i - static_cast<unsigned long>(isMethodOperatorCall));

    m_Varied = false;
    TraverseStmt(arg);
    if (m_Varied) {
      hasVariedArg = true;
      markExpr(arg);
      m_DiffReq.addVariedDecl(PVD);
    }
  }

  if (hasVariedArg || variedBefore) {
    m_Varied = true;
    m_Marking = true;
  }

  TraverseStmt(baseOriginalE);

  m_Varied = false;
  m_Marking = false;

  // A lambda writes what it captures by reference as a callee writes through
  // a reference argument: what its body made varied stays varied after the
  // call.
  if (MD && MD->getParent()->isLambda())
    for (const LambdaCapture& Cap : MD->getParent()->captures())
      if (Cap.capturesVariable() && Cap.getCaptureKind() == LCK_ByRef) {
        const auto* VD = cast<VarDecl>(Cap.getCapturedVar());
        if (m_DiffReq.getVariedDecls().count(VD))
          markVaried(VD);
      }

  m_Varied = hasVariedArg || variedBefore || m_DiffReq.isVaried(baseOriginalE);
  return false;
}

bool VariedAnalyzer::TraverseLambdaExpr(LambdaExpr* LE) {
  // The body is a function of its own: its parameters are not variables of
  // this one. Analyze it as clad differentiates it, with respect to every
  // parameter, and keep what it finds varied, which includes the captured
  // variables it writes.
  CXXMethodDecl* CallOp = LE->getCallOperator();
  if (!CallOp || !CallOp->hasBody())
    return false;
  // A lambda that captures `this` reads the members of the enclosing object,
  // which the analysis would take for its own closure's. Clad does not
  // differentiate such a lambda, nor one that captures a variable-length
  // array; walk it in place, as any other statement.
  if (llvm::any_of(LE->captures(), [](const LambdaCapture& Cap) {
        return !Cap.capturesVariable();
      }))
    return RecursiveASTVisitor<VariedAnalyzer>::TraverseLambdaExpr(LE);
  DiffRequest LambdaReq = m_DiffReq;
  LambdaReq.Function = CallOp;
  for (const ParmVarDecl* PVD : CallOp->parameters())
    LambdaReq.addVariedDecl(PVD);
  clang::CFG::BuildOptions Options;
  AnalysisDeclContext LambdaDC(/*AnalysisDeclContextManager=*/nullptr, CallOp,
                               Options);
  VariedAnalyzer Nested(&LambdaDC, LambdaReq, m_ResSet);
  Nested.Analyze();
  for (const VarDecl* VD : LambdaReq.getVariedDecls())
    m_DiffReq.addVariedDecl(VD);
  return false;
}

bool VariedAnalyzer::TraverseCUDAKernelCallExpr(CUDAKernelCallExpr* KCE) {
  return TraverseCallExpr(KCE);
}

bool VariedAnalyzer::TraverseCallExpr(CallExpr* CE) {
  if (utils::isNoOpDestructorCall(CE))
    return false;

  bool variedBefore = m_Varied;
  bool hasVariedArg = false;
  FunctionDecl* FD = CE->getDirectCallee();
  // A call through a function pointer has no declaration to inspect: assume
  // its arguments and result are varied, and record nothing.
  if (!FD) {
    for (Expr* arg : CE->arguments()) {
      m_Varied = true;
      m_Marking = true;
      TraverseStmt(arg);
      markExpr(arg);
    }
    m_Marking = false;
    m_Varied = true;
    return false;
  }
  bool noHiddenParam = (CE->getNumArgs() == FD->getNumParams());
  if (noHiddenParam) {
    MutableArrayRef<ParmVarDecl*> FDparam = FD->parameters();
    for (std::size_t i = 0, e = CE->getNumArgs(); i != e; ++i) {
      clang::Expr* arg = CE->getArg(i);

      QualType parType = FDparam[i]->getType();
      QualType innerMostType = parType;

      while (innerMostType->isPointerType())
        innerMostType = innerMostType->getPointeeType();
      m_Varied = false;
      if ((utils::isArrayOrPointerType(parType) &&
           !innerMostType.isConstQualified()) ||
          (parType->isReferenceType() &&
           !parType.getNonReferenceType().isConstQualified())) {
        m_Marking = true;
        m_Varied = true;
      }

      TraverseStmt(arg);

      if (m_Varied) {
        markExpr(arg);
        hasVariedArg = true;
        m_DiffReq.addVariedDecl(FDparam[i]);
      }

      m_Marking = false;
      m_Varied = false;
    }
    // Forward mode asks this to decide whether the call needs a pushforward.
    m_DiffReq.recordCallActivity(CE, hasVariedArg);
    m_Varied = hasVariedArg || variedBefore;
  }
  return false;
}

bool VariedAnalyzer::TraverseDeclStmt(DeclStmt* DS) {
  for (Decl* D : DS->decls()) {
    if (auto* VD = dyn_cast<VarDecl>(D)) {
      addVar(VD);
      if (Expr* init = cast<VarDecl>(D)->getInit()) {
        m_Varied = false;
        m_Marking = false;
        TraverseStmt(init);

        if (m_Varied) {
          m_DiffReq.addVariedDecl(VD);
          setIsRequired(getVarDataFromDecl(VD));
        } else {
          setIsRequired(getVarDataFromDecl(VD), /*isReq=*/false);
        }

        auto* VDExpr = &getCurBlockVarsData()[VD];
        QualType VDType = VD->getType();
        // `Buf b{s}` keeps a pointer to s in b: writing through b.p writes s.
        if (VDType->isRecordType() &&
            !utils::reachesNoOtherMemory(m_AnalysisDC->getASTContext(),
                                         VDType)) {
          std::set<const VarDecl*> Named;
          getDependencySet(init, Named);
          for (const VarDecl* N : Named)
            if (N &&
                (N->getType()->isArrayType() || N->getType()->isPointerType()))
              m_ReachedThrough[VD].insert(N);
        }
        // if the declared variable is ref type attach its VarData to the
        // VarData of the RHS variable.
        if (VDExpr->m_Type == VarData::REF_TYPE || VDType->isPointerType()) {
          init = init->IgnoreParenCasts();
          std::set<const VarDecl*> Targets;
          getDependencySet(init, Targets);
          // A pointer to storage no variable names, such as `new T[2]`, is
          // all there is of it: it keeps its own bit, which an alias of
          // nothing would drop.
          if (VDExpr->m_Type == VarData::REF_TYPE || !Targets.empty()) {
            // addVar already gave a reference-typed VDExpr an (empty) REF
            // set; resetAsRef frees it before installing a fresh one rather
            // than placement-new'ing over the live member and leaking it.
            VDExpr->resetAsRef();
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access)
            *VDExpr->m_Val.m_RefData = std::move(Targets);
          }
        }
      }
    }
  }
  return false;
}

bool VariedAnalyzer::TraverseCXXConstructExpr(clang::CXXConstructExpr* CE) {
  CXXConstructorDecl* CD = CE->getConstructor();
  auto parCD = CD->parameters();
  bool variedBefore = m_Varied;
  bool hasVariedArg = false;
  for (unsigned i = 0; i < CE->getNumArgs(); ++i) {
    m_Varied = false;
    clang::Expr* argExpr = CE->getArg(i);

    QualType parType = parCD[i]->getType();
    m_Varied = false;
    if ((utils::isArrayOrPointerType(parType)) ||
        (parType->isLValueReferenceType())) {
      m_Marking = true;
      m_Varied = true;
    }

    TraverseStmt(argExpr);

    if (m_Varied) {
      hasVariedArg = true;
      markExpr(argExpr);
      m_DiffReq.addVariedDecl(parCD[i]);
    }
  }

  m_Varied = variedBefore || hasVariedArg;
  return false;
}

bool VariedAnalyzer::TraverseCXXThisExpr(clang::CXXThisExpr* TE) {
  markExpr(TE);
  setVaried(TE);
  // Report the stored `this` data the way TraverseDeclRefExpr reports a
  // variable: a member can carry the derivative (`c = x; return sq(c);`)
  // and must not read as constant.
  if (VarData* data = getVarDataFromDecl(/*VD=*/nullptr))
    if (findReq(*data))
      m_Varied = true;
  return false;
}

bool VariedAnalyzer::TraverseCXXMemberCallExpr(clang::CXXMemberCallExpr* CE) {
  if (utils::isCUDABuiltinVariable(
          CE->getImplicitObjectArgument()->IgnoreParenImpCasts(),
          m_AnalysisDC->getASTContext())) {
    m_Varied = false;
    return false;
  }

  const CXXMethodDecl* Method = CE->getMethodDecl();
  auto params = Method->parameters();

  for (std::size_t i = 0, e = CE->getNumArgs(); i != e; ++i) {
    Expr* arg = CE->getArg(i);

    QualType parType = params[i]->getType();
    QualType innerMostType = parType;

    while (innerMostType->isPointerType())
      innerMostType = innerMostType->getPointeeType();
    m_Varied = false;
    if ((utils::isArrayOrPointerType(parType) &&
         !innerMostType.isConstQualified()) ||
        (parType->isReferenceType() &&
         !parType.getNonReferenceType().isConstQualified())) {
      m_Marking = true;
      m_Varied = true;
    }

    TraverseStmt(arg);

    if (m_Varied) {
      markExpr(arg);
      m_DiffReq.addVariedDecl(params[i]);
    }
    m_Varied = false;
    m_Marking = false;
  }

  // Since we now support restore tracker for member functions, the adjoint of
  // the object is needed either way.
  m_Varied = true;
  m_Marking = true;

  TraverseStmt(CE->getImplicitObjectArgument());

  m_Varied = false;
  m_Marking = false;

  m_Varied = true;
  return false;
}

bool VariedAnalyzer::TraverseMemberExpr(clang::MemberExpr* ME) {
  TraverseStmt(ME->getBase());
  if (m_Varied) {
    markExpr(ME);
    setVaried(ME);
  }
  return false;
}

bool VariedAnalyzer::TraverseInitListExpr(clang::InitListExpr* ILE) {
  bool hasVariedEntry = false;
  bool variedBefore = m_Varied;
  for (auto* init : ILE->inits()) {
    m_Varied = false;
    TraverseStmt(init);
    if (m_Varied) {
      hasVariedEntry = true;
      markExpr(ILE);
    }
  }
  m_Varied = hasVariedEntry || variedBefore;
  return false;
}

bool VariedAnalyzer::TraverseUnaryOperator(UnaryOperator* UnOp) {
  Expr* E = UnOp->getSubExpr();
  TraverseStmt(E);
  return false;
}

bool VariedAnalyzer::TraverseDeclRefExpr(DeclRefExpr* DRE) {
  if (utils::isCUDABuiltinVariable(DRE, m_AnalysisDC->getASTContext()))
    return false;
  // A reference to something that is not a variable -- a function passed as an
  // argument, an enumerator -- carries no varied state of its own.
  auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
  if (!VD)
    return false;

  if (m_Varied && m_Marking) {
    setVaried(DRE);
    addVariedDeclWithAliases(VD);
    markExpr(DRE);
  } else if (m_Marking)
    setVaried(DRE, false);

  if (VarData* data = getVarDataFromDecl(VD))
    if (findReq(*data))
      m_Varied = true;
  // A read through it reads what it reaches, `b.p[0]` the s of `Buf b{s}`,
  // and its adjoint is how the derivative gets back there.
  auto Reached = m_ReachedThrough.find(VD);
  if (Reached != m_ReachedThrough.end())
    for (const VarDecl* Target : Reached->second) {
      VarData* data = getVarDataFromDecl(Target);
      if (data && findReq(*data)) {
        m_Varied = true;
        m_DiffReq.addVariedDecl(VD);
      }
    }
  return false;
}
} // namespace clad
