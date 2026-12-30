#include "TBRAnalyzer.h"

#include "Analyses.h"

#include <algorithm>
#include <cassert>
#include <iterator>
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

#include "AnalysisBase.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DiffPlanner.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"

#include "clad/Differentiator/CladUtils.h"
#undef DEBUG_TYPE
#define DEBUG_TYPE "clad-tbr"

using namespace clang;

namespace clad {

const Stmt* TBRAnalyzer::asWritten(const Stmt* S) const {
  // The CFG splits `double a = .., b = ..;` into one synthetic DeclStmt per
  // declarator, and that is what the analysis walks.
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

/// Whether \p E stores through a pointer loaded from anything but a pointer
/// variable, such as `ptrs[0][1]` or `h.p[1]`. The variable data follows a
/// pointer variable to what it points to, but not a pointer kept in an array
/// or a struct, so such a store may land in any parameter.
static bool storesThroughLoadedPointer(const Expr* E) {
  while (true) {
    E = E->IgnoreParens();
    const Expr* Base = nullptr;
    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E))
      Base = ASE->getBase();
    else if (const auto* ME = dyn_cast<MemberExpr>(E))
      Base = ME->getBase();
    else if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
      if (UO->getOpcode() != UO_Deref)
        return false;
      Base = UO->getSubExpr();
    } else
      return false;
    Base = Base->IgnoreParens();
    if (const auto* ICE = dyn_cast<ImplicitCastExpr>(Base))
      if (ICE->getCastKind() == CK_LValueToRValue &&
          ICE->getType()->isPointerType() &&
          !isa<DeclRefExpr>(ICE->getSubExpr()->IgnoreParens()))
        return true;
    E = Base->IgnoreParenImpCasts();
  }
}

void TBRAnalyzer::markAllMemoryParamsModified() {
  for (const ParmVarDecl* PVD : m_Function->parameters())
    if (utils::isMemoryType(PVD->getType()))
      (*m_ModifiedParams)[m_Function].insert(PVD);
}

void TBRAnalyzer::markParamModified(const clang::ParmVarDecl* PVD) {
  // A number passed by value is the callee's own copy: its caller never sees
  // the write, and has nothing to restore.
  if (PVD && PVD->getType()->isArithmeticType())
    return;
  (*m_ModifiedParams)[m_Function].insert(PVD);
}

void TBRAnalyzer::setIsRequired(const clang::Expr* E, bool isReq) {
  if (!isReq && m_ModifiedParams && storesThroughLoadedPointer(E))
    markAllMemoryParamsModified();
  llvm::SmallVector<ProfileID, 2> IDSequence;
  const VarDecl* VD = nullptr;
  bool sequenceFound = getIDSequence(E, VD, IDSequence);
  std::set<const clang::VarDecl*> vars;
  if (sequenceFound)
    vars.insert(VD);
  // If it wasn't possible to determine the exact VarData, we have to set all
  // dependencies to tbr.
  else if (isReq || m_ModifiedParams)
    getDependencySet(E, vars);
  // Make sure the current branch has a copy of VarDecl for VD
  auto& curBranch = getCurBlockVarsData();
  for (const VarDecl* iterVD : vars) {
    const auto* PVD = dyn_cast_or_null<ParmVarDecl>(iterVD);
    // A write through a local reference writes what it refers to, through
    // any references in between.
    if (m_ModifiedParams && !isReq && iterVD && !PVD) {
      llvm::SmallVector<const VarDecl*, 4> Refs = {iterVD};
      llvm::SmallPtrSet<const VarDecl*, 4> Seen = {iterVD};
      while (!Refs.empty()) {
        VarData* data = getVarDataFromDecl(Refs.pop_back_val());
        if (!data || data->m_Type != VarData::REF_TYPE)
          continue;
        for (const VarDecl* Target : *data->m_Val.m_RefData)
          if (const auto* TargetPVD = dyn_cast_or_null<ParmVarDecl>(Target))
            markParamModified(TargetPVD);
          else if (Target && Seen.insert(Target).second)
            Refs.push_back(Target);
      }
    }
    if (m_ModifiedParams && (!iterVD || PVD)) {
      if (!isReq)
        markParamModified(PVD);
      else if (m_ModeStack.back() & Mode::kMarkingMode)
        (*m_UsedParams)[m_Function].insert(PVD);
    }
    if (isReq || sequenceFound) {
      if (curBranch.find(iterVD) == curBranch.end()) {
        if (VarData* data = getVarDataFromDecl(iterVD))
          curBranch[iterVD] = data->copy();
        else
          // If this variable was not found in predecessors, add it.
          addVar(iterVD);
      }

      if (!isReq ||
          (m_ModeStack.back() == (Mode::kMarkingMode | Mode::kNonLinearMode))) {
        VarData* data = getVarDataFromDecl(iterVD);
        AnalysisBase::setIsRequired(data, isReq, IDSequence);
      }
    }
  }
}

void TBRAnalyzer::Analyze(const DiffRequest& request) {
  const FunctionDecl* FD = request.Function;
  // A function that calls itself reads, at that call, what it writes and
  // reads of its parameters while that is still being found: run again
  // until it grows no more. It only grows, so it settles.
  while (true) {
    ParamSet modified;
    ParamSet used;
    if (m_ModifiedParams && m_UsedParams) {
      modified = (*m_ModifiedParams)[FD];
      used = (*m_UsedParams)[FD];
    }
    AnalyzeOnce(request);
    if (!m_CallsItself || !m_ModifiedParams || !m_UsedParams ||
        ((*m_ModifiedParams)[FD] == modified && (*m_UsedParams)[FD] == used))
      return;
  }
}

void TBRAnalyzer::AnalyzeOnce(const DiffRequest& request) {
  m_Request = &request;
  m_CallsItself = false;
  m_CheckpointedLocals.clear();
  m_BlockData.clear();
  m_BlockData.resize(request.m_AnalysisDC->getCFG()->size());
  m_BlockPassCounter.assign(request.m_AnalysisDC->getCFG()->size(), 0);

  // Set current block ID to the ID of entry the block.
  CFGBlock& entry = request.m_AnalysisDC->getCFG()->getEntry();
  m_CurBlockID = entry.getBlockID();
  m_BlockData[m_CurBlockID] = std::unique_ptr<VarsData>(new VarsData());

  const FunctionDecl* FD = request.Function;
  m_Function = FD;
  // FIXME: Perform TBR consistently and always pass this info.
  if (m_ModifiedParams)
    (*m_ModifiedParams)[FD];
  if (m_UsedParams)
    (*m_UsedParams)[FD];
  // If we are analysing a non-static method, add a VarData for 'this' pointer
  // (it is represented with nullptr).
  const auto* MD = dyn_cast<CXXMethodDecl>(FD);
  if (MD && !MD->isStatic()) {
    VarData& thisData = getCurBlockVarsData()[nullptr];
    thisData = VarData(MD->getThisType(), /*forceInit=*/true);
    // We have to set all pointer/reference parameters to tbr
    // since method pullbacks aren't supposed to change objects.
    // constructor pullbacks don't take `this` as a parameter
    if (!isa<CXXConstructorDecl>(FD))
      AnalysisBase::setIsRequired(&thisData);
  }
  auto paramsRef = FD->parameters();
  for (std::size_t i = 0; i < FD->getNumParams(); ++i)
    addVar(paramsRef[i], /*forceInit=*/true);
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
    auto& varsData = m_BlockData[succ->getBlockID()];

    // Create VarsData for the succ branch if it hasn't been done previously.
    // If the successor doesn't have a VarsData, assign it and attach the
    // current block as previous.
    if (!varsData) {
      varsData = std::unique_ptr<VarsData>(new VarsData());
      varsData->m_Prev = m_BlockData[block.getBlockID()].get();
    }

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
        // Remove VarsData left after the previous pass. A do-while's back
        // edge also goes to a lower ID but must keep the previous
        // iteration's data, like the back edges of other loops.
        if (!isa_and_nonnull<DoStmt>(block.getLoopTarget()))
          varsData->clear();
      }
    }

    // If the successor's previous block is not this one, perform a merge.
    if (varsData->m_Prev != m_BlockData[block.getBlockID()].get())
      merge(varsData.get(), m_BlockData[block.getBlockID()].get());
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
      if (VarData* data = getVarDataFromDecl(VD)) {
        if (findReq(*data))
          markLocation(DS);
      }
      // The loop around the declaration has stepped the pointer before.
      if (m_SteppedPointers.count(VD))
        markLocation(DS);
      addVar(VD);
      if (clang::Expr* init = VD->getInit()) {

        setMode(Mode::kMarkingMode);
        TraverseStmt(init);
        resetMode();

        auto* VDExpr = &getCurBlockVarsData()[VD];
        QualType VDType = VD->getType();
        // if the declared variable is ref type attach its VarData to the
        // VarData of the RHS variable.
        if (VDExpr->m_Type == VarData::REF_TYPE || VDType->isPointerType()) {
          init = init->IgnoreParenCasts();
          if (VDType->isPointerType() && isa<CXXNewExpr>(init)) {
            VDExpr->initializeAsArray(VDType);
            return false;
          }
          // addVar already gave a reference-typed VDExpr an (empty) REF set;
          // resetAsRef frees it before installing a fresh one rather than
          // placement-new'ing over the live member and leaking it.
          VDExpr->resetAsRef();
          getDependencySet(init, *VDExpr->m_Val.m_RefData);
        }
      }
    }
  }
  return false;
}

bool TBRAnalyzer::TraverseConditionalOperator(clang::ConditionalOperator* CO) {
  setMode(/*mode=*/0);
  TraverseStmt(CO->getCond());
  resetMode();

  std::unique_ptr<VarsData> thenBranch =
      traverseBranch([&] { TraverseStmt(CO->getTrueExpr()); });
  TraverseStmt(CO->getFalseExpr());

  merge(m_BlockData[m_CurBlockID].get(), thenBranch.get());
  return false;
}

std::unique_ptr<VarsData>
TBRAnalyzer::traverseBranch(llvm::function_ref<void()> Traverse) {
  std::unique_ptr<VarsData> Outer = std::move(m_BlockData[m_CurBlockID]);
  m_BlockData[m_CurBlockID] = std::make_unique<VarsData>();
  m_BlockData[m_CurBlockID]->m_Prev = Outer.get();
  Traverse();
  std::unique_ptr<VarsData> Branch = std::move(m_BlockData[m_CurBlockID]);
  m_BlockData[m_CurBlockID] = std::move(Outer);
  return Branch;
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
      // An iteration sets a variable its body declares before reading it.
      llvm::SmallVector<ProfileID, 2> IDSequence;
      const VarDecl* VD = nullptr;
      if (m_Analyzer.getIDSequence(E, VD, IDSequence) &&
          m_Analyzer.m_CheckpointedLocals.lookup(VD) == m_Loop)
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

void TBRAnalyzer::markSteppedPointers(Expr* L) {
  struct StepFinder : public RecursiveASTVisitor<StepFinder> {
    TBRAnalyzer& Analyzer;
    StepFinder(TBRAnalyzer& A) : Analyzer(A) {}
    void mark(const Expr* Stepped) {
      if (!Stepped->getType()->isPointerType())
        return;
      Analyzer.markLocation(Stepped);
      if (const auto* DRE = dyn_cast<DeclRefExpr>(Stepped->IgnoreParens()))
        Analyzer.m_SteppedPointers.insert(DRE->getDecl());
    }
    bool VisitUnaryOperator(UnaryOperator* UO) {
      if (UO->isIncrementDecrementOp())
        mark(UO->getSubExpr());
      return true;
    }
    bool VisitBinaryOperator(BinaryOperator* BO) {
      if (BO->isAssignmentOp())
        mark(BO->getLHS());
      return true;
    }
  } Finder(*this);
  Finder.TraverseStmt(L);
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
        !utils::ShouldRecompute(L, m_AnalysisDC->getASTContext());
    bool RHSIsStored =
        !utils::ShouldRecompute(R, m_AnalysisDC->getASTContext());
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
    if (LHSIsStored)
      setMode(m_ModeStack.back() & ~Mode::kNonLinearMode);
    TraverseStmt(L);
    if (LHSIsStored)
      resetMode();

    if (RHSIsStored)
      setMode(m_ModeStack.back() & ~Mode::kNonLinearMode);
    TraverseStmt(R);
    if (RHSIsStored)
      resetMode();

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
        !utils::ShouldRecompute(L, m_AnalysisDC->getASTContext());
    if (LHSIsStored)
      setMode(m_ModeStack.back() & ~Mode::kNonLinearMode);
    TraverseStmt(L);
    if (LHSIsStored)
      resetMode();
    bool RHSIsStored = utils::UsefulToStore(R);
    if (RHSIsStored)
      setMode(m_ModeStack.back() & ~Mode::kNonLinearMode);
    TraverseStmt(R);
    if (RHSIsStored)
      resetMode();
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
    // If L should be recorded, mark its location.
    const auto* LRef = dyn_cast<DeclRefExpr>(L->IgnoreParens());
    if (findReq(L) || (LRef && m_SteppedPointers.count(LRef->getDecl())))
      markLocation(L);
    markSteppedPointers(L);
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
  } else {
    // The operands of the remaining operators (logical, comparisons, bitwise,
    // shifts, `%`) are read in the current mode. A branch condition sets no
    // mode, and there only a write in an operand has to be recorded.
    const ASTContext& C = m_AnalysisDC->getASTContext();
    bool used = m_ModeStack.back() != 0;
    if (used || L->HasSideEffects(C))
      TraverseStmt(L);
    if (used || R->HasSideEffects(C)) {
      // The right operand of `&&` and `||` runs only on some paths, as a
      // branch of `?:` does.
      if (BinOp->isLogicalOp()) {
        std::unique_ptr<VarsData> rhsBranch =
            traverseBranch([&] { TraverseStmt(R); });
        merge(m_BlockData[m_CurBlockID].get(), rhsBranch.get());
      } else {
        TraverseStmt(R);
      }
    }
  }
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
  TraverseStmt(E);
  if (opCode == UO_PostInc || opCode == UO_PostDec || opCode == UO_PreInc ||
      opCode == UO_PreDec) {
    // If E should be recorded, mark its location.
    if (findReq(E))
      markLocation(E);
    if (m_ModifiedParams) {
      if (storesThroughLoadedPointer(E))
        markAllMemoryParamsModified();
      std::set<const clang::VarDecl*> vars;
      getDependencySet(E, vars);
      for (const VarDecl* VD : vars) {
        const auto* PVD = dyn_cast_or_null<ParmVarDecl>(VD);
        if (!VD || PVD)
          markParamModified(PVD);
      }
    }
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
  // `v[i]` through an element accessor whose derivative accesses the element
  // directly, or `m(i, j)` and `m.at(i)` through a pure element accessor, is
  // an element access, like `a[i]`.
  llvm::ArrayRef<const Expr*> Indices;
  const Expr* Obj = m_Request->ElementAccesses.count(CE)
                        ? utils::splitMethodCall(CE, Indices)
                        : nullptr;
  // splitMethodCall finds an object only for a call to a method.
  const auto* Accessor = Obj ? cast<CXXMethodDecl>(FD) : nullptr;
  if (Accessor && (utils::hasElementAccessor(Accessor->getParent()) ||
                   utils::isPureElementAccessor(Accessor))) {
    // NOLINTBEGIN(cppcoreguidelines-pro-type-const-cast)
    setMode(/*mode=*/0);
    TraverseStmt(const_cast<Expr*>(Obj));
    resetMode();
    setIsRequired(CE);
    setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
    for (const Expr* Index : Indices)
      TraverseStmt(const_cast<Expr*>(Index));
    resetMode();
    // NOLINTEND(cppcoreguidelines-pro-type-const-cast)
    return false;
  }
  if (FD->getCanonicalDecl() == m_Function->getCanonicalDecl())
    m_CallsItself = true;
  // For a container classified as contiguous, data() refers to all elements,
  // like an array decayed to a pointer: reads and writes through it are
  // tracked on the pointer. size() reads no element.
  const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE);
  if (MCE && FD->getIdentifier() &&
      m_Request->ContiguousContainers.count(MCE->getRecordDecl())) {
    bool Size = FD->getName() == "size";
    if (Size || FD->getName() == "data") {
      if (Size)
        setMode(/*mode=*/0);
      TraverseStmt(MCE->getImplicitObjectArgument());
      if (Size)
        resetMode();
      return false;
    }
  }
  // A function template passed a lambda, and otherwise nothing that holds a
  // floating-point number, runs the lambda's body some number of times, as a
  // loop runs its body (utils::GetCallbackLambda). The planner leaves TBR on
  // only for a body without control flow.
  if (const LambdaExpr* LE = utils::GetCallbackLambda(CE)) {
    const CXXMethodDecl* CallOp = LE->getCallOperator();
    std::unique_ptr<VarsData> Ran = traverseBranch([&] {
      for (const ParmVarDecl* PVD : CallOp->parameters())
        addVar(PVD, /*forceInit=*/true);
      // Twice, as for a loop: one call may read what the one before it left.
      // NOLINTBEGIN(cppcoreguidelines-pro-type-const-cast)
      TraverseStmt(const_cast<Stmt*>(CallOp->getBody()));
      TraverseStmt(const_cast<Stmt*>(CallOp->getBody()));
      // NOLINTEND(cppcoreguidelines-pro-type-const-cast)
    });
    merge(m_BlockData[m_CurBlockID].get(), Ran.get());
    return false;
  }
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
  bool shouldAnalyzeParams = m_ModifiedParams && (m_ModifiedParams->find(FD) !=
                                                  m_ModifiedParams->end());
  // Without a summary every argument has to be assumed read, and every one
  // the callee could write, written. Only a callee with no body here is worth
  // reporting: one with a body and no summary had nothing to summarise.
  if (!shouldAnalyzeParams && !FD->getDefinition())
    m_Request->recordMiss(AnalysisMiss::CalleeHasNoBody, CE->getBeginLoc());
  bool hasHiddenParam = (CE->getNumArgs() != FD->getNumParams());
  std::size_t maxParamIdx = FD->getNumParams() - 1;
  setMode(Mode::kMarkingMode | Mode::kNonLinearMode);
  bool nonDiff = utils::hasNonDifferentiableAttribute(CE);
  for (std::size_t i = hasHiddenParam, e = CE->getNumArgs(); i != e; ++i) {
    clang::Expr* arg = CE->getArg(i);
    const ParmVarDecl* par = nullptr;
    std::size_t paramIdx = std::min(i - hasHiddenParam, maxParamIdx);
    par = FD->getParamDecl(paramIdx);
    bool passByRef = false;
    if (par)
      passByRef = utils::isMemoryType(par->getType());
    bool paramUnused = false;
    if (shouldAnalyzeParams) {
      auto& usedParams = (*m_UsedParams)[FD];
      if (usedParams.find(par) == usedParams.end())
        paramUnused = true;
    }
    if (nonDiff)
      paramUnused = true;
    if (paramUnused)
      setMode(/*mode=*/0);
    TraverseStmt(arg);
    if (paramUnused)
      resetMode();
    if (passByRef) {
      bool paramModified = true;
      if (shouldAnalyzeParams) {
        auto& modifiedParams = (*m_ModifiedParams)[FD];
        if (modifiedParams.find(par) == modifiedParams.end())
          paramModified = false;
      }
      if (paramModified && findReq(arg)) {
        setIsRequired(arg, /*isReq=*/false);
        markLocation(arg);
      }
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
    bool paramUnused = false;
    if (shouldAnalyzeParams) {
      auto& usedParams = (*m_UsedParams)[FD];
      if (usedParams.find(nullptr) == usedParams.end())
        paramUnused = true;
    }
    if (nonDiff)
      paramUnused = true;
    if (paramUnused)
      setMode(/*mode=*/0);
    TraverseStmt(base);
    if (paramUnused)
      resetMode();
    bool paramModified = true;
    if (shouldAnalyzeParams) {
      auto& modifiedParams = (*m_ModifiedParams)[FD];
      if (modifiedParams.find(nullptr) == modifiedParams.end())
        paramModified = false;
    }
    if (paramModified && findReq(base)) {
      markLocation(base);
      setIsRequired(base, /*isReq=*/false);
    }
  }

  resetMode();
  return false;
}

bool TBRAnalyzer::TraverseCXXMemberCallExpr(clang::CXXMemberCallExpr* CE) {
  TBRAnalyzer::TraverseCallExpr(CE);
  return false;
}

bool TBRAnalyzer::TraverseCXXOperatorCallExpr(clang::CXXOperatorCallExpr* CE) {
  TBRAnalyzer::TraverseCallExpr(CE);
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
