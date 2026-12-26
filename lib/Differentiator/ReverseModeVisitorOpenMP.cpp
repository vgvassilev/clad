#include "ConstantFolder.h"
#include "LoopAnalyzer.h"
#include "LoopScope.h"
#include "clad/Differentiator/Compatibility.h"
#include "clad/Differentiator/DerivativeBuilder.h"
#include "clad/Differentiator/MultiplexExternalRMVSource.h"
#include "clad/Differentiator/ReverseModeVisitor.h"
#include "clad/Differentiator/VisitorBase.h"

#include <clang/AST/DeclarationName.h>
#include <clang/AST/Expr.h>
#include <clang/AST/OpenMPClause.h>
#include <clang/AST/OperationKinds.h>
#include <clang/AST/RecursiveASTVisitor.h>
#include <clang/AST/Stmt.h>
#include <clang/AST/StmtOpenMP.h>
#include <clang/AST/Type.h>
#include <clang/Basic/Diagnostic.h>
#include <clang/Basic/LLVM.h>
#include <clang/Basic/OpenMPKinds.h>
#include <clang/Basic/OperatorKinds.h>
#include <clang/Basic/Specifiers.h>
#include <clang/Sema/DeclSpec.h>
#include <clang/Sema/Scope.h>
#include <llvm/ADT/STLExtras.h>
#include <llvm/Frontend/OpenMP/OMP.h.inc>
#include <llvm/Support/ErrorHandling.h>

#include <array>
#include <cassert>

using namespace clang;
using namespace llvm::omp;

namespace clad {
// TODO: Support dynamic scheduling
StmtDiff ReverseModeVisitor::DifferentiateCanonicalLoop(const ForStmt* S) {
  // OpenMP canonical loops have the form:
  // for (init-expr; test-expr; incr-expr) structured-block
  // where init-expr: var = lb
  //       test-expr: var relational-op ub
  //       incr-expr: ++var, var++, --var, var--, var += incr, var -= incr,
  //                  var = var + incr, var = incr + var, var = var - incr

  beginScope(Scope::DeclScope | Scope::ControlScope);

  // Extract loop components
  const Stmt* Init = S->getInit();
  const Expr* Cond = S->getCond();
  const Expr* Inc = S->getInc();
  const Stmt* Body = S->getBody();

  assert(Init && Cond && Inc && Body);

  // Extract loop variable, lower bound, upper bound, and stride
  const VarDecl* LoopVarDecl = nullptr;
  Expr* LowerBound = nullptr;
  Expr* UpperBound = nullptr;
  Expr* Stride = nullptr;

  // Parse init expression: var = lb
  // Handle both DeclStmt (int i = 0) and BinaryOperator (i = 0)
  if (const auto* DS = dyn_cast<DeclStmt>(Init)) {
    if (DS->isSingleDecl()) {
      LoopVarDecl = dyn_cast<VarDecl>(DS->getSingleDecl());
      if (LoopVarDecl && LoopVarDecl->hasInit())
        LowerBound = Clone(LoopVarDecl->getInit());
    }
  } else if (const auto* BO = dyn_cast<BinaryOperator>(Init)) {
    if (BO->getOpcode() == BO_Assign) {
      const Expr* LHS = BO->getLHS()->IgnoreImplicitAsWritten();
      if (const auto* DRE = dyn_cast<DeclRefExpr>(LHS)) {
        LoopVarDecl = dyn_cast<VarDecl>(DRE->getDecl());
        LowerBound = Clone(BO->getRHS());
      }
    }
  }

  // Parse condition expression: var < ub, var <= ub, etc.
  // Need to handle implicit casts and other wrappers
  // Track the original comparison operator to adjust bounds for
  // GetStaticSchedule
  BinaryOperatorKind CondOp = BO_LT; // Default
  bool NeedAdjustUpperBound = false;
  bool IsReversed = false; // true if pattern is ub > var instead of var < ub

  const Expr* CondExpr = Cond->IgnoreImplicitAsWritten();
  if (const auto* BO = dyn_cast<BinaryOperator>(CondExpr)) {
    // Try to match: var relop ub
    const Expr* LHS = BO->getLHS()->IgnoreImplicitAsWritten();
    const Expr* RHS = BO->getRHS()->IgnoreImplicitAsWritten();

    // First try to find which side has the loop variable
    const auto* LHS_DRE = dyn_cast<DeclRefExpr>(LHS);
    const auto* RHS_DRE = dyn_cast<DeclRefExpr>(RHS);

    if (LHS_DRE && LHS_DRE->getDecl() == LoopVarDecl) {
      // Pattern: var < ub, var <= ub, var > ub, var >= ub, var != ub
      CondOp = BO->getOpcode();
      UpperBound = Clone(BO->getRHS());
      IsReversed = false;
      // For < and >, we need closed interval for GetStaticSchedule
      NeedAdjustUpperBound = (CondOp == BO_LT || CondOp == BO_GT);
    } else if (RHS_DRE && RHS_DRE->getDecl() == LoopVarDecl) {
      // Pattern: ub > var, ub >= var, ub < var, ub <= var, ub != var (reversed)
      CondOp = BO->getOpcode();
      UpperBound = Clone(BO->getLHS());
      IsReversed = true;
      // For > and <, we need closed interval for GetStaticSchedule
      NeedAdjustUpperBound = (CondOp == BO_GT || CondOp == BO_LT);
    }
  }

  // Parse increment expression and extract stride
  // Supported forms: ++var, var++, var += incr, var = var + incr, etc.
  Stride = ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context,
                                             /*val=*/1); // Default stride
  bool IsIncrement = true; // true for +=, false for -=

  if (const auto* UO = dyn_cast<UnaryOperator>(Inc)) {
    // ++var or var++, --var or var--
    IsIncrement =
        (UO->getOpcode() == UO_PreInc || UO->getOpcode() == UO_PostInc);
    Stride = ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context,
                                               /*val=*/1);
  } else if (const auto* BO = dyn_cast<BinaryOperator>(Inc)) {
    if (BO->getOpcode() == BO_AddAssign) {
      IsIncrement = true;
      Stride = Clone(BO->getRHS());
    } else if (BO->getOpcode() == BO_SubAssign) {
      IsIncrement = false;
      Stride = Clone(BO->getRHS());
    } else if (BO->getOpcode() == BO_Assign) {
      // var = var + incr or var = var - incr
      const Expr* RHS = BO->getRHS()->IgnoreImplicitAsWritten();
      if (const auto* InnerBO = dyn_cast<BinaryOperator>(RHS)) {
        if (InnerBO->getOpcode() == BO_Add) {
          IsIncrement = true;
          // Check which side is the variable
          const Expr* InnerLHS = InnerBO->getLHS()->IgnoreImplicitAsWritten();
          const Expr* InnerRHS = InnerBO->getRHS()->IgnoreImplicitAsWritten();
          if (const auto* DRE = dyn_cast<DeclRefExpr>(InnerLHS)) {
            if (DRE->getDecl() == LoopVarDecl)
              Stride = Clone(InnerBO->getRHS());
          } else if (const auto* DRE = dyn_cast<DeclRefExpr>(InnerRHS)) {
            if (DRE->getDecl() == LoopVarDecl)
              Stride = Clone(InnerBO->getLHS());
          }
        } else if (InnerBO->getOpcode() == BO_Sub) {
          IsIncrement = false;
          const Expr* InnerLHS = InnerBO->getLHS()->IgnoreImplicitAsWritten();
          if (const auto* DRE = dyn_cast<DeclRefExpr>(InnerLHS)) {
            if (DRE->getDecl() == LoopVarDecl)
              Stride = Clone(InnerBO->getRHS());
          }
        }
      }
    }
  }

  assert(LoopVarDecl && LowerBound && UpperBound && Stride);

  // Adjust upper bound for GetStaticSchedule if needed
  // GetStaticSchedule expects a closed interval [lo, hi]
  // If the original loop uses < or >, we need to adjust the bound
  Expr* AdjustedUpperBound = UpperBound;
  if (NeedAdjustUpperBound) {
    // For increment loops with <: ub should become ub - 1
    // For decrement loops with >: ub should become ub + 1
    // For reversed patterns, the logic is inverted
    Expr* One = ConstantFolder::synthesizeLiteral(m_Context.IntTy, m_Context,
                                                  /*val=*/1);
    if ((CondOp == BO_LT && !IsReversed) || (CondOp == BO_GT && IsReversed)) {
      // var < ub or ub > var: use ub - 1
      AdjustedUpperBound = BuildOp(BO_Sub, Clone(UpperBound), One);
    } else if ((CondOp == BO_GT && !IsReversed) ||
               (CondOp == BO_LT && IsReversed)) {
      // var > ub or ub < var: use ub + 1
      AdjustedUpperBound = BuildOp(BO_Add, Clone(UpperBound), One);
    }
  }

  // If stride is negative (decrement), negate it for getStaticSchedule
  if (!IsIncrement)
    Stride = BuildOp(UO_Minus, Stride);

  // The statements below are the loop's own, so they are taped.
  assert(m_CurrentLoop && "a canonical loop is differentiated in its region");
  llvm::SaveAndRestore<bool> SaveTapes(m_CurrentLoop->Tapes, true);
  llvm::SaveAndRestore<bool> SaveNeedsAtomicReverseWrites(
      m_NeedsAtomicReverseWrites);
  m_NeedsAtomicReverseWrites =
      reverseWritesMayOverlap(S, LoopVarDecl, m_Context);

  // Create variables for chunk bounds: threadlo, threadhi
  QualType IntTy = m_Context.IntTy;
  IdentifierInfo* ThreadLoII = CreateUniqueIdentifier("_t_chunklo");
  VarDecl* ThreadLoDecl = BuildVarDecl(IntTy, ThreadLoII, getZeroInit(IntTy));

  IdentifierInfo* ThreadHiII = CreateUniqueIdentifier("_t_chunkhi");
  VarDecl* ThreadHiDecl = BuildVarDecl(IntTy, ThreadHiII, getZeroInit(IntTy));

  // Build call to GetStaticSchedule(lo, hi, stride, &threadlo, &threadhi)
  llvm::SmallVector<Expr*, 5> ScheduleCallArgs;
  ScheduleCallArgs.push_back(LowerBound);
  ScheduleCallArgs.push_back(AdjustedUpperBound);
  ScheduleCallArgs.push_back(Stride);
  ScheduleCallArgs.push_back(BuildOp(UO_AddrOf, BuildDeclRef(ThreadLoDecl)));
  ScheduleCallArgs.push_back(BuildOp(UO_AddrOf, BuildDeclRef(ThreadHiDecl)));

  Expr* ScheduleCall =
      GetFunctionCall("GetStaticSchedule", "clad", ScheduleCallArgs);

  // Create forward sweep loop: for (i = threadlo; i <= threadhi; i += stride)
  // Use unique identifier to avoid conflicts when differentiating multiple
  // times
  IdentifierInfo* FwdLoopVarII =
      CreateUniqueIdentifier(LoopVarDecl->getNameAsString());
  VarDecl* FwdLoopVar = BuildVarDecl(LoopVarDecl->getType(), FwdLoopVarII,
                                     BuildDeclRef(ThreadLoDecl));

  Stmt* FwdInit = BuildDeclStmt(FwdLoopVar);

  // Condition: i <= threadhi (or appropriate comparison based on original)
  Expr* FwdCond = BuildOp((IsIncrement ? BO_LE : BO_GE),
                          BuildDeclRef(FwdLoopVar), BuildDeclRef(ThreadHiDecl));

  // Increment: i += stride
  Expr* FwdInc = BuildOp(BO_AddAssign, BuildDeclRef(FwdLoopVar), Clone(Stride));

  // Register loop variable replacement for Visit
  // This ensures references to the original loop variable in the body
  // are replaced with the new forward loop variable
  m_DeclReplacements[LoopVarDecl] = FwdLoopVar;

  // Differentiate the loop body for forward sweep.
  StmtDiff BodyDiff;
  if (isa<CompoundStmt>(Body)) {
    BodyDiff = Visit(Body);
  } else {
    beginScope(Scope::DeclScope);
    beginBlock(direction::forward);
    beginBlock(direction::reverse);
    StmtDiff SDiff = DifferentiateSingleStmt(Body);
    addToCurrentBlock(SDiff.getStmt(), direction::forward);
    addToCurrentBlock(SDiff.getStmt_dx(), direction::reverse);
    Stmt* Forward = endBlock(direction::forward);
    Stmt* Reverse = endBlock(direction::reverse);
    endScope();
    BodyDiff = {Forward, Reverse};
  }

  // Clear the replacement after Visit
  m_DeclReplacements.erase(LoopVarDecl);

  // Build forward loop
  Stmt* ForwardLoop =
      new (m_Context) ForStmt(m_Context, FwdInit, FwdCond, nullptr, FwdInc,
                              BodyDiff.getStmt(), noLoc, noLoc, noLoc);

  // Create reverse chunk variables
  VarDecl* RevThreadLoDecl = BuildVarDecl(
      IntTy, CreateUniqueIdentifier("_t_chunklo"), getZeroInit(IntTy));
  VarDecl* RevThreadHiDecl = BuildVarDecl(
      IntTy, CreateUniqueIdentifier("_t_chunkhi"), getZeroInit(IntTy));

  // Reuse the forward loop variable declaration for reverse loop
  // by creating a new VarDecl with the same identifier
  VarDecl* RevLoopVar =
      BuildVarDecl(FwdLoopVar->getType(), FwdLoopVar->getIdentifier(),
                   BuildDeclRef(RevThreadHiDecl));

  // Get the reverse body - it already references FwdLoopVar
  Stmt* ReverseLoopBody = BodyDiff.getStmt_dx();

  // We need to manually update all DeclRefExprs in the reverse body
  // that refer to FwdLoopVar to refer to RevLoopVar instead
  if (ReverseLoopBody) {
    class LoopVarReplacer : public RecursiveASTVisitor<LoopVarReplacer> {
    public:
      VarDecl* OldVar;
      VarDecl* NewVar;

      LoopVarReplacer(VarDecl* oldVar, VarDecl* newVar)
          : OldVar(oldVar), NewVar(newVar) {}

      bool VisitDeclRefExpr(DeclRefExpr* DRE) const {
        if (DRE->getDecl() == OldVar)
          DRE->setDecl(NewVar);
        return true;
      }
    };

    LoopVarReplacer replacer(FwdLoopVar, RevLoopVar);
    replacer.TraverseStmt(ReverseLoopBody);
  }

  // Create compound statement with declarations and loops
  // Forward: { int threadlo = 0, threadhi = 0;
  //            GetStaticSchedule(...);
  //            for (...) {...} }
  beginBlock(direction::forward);
  addToCurrentBlock(BuildDeclStmt(ThreadLoDecl));
  addToCurrentBlock(BuildDeclStmt(ThreadHiDecl));
  addToCurrentBlock(ScheduleCall);
  addToCurrentBlock(ForwardLoop);
  for (Stmt* S : m_OMPBlocks)
    addToCurrentBlock(S, direction::forward);
  m_OMPBlocks.clear();
  Stmt* ForwardBlock = endBlock(direction::forward);

  // Reverse: { int threadlo = 0, threadhi = 0;
  //            GetStaticSchedule(...);
  //            for (...) {...} }
  Stmt* ReverseBlock = nullptr;
  if (ReverseLoopBody) {
    // Use the chunk variables we already created
    llvm::SmallVector<Expr*, 5> RevScheduleCallArgs;
    RevScheduleCallArgs.push_back(Clone(LowerBound));
    RevScheduleCallArgs.push_back(Clone(AdjustedUpperBound));
    RevScheduleCallArgs.push_back(Clone(Stride));
    RevScheduleCallArgs.push_back(
        BuildOp(UO_AddrOf, BuildDeclRef(RevThreadLoDecl)));
    RevScheduleCallArgs.push_back(
        BuildOp(UO_AddrOf, BuildDeclRef(RevThreadHiDecl)));

    Expr* RevScheduleCall =
        GetFunctionCall("GetStaticSchedule", "clad", RevScheduleCallArgs);

    // Create the reverse loop using the reverse loop variable
    Stmt* RevInit = BuildDeclStmt(RevLoopVar);

    // Condition: rev_loop_var >= threadlo
    Expr* RevCond =
        BuildOp((IsIncrement ? BO_GE : BO_LE), BuildDeclRef(RevLoopVar),
                BuildDeclRef(RevThreadLoDecl));

    // Decrement: rev_loop_var -= stride
    Expr* RevInc =
        BuildOp(BO_SubAssign, BuildDeclRef(RevLoopVar), Clone(Stride));

    Stmt* ReverseLoop =
        new (m_Context) ForStmt(m_Context, RevInit, RevCond, nullptr, RevInc,
                                ReverseLoopBody, noLoc, noLoc, noLoc);

    beginBlock(direction::reverse);
    addToCurrentBlock(ReverseLoop, direction::reverse);
    addToCurrentBlock(RevScheduleCall, direction::reverse);
    addToCurrentBlock(BuildDeclStmt(RevThreadHiDecl), direction::reverse);
    addToCurrentBlock(BuildDeclStmt(RevThreadLoDecl), direction::reverse);
    for (Stmt* S : m_OMPReverseBlocks)
      addToCurrentBlock(S, direction::reverse);
    m_OMPReverseBlocks.clear();
    ReverseBlock = endBlock(direction::reverse);
  }
  endScope();
  return {ForwardBlock, ReverseBlock};
}

OMPClause* ReverseModeVisitor::BuildOMPPrivateClause(ArrayRef<Expr*> VarList,
                                                     SourceLocation StartLoc,
                                                     SourceLocation LParenLoc,
                                                     SourceLocation EndLoc) {
  llvm::SmallVector<Expr*, 8> Vars;
  llvm::SmallVector<Expr*, 8> PrivateCopies;

  for (Expr* RefExpr : VarList) {
    // Extract the variable declaration from the expression
    Expr* SimpleRefExpr = RefExpr->IgnoreParenImpCasts();
    auto* DRE = cast<DeclRefExpr>(SimpleRefExpr);
    ValueDecl* D = DRE->getDecl();

    // Get the type without qualifiers
    QualType Type = D->getType().getNonReferenceType().getUnqualifiedType();

    // Build a private copy variable using VarDecl::Create directly
    // This matches the behavior of buildVarDecl in ActOnOpenMPPrivateClause
    DeclContext* DC = m_Sema.CurContext;
    IdentifierInfo* II = &m_Context.Idents.get(D->getName());
    TypeSourceInfo* TInfo = m_Context.getTrivialTypeSourceInfo(Type, noLoc);

    VarDecl* VDPrivate =
        VarDecl::Create(m_Context, DC, noLoc, noLoc, II, Type, TInfo, SC_None);

    // Mark it as implicit to match ActOnOpenMPPrivateClause behavior
    VDPrivate->setImplicit();

    // Create a DeclRefExpr using DeclRefExpr::Create directly
    // This matches the behavior of buildDeclRefExpr in ActOnOpenMPPrivateClause
    VDPrivate->setReferenced();
    VDPrivate->markUsed(m_Context);

    DeclRefExpr* VDPrivateRefExpr = DeclRefExpr::Create(
        m_Context, NestedNameSpecifierLoc(), noLoc, VDPrivate,
        /*RefersToEnclosingVariableOrCapture=*/false, noLoc,
        RefExpr->getType().getUnqualifiedType(), VK_LValue);

    // Add to the lists
    Vars.push_back(RefExpr->IgnoreParens());
    PrivateCopies.push_back(VDPrivateRefExpr);
  }

  assert(!Vars.empty());

  // Use invalid source locations since we're building this synthetically
  return OMPPrivateClause::Create(m_Context, StartLoc, LParenLoc, EndLoc, Vars,
                                  PrivateCopies);
}

/// Wrap \p Update in `#pragma omp atomic`, so that threads adding to the same
/// adjoint do not lose each other's work.
static Stmt* buildAtomicUpdate(Sema& S, Expr* Update, SourceLocation StartLoc,
                               SourceLocation EndLoc) {
  DeclarationNameInfo DirName;
  llvm::SmallVector<OMPClause*, 0> NoClauses;
  return CLAD_COMPAT_CLANG19_SemaOpenMP(S)
      .ActOnOpenMPExecutableDirective(OMPD_atomic, DirName, OMPD_unknown,
                                      NoClauses, Update, StartLoc, EndLoc)
      .get();
}

Stmt* ReverseModeVisitor::BuildSharedAdjointUpdate(Expr* Update) {
  if (!m_NeedsAtomicReverseWrites)
    return Update;
  if (Stmt* Atomic = buildAtomicUpdate(m_Sema, Update, noLoc, noLoc))
    return Atomic;
  return Update;
}

/// Build `reduction(+: Vars)`, which is how a clause gives its adjoint a copy
/// per thread that starts at the identity and is summed back at the end.
static OMPClause* buildSumReduction(Sema& S, ASTContext& Ctx,
                                    ArrayRef<Expr*> Vars,
                                    SourceLocation StartLoc,
                                    SourceLocation LParenLoc,
                                    SourceLocation EndLoc) {
  CXXScopeSpec ReductionIdScopeSpec;
  DeclarationName Plus =
      Ctx.DeclarationNames.getCXXOperatorName(clang::OO_Plus);
  DeclarationNameInfo ReductionId(Plus, StartLoc);
  return CLAD_COMPAT_CLANG19_SemaOpenMP(S).ActOnOpenMPReductionClause(
      Vars, CLAD_COMPAT_CLANG21_createModifier(OMPC_REDUCTION_unknown),
      StartLoc, LParenLoc, noLoc, noLoc, EndLoc, ReductionIdScopeSpec,
      ReductionId);
}

std::array<OMPClause*, 3>
ReverseModeVisitor::VisitOMPPrivateClause(const OMPPrivateClause* C) {
  llvm::SmallVector<Expr*, 16> Vars;
  llvm::SmallVector<Expr*, 16> DiffVars;
  Vars.reserve(C->varlist_size());
  DiffVars.reserve(C->varlist_size());
  for (const auto* Var : CLAD_COMPAT_CLANG20_getvarlist(C)) {
    DiffVars.push_back(Visit(Var).getExpr_dx());
    Vars.push_back(Clone(Var));
  }
  // The primal's copy is private because each thread writes it before reading
  // it; the adjoint is the other way round, since the reverse sweep only ever
  // accumulates into it, and a private copy leaves every thread adding to
  // whatever was on the stack. A reduction starts each copy at the identity,
  // as the clauses below already arrange for theirs. Summing the copies back
  // adds nothing as long as the region writes the variable before reading it,
  // which is what private asks of it.
  //
  // A reduction needs a type '+' accepts. For anything else the adjoint stays
  // private, uninitialised as before, and says so rather than letting the
  // generated clause fail to compile inside the user's pragma.
  bool Reducible = llvm::all_of(DiffVars, [](const Expr* E) {
    return E && E->getType().getNonReferenceType()->isArithmeticType();
  });
  if (!Reducible)
    diag(DiagnosticsEngine::Warning, C->getBeginLoc(),
         "adjoints of private variables are accumulated per thread, which "
         "needs a type '+' accepts; this one is left uninitialised")
        << C->getBeginLoc();
  OMPClause* AdjointClause =
      Reducible
          ? buildSumReduction(m_Sema, m_Context, DiffVars, C->getBeginLoc(),
                              C->getLParenLoc(), C->getEndLoc())
          : CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPPrivateClause(
                DiffVars, C->getBeginLoc(), C->getLParenLoc(), C->getEndLoc());
  return {CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPPrivateClause(
              Vars, C->getBeginLoc(), C->getLParenLoc(), C->getEndLoc()),
          CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPPrivateClause(
              Vars, C->getBeginLoc(), C->getLParenLoc(), C->getEndLoc()),
          AdjointClause};
}

std::array<OMPClause*, 3>
ReverseModeVisitor::VisitOMPFirstprivateClause(const OMPFirstprivateClause* C) {
  llvm::SmallVector<Expr*, 16> Vars;
  llvm::SmallVector<Expr*, 16> DiffVars;
  Vars.reserve(C->varlist_size());
  DiffVars.reserve(C->varlist_size());
  for (const auto* Var : CLAD_COMPAT_CLANG20_getvarlist(C)) {
    DiffVars.push_back(Visit(Var).getExpr_dx());
    Vars.push_back(Clone(Var));
  }
  return {CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPFirstprivateClause(
              Vars, C->getBeginLoc(), C->getLParenLoc(), C->getEndLoc()),
          CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPFirstprivateClause(
              Vars, C->getBeginLoc(), C->getLParenLoc(), C->getEndLoc()),
          buildSumReduction(m_Sema, m_Context, DiffVars, C->getBeginLoc(),
                            C->getLParenLoc(), C->getEndLoc())};
}

std::array<OMPClause*, 3>
ReverseModeVisitor::VisitOMPSharedClause(const OMPSharedClause* C) {
  llvm::SmallVector<Expr*, 16> Vars;
  llvm::SmallVector<Expr*, 16> DiffVars;
  Vars.reserve(C->varlist_size());
  DiffVars.reserve(C->varlist_size());
  for (const auto* Var : CLAD_COMPAT_CLANG20_getvarlist(C)) {
    DiffVars.push_back(Visit(Var).getExpr_dx());
    Vars.push_back(Clone(Var));
  }
  return {CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPSharedClause(
              Vars, C->getBeginLoc(), C->getLParenLoc(), C->getEndLoc()),
          CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPSharedClause(
              Vars, C->getBeginLoc(), C->getLParenLoc(), C->getEndLoc()),
          buildSumReduction(m_Sema, m_Context, DiffVars, C->getBeginLoc(),
                            C->getLParenLoc(), C->getEndLoc())};
}

std::array<OMPClause*, 3>
ReverseModeVisitor::VisitOMPReductionClause(const OMPReductionClause* C) {
  llvm::SmallVector<Expr*, 16> Vars;
  llvm::SmallVector<Expr*, 16> DiffVars;
  Vars.reserve(C->varlist_size());
  DiffVars.reserve(C->varlist_size());
  for (const auto* Var : CLAD_COMPAT_CLANG20_getvarlist(C)) {
    DiffVars.push_back(Visit(Var).getExpr_dx());
    Vars.push_back(Clone(Var));
  }
  CXXScopeSpec ReductionIdScopeSpec;
  ReductionIdScopeSpec.Adopt(C->getQualifierLoc());
  DeclarationNameInfo NameInfo = C->getNameInfo();
  assert(NameInfo.getAsString() == "operator+" &&
         "Only support reduction with operator+");
  return {CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPReductionClause(
              Vars, CLAD_COMPAT_CLANG21_getModifier(C), C->getBeginLoc(),
              C->getLParenLoc(), C->getModifierLoc(), C->getColonLoc(),
              C->getEndLoc(), ReductionIdScopeSpec, NameInfo),
          BuildOMPPrivateClause(Vars, C->getBeginLoc(), C->getLParenLoc(),
                                C->getEndLoc()),
          CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPFirstprivateClause(
              DiffVars, C->getBeginLoc(), C->getLParenLoc(), C->getEndLoc())};
}

StmtDiff ReverseModeVisitor::VisitOMPExecutableDirective(
    const OMPExecutableDirective* D) {
  llvm::SmallVector<OMPClause*, 16> OrigClauses;
  llvm::SmallVector<OMPClause*, 16> DiffClauses;
  ArrayRef<OMPClause*> Clauses = D->clauses();
  OrigClauses.reserve(Clauses.size());
  DiffClauses.reserve(Clauses.size());
  for (auto* I : Clauses) {
    assert(I);
    CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).StartOpenMPClause(
        I->getClauseKind());
    auto Clauses = Visit(I);
    CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).EndOpenMPClause();
    OrigClauses.push_back(Clauses[0]);
    assert(Clauses[2]);
    DiffClauses.push_back(Clauses[1]);
    DiffClauses.push_back(Clauses[2]);
  }
  StmtDiff AssociatedSDiff;
  if (D->hasAssociatedStmt() && D->getAssociatedStmt()) {
    const auto* CS = D->getInnermostCapturedStmt()->getCapturedStmt();

    // For reverse mode, we need to create two separate OpenMP regions:
    // one for the forward sweep and one for the reverse sweep.

    // Set the flag to indicate we are inside an OpenMP block
    llvm::SaveAndRestore<bool> SaveisInsideOMPBlock(isInsideOMPBlock);
    isInsideOMPBlock = true;
    // An enclosing loop keeps its accumulators outside this region, where
    // every thread would share them, so none of them is visible in here.
    LoopScope Region(*this);
    Region.Sums = nullptr;

    CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPRegionStart(
        OMPD_parallel, getCurrentScope());
    StmtDiff BodyDiff;
    {
      Sema::CompoundScopeRAII CompoundScope(m_Sema);
      if (isOpenMPLoopDirective(D->getDirectiveKind())) {
        const auto* FS = cast<ForStmt>(CS);
        Region.Facts = &m_DiffReq.getLoopFacts(FS);
        // For the body alone. What is summed here is declared in the region
        // the body belongs to, so a read reaching this scope afterwards --
        // the reverse region is built from it -- would name a variable
        // declared in a region it sits outside of.
        llvm::SaveAndRestore<LoopScope*> SumHere(
            Region.Sums, Region.Facts->IndVar ? &Region : nullptr);
        BodyDiff = DifferentiateCanonicalLoop(FS);
      } else {
        BodyDiff = Visit(CS);
      }
    }
    Stmt* Forward = CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema)
                        .ActOnOpenMPRegionEnd(BodyDiff.getStmt(), OrigClauses)
                        .get();

    CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).ActOnOpenMPRegionStart(
        OMPD_parallel, getCurrentScope());
    // Visit twice, but use only the result of the first visit, for capture
    // variables only.
    {
      Sema::CompoundScopeRAII CompoundScope(m_Sema);
      Stmts temp;
      m_Globals.swap(temp);
      if (isOpenMPLoopDirective(D->getDirectiveKind())) {
        const auto* FS = cast<ForStmt>(CS);
        DifferentiateCanonicalLoop(FS);
      } else {
        StmtDiff SecondDiff = Visit(CS);
        auto& II = m_Context.Idents.get("_clad_reverse_guard");
        DeclarationNameInfo CritDirName(DeclarationName(&II), D->getBeginLoc());
        llvm::SmallVector<OMPClause*, 0> NoClauses;
        Stmt* ProtectedReverse =
            CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema)
                .ActOnOpenMPExecutableDirective(
                    OMPD_critical, CritDirName, OMPD_unknown, NoClauses,
                    SecondDiff.getStmt_dx(), D->getBeginLoc(), D->getEndLoc())
                .get();
        BodyDiff = {BodyDiff.getStmt(), ProtectedReverse};
      }
      m_Globals.swap(temp);
    }
    // Every thread adds to such an adjoint at the same index. Each sums its
    // share into an accumulator declared inside the region, so it has one of
    // its own, and adds it once under `omp atomic`: one update per thread in
    // place of one racing store per iteration.
    if (!Region.Accumulators.empty()) {
      Stmts Body;
      for (const LoopScope::Accumulator& A : Region.Accumulators) {
        // Made while the forward region was open, so that is its context. It
        // belongs to the reverse region, which declares it.
        A.Acc->setDeclContext(m_Sema.CurContext);
        Body.push_back(BuildDeclStmt(A.Acc));
      }
      Body.push_back(BodyDiff.getStmt_dx());
      for (const LoopScope::Accumulator& A : Region.Accumulators)
        Body.push_back(buildAtomicUpdate(
            m_Sema, BuildOp(BO_AddAssign, A.Target, BuildDeclRef(A.Acc)),
            D->getBeginLoc(), D->getEndLoc()));
      BodyDiff = {BodyDiff.getStmt(), MakeCompoundStmt(Body)};
    }

    Stmt* Reverse =
        CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema)
            .ActOnOpenMPRegionEnd(BodyDiff.getStmt_dx(), DiffClauses)
            .get();

    AssociatedSDiff = {Forward, Reverse};
  }
  DeclarationNameInfo DirName;
  OpenMPDirectiveKind CancelRegion = OMPD_unknown;
  return {CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema)
              .ActOnOpenMPExecutableDirective(
                  OMPD_parallel, DirName, CancelRegion, OrigClauses,
                  AssociatedSDiff.getStmt(), D->getBeginLoc(), D->getEndLoc())
              .get(),
          CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema)
              .ActOnOpenMPExecutableDirective(OMPD_parallel, DirName,
                                              CancelRegion, DiffClauses,
                                              AssociatedSDiff.getStmt_dx(),
                                              D->getBeginLoc(), D->getEndLoc())
              .get()};
}
StmtDiff
ReverseModeVisitor::VisitOMPParallelDirective(const OMPParallelDirective* D) {
  DeclarationNameInfo DirName;
  CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).StartOpenMPDSABlock(
      OMPD_parallel, DirName, nullptr, D->getBeginLoc());
  StmtDiff SDiff = VisitOMPExecutableDirective(D);
  CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).EndOpenMPDSABlock(SDiff.getStmt());
  return SDiff;
}
StmtDiff ReverseModeVisitor::VisitOMPParallelForDirective(
    const OMPParallelForDirective* D) {
  DeclarationNameInfo DirName;
  CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).StartOpenMPDSABlock(
      OMPD_parallel, DirName, nullptr, D->getBeginLoc());
  StmtDiff SDiff = VisitOMPExecutableDirective(D);
  CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema).EndOpenMPDSABlock(SDiff.getStmt());
  return SDiff;
}

StmtDiff
ReverseModeVisitor::VisitOMPCriticalDirective(const OMPCriticalDirective* D) {
  StmtDiff BodyDiff = Visit(D->getAssociatedStmt());
  DeclarationNameInfo DirName = D->getDirectiveName();
  OpenMPDirectiveKind CancelRegion = OMPD_unknown;
  llvm::SmallVector<OMPClause*, 0> Clauses;

  Stmt* ForwardCritical =
      CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema)
          .ActOnOpenMPExecutableDirective(OMPD_critical, DirName, CancelRegion,
                                          Clauses, BodyDiff.getStmt(),
                                          D->getBeginLoc(), D->getEndLoc())
          .get();

  Stmt* ReverseCritical =
      CLAD_COMPAT_CLANG19_SemaOpenMP(m_Sema)
          .ActOnOpenMPExecutableDirective(OMPD_critical, DirName, CancelRegion,
                                          Clauses, BodyDiff.getStmt_dx(),
                                          D->getBeginLoc(), D->getEndLoc())
          .get();

  return {ForwardCritical, ReverseCritical};
}
} // namespace clad