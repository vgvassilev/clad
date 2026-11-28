#ifndef CLAD_DIFF_PLANNER_H
#define CLAD_DIFF_PLANNER_H

#include "clad/Differentiator/DerivedFnCollector.h"
#include "clad/Differentiator/DiffMode.h"
#include "clad/Differentiator/DynamicGraph.h"
#include "clad/Differentiator/Options.h"
#include "clad/Differentiator/ParseDiffArgsTypes.h"
#include "clad/Differentiator/Timers.h"

#include "clang/AST/Decl.h"
#include "clang/AST/DeclBase.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/Type.h"
#include "clang/AST/TypeLoc.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Basic/SourceLocation.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Compiler.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <unordered_map>
#include <vector>

namespace clang {
class CallExpr;
class CompilerInstance;
class DeclGroupRef;
class Expr;
class ForStmt;
class FunctionDecl;
class ParmVarDecl;
class Sema;
class Type;
class VarDecl;
} // namespace clang

namespace clad {
/// The loop analysis lives in lib/, so a request names its results without
/// seeing how they are built.
struct FunctionLoopFacts;
class AccessAnalysis;
/// The analyses describe what they look for in lib/Differentiator, and a
/// request only names their verdicts: the enumerators have a fixed underlying
/// type so that naming them here needs no definition.
enum class AnalysisMiss : std::uint8_t;
enum class AnalysisId : std::uint8_t;
struct UnexplainedRecord;
struct AnalysisMissRecord;
struct AnalysisMisses;
struct LoopFacts;
struct WrittenExtent;

using OwnedAnalysisContexts =
    llvm::SmallVector<std::unique_ptr<clang::AnalysisDeclContext>, 4>;
using ParamSet = std::set<const clang::ParmVarDecl*>;
using ParamInfo = std::map<const clang::FunctionDecl*, ParamSet>;
/// The source ranges where clad was switched on, in order.
using DiffInterval = std::vector<clang::SourceRange>;
/// Where each `#pragma clad checkpoint loop` is.
using CheckpointPragmas = std::set<clang::SourceLocation>;

/// Reports a clad entry-point call in the initialiser of a variable the
/// compiler has to work out before clad is handed the declaration, and says
/// what to write instead. clad cannot fix such a call: by the time the
/// declaration reaches this plugin the compiler has already diagnosed the
/// initialiser. See #2188.
void DiagnoseConstantInitRequests(clang::Sema& S, const DiffInterval& Interval,
                                  clang::DeclGroupRef DGR);

/// A read-only, AD-oriented view over the primal being differentiated: it
/// wraps the primal FunctionDecl and surfaces the AD-relevant facts the
/// FunctionDecl itself does not. Recording such facts here, rather than
/// rediscovering them inside a visitor, keeps them available to every visitor
/// and correct after a request is copied and re-pointed at another Function.
/// \ingroup pipeline
struct DiffRequest {
  /// Recognises a C heap-memory builtin call and centralises the invariants
  /// reverse mode must preserve for it, so all memory-op reasoning goes through
  /// one place instead of ad-hoc name checks scattered across the code base.
  /// The planner uses it to record which pointers are reallocated in place; the
  /// reverse-mode visitor uses it to emit and undo the resize.
  class AllocCallInfo {
  public:
    enum class Kind : std::uint8_t { None, Malloc, Calloc, Realloc, Free };

    AllocCallInfo() = default;

    // Recognise E as a memory builtin; Kind::None if it is not one. Strips the
    // C-style cast that wraps the call (e.g. `(double*)realloc(...)`), so
    // IgnoreParenCasts, not IgnoreParenImpCasts, is required here.
    [[nodiscard]] static AllocCallInfo recognize(clang::Expr* E) {
      auto* CE = llvm::dyn_cast_or_null<clang::CallExpr>(
          E ? E->IgnoreParenCasts() : nullptr);
      if (!CE)
        return {};
      const clang::FunctionDecl* FD = CE->getDirectCallee();
      // getName() asserts on non-identifier names (operators, constructors),
      // which vector/STL code produces; the builtins are plain identifiers.
      if (!FD || !FD->getDeclName().isIdentifier())
        return {};
      Kind k = llvm::StringSwitch<Kind>(FD->getName())
                   .Case("malloc", Kind::Malloc)
                   .Case("calloc", Kind::Calloc)
                   .Case("realloc", Kind::Realloc)
                   .Case("free", Kind::Free)
                   .Default(Kind::None);
      return AllocCallInfo(k, CE);
    }

    [[nodiscard]] Kind getKind() const { return m_Kind; }
    [[nodiscard]] clang::CallExpr* getCall() const { return m_Call; }

    // The number-of-bytes operand that a following memset must zero:
    // malloc(n) -> n, realloc(p, n) -> n. calloc self-zeroes and needs no
    // memset, so it (and free/none) report null here.
    [[nodiscard]] clang::Expr* memsetByteSize() const {
      switch (m_Kind) {
      case Kind::Malloc:
        return m_Call->getArg(0);
      case Kind::Realloc:
        return m_Call->getArg(1);
      default:
        return nullptr;
      }
    }

    // True for an in-place `p = realloc(p, n)`: the LHS is realloc's own
    // pointer argument. Only then may the reallocated pointer be kept across
    // the call (realloc frees the old block, so a saved pointer would dangle).
    [[nodiscard]] bool isInPlaceRealloc(const clang::Expr* LHS) const {
      if (m_Kind != Kind::Realloc || m_Call->getNumArgs() == 0)
        return false;
      const auto* LDRE =
          llvm::dyn_cast<clang::DeclRefExpr>(LHS->IgnoreParenCasts());
      const auto* ArgDRE = llvm::dyn_cast<clang::DeclRefExpr>(
          m_Call->getArg(0)->IgnoreParenCasts());
      return LDRE && ArgDRE && LDRE->getDecl() == ArgDRE->getDecl();
    }

    // The pointer variable of an in-place `p = realloc(p, n)`, or null.
    [[nodiscard]] const clang::VarDecl*
    getInPlaceReallocPtr(const clang::Expr* LHS) const {
      if (!isInPlaceRealloc(LHS))
        return nullptr;
      return llvm::dyn_cast<clang::VarDecl>(
          llvm::cast<clang::DeclRefExpr>(LHS->IgnoreParenCasts())->getDecl());
    }

  private:
    AllocCallInfo(Kind k, clang::CallExpr* c) : m_Kind(k), m_Call(c) {}
    Kind m_Kind = Kind::None;
    clang::CallExpr* m_Call = nullptr;
  };

private:
  /// Based on To-Be-Recorded analysis performed before differentiation, tells
  /// UsefulToStoreGlobal whether a variable with a given SourceLocation has to
  /// be stored before being changed or not.
  mutable struct TbrRunInfo {
    std::set<const clang::Stmt*> ToBeRecorded;
    ParamInfo m_ModifiedParams;
    ParamInfo m_UsedParams;
    bool HasAnalysisRun = false;
  } m_TbrRunInfo;

  mutable struct ActivityRunInfo {
    std::set<const clang::VarDecl*> VariedDecls;
    std::set<const clang::Stmt*> VariedS;
    /// Whether a call of the primal has a varied argument. Only filled for
    /// requests varied analysis has run on; see shouldHavePushforward().
    llvm::DenseMap<const clang::CallExpr*, bool> VariedCalls;
    bool HasAnalysisRun = false;
  } m_ActivityRunInfo;

  mutable struct UsefulRunInfo {
    std::set<const clang::VarDecl*> UsefulDecls;
    bool HasAnalysisRun = false;
  } m_UsefulRunInfo;

  /// Cache for hasEarlyReturns(): whether the primal body has a return that is
  /// not in tail position. A property of the Function, computed once on demand.
  mutable struct EarlyReturnInfo {
    bool HasEarlyReturns = false;
    bool HasAnalysisRun = false;
  } m_EarlyReturnInfo;

  /// Cache for hasBreakOrContinue(), per loop body: asked at every return
  /// inside the loop, so walked once.
  mutable llvm::DenseMap<const clang::Stmt*, bool> m_BreakOrContinueInfo;

  /// Cache for mayHaveNullTangent(): the primal's pointer variables that may
  /// be given a null tangent. A property of the Function, computed once on
  /// demand.
  mutable struct NullTangentInfo {
    std::set<const clang::VarDecl*> MaybeNullPtrs;
    bool HasAnalysisRun = false;
  } m_NullTangentInfo;

  /// The primal's local variables and parameters it may write. A property of
  /// the Function, so worked out once and kept.
  mutable struct WrittenVarInfo {
    std::set<const clang::VarDecl*> Written;
    bool HasAnalysisRun = false;
    /// Cached result of writesOnlyLocals(), computed on first use.
    std::optional<bool> OnlyLocals;
  } m_WrittenVarInfo;

  /// The locals of the primal's loops the reverse pass can compute again
  /// instead of storing. A property of the Function, so worked out once.
  mutable struct RecomputeInfo {
    llvm::SmallPtrSet<const clang::VarDecl*, 8> Locals;
    llvm::DenseMap<const clang::VarDecl*, AnalysisMiss> Why;
    bool HasAnalysisRun = false;
  } m_RecomputeInfo;

  /// The calls of the primal's body whose results nothing reads. A property
  /// of the Function, so worked out once and kept.
  mutable struct UnreadCallInfo {
    std::set<const clang::Stmt*> Unread;
    bool HasAnalysisRun = false;
  } m_UnreadCallInfo;

  /// The stores of outputs the pullback's forward sweep leaves out
  /// (isDeadOutputStore), worked out once.
  mutable struct DeadStoreInfo {
    std::set<const clang::Stmt*> Dead;
    bool HasAnalysisRun = false;
  } m_DeadStoreInfo;
  void findDeadOutputStores() const;
  /// Records, for -fcheck-analysis-reasons, each fact of \p Facts the loop
  /// analysis left conservative without the miss that made it so.
  void fileUnexplainedLoopFacts(const FunctionLoopFacts& Facts) const;
  /// What may block a store into an output from being dead, for the search
  /// to lift when it looks for the reason one is kept.
  enum class DeadStoreLift : std::uint8_t { None, Restrict, Effects, Unplaced };
  /// The stores into an output nothing reads, with \p Lift lifted.
  std::set<const clang::Stmt*> deadOutputStores(DeadStoreLift Lift) const;
  /// The calls of the primal's body that write their arguments inside a
  /// larger expression. A property of the Function, so worked out once.
  mutable struct CallInExpressionInfo {
    std::set<const clang::Stmt*> Calls;
    bool HasAnalysisRun = false;
  } m_CallInExpressionInfo;

  /// What the loop analysis proved about the primal, worked out once on first
  /// use. Held by pointer: a request is copied often, and every copy of a
  /// function has the same facts.
  mutable std::shared_ptr<const FunctionLoopFacts> m_LoopFacts;

  /// Runs the loop analysis on first use and hands back what it proved.
  const FunctionLoopFacts& getLoopFacts() const;

  /// What an analysis looked for in this function and did not find.
  ///
  /// An analysis with a result of its own keeps its misses there, beside the
  /// facts they explain. A data-flow analysis has no such result, so it files
  /// them here. Held by pointer, and defined where the analyses are, so this
  /// header does not carry the table with it.
  mutable std::shared_ptr<AnalysisMisses> m_Misses;

public:
  /// The primal body's tail-position return -- the one an early-return encoder
  /// lets control fall through to, as opposed to an early return that needs a
  /// jump/call. Null when the body does not end in a return. O(1): reads
  /// Function's body directly, so a copied request re-pointed at a new Function
  /// (a lambda's operator(), a pullback callee) answers for its own Function.
  const clang::ReturnStmt* getTailReturn() const;

  /// Whether the primal body has a return that is not the tail return -- one
  /// the reverse mode must encode with the early-return lambda. A fact about
  /// the primal, read directly off Function's body (returns inside nested
  /// lambdas belong to their own function and are skipped). A void function
  /// seeds no return value, so its returns skip the encoding.
  bool hasEarlyReturns() const;

  /// The parameters the primal writes its result through, in parameter order:
  /// non-const lvalue references to a floating point type. Only a function
  /// returning void has them -- it has nowhere else to put a result -- and
  /// only one whose derivative can carry a return type of its own, which is
  /// what utils::CanReturnOutputTangent answers. Empty for every other
  /// function. Reads Function's parameters directly, so a copied request
  /// re-pointed at another Function answers for its own.
  llvm::SmallVector<const clang::ParmVarDecl*, 2> getOutputParams() const;

  /// The parameter whose tangent this request's derivative returns, or null
  /// when the derivative keeps the primal's void return type. There is one
  /// only when the primal writes through exactly one: forward mode hands back
  /// a single tangent, so any choice among several would be a guess.
  ///
  /// utils::GetDerivativeType gives the derivative its return type by this
  /// same rule, and ExtractDerivedFnTraitsForwMode repeats it from the header
  /// side; where the three disagree CladFunction::execute calls through a
  /// type whose return it has wrong.
  const clang::ParmVarDecl* getOutputTangentParam() const;

  /// Whether the loop whose body is \p LoopBody has a `break` or `continue`
  /// of its own -- not one of a nested loop, nor a `break` of a switch in
  /// it. A fact about the primal, needed before the visitor reaches the
  /// statement: a return can come before the break or continue that makes
  /// the loop record its control flow.
  bool hasBreakOrContinue(const clang::Stmt* LoopBody) const;

  /// Whether the tangent of the primal's pointer variable \p VD may be null at
  /// run time. Clad cannot synthesize a tangent buffer for a const-qualified
  /// pointer parameter, because its size is unknown, so a pushforward call
  /// receives a null tangent for it, spelling "the derivative of this argument
  /// is identically zero". A pointer of the body derived from such a parameter
  /// -- and one clad has no tangent to give at all -- inherits that, so forward
  /// mode has to guard the reads through their tangents. Every other tangent is
  /// either a buffer clad allocated or a pointer the caller has to provide, and
  /// is therefore never null. Answers false for a non-pointer, and for a
  /// variable belonging to a function other than this request's.
  bool mayHaveNullTangent(const clang::VarDecl* VD) const;

  /// Whether the primal may write the local variable or parameter \p VD.
  /// "Write" is meant broadly, as anything that can change the value between
  /// two points of the body: an assignment, an increment, a taken address, or
  /// a bind to a non-const reference. A variable this answers false for holds
  /// the same value throughout the call, so the reverse sweep may read it and
  /// see what the forward sweep saw -- which is what lets a loop's iteration
  /// count be recomputed from its bounds rather than counted.
  ///
  /// Answers true, conservatively, for anything it cannot see through: a
  /// variable with static or external storage (a callee may write it), and one
  /// belonging to a function other than this request's.
  bool writesVariable(const clang::VarDecl* VD) const;
  /// Whether \p E uses only parameters that the function never writes,
  /// combined with arithmetic, comparison and logical operators. Such an
  /// expression has the same value anywhere in the body. Globals do not
  /// qualify: a callee can write them without the body showing it.
  bool readsOnlyUnwrittenParams(const clang::Expr* E) const;
  /// Whether the function, and what it calls, stores only to its own locals
  /// and to blocks it allocates, as the access layer finds, and calls
  /// nothing it cannot see into. If so, memory it loads from is not changed
  /// by the function.
  bool writesOnlyLocals() const;
  /// Whether the reverse pass can compute the initial value of \p VD, a local
  /// declared in the body of a loop, again when it enters an iteration,
  /// instead of storing it (see findRecomputableLocals).
  bool isRecomputableInLoop(const clang::VarDecl* VD) const;
  /// Why the reverse sweep does not compute \p VD again, a local declared
  /// directly in a counted loop's body; None if it does or is no such local.
  AnalysisMiss whyNotRecomputed(const clang::VarDecl* VD) const;

  /// Whether \p S, a statement of the primal's body, is a call whose results
  /// nothing reads, so the forward sweep need not run it. False where the
  /// liveness analysis is off.
  bool isUnreadCall(const clang::Stmt* S) const;
  /// Whether \p Arg is an argument of a call whose callee leaves what it
  /// points to as it found it, so that nothing has to put that back.
  bool calleePutsBack(const clang::Expr* Arg) const;
  /// Whether \p S, in a pullback, is `p[i] = e` storing an output nothing
  /// reads: p a __restrict parameter the function does not put back, TBR
  /// stores nothing for it, and every read of the function that sees the
  /// store is a term of such a store's right side, which its reverse does
  /// not need the value of. The forward sweep of the pullback may leave it
  /// out: a caller that needs what p points to after the pullback puts it
  /// back itself, as it does for any call writing there.
  bool isDeadOutputStore(const clang::Stmt* S) const;
  /// Whether \p CE writes its arguments and its value is an operand of
  /// another expression, not a whole statement, an initializer or the
  /// right-hand side of an assignment.
  bool isCallInExpression(const clang::CallExpr* CE) const;

  /// What is known about the loop \p S, or an empty result when nothing is.
  /// Reading the facts does not build anything: a caller that wants a
  /// trip-count expression builds it from Init and Bound.
  const LoopFacts& getLoopFacts(const clang::Stmt* S) const;

  /// The extent each parameter of Function is written over, in parameter
  /// order, or empty when there is no Function to look at.
  llvm::ArrayRef<WrittenExtent> getWrittenExtents() const;
  /// Prints, for each call in this request's function, whether its pullback
  /// needs saved state and whether the call contributes nothing.
  void printCallEdges(llvm::raw_ostream& OS) const;
  /// Whether shouldBeRecorded() answers from TBR's results: TBR is on and has
  /// run, or can run now. Otherwise its answer says nothing.
  bool hasRecordedAnswers() const {
    return EnableTBRAnalysis &&
           (m_TbrRunInfo.HasAnalysisRun || m_AnalysisDC != nullptr);
  }

  /// Files what an analysis looked for at \p At and did not find.
  ///
  /// The same record twice is a data-flow analysis reaching the same
  /// statement again, not two things to report, so the second is dropped.
  void recordMiss(AnalysisMiss M, clang::SourceLocation At,
                  const clang::Stmt* S = nullptr) const;
  llvm::ArrayRef<AnalysisMissRecord> getAnalysisMisses() const;
  /// Records that analysis \p A kept what is at \p At for no reason it can
  /// name. An analysis that falls back keeps what it cannot show unneeded,
  /// and files either the miss that made it fall back or this.
  void recordUnexplained(AnalysisId A, clang::SourceLocation At,
                         const clang::Stmt* S = nullptr) const;
  llvm::ArrayRef<UnexplainedRecord> getUnexplained() const;
  /// Why the planner has no summary of what the pullback of a callee reads,
  /// for each callee it gave none: the miss TBR keeps its arguments for.
  llvm::DenseMap<const clang::FunctionDecl*, AnalysisMiss> NoSummaryWhy;

  /// Function to be differentiated.
  const clang::FunctionDecl* Function = nullptr;
  /// Name of the base function to be differentiated. Can be different from
  /// function->getNameAsString() when higher-order derivatives are computed.
  std::string BaseFunctionName = {};
  /// Current derivative order to be computed.
  unsigned CurrentDerivativeOrder = 1;
  /// Highest requested derivative order.
  unsigned RequestedDerivativeOrder = 1;
  /// Context in which the function is being called, or a call to
  /// clad::gradient/differentiate, where function is the first arg.
  clang::Expr* CallContext = nullptr;
  /// Args provided to the call to clad::gradient/differentiate.
  const clang::Expr* Args = nullptr;
  /// Indexes of global GPU args of function as a subset of Args.
  std::vector<size_t> CUDAGlobalArgsIndexes;
  /// Pointer variables that are the target of an in-place `p = realloc(p, n)`
  /// in this function, collected by DiffCollector during planning. Reverse
  /// mode gives exactly these an allocation-size shadow so the realloc can be
  /// undone; other allocated pointers get none. Empty unless the body
  /// reallocates in place.
  std::set<const clang::VarDecl*> InPlaceReallocPtrs;
  /// Whether VD is reallocated in place somewhere in this function.
  bool isInPlaceReallocated(const clang::VarDecl* VD) const {
    return InPlaceReallocPtrs.count(VD) != 0;
  }
  /// The calls in this function's body that move a derivative through a
  /// global's adjoint, whatever their arguments; only a pullback can.
  std::set<const clang::Expr*> ActiveGlobalCalls;
  /// The arguments of the calls in this function's body that write
  /// something, and that the reverse sweep evaluates once: with the writes
  /// they make, outermost first, for one bound to a reference, and none for a
  /// number passed by value, which is kept.
  std::map<const clang::Expr*, llvm::SmallVector<const clang::Expr*, 2>>
      ArgWrites;
  /// The writes of \p Arg, if it is one of ArgWrites; null otherwise.
  const llvm::SmallVectorImpl<const clang::Expr*>*
  argWrites(const clang::Expr* Arg) const {
    auto found = ArgWrites.find(Arg);
    return found == ArgWrites.end() ? nullptr : &found->second;
  }
  /// The calls in this function's body whose pullback needs nothing from the
  /// forward sweep beyond the arguments: they have a pullback, and their
  /// reverse_forw hands it no pullback_state and shapes no adjoint buffer. The
  /// forward sweep may leave such a call out when nothing reads its results.
  std::set<const clang::Expr*> ReplayableCalls;
  /// Whether clad plans this derivative after it generates the function it
  /// differentiates, or one that calls it, which leaves the activity and the
  /// useful analyses off for it.
  bool Nested = false;
  /// Calls in this function that have a user-provided pullback but no
  /// reverse_forw. The pullback may not re-execute the callee, so the caller
  /// saves and restores the memory the call writes.
  std::set<const clang::Expr*> NonReplayingCalls;
  /// The operator[] calls in this function whose custom reverse_forw is
  /// elidable. The derivative accesses the returned element directly, like an
  /// array subscript, instead of calling the reverse_forw.
  std::set<const clang::Expr*> ElementAccesses;
  /// The classes of the containers this function calls members of that are
  /// classified as contiguous (see clad::is_contiguous_container).
  std::set<const clang::CXXRecordDecl*> ContiguousContainers;
  /// The globals each call in this function's body assigns, directly or
  /// through what it calls. Its pullback replays those assignments, so the
  /// reverse sweep puts the globals back around it, as it does for the
  /// arguments the call changes.
  std::map<const clang::Expr*, std::vector<const clang::VarDecl*>>
      CalleeGlobalWrites;
  /// The variables each lambda in this function's body captures by reference
  /// and may write, in capture order. The pullback of a call to it reads them
  /// as they were before the call, so the reverse sweep puts them back around
  /// it, as it does for the arguments the call changes.
  std::map<const clang::LambdaExpr*, std::vector<const clang::VarDecl*>>
      LambdaCaptureWrites;
  /// The by-reference captures \p LE may write; empty if none.
  llvm::ArrayRef<const clang::VarDecl*>
  lambdaCaptureWrites(const clang::LambdaExpr* LE) const {
    auto found = LambdaCaptureWrites.find(LE);
    if (found == LambdaCaptureWrites.end())
      return {};
    return found->second;
  }
  /// Whether \p Call is one of ActiveGlobalCalls.
  bool touchesActiveGlobal(const clang::Expr* Call) const {
    return ActiveGlobalCalls.count(Call) != 0;
  }
  /// Requested differentiation mode, forward or reverse.
  DiffMode Mode = DiffMode::unknown;
  /// If function appears in the call to clad::gradient/differentiate,
  /// the call must be updated and the first arg replaced by the derivative.
  bool CallUpdateRequired = false;
  /// A flag to enable/disable diag warnings/errors during differentiation.
  bool VerboseDiags = false;
  /// Whether each analysis runs for this request. One member per entry in
  /// Analyses.td, spelled Enable\<Id\>Analysis.
#define CLAD_ANALYSIS(Id, Name, Legacy, Default, FirstBit, Desc)               \
  bool Enable##Id##Analysis = false;
#include "clad/Differentiator/Analyses.def"
  /// Whether the user asked to hear what each analysis left behind
  /// (-Rclad-analysis=\<name\>). Diagnostic-only, like EmitPortingHints, and
  /// therefore excluded from request equality.
#define CLAD_ANALYSIS(Id, Name, Legacy, Default, FirstBit, Desc)               \
  bool Remark##Id##Analysis = false;
#include "clad/Differentiator/Analyses.def"

  /// Fall back the way \p Other does: a nested call falls back the way the
  /// outer one was asked to.
  void inheritFallbacksFrom(const DiffRequest& Other) {
#define CLAD_FALLBACK(Id, Opt, Flag, Default, FirstBit, Desc)                  \
  Enable##Id##Fallback = Other.Enable##Id##Fallback;
#include "clad/Differentiator/Analyses.def"
    FallbacksSeeded = Other.FallbacksSeeded;
  }

  /// Run the same analyses \p Other runs. A derived request -- the pullback of
  /// a callee, the pushforward of a nested call -- covers a different
  /// function, but the user asked for the analyses once, for the whole
  /// differentiation.
  void inheritAnalysesFrom(const DiffRequest& Other) {
#define CLAD_ANALYSIS(Id, Name, Legacy, Default, FirstBit, Desc)               \
  Enable##Id##Analysis = Other.Enable##Id##Analysis;
#include "clad/Differentiator/Analyses.def"
#define CLAD_ANALYSIS(Id, Name, Legacy, Default, FirstBit, Desc)               \
  Remark##Id##Analysis = Other.Remark##Id##Analysis;
#include "clad/Differentiator/Analyses.def"
    inheritFallbacksFrom(Other);
  }
  /// A flag to emit porting-hint remarks (-fclad-porting-hints) when a function
  /// defined outside the main source file is differentiated by cloning its
  /// definition. Diagnostic-only; it does not affect the generated derivative
  /// and is therefore excluded from request equality.
  bool EmitPortingHints = false;
  /// A flag to request a clad::restore_tracker parameter in the generated
  /// _reverse_forw function.
  bool UseRestoreTracker = false;
  /// The function whose body holds the call asking for this derivative, or
  /// null at namespace scope. Read from where the call is, not from anything
  /// a user asks for; what it means for scheduling is decided in one place,
  /// CladPlugin::HandleTopLevelDeclForClad.
  const clang::FunctionDecl* ImmediateContext = nullptr;
  /// A flag specifying whether this differentiation is to be used
  /// for error estimation.
  bool EnableErrorEstimation = false;
  /// Whether the reverse sweep checks, at run time, that each value it reads
  /// is the one the forward sweep had (-fcheck-tbr).
  bool CheckTBR = false;
  /// Whether each thing an analysis keeps without a reason it can name is
  /// an error (-fcheck-analysis-reasons).
  bool CheckAnalysisReasons = false;
  /// Assemble the hessian from hessian-vector products -- one pushforward of
  /// the function and one pullback of it -- instead of one second-order
  /// function per direction. The planner decides this (and schedules the
  /// pushforward); HessianModeVisitor only consumes the decision. Derived
  /// from Function, Mode and Args, so excluded from request equality.
  bool UseHessianVectorProducts = false;
  /// Marks a copy of a request that plans, once the graph reaches it, what
  /// the planner could not plan before: the functions to differentiate do not
  /// exist yet. A hessian's are its first derivatives, and the entry plans the
  /// reverse passes over them (a diagonal has none, but waits here for its
  /// second derivatives). A derivative declared in the source has none until
  /// clad defines it, and the entry plans the request itself.
  bool DefersPlanning = false;
  /// Puts the derived function and its code in the diff call
  void updateCall(clang::FunctionDecl* FD, clang::FunctionDecl* OverloadedFD,
                  clang::Sema& SemaRef);
  /// Functor type to be differentiated, if any.
  ///
  /// It is required because we cannot always determine if we are
  /// differentiating a call operator using the function to be
  /// differentiated, for example, when we are computing higher
  /// order derivatives.
  const clang::CXXRecordDecl* Functor = nullptr;
  /// Stores loop checkpoint pragma locations and attached loop locations.
  /// Key: pragma location; value: attached loop location, if any.
  /// The key order is reversed to simplify location range lookups.
  mutable std::map<clang::SourceLocation, clang::SourceLocation, std::greater<>>
      m_CladLoopCheckpoints;
  /// Adds the pragmas among \p Pragmas that lie in the function, each with
  /// the loop it is attached to.
  void addLoopCheckpoints(const CheckpointPragmas& Pragmas);
  /// Whether a pragma is attached to the loop that begins at \p LoopLoc.
  bool isCheckpointedLoop(clang::SourceLocation LoopLoc) const;

  /// Global VarDecl to differentiate, if any.
  ///
  /// DiffRequests are also used to differentiate global variables.
  const clang::VarDecl* Global = nullptr;

  /// Stores differentiation parameters information. Stored information
  /// includes info on indices range for array parameters, and nested data
  /// member information for record (class) type parameters.
  DiffInputVarsInfo DVI;

  // A flag to enable the use of enzyme for backend instead of clad
  bool use_enzyme = false;

  /// UnresolvedLookupExpr or DeclRefExpr representing the custom derivative
  /// overload
  clang::Expr* CustomDerivative = nullptr;
  /// The function of CustomDerivative whose type matched the derivative
  /// clad needs, as a template deduced for it; null if not known.
  clang::FunctionDecl* CustomDerivativeMatch = nullptr;

  /// The trailing clad::pullback_state\<S\> parameter a custom reverse_forw /
  /// pullback carries, already in argument form (by reference for a
  /// reverse_forw, by value for a pullback), or null when none. clad does not
  /// synthesize this parameter, so it is appended to the expected derivative
  /// signature when matching the overload and when building its overload call.
  clang::QualType PullbackStateParam;
  // FIXME: First per-request fact communicated across the request graph. The
  // finer call-site activity that would let a pullback early-exit inactive
  // branches or narrow toward a directional call wants the same channel: rework
  // DVI and the varied/useful structs into one composable, finer-grained
  // activity model on the request (on the AST), propagated down each subgraph.

  /// A boolean to indicate if only the declaration of the derived function
  /// is required (and not the definition or body).
  /// This will be particularly useful for pushforward and pullback functions.
  bool DeclarationOnly = false;

  /// Whether clad takes each fallback for this request. One member per
  /// Fallback in Analyses.td, spelled Enable\<Id\>Fallback. A request nobody
  /// seeded falls back as clad does by default.
#define CLAD_FALLBACK(Id, Opt, Flag, Default, FirstBit, Desc)                  \
  bool Enable##Id##Fallback = Default;
#include "clad/Differentiator/Analyses.def"
  /// Whether the fallbacks above say what the user asked for: set where a
  /// request is read off its call and carried to the requests derived from it.
  /// A request built only to look a derivative up leaves it unset and takes
  /// whichever derivative there is.
  bool FallbacksSeeded = false;

  clang::AnalysisDeclContext* m_AnalysisDC = nullptr;

  /// Recomputes `DiffInputVarsInfo` using the current values of data members.
  ///
  /// Differentiation parameters info is computed by parsing the argument
  /// expression for the clad differentiation function calls. The argument is
  /// used to specify independent parameter(s) for differentiation. There are
  /// three valid options for the argument expression:
  ///   1) A string literal, containing comma-separated names of function's
  ///      parameters, as defined in function's definition. If any of the
  ///      parameters are of array or pointer type the indexes of the array
  ///      that needs to be differentiated can also be specified, e.g.
  ///      "arr[1]" or "arr[2:5]". The function will be differentiated w.r.t.
  ///      all the specified parameters.
  ///   2) A numeric literal. The function will be differentiated w.r.t. to
  ///      the parameter corresponding to literal's value index.
  ///   3) If no argument is provided, a default argument is used. The
  ///      function will be differentiated w.r.t. to its every parameter.
  void UpdateDiffParamsInfo(clang::Sema& semaRef);

  /// The pushforward request a hessian assembled from hessian-vector products
  /// consumes. One factory serves both sides: the planner schedules the
  /// request this builds, and HessianModeVisitor builds it again to find that
  /// scheduled derivative, so the two must stay structurally identical.
  [[nodiscard]] DiffRequest
  pushforwardRequestForHessian(clang::Sema& semaRef) const;
  /// Calls \p Fn with the forward request of each direction this hessian,
  /// assembled per direction, differentiates along. The request is reused:
  /// \p FirstRow says whether it starts a parameter, an array's first row.
  void forEachHessianDirection(
      clang::Sema& S,
      llvm::function_ref<void(DiffRequest&, bool FirstRow)> Fn) const;
  /// The reverse pass over \p FirstDerivative this hessian calls: the
  /// pullback of its pushforward, or the gradient of its forward derivative
  /// in one direction.
  DiffRequest
  hessianReversePass(const clang::FunctionDecl* FirstDerivative) const;

  /// Whether \p Other takes the same fallbacks. A fallback changes the values
  /// a derivative computes, so two requests that differ in one are two
  /// derivatives; one nobody seeded asks nothing of them.
  bool takesSameFallbacks(const DiffRequest& Other) const {
    if (!FallbacksSeeded || !Other.FallbacksSeeded)
      return true;
#define CLAD_FALLBACK(Id, Opt, Flag, Default, FirstBit, Desc)                  \
  if (Enable##Id##Fallback != Other.Enable##Id##Fallback)                      \
    return false;
#include "clad/Differentiator/Analyses.def"
    return true;
  }

  /// Allow comparing DiffRequests.
  bool operator==(const DiffRequest& other) const {
    // Note that CallContext is always different and we should ignore it.
    // CustomDerivative is an Expr* and is not always equal even if
    // the set of overloads is the same.
    // Including AnalysisDC would complicate constructing requests to find the
    // existing once.
    return Function == other.Function &&
           BaseFunctionName == other.BaseFunctionName &&
           CurrentDerivativeOrder == other.CurrentDerivativeOrder &&
           RequestedDerivativeOrder == other.RequestedDerivativeOrder &&
           Args == other.Args && Mode == other.Mode &&
           // Written out rather than expanded from the table, so that the loop
           // analysis can be left out: a pullback does not inherit it, so
           // comparing it would make the request that looks a derivative up
           // differ from the one that generated it, and clad would call a
           // signature it never wrote. #2145 is the inheritance this waits on.
           EnableTBRAnalysis == other.EnableTBRAnalysis &&
           EnableVariedAnalysis == other.EnableVariedAnalysis &&
           EnableUsefulAnalysis == other.EnableUsefulAnalysis &&
           takesSameFallbacks(other) && DVI == other.DVI &&
           use_enzyme == other.use_enzyme &&
           DeclarationOnly == other.DeclarationOnly && Global == other.Global &&
           DefersPlanning == other.DefersPlanning &&
           CUDAGlobalArgsIndexes == other.CUDAGlobalArgsIndexes;
  }

  const clang::FunctionDecl* operator->() const { return Function; }

  operator std::string() const {
    std::string res;
    llvm::raw_string_ostream s(res);
    print(s);
    s.flush();
    return res;
  }
  void print(llvm::raw_ostream& Out) const;
  LLVM_DUMP_METHOD void dump() const { print(llvm::errs()); }

  /// Whether the derivative has an adjoint for \p PVD, a parameter of
  /// Function, to pass on to what it calls.
  bool hasAdjoint(const clang::ParmVarDecl* PVD) const;
  bool shouldBeRecorded(const clang::Stmt* S) const;
  bool shouldHaveAdjoint(const clang::Stmt* S) const;
  bool shouldHaveAdjoint(const clang::VarDecl* VD) const;
  bool shouldHaveAdjointForw(const clang::VarDecl* VD) const;
  bool isVaried(const clang::Expr* E) const;
  /// Whether \p E names a local variable that is given no adjoint because it
  /// does not vary.
  bool isInactiveLocal(const clang::Expr* E) const;
  /// Whether nothing differentiated flows into the value of \p E: it is an
  /// inactive local, or built only of constants, parameters not
  /// differentiated, and locals never written after they are initialized
  /// from such. The other factor of a product with it is then read by no
  /// adjoint that matters.
  bool carriesNoDerivative(const clang::Expr* E) const;
  /// Whether forward mode has to differentiate through the call \p CE. False
  /// only when varied analysis proved that no argument of the call depends on
  /// the direction this request differentiates along. A call the analysis
  /// never saw answers true.
  [[nodiscard]] bool shouldHavePushforward(const clang::CallExpr* CE) const;
  /// Select zero_like for this call's default adjoint, or null if inapplicable.
  /// nonDiff is the visitor's final call-activity result.
  clang::FunctionDecl* getDefaultAdjoint(clang::Sema& S,
                                         const clang::CallExpr* CE,
                                         bool nonDiff) const;
  std::string ComputeDerivativeName() const;
  /// Whether the derivative of a member function or constructor is generated
  /// as a free function rather than as a member. That is the case for the
  /// derivatives clad calls from other derivatives, unless the class itself
  /// declares the derivative: then the derivative defines that member.
  bool isFreeMemberDerivative() const;
  /// Whether the free derivative takes the object as its first parameter,
  /// `self`. True for member functions; false for constructors, whose
  /// derivative creates the object.
  bool takesSelf() const;
  /// Where to declare the derivative: a free derivative of a member goes in
  /// the namespace that contains the class; any other goes where its
  /// function is.
  clang::DeclContext* getDerivativeDeclContext() const;
  bool HasIndependentParameter(const clang::ParmVarDecl* PVD) const;

  std::set<const clang::Stmt*>& getToBeRecorded() const {
    m_TbrRunInfo.HasAnalysisRun = true;
    return m_TbrRunInfo.ToBeRecorded;
  }
  ParamInfo& getModifiedParams() const { return m_TbrRunInfo.m_ModifiedParams; }
  /// Whether the stores this function makes anyway hold everything the call
  /// \p CE writes: the callee writes only into objects passed by non-const
  /// reference that reach no other memory, and each of them is recorded.
  bool restoresCallWrites(const clang::CallExpr* CE) const;
  /// Whether the callee \p FD may write through a struct passed by value,
  /// which can hold a pointer or a reference into the caller's memory: the
  /// to-be-recorded analysis lists such a parameter as written, or, without
  /// its summary of \p FD, any such parameter counts.
  bool writesThroughValueParam(const clang::FunctionDecl* FD) const;
  ParamInfo& getUsedParams() const { return m_TbrRunInfo.m_UsedParams; }
  void addFunctionUsedParams(const clang::FunctionDecl* FD,
                             const ParamSet& params) {
    m_TbrRunInfo.m_UsedParams[FD] = params;
  }
  /// Whether the planner gave it what the derivatives of its callees read
  /// and write (DiffCollector::giveCalleeSummaries), for its TBR.
  bool CalleeSummariesGiven = false;
  void addVariedDecl(const clang::VarDecl* init) {
    m_ActivityRunInfo.VariedDecls.insert(init);
  }

  /// Records whether varied analysis found a varied argument of the call
  /// \p CE. Only a forward-mode request is analyzed along exactly the
  /// direction it differentiates; other -enable-va runs are unseeded or
  /// seeded for a caller, and their verdicts must not drop pushforwards.
  /// Monotone, because a loop body is passed over more than once and a later
  /// pass may find an argument varied.
  void recordCallActivity(const clang::CallExpr* CE, bool isVaried) const {
    if (Mode == DiffMode::forward)
      m_ActivityRunInfo.VariedCalls[CE] |= isVaried;
  }

  /// Drops the result of a previous varied-analysis run. A request reused for
  /// another direction -- as the hessian reuses one forward request per row --
  /// has to be analyzed from scratch.
  void resetActivityInfo() const { m_ActivityRunInfo = ActivityRunInfo(); }
  /// Drops what varied analysis found of the calls, for an analysis that
  /// replaces it.
  void clearCallActivity() const { m_ActivityRunInfo.VariedCalls.clear(); }

  /// Widens what the analyses found of this request with what they found of
  /// \p other, an equal request planned for another call. The two compare
  /// equal and share one derivative, but each call seeds what varies in the
  /// callee: the derivative has to be right for all of them. Every analysis
  /// errs on the side of more, so the union is right for each.
  void mergeAnalyses(const DiffRequest& other) const {
    const ActivityRunInfo& A = other.m_ActivityRunInfo;
    m_ActivityRunInfo.VariedDecls.insert(A.VariedDecls.begin(),
                                         A.VariedDecls.end());
    m_ActivityRunInfo.VariedS.insert(A.VariedS.begin(), A.VariedS.end());
    // VariedCalls is filled only for a forward request clad::differentiate
    // asks for, seeded from its DVI alone: equal ones agree on it.
    m_ActivityRunInfo.HasAnalysisRun |= A.HasAnalysisRun;
    const std::set<const clang::VarDecl*>& U =
        other.m_UsefulRunInfo.UsefulDecls;
    m_UsefulRunInfo.UsefulDecls.insert(U.begin(), U.end());
    m_UsefulRunInfo.HasAnalysisRun |= other.m_UsefulRunInfo.HasAnalysisRun;
    // TBR keeps a factor of a product for the adjoint of the other only if
    // that one varies: what the union of what varies needs kept is what
    // either call's analysis kept.
    const TbrRunInfo& T = other.m_TbrRunInfo;
    if (!T.HasAnalysisRun)
      return;
    m_TbrRunInfo.ToBeRecorded.insert(T.ToBeRecorded.begin(),
                                     T.ToBeRecorded.end());
    for (const auto& Params : T.m_ModifiedParams)
      m_TbrRunInfo.m_ModifiedParams[Params.first].insert(Params.second.begin(),
                                                         Params.second.end());
    for (const auto& Params : T.m_UsedParams)
      m_TbrRunInfo.m_UsedParams[Params.first].insert(Params.second.begin(),
                                                     Params.second.end());
    m_TbrRunInfo.HasAnalysisRun = true;
  }
  std::set<const clang::VarDecl*>& getVariedDecls() const {
    return m_ActivityRunInfo.VariedDecls;
  }

  std::set<const clang::Stmt*>& getVariedStmt() const {
    return m_ActivityRunInfo.VariedS;
  }

  void addUsefulDecl(const clang::VarDecl* init) {
    m_UsefulRunInfo.UsefulDecls.insert(init);
  }
  std::set<const clang::VarDecl*>& getUsefulDecls() const {
    return m_UsefulRunInfo.UsefulDecls;
  }
  bool HasTbrAnalysisRun() const { return m_TbrRunInfo.HasAnalysisRun; }
};

  /// \ingroup pipeline
  class DiffCollector: public clang::RecursiveASTVisitor<DiffCollector> {
    /// The source interval where clad was activated.
    ///
    DiffInterval& m_Interval;
    /// The checkpoint pragmas, attached to a call's request as it is planned.
    const CheckpointPragmas& m_CheckpointPragmas;

    /// Graph to store the dependencies between different requests.
    ///
    clad::DynamicGraph<DiffRequest>& m_DiffRequestGraph;
    /// Map that contains all AnalysisDeclContext for all declrations.
    /// Essentially needed for prolonging the lifetime of
    /// unique_ptr<clang::AnalysisDeclContext>.
    OwnedAnalysisContexts& m_AllAnalysisDC;
    /// The contexts PlanAsTopMost built, keyed by the function they
    /// describe, so that repeated planning of the same lazily-scheduled
    /// request reuses one context (and one CFG) instead of building another.
    llvm::DenseMap<const clang::FunctionDecl*, clang::AnalysisDeclContext*>
        m_NestedAnalysisDC;
    /// If set it means that we need to find the called functions and
    /// add them for implicit diff.
    ///
    const DiffRequest* m_TopMostReq = nullptr;
    /// Off while planning a hessian's reverse passes: they keep no adjoints
    /// for globals, as before they were planned.
    bool m_PlansGlobalAdjoints = true;

    DiffRequest* m_ParentReq = nullptr;
    clang::Sema& m_Sema;

    const Options& m_Options;

    /// The requests whose bodies the planner has walked. Two requests for the
    /// same function, such as two pullbacks that take different parameters,
    /// each get a walk: what it records goes to the request walked.
    std::vector<DiffRequest> m_Traversed;

    /// What each function TBR analysed so far reads of its parameters (what
    /// it writes comes from the access layer). That depends on the function
    /// alone, and a request that
    /// was not walked -- a recursive call met inside the walk of an equal
    /// request -- has no other way to learn it of the functions it calls:
    /// each analysis starts from those of its direct callees.
    ParamInfo m_UsedSummaries;
    /// The functions calleePullbackReads is working out, against a call
    /// cycle.
    std::set<const clang::FunctionDecl*> m_SummariesInProgress;

    /// The memory accesses of each function, for the cross-check against the
    /// analyses below and for the call-edge queries.
    std::unique_ptr<AccessAnalysis> m_Access;
    /// A call whose callee got a reverse_forw with a restore_tracker.
    struct TrackerSite {
      const clang::FunctionDecl* Callee;
      const clang::CallExpr* Call;
      const clang::FunctionDecl* Caller;
      DiffMode CallerMode;
    };
    std::vector<TrackerSite> m_TrackerSites;
    /// How many of m_TrackerSites the last dropUnneededTrackers() saw.
    size_t m_TrackerSitesSeen = 0;
    /// Drops the restore_tracker of each reverse_forw that no call needs it
    /// for. A tracker puts back what the callee overwrote. Nothing needs that
    /// when the callee writes each pointee before it reads it (its pullback
    /// replays it from the other inputs), and TBR records none of the
    /// overwritten arguments at any call (no caller reverse reads the old
    /// values). Decided over all calls planned so far, so it is redone after
    /// each walk.
    void dropUnneededTrackers();
    std::set<const clang::FunctionDecl*> m_AccessChecked;
    /// Compares the access layer with collectWrittenVars, the written extents
    /// and the global-access collector for \p R's function, and reports the
    /// call edges that need no saved state or contribute nothing. Runs only
    /// when /tmp/clad-access-check.on exists; writes to
    /// /tmp/clad-access-check.log.
    void crossCheckAccess(const DiffRequest& R);

    /// The globals a function's own body reads and assigns, and the functions
    /// it calls directly.
    struct GlobalAccess {
      std::set<const clang::VarDecl*> Reads;
      std::set<const clang::VarDecl*> Writes;
      /// Every global the body assigns, and every global it reads, of any
      /// type a caller can copy aside: what a caller may have to put back
      /// around a replay of it.
      std::set<const clang::VarDecl*> AnyWrites;
      std::set<const clang::VarDecl*> AnyReads;
      std::set<const clang::VarDecl*> IndirectReads;
      std::vector<const clang::FunctionDecl*> Callees;
    };
    /// A std::map: references into it stay valid while it grows.
    std::map<const clang::FunctionDecl*, GlobalAccess> m_GlobalAccess;
    const GlobalAccess& getGlobalAccess(const clang::FunctionDecl* FD);
    /// The union of getGlobalAccess() over the functions reachable from a
    /// callee through direct calls, itself included.
    std::map<const clang::FunctionDecl*, GlobalAccess> m_ReachableGlobalAccess;
    const GlobalAccess&
    getReachableGlobalAccess(const clang::FunctionDecl* Callee);
    /// Whether the call \p E reads a global the differentiated code assigns,
    /// or assigns one it reads; if so, records \p E on the parent request.
    bool touchesActiveGlobal(const clang::Expr* E,
                             const clang::FunctionDecl* Callee);

    /// Whether the body being walked is replaced by a custom derivative.
    bool m_BodyIsReplaced = false;
    /// Reports \p E if it is an active byte copy of floating-point values,
    /// which has no derivative; true if so.
    bool diagnoseByteCopy(const clang::CallExpr* E);

    bool m_IsTraversingTopLevelDecl = true;

    /// The function whose body the traversal is currently inside, or null at
    /// namespace scope. VisitCallExpr copies it onto each request it makes.
    const clang::FunctionDecl* m_EnclosingFD = nullptr;

    /// True while Walk is traversing a DeclGroupRef. A traversal can trigger
    /// name lookups that make the ASTReader deserialize pending module decls
    /// and hand them to the consumers, re-entering Walk; such groups are
    /// parked in m_DeferredDGRs and traversed once the active walk finishes.
    bool m_TraversalInFlight = false;

    /// Decl groups delivered while a traversal was in flight (see
    /// m_TraversalInFlight); drained at the end of the outermost Walk.
    llvm::SmallVector<clang::DeclGroupRef, 4> m_DeferredDGRs;

  public:
    DiffCollector(DiffInterval& Interval, const CheckpointPragmas& Pragmas,
                  clad::DynamicGraph<DiffRequest>& requestGraph, clang::Sema& S,
                  Options& opts, OwnedAnalysisContexts& AllAnalysisDC);
    ~DiffCollector();
    /// Run the static planning pass over a group of top-level declarations,
    /// populating the request graph. A no-op when the clad-enabled interval is
    /// empty. Re-entrant calls (e.g. module decls deserialized during a
    /// lookup issued by an active traversal) defer their group until the
    /// active traversal finishes.
    void Walk(clang::DeclGroupRef DGR);
    /// True while Walk is traversing; see m_TraversalInFlight.
    [[nodiscard]] bool isTraversalInFlight() const {
      return m_TraversalInFlight;
    }
    /// Tracks m_EnclosingFD across the traversal.
    bool TraverseDecl(clang::Decl* D);
    bool VisitCallExpr(clang::CallExpr* E);
    bool VisitDeclRefExpr(clang::DeclRefExpr* DRE);
    /// Record an in-place `p = realloc(p, n)` on the request whose body is
    /// being traversed, so reverse mode knows p needs an allocation-size
    /// shadow.
    bool VisitBinaryOperator(clang::BinaryOperator* BO);
    bool VisitCXXConstructExpr(clang::CXXConstructExpr* e);
    bool shouldVisitImplicitCode() const { return true; }
    /// The variable a binding of a tuple-like type refers to is initialized
    /// with a call to get: plan its calls, which only newer clang traverses
    /// as implicit code.
    bool TraverseBindingDecl(clang::BindingDecl* BD) {
      if (clang::VarDecl* Holding = BD->getHoldingVar())
        return TraverseDecl(Holding);
      return true;
    }
    /// The operand of `decltype` or `sizeof` is never evaluated, so it needs
    /// no derivative. clang-22 added a trailing bool (TraverseQualifier) to
    /// TraverseDecltypeTypeLoc; a defaulted parameter matches both calls.
    bool TraverseDecltypeTypeLoc(clang::DecltypeTypeLoc, bool = false) {
      return true;
    }
    bool TraverseUnaryExprOrTypeTraitExpr(clang::UnaryExprOrTypeTraitExpr*) {
      return true;
    }
    /// Here we use TraverseLambdaExpr and not VisitLambdaExpr to ensure the
    /// new nested DiffRequest is created before the visitor goes to the capture
    /// or constructor initializers. If we use Visit they would be processed
    /// under the parent DiffRequest which is not in the lambda scope.
    bool TraverseLambdaExpr(clang::LambdaExpr* LE);
    bool TraverseCallExpr(clang::CallExpr* E);
    /// Plans the requests a kernel launch contains without descending into
    /// its execution configuration.
    bool TraverseCUDAKernelCallExpr(clang::CUDAKernelCallExpr* KCE);
    /// Plans \p request as a top-level request is planned: what it calls
    /// first, then itself.
    void PlanAsTopMost(DiffRequest& request);
    /// Gives \p R, a request for \p Def whose TBR runs lazily on a body the
    /// static walk did not plan, what the walk gives a planned one: what
    /// \p Def and each function it calls with a body may write of their
    /// parameters, from the access layer, and what the pullback of each
    /// callee reads of them (calleePullbackReads).
    void giveCalleeSummaries(DiffRequest& R, const clang::FunctionDecl* Def);
    /// Runs TBR on \p R, which differentiates \p FD, with its callee
    /// summaries. \returns what R reads of FD's parameters, the summary the
    /// TBR of FD's callers takes, and keeps it for them.
    ParamSet analyzeTBR(DiffRequest& R, const clang::FunctionDecl* FD);
    /// Gives each planned request whose TBR runs when it is derived its
    /// callee summaries: the one place they come from for those requests.
    void giveSummariesToPlanned();
    /// One pass of giveSummariesToPlanned over the graph.
    void giveSummariesOnce();
    /// Whether giveSummariesToPlanned is running, and whether planning it
    /// caused asked for it again meanwhile.
    bool m_GivingSummaries = false;
    bool m_SummariesAskedAgain = false;
    /// The parameters of \p Callee, called at \p Call, whose values or
    /// pointees its pullback reads: those its custom pullback's body reads,
    /// or, when clad generates the pullback, what TBR of \p Callee's body
    /// finds. None when neither can be seen, a body missing or calling what
    /// the layer cannot see into: TBR then takes every parameter as read, and
    /// \p Why says why.
    std::optional<ParamSet>
    calleePullbackReads(const clang::FunctionDecl* Callee,
                        const clang::CallExpr* Call, AnalysisMiss& Why);
    /// Walks the body of the function of \p request, once for each request.
    bool TraverseFunctionDeclOnce(const DiffRequest& request);
    /// Records in \p request the operator[] calls in its body whose custom
    /// reverse_forw is elidable, and the classes it calls members of that are
    /// classified as contiguous containers, for TBR.
    void noteElementAccesses(DiffRequest& request);
    /// Caches: whether each operator[] has an elidable custom reverse_forw,
    /// and whether each class is classified as a contiguous container.
    llvm::DenseMap<const clang::CXXMethodDecl*, bool> m_ElidedAccessors;
    llvm::DenseMap<const clang::CXXRecordDecl*, bool> m_Contiguous;
    /// Looks up if the user has defined a custom derivative for the given
    /// derivative function. If found, it is automatically attached to the
    /// request in derived function collector.
    /// \param[in] request The request for the derivative to lookup.
    /// \param[out] foundAnyDecl If given, the lookup reports nothing, and is
    /// told whether a declaration of the derivative's name exists at all.
    /// \returns true if a custom derivative was found, false otherwise
    bool LookupCustomDerivativeDecl(DiffRequest& request,
                                    bool* foundAnyDecl = nullptr);

  private:
    bool isInInterval(clang::SourceLocation Loc) const;
  };
}

// Define the hash function for DiffRequest.
/// \cond DOXYGEN_CANNOT_PARSE_THIS
template <> struct std::hash<clad::DiffRequest> {
    std::size_t operator()(const clad::DiffRequest& DR) const {
      const clang::Decl* D = nullptr;
      if (DR.Function)
        D = DR.Function;
      else
        D = DR.Global;
      // Use the function pointer as the hash of the DiffRequest, it
      // is sufficient to break a reasonable number of collisions.
      if (D->getPreviousDecl())
        return std::hash<const void*>{}(D->getPreviousDecl());
      return std::hash<const void*>{}(D);
    }
};

/// \endcond

#endif
