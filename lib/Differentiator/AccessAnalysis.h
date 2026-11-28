//===--- AccessAnalysis.h - Memory accesses of a function -------*- C++ -*-===//
//
// One walk over a function body records every read and write of memory, as a
// location and a range of elements. The results are summarized per function,
// callees first, and the other analyses ask their questions of the summary.
//
//===----------------------------------------------------------------------===//

#ifndef CLAD_DIFFERENTIATOR_ACCESSANALYSIS_H
#define CLAD_DIFFERENTIATOR_ACCESSANALYSIS_H

#include "Analyses.h"

#include "clang/Basic/SourceLocation.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <vector>

namespace clang {
class FieldDecl;
class ASTContext;
class CallExpr;
class Expr;
class FunctionDecl;
class ParmVarDecl;
class Stmt;
class ValueDecl;
class VarDecl;
} // namespace clang

namespace clad {

/// One end of a range of elements: Sym + Off, or Off alone when Sym is null.
/// Sym is a parameter or a loop induction variable.
struct Bound {
  const clang::ValueDecl* Sym = nullptr;
  int64_t Off = 0;
  bool operator==(const Bound& O) const { return Sym == O.Sym && Off == O.Off; }
  bool operator!=(const Bound& O) const { return !(*this == O); }
};

/// Elements [Lo, Hi) of an object, the whole object, or nothing.
struct Region {
  bool Empty = true;
  bool Whole = false;
  Bound Lo, Hi;

  static Region whole() {
    Region R;
    R.Empty = false;
    R.Whole = true;
    return R;
  }
  static Region range(Bound Lo, Bound Hi) {
    Region R;
    R.Empty = false;
    R.Lo = Lo;
    R.Hi = Hi;
    return R;
  }
  /// The smallest region in the domain that contains both.
  void join(const Region& O);
  /// Whether every element of \p O is in this region.
  [[nodiscard]] bool covers(const Region& O) const;
  /// False only when the two regions are provably disjoint.
  [[nodiscard]] bool mayOverlap(const Region& O) const;
  /// The one element at \p I.
  static Region element(const Bound& I) {
    return range(I, Bound{I.Sym, I.Off + 1});
  }
  bool operator==(const Region& O) const {
    return Empty == O.Empty && Whole == O.Whole && Lo == O.Lo && Hi == O.Hi;
  }
  void print(llvm::raw_ostream& OS) const;
};

/// A piece of memory. Var is the storage of a variable (a scalar, an array or
/// a record, as a whole or by element). Pointee is what a pointer or
/// reference parameter points to on entry, and, with no VD, the object of a
/// method (*this). Reach is memory reached through a pointer or a reference
/// stored in a by-value parameter, in a parameter's pointee or in *this
/// (with no VD): what their fields and elements point to. Heap is the block a
/// new expression, Site, allocates. Unknown is memory reached in a way not
/// modeled. Elems is the element array of a container
/// object, for a class with an element accessor (see AccessAnalysis.cpp):
/// `v[i]` is element i of v's Elems location, separate from v's own storage
/// (its size and pointer).
struct Loc {
  enum Kind : uint8_t { Var, Pointee, Reach, Heap, Unknown } K = Unknown;
  const clang::VarDecl* VD = nullptr;
  bool Elems = false;
  const clang::Expr* Site = nullptr;
  bool operator<(const Loc& O) const {
    if (K != O.K)
      return K < O.K;
    if (VD != O.VD)
      return VD < O.VD;
    if (Elems != O.Elems)
      return Elems < O.Elems;
    return Site < O.Site;
  }
  bool operator==(const Loc& O) const {
    return K == O.K && VD == O.VD && Elems == O.Elems && Site == O.Site;
  }
  void print(llvm::raw_ostream& OS) const;
};

using RegionMap = std::map<Loc, Region>;

/// A call in the summarized function, with what it does to the caller's
/// memory after the callee's summary is applied at the call.
/// One read or write the walk saw, in the order it saw them: a node of the
/// function's def-use graph.
struct AccessEvent {
  /// The innermost expression walked when it happened: the lvalue a write
  /// stores to, the declaration statement of an initialization, the call
  /// for a callee's access.
  const clang::Stmt* At = nullptr;
  Loc L;
  /// The region, widened over the loops the access is in.
  Region R;
  bool Write = false;
  /// For a read: whether it may read the value the location had when the
  /// function was called.
  bool FromEntry = false;
  /// For a read: the writes whose value it may read, as indices into
  /// AccessSummary::Events.
  llvm::SmallVector<unsigned, 2> Defs;
  /// For a write: the reads from FeedBegin up to it may give it its value,
  /// those of an assignment's right side, an initializer, a call's
  /// arguments, or else of the statement so far.
  unsigned FeedBegin = 0;
  /// For a callee's write, the end of the call's reads, which come after
  /// it; zero for any other write, fed by the reads up to it.
  unsigned FeedEnd = 0;
  /// For a read: whether its value is returned.
  bool Output = false;
  /// For a read: whether it is of a variable a return returns whole, as
  /// `return x;` or `return {x, y};`. The reverse of such a return reads no
  /// value of it.
  bool ReturnedWhole = false;
  /// Whether it is in a loop's condition, which also runs as the loop
  /// exits: the reverse sweep runs the loop back from the values it sees
  /// last.
  bool LoopCond = false;
  /// Whether it is in code that never runs, a branch of an if whose
  /// condition is known: it takes part in no closure over the graph.
  bool Dead = false;
  /// For a write: the reads that may come between the write before it and
  /// it, of what it overwrites -- on some path, no write covers their region
  /// between them and it.
  llvm::SmallVector<unsigned, 2> ReadsBefore;
  /// For a write: the latest write before it that covers its region on
  /// every path, or -1. A read from an iteration before a covered write does
  /// not reach it.
  int CoveredBy = -1;
};

struct CallSite {
  const clang::CallExpr* Call = nullptr;
  const clang::FunctionDecl* Callee = nullptr;
  /// The callee's writes and reads, in the caller's locations, and what it
  /// reads before it writes it.
  RegionMap Writes, Reads, EntryReads;
  /// What the caller read before the call, in program order. Inside a loop
  /// this is all the loop body reads, since earlier iterations come first.
  RegionMap ReadsBefore;
  /// What the caller reads after the call, but for ReturnReads.
  RegionMap ReadsAfter;
  /// What the caller reads after the call to return a variable whole,
  /// `return x;`: a gradient or a pullback does not compute the value its
  /// function returns, and the reverse of such a return needs no value of x.
  RegionMap ReturnReads;
  /// Whether the call's value is used.
  bool ResultUsed = false;
  /// Whether evaluating its arguments writes something, as `step(s, i++)`
  /// does: leaving the call out leaves that out too.
  bool ArgsWrite = false;
  /// The arguments the callee leaves what they point to as it found it:
  /// it writes there and puts back what it wrote (restoredParams).
  llvm::SmallVector<unsigned, 2> PutBack;
};

/// What one lvalue names: region R of location L, in terms of the loop
/// indices of the iteration it is evaluated in. Exact says R is the storage
/// itself rather than a region containing it.
/// The form of an lvalue and its parts: what every walk of an lvalue tells
/// apart, decided in one place so that the walks agree on the forms and on
/// the order they are told apart in (splitLvalue).
struct LvalueForm {
  enum Kind : uint8_t {
    Var,           ///< A variable that is not a reference: VD.
    RefVar,        ///< A reference variable: VD.
    NotAVariable,  ///< The name of something other than a variable.
    ArrayElem,     ///< An element of an array object: Base[Index].
    PtrElem,       ///< An element reached through a pointer: Base[Index].
    Deref,         ///< *Base.
    ContainerElem, ///< Base[Index] through the element accessor of Base's
                   ///< class, a call (Call).
    Member,        ///< A member of the object Base.
    ArrowMember,   ///< A member of what the pointer Base points to.
    OtherCall,     ///< Any other call: Call.
    Other,
  };
  Kind K = Other;
  const clang::VarDecl* VD = nullptr;
  const clang::Expr* Base = nullptr;
  const clang::Expr* Index = nullptr;
  const clang::CallExpr* Call = nullptr;
};

/// The form of \p E, taken as given: each walk first strips what it looks
/// through. An element of a container is told apart before a call, which
/// its operator also is.
LvalueForm splitLvalue(const clang::Expr* E);

struct LvalueTarget {
  Loc L;
  Region R;
  bool Exact = false;
  /// For a member access, the fields from R's elements down to the member,
  /// and whether that member is all the access names: `s.a.b` names field
  /// b of field a of s exactly, though R, all of s, does not.
  llvm::SmallVector<const clang::FieldDecl*, 2> Fields;
  bool FieldExact = false;

  /// All of region \p R of \p L, no field in particular.
  static LvalueTarget of(const Loc& L, const Region& R, bool Exact) {
    LvalueTarget T;
    T.L = L;
    T.R = R;
    T.Exact = Exact;
    return T;
  }
};

/// The elements of a pointer parameter's pointee a call may write, in the
/// form a caller records them before the call: nothing, one constant
/// element, [0, End) with End a constant or a by-value parameter of the
/// function, or Unknown, with why and where the analysis gave up.
struct ParamExtent {
  enum Kind : uint8_t { None, Element, Range, Unknown } K = None;
  int64_t Offset = 0;
  Bound End;
  AnalysisMiss Why = AnalysisMiss::None;
  clang::SourceLocation At;
  [[nodiscard]] bool isProven() const { return K != Unknown; }
};

/// What a function does to memory.
struct AccessSummary {
  /// Locals and parameters whose own storage the function may write: by an
  /// assignment, an increment, taking their address, a non-const reference
  /// argument or a non-const method call. Writes to elements of a local
  /// array are in Write, not here, as for utils::collectWrittenVars.
  std::set<const clang::VarDecl*> WrittenVars;
  /// Every region read and written, and the regions read before the
  /// function writes them (IN).
  RegionMap Read, Write, In;
  /// Globals read and written, including through callees.
  std::set<const clang::VarDecl*> GlobalReads, GlobalWrites;
  /// Globals the function's own body reads and writes.
  std::set<const clang::VarDecl*> OwnGlobalReads, OwnGlobalWrites;
  /// The functions the body calls directly, constructors included.
  std::vector<const clang::FunctionDecl*> Callees;
  /// The calls in the body.
  std::vector<CallSite> Calls;
  /// Every read and write, with the writes each read may see: reaching
  /// definitions on the layer's locations. A callee's reads are those of
  /// what it reads before writing.
  std::vector<AccessEvent> Events;
  /// The writes that may reach the function's exit, at its end or at a
  /// return: their values are what the caller sees.
  std::vector<unsigned> ExitDefs;
  /// What each pointer variable, and each local record holding pointers the
  /// layer tracks, may point to; Unknown where that is not known. A variable
  /// missing here holds no pointer the layer follows.
  std::map<const clang::VarDecl*, llvm::SmallVector<Loc, 2>> PointsTo;
  /// Whether some access could not be attributed to a location.
  bool HasUnknown = false;
  /// Whether the function, or one it calls, makes a call the layer cannot
  /// see into, which may do what memory does not show, print say: through a
  /// pointer or a virtual function, or to a function without a body other
  /// than a builtin without side effects.
  bool CallsIndirectly = false;
  bool CallsBodiless = false;
  /// Whether the function, or one it calls, writes through a pointer whose
  /// target is not known: what it writes may be anything, a global say.
  bool WritesUnknown = false;
  /// Whether the summary was cut short by a call cycle and is conservative.
  bool Recursive = false;

  /// One write to a parameter's pointee, for the written-extent reports.
  /// R is the region it covers over the whole call. Bounded says that every
  /// element below R's end is one the caller's buffer has: the write names
  /// its elements, and a loop it is widened over runs to its bound. When it
  /// is not, Why says what the code does instead.
  /// IdxWhy and IdxAt are what to report should R have no extent form, which
  /// is then down to the index.
  struct ParamWrite {
    Region R;
    bool Bounded = true;
    AnalysisMiss Why = AnalysisMiss::None;
    clang::SourceLocation At;
    AnalysisMiss IdxWhy = AnalysisMiss::None;
    clang::SourceLocation IdxAt;
  };
  /// For a function returning a pointer or a reference, the locations it may
  /// point into, in terms of the function's parameters and object, and
  /// whether it may point anywhere else.
  std::vector<Loc> ReturnTargets;
  bool ReturnUnknown = false;

  /// The targets of each lvalue the body evaluates, keyed by the expression
  /// as written. An analysis that walks the body itself asks here what an
  /// lvalue names instead of modeling pointers and containers again.
  std::map<const clang::Expr*, llvm::SmallVector<LvalueTarget, 2>> Lvalues;
  /// The memory each pointer or reference argument of a call gives the
  /// callee, keyed by the argument as written: what `&x`, `buf.data()` or
  /// `b + 1` point into, as whole locations.
  std::map<const clang::Expr*, llvm::SmallVector<LvalueTarget, 2>> ArgTargets;

  /// The distinct writes to each parameter's pointee, in program order.
  std::map<const clang::ParmVarDecl*, llvm::SmallVector<ParamWrite, 2>>
      ParamWrites;
  /// Per pointer parameter, one past the last element every complete run
  /// writes, by a statement of the body itself ahead of anything that may
  /// leave early: the caller's buffer has the elements below it.
  std::map<const clang::ParmVarDecl*, int64_t> UncondEnd;
  /// The extent of each pointer parameter the function writes through.
  std::map<const clang::ParmVarDecl*, ParamExtent> Extents;

  /// The region of pointer parameter \p PVD's pointee that \p M records, or
  /// an empty region.
  [[nodiscard]] Region pointee(const RegionMap& M,
                               const clang::ParmVarDecl* PVD) const;
  void print(llvm::raw_ostream& OS) const;
};

/// Computes and caches summaries. Callees are summarized before their
/// callers. A call cycle makes the functions in it conservative.
class AccessAnalysis {
public:
  AccessAnalysis();
  ~AccessAnalysis();
  AccessAnalysis(const AccessAnalysis&) = delete;
  AccessAnalysis& operator=(const AccessAnalysis&) = delete;
  AccessAnalysis(AccessAnalysis&&) = delete;
  AccessAnalysis& operator=(AccessAnalysis&&) = delete;

  /// The summary of \p FD. A function without a body has a conservative one.
  const AccessSummary& get(const clang::FunctionDecl* FD);

  /// The locals and parameters of \p FD whose own storage \p S may write,
  /// as AccessSummary::WrittenVars says for a whole body.
  static std::set<const clang::VarDecl*>
  writtenVarsIn(const clang::FunctionDecl* FD, const clang::Stmt* S);

  /// The analysis shared by everything that works on \p C: summaries are a
  /// property of the functions, not of who asks.
  static AccessAnalysis& forContext(const clang::ASTContext& C);

  /// Whether the pullback of \p CS has to save and restore memory: the
  /// callee writes something the caller read before the call, or something
  /// the callee reads before writing it.
  bool callNeedsState(const CallSite& CS);
  /// The variables whose value reaches what \p S's function returns or
  /// leaves where its caller sees it: backward over the def-use graph, from
  /// the returned reads and the writes to visible memory that reach the
  /// exit, through the writes each read may see and the reads that feed
  /// each write. A parameter counts when what it points to does.
  static std::set<const clang::VarDecl*> usefulVars(const AccessSummary& S);
  /// Adds to \p Vars, and their storage to \p Marked, the variables of \p S
  /// that may point to or be bound to a location in \p Marked, to a
  /// fixpoint: an access through them is recorded on what they point to,
  /// not on them.
  static void closeOverPointers(const AccessSummary& S, std::set<Loc>& Marked,
                                std::set<const clang::VarDecl*>& Vars);
  /// The events of \p S whose value may depend on the function's inputs that
  /// \p Seeded says vary: forward over the def-use graph, from the reads that
  /// may see such an input's value from before the call, through the writes
  /// each read feeds and the reads that may see each write.
  static std::vector<bool>
  variedEvents(const AccessSummary& S,
               llvm::function_ref<bool(const Loc&)> Seeded);
  /// Whether the call \p CE in \p Caller reads, in the caller's memory,
  /// something it also writes, or reaches memory not modeled. Two arguments
  /// that alias, as in memmove(b + 1, b, n), make a callee that reads one
  /// parameter and writes another read what it overwrites.
  bool callOverwritesWhatItReads(const clang::FunctionDecl* Caller,
                                 const clang::CallExpr* CE);
  /// Whether nothing reads what the call \p CS computes, so that the forward
  /// sweep may leave it out; \p Pullback says the caller is a pullback, and
  /// \p ReturnUnread that it does not compute the value it returns. When
  /// only what the layer cannot see keeps it, and it writes something, \p Why
  /// says what: in the caller, a global or through an unknown pointer.
  /// The statements of \p Def's body, each one at its top level, whose
  /// writes nothing reads but a variable a return returns whole or another
  /// of them: each calls nothing and writes only numbers of \p Def's own
  /// whose address is not taken. A gradient or a pullback does not compute
  /// the value its function returns, so its forward sweep has no use for
  /// them.
  void unreadStatements(const clang::FunctionDecl* Def,
                        llvm::SmallVectorImpl<const clang::Stmt*>& Out);
  bool callIsDead(const CallSite& CS, bool Pullback = false,
                  AnalysisMiss* Why = nullptr, bool ReturnUnread = false);
  /// The parameters of \p Def it puts back what it writes in, as
  /// restoredParams says, cached.
  const std::set<const clang::ParmVarDecl*>&
  restoredParamsOf(const clang::FunctionDecl* Def);

private:
  std::map<const clang::FunctionDecl*, AccessSummary> m_Cache;
  /// Summaries that are not cached: conservative stand-ins for functions
  /// without a body or on the current call cycle, and summaries that used
  /// such a stand-in. A std::map keeps references to them valid.
  std::map<const clang::FunctionDecl*, AccessSummary> m_Provisional;
  llvm::SmallPtrSet<const clang::FunctionDecl*, 8> m_InProgress;
  /// The functions on the current call cycle that a walk reached.
  llvm::SmallPtrSet<const clang::FunctionDecl*, 4> m_CycleHits;
  /// For a function that calls itself, the summary its self-calls use while
  /// it is iterated to a fixpoint.
  std::map<const clang::FunctionDecl*, AccessSummary> m_Approx;
  std::map<const clang::FunctionDecl*, std::set<const clang::ParmVarDecl*>>
      m_Restored;
};

} // namespace clad

#endif // CLAD_DIFFERENTIATOR_ACCESSANALYSIS_H
