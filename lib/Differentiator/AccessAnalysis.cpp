//===--- AccessAnalysis.cpp - Memory accesses of a function ---------------===//
//
// The walk visits the body in evaluation order. Every access is recorded as
// (location, region, read or write). A read is an entry read (IN) unless an
// earlier write on every path to it covers the same region. Pointers are
// resolved with a flow-insensitive points-to map of the function's own
// pointer variables. A call applies the callee's summary to the arguments.
//
//===----------------------------------------------------------------------===//

#include "AccessAnalysis.h"
#include "RestoreAnalysis.h"

#include "clad/Differentiator/CladUtils.h"
#include "clad/Differentiator/Timers.h"

#include "clang/AST/ASTContext.h"
#include "clang/AST/Attr.h"
#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Basic/Builtins.h"
#include "clang/Basic/SourceLocation.h"
#include "clang/Basic/Version.h"
#include "llvm/ADT/APSInt.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <utility>
#include <vector>

using namespace clang;

namespace clad {

//===----------------------------------------------------------------------===//
// Regions
//===----------------------------------------------------------------------===//

void Region::join(const Region& O) {
  if (O.Empty)
    return;
  if (Empty) {
    *this = O;
    return;
  }
  if (Whole || O.Whole || Lo.Sym != O.Lo.Sym || Hi.Sym != O.Hi.Sym) {
    *this = whole();
    return;
  }
  Lo.Off = std::min(Lo.Off, O.Lo.Off);
  Hi.Off = std::max(Hi.Off, O.Hi.Off);
}

bool Region::covers(const Region& O) const {
  if (O.Empty)
    return true;
  if (Empty)
    return false;
  if (Whole)
    return true;
  if (O.Whole || Lo.Sym != O.Lo.Sym || Hi.Sym != O.Hi.Sym)
    return false;
  return Lo.Off <= O.Lo.Off && Hi.Off >= O.Hi.Off;
}

bool Region::mayOverlap(const Region& O) const {
  if (Empty || O.Empty)
    return false;
  if (Whole || O.Whole)
    return true;
  const ValueDecl* S = Lo.Sym;
  if (Hi.Sym != S || O.Lo.Sym != S || O.Hi.Sym != S)
    return true;
  return Lo.Off < O.Hi.Off && O.Lo.Off < Hi.Off;
}

static void printBound(llvm::raw_ostream& OS, const Bound& B) {
  if (B.Sym) {
    OS << B.Sym->getName();
    if (B.Off)
      OS << (B.Off > 0 ? "+" : "") << B.Off;
  } else {
    OS << B.Off;
  }
}

void Region::print(llvm::raw_ostream& OS) const {
  if (Empty) {
    OS << "{}";
    return;
  }
  if (Whole) {
    OS << "[*]";
    return;
  }
  OS << "[";
  printBound(OS, Lo);
  OS << ", ";
  printBound(OS, Hi);
  OS << ")";
}

void Loc::print(llvm::raw_ostream& OS) const {
  switch (K) {
  case Var:
    OS << VD->getName();
    break;
  case Pointee:
    OS << "*" << (VD ? VD->getName() : "this");
    break;
  case Reach:
    OS << "reach(" << (VD ? VD->getName() : "this") << ")";
    break;
  case Heap:
    OS << "new";
    break;
  case Unknown:
    OS << "?";
    break;
  }
  if (Elems)
    OS << "[]";
}

//===----------------------------------------------------------------------===//
// Containers, recognized by property
//===----------------------------------------------------------------------===//

using utils::hasElementAccessor;

/// The element type of a class with an element accessor.
static QualType elementType(const CXXRecordDecl* RD) {
  RD = RD->getDefinition();
  for (const CXXMethodDecl* MD : RD->methods())
    if (MD->getOverloadedOperator() == OO_Subscript)
      return MD->getReturnType().getNonReferenceType();
  return QualType();
}

/// A method without parameters that returns a pointer to the element type:
/// the start of the element array, for a contiguous container (one with an
/// element accessor, size() and data(), as utils::isContiguousContainer).
static bool isElementPointerMethod(const CXXMethodDecl* MD) {
  if (!MD || MD->getNumParams() || !MD->getReturnType()->isPointerType())
    return false;
  const CXXRecordDecl* RD = MD->getParent();
  if (!hasElementAccessor(RD))
    return false;
  QualType E = elementType(RD);
  auto same = [](QualType A, QualType B) {
    return A.getCanonicalType().getUnqualifiedType() ==
           B.getCanonicalType().getUnqualifiedType();
  };
  if (!same(MD->getReturnType()->getPointeeType(), E))
    return false;
  // The witness methods of contiguity, as utils::isContiguousContainer.
  bool HasSize =
      llvm::any_of(RD->getDefinition()->methods(), [](const CXXMethodDecl* M) {
        return M->getIdentifier() && M->getName() == "size" &&
               !M->getNumParams() && M->getReturnType()->isIntegerType();
      });
  return HasSize && MD->getIdentifier() && MD->getName() == "data";
}

/// Whether \p FD reads no memory through a pointer: only the storage of its
/// own object and its parameters. size(), empty() and capacity() of a
/// container are like this; they read the container's pointers but no
/// element. Calls are followed into their bodies; anything unknown answers no.
static bool readsNoPointee(const FunctionDecl* FD,
                           llvm::DenseMap<const FunctionDecl*, bool>& Cache,
                           unsigned Depth = 0) {
  if (!FD)
    return false;
  const FunctionDecl* Def = FD->getDefinition();
  if (!Def || !Def->hasBody() || Depth > 8)
    return false;
  auto It = Cache.find(Def);
  if (It != Cache.end())
    return It->second;
  Cache[Def] = false; // A call cycle answers no.
  bool OK = true;
  llvm::SmallVector<const Stmt*, 32> Work{Def->getBody()};
  while (OK && !Work.empty()) {
    const Stmt* S = Work.pop_back_val();
    if (!S)
      continue;
    if (const auto* UO = dyn_cast<UnaryOperator>(S))
      if (UO->getOpcode() == UO_Deref)
        OK = false;
    if (isa<ArraySubscriptExpr>(S))
      OK = false;
    if (const auto* ME = dyn_cast<MemberExpr>(S))
      if (ME->isArrow() && !isa<CXXThisExpr>(ME->getBase()->IgnoreImpCasts()))
        OK = false;
    if (const auto* CE = dyn_cast<CallExpr>(S))
      if (!readsNoPointee(CE->getDirectCallee(), Cache, Depth + 1))
        OK = false;
    if (const auto* CCE = dyn_cast<CXXConstructExpr>(S))
      if (!CCE->getConstructor()->isTrivial() &&
          !readsNoPointee(CCE->getConstructor(), Cache, Depth + 1))
        OK = false;
    for (const Stmt* Child : S->children())
      Work.push_back(Child);
  }
  Cache[Def] = OK;
  return OK;
}

/// The class of an object expression or of what a pointer to it points to.
static const CXXRecordDecl* classOf(QualType T) {
  T = T.getNonReferenceType();
  if (T->isPointerType())
    T = T->getPointeeType();
  return T->getAsCXXRecordDecl();
}

/// Whether \p E is v[i] through the element accessor of v's class.
static const CXXOperatorCallExpr* elementSubscript(const Expr* E) {
  const auto* OCE = dyn_cast<CXXOperatorCallExpr>(E->IgnoreParens());
  if (!OCE || OCE->getOperator() != OO_Subscript || OCE->getNumArgs() != 2)
    return nullptr;
  const auto* MD = dyn_cast_or_null<CXXMethodDecl>(OCE->getDirectCallee());
  if (!MD || !MD->getReturnType()->isLValueReferenceType() ||
      !hasElementAccessor(MD->getParent()))
    return nullptr;
  return OCE;
}

Region AccessSummary::pointee(const RegionMap& M,
                              const ParmVarDecl* PVD) const {
  auto It = M.find(Loc{Loc::Pointee, PVD});
  return It == M.end() ? Region() : It->second;
}

void AccessSummary::print(llvm::raw_ostream& OS) const {
  auto printMap = [&](const char* Name, const RegionMap& M) {
    OS << "  " << Name << ":";
    for (const auto& E : M) {
      OS << " ";
      E.first.print(OS);
      E.second.print(OS);
    }
    OS << "\n";
  };
  printMap("read", Read);
  printMap("write", Write);
  printMap("in", In);
  OS << "  written vars:";
  for (const VarDecl* VD : WrittenVars)
    OS << " " << VD->getName();
  OS << "\n  globals read:";
  for (const VarDecl* VD : GlobalReads)
    OS << " " << VD->getName();
  OS << "\n  globals written:";
  for (const VarDecl* VD : GlobalWrites)
    OS << " " << VD->getName();
  OS << "\n";
}

//===----------------------------------------------------------------------===//
// The walk
//===----------------------------------------------------------------------===//

/// A statement by which \p S can leave the loop it belongs to before the
/// loop's condition says so, or null. A nested loop's own `break` and
/// `continue` count too: telling whose they are costs more than it saves.
/// Whether \p S has a label a goto can jump to.
static bool hasLabels(const Stmt* S) {
  if (!S)
    return false;
  if (isa<LabelStmt>(S) || isa<IndirectGotoStmt>(S))
    return true;
  return llvm::any_of(S->children(),
                      [](const Stmt* C) { return hasLabels(C); });
}

static const Stmt* findEarlyExit(const Stmt* S) {
  if (!S)
    return nullptr;
  if (isa<BreakStmt>(S) || isa<ContinueStmt>(S) || isa<ReturnStmt>(S) ||
      isa<GotoStmt>(S) || isa<IndirectGotoStmt>(S) || isa<LabelStmt>(S) ||
      isa<CXXThrowExpr>(S))
    return S;
  for (const Stmt* C : S->children())
    if (const Stmt* Exit = findEarlyExit(C))
      return Exit;
  return nullptr;
}

/// The extent of a bounded write region \p R of a parameter's pointee in
/// \p FD: one constant element, or [0, End) with End a constant or a
/// by-value parameter. A region starting above zero is widened to start at
/// zero. Unknown when it has no such form: with Why None when the index takes
/// values outside [0, 2^40), and BoundNotUsable when the end is not
/// something a call site can work out.
static ParamExtent extentOf(const FunctionDecl* FD, const Region& R) {
  ParamExtent W;
  if (R.Empty)
    return W;
  W.K = ParamExtent::Unknown;
  // Below zero is before the buffer a caller passed, which a record of
  // [0, End) does not hold, and far past it is no buffer at all.
  constexpr int64_t Limit = static_cast<int64_t>(1) << 40;
  if (R.Whole || R.Lo.Sym || R.Lo.Off < 0 || R.Hi.Off < 0 || R.Hi.Off >= Limit)
    return W;
  if (!R.Hi.Sym && R.Hi.Off == R.Lo.Off + 1) {
    W.K = ParamExtent::Element;
    W.Offset = R.Lo.Off;
    return W;
  }
  W.K = ParamExtent::Range;
  W.End = R.Hi;
  if (!R.Hi.Sym)
    return W;
  // The layer bounds a region by an integer parameter only while the body
  // leaves it unassigned, so a call site can substitute its argument.
  const auto* B = dyn_cast<ParmVarDecl>(R.Hi.Sym);
  if (!B || R.Hi.Off != 0 || B->getType()->isReferenceType() ||
      B->getDeclContext() != FD) {
    W.K = ParamExtent::Unknown;
    W.Why = AnalysisMiss::BoundNotUsable;
  }
  return W;
}

static bool isConstExtent(const ParamExtent& W) {
  return W.K == ParamExtent::Element ||
         (W.K == ParamExtent::Range && !W.End.Sym);
}

/// One past the last element constant extent \p W covers.
static int64_t constEnd(const ParamExtent& W) {
  return W.K == ParamExtent::Element ? W.Offset + 1 : W.End.Off;
}

/// Widens \p Cur so it also covers \p New. Two extents widen to the larger
/// only when it provably contains the other, and to Unknown otherwise rather
/// than to their hull: a caller records every element below the end, and a
/// hull can end past the buffer one of the writes reaches.
static void widenExtent(ParamExtent& Cur, const ParamExtent& New) {
  if (New.K == ParamExtent::None)
    return;
  if (Cur.K == ParamExtent::None) {
    Cur = New;
    return;
  }
  if (Cur.K == ParamExtent::Unknown || New.K == ParamExtent::Unknown) {
    // Keep the refusal that was already recorded: the first thing the
    // analysis could not bound is the one worth reporting.
    if (Cur.K != ParamExtent::Unknown) {
      Cur.Why = New.Why;
      Cur.At = New.At;
    }
    Cur.K = ParamExtent::Unknown;
    return;
  }
  bool Same = Cur.K == New.K &&
              (Cur.K == ParamExtent::Element ? Cur.Offset == New.Offset
                                             : Cur.End == New.End);
  if (Same)
    return;
  // With the end a constant it is known, and every range starts at zero, so
  // of a range and anything inside it the range is the exact union.
  auto contains = [](const ParamExtent& Outer, const ParamExtent& In) {
    return Outer.K == ParamExtent::Range && !Outer.End.Sym &&
           isConstExtent(In) && constEnd(In) <= Outer.End.Off;
  };
  if (contains(Cur, New))
    return;
  if (contains(New, Cur)) {
    Cur = New;
    return;
  }
  Cur.K = ParamExtent::Unknown;
  Cur.Why = AnalysisMiss::WritesDisagree;
  Cur.At = New.At;
}

/// Fills S.Extents from S.ParamWrites. Constant extents that disagree,
/// `p[0]` and `p[2]` say, are covered by [0, n) where every complete run
/// writes up to p[n - 1]: those elements exist, and putting back one the
/// call did not write leaves it as it was.
static void computeExtents(const FunctionDecl* FD, AccessSummary& S) {
  S.Extents.clear();
  for (const auto& [P, Writes] : S.ParamWrites) {
    if (!P->getType()->isPointerType())
      continue;
    ParamExtent Cur;
    int64_t End = 0;
    bool AllConst = true;
    for (const AccessSummary::ParamWrite& PW : Writes) {
      ParamExtent E;
      if (PW.Bounded) {
        E = extentOf(FD, PW.R);
        E.At = PW.At;
        // A range the index leaves is a fault of the index.
        if (E.K == ParamExtent::Unknown && E.Why == AnalysisMiss::None) {
          E.Why = PW.IdxWhy;
          E.At = PW.IdxAt;
        }
      } else {
        E.K = ParamExtent::Unknown;
        E.Why = PW.Why;
        E.At = PW.At;
      }
      if (isConstExtent(E))
        End = std::max(End, constEnd(E));
      else
        AllConst = false;
      widenExtent(Cur, E);
    }
    auto U = S.UncondEnd.find(P);
    if (Cur.K == ParamExtent::Unknown &&
        Cur.Why == AnalysisMiss::WritesDisagree && AllConst &&
        U != S.UncondEnd.end() && End <= U->second) {
      Cur.K = ParamExtent::Range;
      Cur.Why = AnalysisMiss::None;
      Cur.End = Bound{nullptr, End};
    }
    S.Extents[P] = Cur;
  }
}

/// Whether an object of type \p T holds a pointer or a reference, so that
/// memory can be reached through it.
static bool holdsPointers(QualType T, unsigned Depth = 0) {
  // A reference member holds an address as a pointer member does.
  T = T.getCanonicalType();
  if (T->isPointerType() || T->isReferenceType() || T->isMemberPointerType())
    return true;
  if (const auto* AT = dyn_cast<ArrayType>(T.getTypePtr()))
    return holdsPointers(AT->getElementType(), Depth);
  const auto* RD = T->getAsCXXRecordDecl();
  if (!RD)
    return false;
  // Deep or incomplete: assume it does.
  if (Depth > 8 || !RD->hasDefinition())
    return true;
  RD = RD->getDefinition();
  for (const CXXBaseSpecifier& B : RD->bases())
    if (holdsPointers(B.getType(), Depth + 1))
      return true;
  return llvm::any_of(RD->fields(), [&](const FieldDecl* F) {
    return holdsPointers(F->getType(), Depth + 1);
  });
}

/// Whether memory can be reached through pointers stored in parameter \p P
/// (taken by value) or in what it points to.
static bool hasReach(const ParmVarDecl* P) {
  QualType T = P->getType();
  if (T->isPointerType() || T->isReferenceType())
    return holdsPointers(T->getPointeeType());
  return !T->isArithmeticType() && holdsPointers(T);
}

/// Whether memory can be reached through pointers stored in the object of
/// method \p MD.
static bool hasThisReach(const CXXMethodDecl* MD) {
  return holdsPointers(MD->getThisType()->getPointeeType());
}

/// Whether \p S can leave the function: a break or continue only leaves a
/// loop or switch inside it.
static bool mayLeave(const Stmt* S) {
  if (!S)
    return false;
  if (isa<ReturnStmt, GotoStmt, IndirectGotoStmt, LabelStmt, CXXThrowExpr>(S))
    return true;
  return llvm::any_of(S->children(), mayLeave);
}

namespace {

/// Where a pointer value points: element Off of location L. Off may be
/// unknown, in which case anything in L may be reached.
struct PtrTarget {
  Loc L;
  std::optional<Bound> Off;
};
/// The targets of a pointer value; Unknown when it was not tracked.
struct PtrValue {
  bool Unknown = true;
  llvm::SmallVector<PtrTarget, 2> Targets;
};

/// One access an lvalue makes: a region of a location.
/// What an lvalue names. Exact says R is exactly what the access touches;
/// otherwise R contains it: an index that was not understood gives the whole
/// object, and a member gives the record holding it. Only an exact write
/// covers a later read.
using Target = LvalueTarget;

struct LoopCtx {
  const VarDecl* IV;
  Bound Lo, Hi;
  /// Whether the body can leave before the condition fails, so the index
  /// need not reach Hi - 1.
  bool ExitsEarly = false;
  /// Whether Lo and Hi are bounds at all. A start or a bound the domain does
  /// not read still leaves the index one value per iteration.
  bool LoKnown = true, HiKnown = true;
};

/// An integer index as `C + sum(a_k * v_k)`, with constant `C` and `a_k`, and
/// each `v_k` the index of an enclosing counted loop with constant bounds.
/// Such loops range over a product of intervals, so the extremes of the sum
/// are the corners: the bounds computed are values the index really takes.
struct AffineIndex {
  llvm::SmallVector<std::pair<const VarDecl*, int64_t>, 4> Terms;
  int64_t C = 0;
};

/// Each coefficient and constant is kept below this, so no sum or product of
/// two of them overflows int64_t on the way to the next check.
constexpr int64_t AffineLimit = static_cast<int64_t>(1) << 40;
/// Whether \p V is inside AffineLimit.
static bool inLimit(int64_t V) { return V > -AffineLimit && V < AffineLimit; }

/// A loop index that takes values in the constant interval [Lo, Hi].
struct IndexRange {
  const VarDecl* Var;
  int64_t Lo, Hi;
};

Loc elemsOf(Loc L) {
  if (L.K != Loc::Unknown)
    L.Elems = true;
  return L;
}

/// The variables a body assigns, increments or takes the address of. Used to
/// decide which integer parameters stay constant and so can bound a region.
/// A call's arguments as its callee's parameters see them: a member
/// operator's object is its first argument and has no parameter.
struct CallArgs {
  const CallExpr* CE;
  const FunctionDecl* Callee;
  unsigned Shift;
  explicit CallArgs(const CallExpr* Call)
      : CE(Call), Callee(Call->getDirectCallee()),
        Shift(isa<CXXOperatorCallExpr>(Call) &&
                      isa_and_nonnull<CXXMethodDecl>(Callee)
                  ? 1
                  : 0) {}
  /// The argument passed for parameter \p P, or null.
  [[nodiscard]] const Expr* argFor(const ParmVarDecl* P) const {
    unsigned I = P->getFunctionScopeIndex() + Shift;
    return I < CE->getNumArgs() ? CE->getArg(I) : nullptr;
  }
  /// The callee's parameter argument \p I is passed for, or null: none for
  /// a variadic argument or an indirect call.
  [[nodiscard]] const ParmVarDecl* paramFor(unsigned I) const {
    if (!Callee || I < Shift || I - Shift >= Callee->getNumParams())
      return nullptr;
    return Callee->getParamDecl(I - Shift);
  }
  /// The type of paramFor(I), or a null type.
  [[nodiscard]] QualType paramType(unsigned I) const {
    const ParmVarDecl* P = paramFor(I);
    return P ? P->getType() : QualType();
  }
};

class AssignedVars : public RecursiveASTVisitor<AssignedVars> {
public:
  llvm::SmallPtrSet<const VarDecl*, 16> Vars;
  void mark(const Expr* E) {
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts()))
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
        Vars.insert(VD);
  }
  bool VisitBinaryOperator(BinaryOperator* BO) {
    if (BO->isAssignmentOp())
      mark(BO->getLHS());
    return true;
  }
  bool VisitUnaryOperator(UnaryOperator* UO) {
    if (UO->isIncrementDecrementOp() || UO->getOpcode() == UO_AddrOf)
      mark(UO->getSubExpr());
    return true;
  }
  /// A non-const reference bound to a variable may assign it later, as in
  /// `int& r = i; r += 2;`.
  bool VisitVarDecl(VarDecl* VD) {
    QualType T = VD->getType();
    if (VD->getInit() && T->isReferenceType() &&
        !T.getNonReferenceType().isConstQualified())
      mark(VD->getInit());
    return true;
  }
  bool VisitCXXConstructExpr(CXXConstructExpr* CE) {
    const CXXConstructorDecl* Ctor = CE->getConstructor();
    for (unsigned I = 0, N = CE->getNumArgs(); I != N; ++I) {
      if (!Ctor || I >= Ctor->getNumParams())
        continue;
      QualType T = Ctor->getParamDecl(I)->getType();
      if (T->isLValueReferenceType() &&
          !T.getNonReferenceType().isConstQualified())
        mark(CE->getArg(I));
    }
    return true;
  }
  bool VisitCallExpr(CallExpr* CE) {
    // A non-const reference argument may be assigned by the callee. A
    // member operator's object is its first argument and has no parameter.
    CallArgs CA(CE);
    for (unsigned I = CA.Shift, N = CE->getNumArgs(); I != N; ++I) {
      QualType T = CA.paramType(I);
      if (!T.isNull() && T->isLValueReferenceType() &&
          !T.getNonReferenceType().isConstQualified())
        mark(CE->getArg(I));
    }
    return true;
  }
};

class Walker {
  AccessAnalysis& m_AA;
  const FunctionDecl* m_FD;
  AccessSummary& m_S;
  ASTContext& m_C;
  /// Variables assigned anywhere in the body.
  llvm::SmallPtrSet<const VarDecl*, 16> m_Assigned;
  /// Flow-insensitive points-to sets of the function's pointer variables.
  std::map<const VarDecl*, PtrValue> m_PointsTo;
  /// The pointer variables whose targets are not known: assigned an untraced
  /// value, moved through their address, or handed to a callee that can.
  llvm::SmallPtrSet<const VarDecl*, 8> m_UnknownPointers;
  /// The `&p` of a pointer variable p that only initialize or are assigned
  /// to local pointer variables: every store through them is seen, so p
  /// stays tracked.
  llvm::SmallPtrSet<const Expr*, 8> m_TrackedAddrOf;
  /// The pointer variables whose address a tracked `&p` takes.
  llvm::SmallPtrSet<const VarDecl*, 8> m_AddrTaken;
  /// Whether some pointer was stored through a pointer not traced.
  bool m_UntracedPointerStore = false;
  /// What the pointer and reference fields of a local record may point to,
  /// for the locals whose fields are only used by name. Any other local
  /// holds pointers that are not tracked.
  llvm::DenseMap<const VarDecl*, PtrValue> m_Held;
  /// The member accesses whose value is loaded, for collectHeld.
  llvm::SmallPtrSet<const MemberExpr*, 8> m_LoadedFields;
  std::vector<LoopCtx> m_Loops;
  /// The enclosing loops whose index stays in a constant interval, innermost
  /// last.
  llvm::SmallVector<IndexRange, 4> m_Ranges;
  /// A local integer the function never writes after its initializer, as an
  /// AffineIndex of the loop indices around its declaration, which are still
  /// around every use of it.
  llvm::DenseMap<const VarDecl*, AffineIndex> m_LocalForms;
  /// Regions written on every path so far.
  /// A region written on every path, and the write event that wrote it.
  struct MustWrite {
    Region R;
    unsigned Ev;
  };
  using MustMap = std::map<Loc, llvm::SmallVector<MustWrite, 2>>;
  MustMap m_Must;
  /// What reaches the point of the walk, per location, as indices into
  /// m_S.Events: the writes whose value may still be there, and the reads
  /// made since a write last covered them, which the next write overwrites
  /// the value of.
  using ReachMap = std::map<Loc, llvm::SmallVector<unsigned, 4>>;
  struct Reaching {
    ReachMap Defs;
    ReachMap Reads;
  };
  Reaching m_Reach;
  /// Per event, the region as accessed, before widening: a definite write
  /// kills the earlier writes whose region it covers.
  std::vector<Region> m_EventRegion;
  /// The expression or statement events are attributed to.
  const Stmt* m_Anchor = nullptr;
  /// The first event whose reads may feed a write made now.
  unsigned m_FeedFrom = 0;
  /// Whether the walk is in a returned value.
  bool m_InReturn = false;
  /// Non-zero in code that never runs.
  unsigned m_Dead = 0;
  /// Non-zero where control can enter or leave in ways the walk does not
  /// follow in order -- a switch's cases, a try block, a function with
  /// labels -- and a write kills nothing.
  unsigned m_NoKill = 0;
  /// The loops and switches the walk is in: what reaches a break or a
  /// continue, which reaches past them.
  struct JumpTarget {
    bool IsLoop;
    Reaching Out;
  };
  std::vector<JumpTarget> m_Jumps;
  /// Everything read so far, in program order.
  RegionMap m_ReadsSoFar;
  /// Whether the walk is reading a variable a return statement returns whole.
  bool m_ReturnedWhole = false;
  /// The same, a return of several variables whole, `return {x, y};`, too.
  bool m_ReturnedParts = false;
  /// The variables a lambda defined so far captures by reference.
  llvm::SmallSetVector<const VarDecl*, 4> m_RefCaptured;
  /// Reads inside each loop being walked.
  std::vector<RegionMap> m_LoopReads;
  /// For each loop being walked, the first call recorded inside it.
  std::vector<size_t> m_LoopFirstCall;
  /// Whether the value of the expression being walked is used.
  bool m_Used = true;
  /// The write being recorded, and why its region would not bound it. For
  /// ParamWrites.
  SourceLocation m_At, m_IdxAt;
  AnalysisMiss m_Why = AnalysisMiss::OpaqueWrite;
  /// What to blame should the index's range have no extent form.
  AnalysisMiss m_IdxWhy = AnalysisMiss::OpaqueWrite;
  /// Whether the write is a callee's whose region does not bound it: one
  /// with no summary, or with a write through the parameter it cannot bound.
  bool m_CalleeWrite = false;
  llvm::DenseMap<const FunctionDecl*, bool> m_NoPointee;

public:
  Walker(AccessAnalysis& AA, const FunctionDecl* FD, AccessSummary& S)
      : m_AA(AA), m_FD(FD), m_S(S), m_C(FD->getASTContext()) {}

  void run(const Stmt* Body) {
    AssignedVars AV;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    AV.TraverseStmt(const_cast<Stmt*>(Body));
    m_Assigned = std::move(AV.Vars);
    for (const ParmVarDecl* P : m_FD->parameters())
      if (P->getType()->isPointerType() || P->getType()->isReferenceType()) {
        PtrValue V;
        V.Unknown = false;
        V.Targets.push_back({Loc{Loc::Pointee, P}, Bound{nullptr, 0}});
        m_PointsTo[P] = V;
      }
    noteTrackedAddrOf(Body);
    bool Labels = hasLabels(Body);
    if (Labels)
      ++m_NoKill;
    // Two rounds settle chains such as `q = p; r = q;` in either order.
    for (int Round = 0; Round < 2; ++Round) {
      collectHeld(Body);
      collectPointsTo(Body);
    }
    collectHeld(Body);
    // A pointer stored through a pointer not traced may be any pointer whose
    // address was taken.
    if (m_UntracedPointerStore)
      for (const VarDecl* VD : m_AddrTaken)
        addPointsTo(VD, PtrValue{});
    // A constructor's member initializers run before its body and are not
    // part of it.
    if (const auto* Ctor = dyn_cast<CXXConstructorDecl>(m_FD))
      if (Body == Ctor->getBody())
        for (const CXXCtorInitializer* Init : Ctor->inits())
          expr(Init->getInit(), /*Used=*/true);
    stmt(Body);
    noteExit();
    auto exportTargets = [&](const auto& Map) {
      for (const auto& [VD, V] : Map) {
        llvm::SmallVector<Loc, 2>& Out = m_S.PointsTo[VD];
        for (const PtrTarget& T : V.Targets)
          Out.push_back(T.L);
        if (V.Unknown)
          Out.push_back(Loc{});
      }
    };
    exportTargets(m_PointsTo);
    exportTargets(m_Held);
    // A label may be jumped to from anywhere after it, too.
    if (Labels)
      carryAround(0, m_Reach);
    noteUnconditionalWrites(Body);
    computeExtents(m_FD, m_S);
  }

private:
  //===--- Points-to -----------------------------------------------------===//

  void addPointsTo(const VarDecl* VD, const PtrValue& V) {
    PtrValue& Cur = m_PointsTo[VD];
    // Once unknown, a variable stays so: the next round of collection would
    // otherwise add back the targets it had before.
    if (V.Unknown || m_UnknownPointers.count(VD)) {
      m_UnknownPointers.insert(VD);
      Cur.Unknown = true;
      Cur.Targets.clear();
      return;
    }
    Cur.Unknown = false;
    for (const PtrTarget& T : V.Targets) {
      bool Seen = false;
      for (PtrTarget& C : Cur.Targets)
        if (C.L == T.L) {
          Seen = true;
          if (!C.Off || !T.Off || *C.Off != *T.Off)
            C.Off.reset();
        }
      if (!Seen)
        Cur.Targets.push_back(T);
    }
  }

  void collectPointsTo(const Stmt* S) {
    if (!S)
      return;
    if (const auto* DS = dyn_cast<DeclStmt>(S)) {
      for (const Decl* D : DS->decls())
        if (const auto* VD = dyn_cast<VarDecl>(D)) {
          QualType T = VD->getType();
          if (!VD->getInit())
            continue;
          if (T->isPointerType())
            addPointsTo(VD, pointerValue(VD->getInit()));
          else if (T->isReferenceType())
            addPointsTo(VD, addressOf(VD->getInit()));
        }
    } else if (const auto* BO = dyn_cast<BinaryOperator>(S)) {
      if (BO->getOpcode() == BO_Assign &&
          BO->getLHS()->getType()->isPointerType())
        if (const auto* DRE =
                dyn_cast<DeclRefExpr>(BO->getLHS()->IgnoreParenImpCasts()))
          if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
            addPointsTo(VD, pointerValue(BO->getRHS()));
      // `p += n` moves p within what it points to, by an amount the
      // flow-insensitive set cannot follow.
      if (BO->isCompoundAssignmentOp())
        if (const VarDecl* VD = pointerVar(BO->getLHS()))
          dropOffsets(VD);
      // `*r = q`, `r[i] = q` and `*r += n` store a pointer through r.
      if (BO->isAssignmentOp() && BO->getLHS()->getType()->isPointerType() &&
          !pointerVar(BO->getLHS()))
        storedThrough(BO->getLHS(),
                      BO->getOpcode() == BO_Assign ? BO->getRHS() : nullptr);
    } else if (const auto* UO = dyn_cast<UnaryOperator>(S)) {
      if (UO->isIncrementDecrementOp())
        if (const VarDecl* VD = pointerVar(UO->getSubExpr()))
          dropOffsets(VD);
      // A pointer whose address is taken can be changed through it: where
      // the address only goes into local pointer variables, the stores
      // through them are followed below; anywhere else, it is unknown.
      if (UO->getOpcode() == UO_AddrOf)
        if (const VarDecl* VD = pointerVar(UO->getSubExpr())) {
          if (m_TrackedAddrOf.count(UO))
            m_AddrTaken.insert(VD);
          else
            addPointsTo(VD, PtrValue{});
        }
      // `++*r` moves the pointer r points to.
      if (UO->isIncrementDecrementOp())
        storedThrough(UO->getSubExpr(), /*Value=*/nullptr);
    } else if (const auto* CE = dyn_cast<CallExpr>(S)) {
      // A pointer bound to a non-const reference parameter can be changed by
      // the callee, and one passed to a call with no parameter to look at may
      // be too.
      CallArgs CA(CE);
      for (unsigned I = CA.Shift, N = CE->getNumArgs(); I != N; ++I) {
        const VarDecl* VD = pointerVar(CE->getArg(I));
        if (!VD)
          continue;
        QualType T = CA.paramType(I);
        if (T.isNull() || (T->isLValueReferenceType() &&
                           !T.getNonReferenceType().isConstQualified()))
          addPointsTo(VD, PtrValue{});
      }
      // A callee taking T** may store into the pointers its argument points
      // to.
      for (unsigned I = CA.Shift, N = CE->getNumArgs(); I != N; ++I) {
        QualType T = CA.paramType(I);
        if (T.isNull())
          T = CE->getArg(I)->getType();
        if (!T->isPointerType() || !T->getPointeeType()->isPointerType() ||
            T->getPointeeType().isConstQualified())
          continue;
        PtrValue V = pointerValue(CE->getArg(I));
        if (V.Unknown)
          m_UntracedPointerStore = true;
        for (const PtrTarget& PT : V.Targets)
          if (PT.L.K == Loc::Var && PT.L.VD &&
              PT.L.VD->getType()->isPointerType())
            addPointsTo(PT.L.VD, PtrValue{});
      }
    }
    for (const Stmt* Child : S->children())
      collectPointsTo(Child);
  }

  /// Adds to \p V the locations \p W may point to, without their elements.
  static void joinHeld(PtrValue& V, const PtrValue& W) {
    if (V.Unknown)
      return;
    if (W.Unknown) {
      V = PtrValue{};
      return;
    }
    for (const PtrTarget& T : W.Targets)
      if (llvm::none_of(V.Targets,
                        [&](const PtrTarget& U) { return U.L == T.L; }))
        V.Targets.push_back({T.L, std::nullopt});
  }

  /// The local record \p E names, if m_Held tracks it.
  const VarDecl* heldLocal(const Expr* E) const {
    const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
    const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
    return VD && m_Held.count(VD) ? VD : nullptr;
  }

  /// Fills m_Held. A local record holding pointers, initialized from a
  /// braced list, holds what its initializer and the assignments to its
  /// pointer fields point to, as long as it is otherwise only copied and its
  /// fields are only loaded, assigned or stepped by name. Its address taken,
  /// a binding to a reference, a method called on it, or a field holding
  /// pointers other than as a pointer or a reference leave it untracked.
  void collectHeld(const Stmt* Body) {
    m_Held.clear();
    collectHeldDecls(Body);
    llvm::SmallPtrSet<const VarDecl*, 4> Lost;
    collectHeldUses(Body, nullptr, Lost);
    for (const VarDecl* VD : Lost)
      m_Held.erase(VD);
  }

  void collectHeldDecls(const Stmt* S) {
    if (!S)
      return;
    if (const auto* DS = dyn_cast<DeclStmt>(S))
      for (const Decl* D : DS->decls()) {
        const auto* VD = dyn_cast<VarDecl>(D);
        if (!VD || !VD->hasLocalStorage() || isa<ParmVarDecl>(VD) ||
            !VD->getType()->isRecordType() || !holdsPointers(VD->getType()) ||
            !VD->getInit() ||
            !isa<InitListExpr>(VD->getInit()->IgnoreParenImpCasts()))
          continue;
        PtrValue V;
        V.Unknown = false;
        for (const PtrTarget& T : fieldTargets(VD->getInit()))
          joinHeld(V,
                   T.L.K == Loc::Unknown ? PtrValue{} : PtrValue{false, {T}});
        m_Held[VD] = V;
      }
    for (const Stmt* C : S->children())
      collectHeldDecls(C);
  }

  /// Checks the uses below \p S, whose parent past parentheses and
  /// implicit casts is \p P.
  void collectHeldUses(const Stmt* S, const Stmt* P,
                       llvm::SmallPtrSetImpl<const VarDecl*>& Lost) {
    if (!S)
      return;
    const auto* E = dyn_cast<Expr>(S);
    bool Transparent = E && (isa<ParenExpr>(E) || isa<ImplicitCastExpr>(E));
    if (E && !Transparent) {
      // The local by name: only as a member's base or copied.
      if (const VarDecl* VD = heldLocal(E)) {
        const auto* ME = dyn_cast_or_null<MemberExpr>(P);
        const auto* CCE = dyn_cast_or_null<CXXConstructExpr>(P);
        bool Ok =
            (ME && !ME->isArrow() && isa<FieldDecl>(ME->getMemberDecl())) ||
            (CCE && CCE->getNumArgs() == 1 && CCE->getConstructor() &&
             CCE->getConstructor()->isCopyOrMoveConstructor());
        if (!Ok)
          Lost.insert(VD);
      }
      // One of its fields: a pointer field only loaded, assigned or stepped.
      if (const auto* ME = dyn_cast<MemberExpr>(E))
        if (const VarDecl* VD =
                ME->isArrow() ? nullptr : heldLocal(ME->getBase()))
          if (const auto* F = dyn_cast<FieldDecl>(ME->getMemberDecl())) {
            QualType T = F->getType();
            if (T->isPointerType()) {
              const auto* BO = dyn_cast_or_null<BinaryOperator>(P);
              const auto* UO = dyn_cast_or_null<UnaryOperator>(P);
              if (BO && BO->getLHS()->IgnoreParens() == ME &&
                  BO->isAssignmentOp()) {
                if (BO->getOpcode() == BO_Assign)
                  joinHeld(m_Held[VD], pointerValue(BO->getRHS()));
              } else if (!(UO && UO->isIncrementDecrementOp()) &&
                         !m_LoadedFields.count(ME)) {
                Lost.insert(VD);
              }
            } else if (!T->isReferenceType() && holdsPointers(T)) {
              Lost.insert(VD);
            }
          }
    }
    if (E && isa<ImplicitCastExpr>(E) &&
        cast<ImplicitCastExpr>(E)->getCastKind() == CK_LValueToRValue)
      if (const auto* ME = dyn_cast<MemberExpr>(
              cast<ImplicitCastExpr>(E)->getSubExpr()->IgnoreParens()))
        m_LoadedFields.insert(ME);
    for (const Stmt* C : S->children())
      collectHeldUses(C, Transparent ? P : S, Lost);
  }

  /// Finds the `&p` of pointer variables that go straight into a local
  /// pointer variable: its initializer or a plain assignment to it, through
  /// conditionals and parentheses.
  void noteTrackedAddrOf(const Stmt* S) {
    if (!S)
      return;
    auto value = [&](const Expr* E, auto& Self) -> void {
      E = E->IgnoreParenImpCasts();
      if (const auto* CO = dyn_cast<AbstractConditionalOperator>(E)) {
        Self(CO->getTrueExpr(), Self);
        Self(CO->getFalseExpr(), Self);
        return;
      }
      if (const auto* UO = dyn_cast<UnaryOperator>(E))
        if (UO->getOpcode() == UO_AddrOf && pointerVar(UO->getSubExpr()))
          m_TrackedAddrOf.insert(UO);
    };
    if (const auto* DS = dyn_cast<DeclStmt>(S)) {
      for (const Decl* D : DS->decls())
        if (const auto* VD = dyn_cast<VarDecl>(D))
          if (VD->hasLocalStorage() && VD->getType()->isPointerType() &&
              VD->getInit())
            value(VD->getInit(), value);
    } else if (const auto* BO = dyn_cast<BinaryOperator>(S)) {
      if (BO->getOpcode() == BO_Assign && pointerVar(BO->getLHS()))
        value(BO->getRHS(), value);
    }
    for (const Stmt* C : S->children())
      noteTrackedAddrOf(C);
  }

  /// A pointer stored through the lvalue \p LHS, `*r` or `r[i]`: Value,
  /// or, for a step such as `++*r`, null. The pointer variables LHS may
  /// name get it, or forget their element.
  void storedThrough(const Expr* LHS, const Expr* Value) {
    if (!LHS->getType()->isPointerType())
      return;
    PtrValue Where = addressOf(LHS);
    if (Where.Unknown) {
      m_UntracedPointerStore = true;
      return;
    }
    for (const PtrTarget& T : Where.Targets) {
      if (T.L.K != Loc::Var || !T.L.VD || !T.L.VD->getType()->isPointerType())
        continue;
      if (Value)
        addPointsTo(T.L.VD, pointerValue(Value));
      else
        dropOffsets(T.L.VD);
    }
  }

  /// The pointer variable \p E names, or null.
  static const VarDecl* pointerVar(const Expr* E) {
    const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
    const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
    return VD && VD->getType()->isPointerType() ? VD : nullptr;
  }

  /// Keeps where \p VD points but forgets the element.
  void dropOffsets(const VarDecl* VD) {
    auto It = m_PointsTo.find(VD);
    if (It == m_PointsTo.end())
      return;
    for (PtrTarget& T : It->second.Targets)
      T.Off.reset();
  }

  /// What the pointer-valued expression \p E points to.
  PtrValue pointerValue(const Expr* E) {
    E = E->IgnoreParens();
    if (const auto* DAE = dyn_cast<CXXDefaultArgExpr>(E))
      return pointerValue(DAE->getExpr());
    if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(E))
      if (isElementPointerMethod(MCE->getMethodDecl())) {
        const Expr* Obj = MCE->getImplicitObjectArgument();
        PtrValue V = Obj->getType()->isPointerType() ? pointerValue(Obj)
                                                     : addressOf(Obj);
        for (PtrTarget& T : V.Targets) {
          T.L = elemsOf(T.L);
          T.Off = Bound{nullptr, 0};
        }
        return V;
      }
    if (const auto* ICE = dyn_cast<ImplicitCastExpr>(E)) {
      if (ICE->getCastKind() == CK_ArrayToPointerDecay)
        return addressOf(ICE->getSubExpr());
      if (ICE->getCastKind() == CK_NullToPointer)
        return PtrValue{false, {}};
      return pointerValue(ICE->getSubExpr());
    }
    if (const auto* CE = dyn_cast<ExplicitCastExpr>(E))
      return pointerValue(CE->getSubExpr());
    if (isa<CXXNullPtrLiteralExpr>(E) || isa<GNUNullExpr>(E))
      return PtrValue{false, {}};
    if (isa<CXXThisExpr>(E))
      return PtrValue{false, {{Loc{Loc::Pointee, nullptr}, Bound{nullptr, 0}}}};
    // Either branch: what both may point to.
    if (const auto* CO = dyn_cast<AbstractConditionalOperator>(E)) {
      PtrValue V = pointerValue(CO->getTrueExpr());
      PtrValue F = pointerValue(CO->getFalseExpr());
      if (V.Unknown || F.Unknown)
        return PtrValue{};
      for (const PtrTarget& T : F.Targets) {
        auto It = llvm::find_if(V.Targets,
                                [&](const PtrTarget& U) { return U.L == T.L; });
        if (It == V.Targets.end())
          V.Targets.push_back(T);
        else if (!It->Off || !T.Off || *It->Off != *T.Off)
          It->Off.reset();
      }
      return V;
    }
    // A block of its own, element 0 of it.
    if (const auto* NE = dyn_cast<CXXNewExpr>(E))
      if (!NE->getNumPlacementArgs())
        return PtrValue{
            false, {{Loc{Loc::Heap, nullptr, false, NE}, Bound{nullptr, 0}}}};
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E))
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
        // A pointer of static storage keeps what an earlier call, or any
        // other function, stored in it: its initializer runs once.
        if (VD->hasGlobalStorage() && !VD->getType().isConstQualified())
          return PtrValue{};
        auto It = m_PointsTo.find(VD);
        if (It != m_PointsTo.end())
          return It->second;
        return PtrValue{};
      }
    if (const auto* CE = dyn_cast<CallExpr>(E))
      return returnedValue(CE);
    // A pointer kept in a field, an element or what a pointer points to:
    // what it points to is reached through the object that holds it.
    if (isa<MemberExpr>(E) || isa<ArraySubscriptExpr>(E))
      return reachedThrough(E);
    if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
      if (UO->getOpcode() == UO_AddrOf)
        return addressOf(UO->getSubExpr());
      if (UO->getOpcode() == UO_Deref)
        return reachedThrough(E);
    }
    if (const auto* BO = dyn_cast<BinaryOperator>(E))
      if (BO->isAdditiveOp() && BO->getLHS()->getType()->isPointerType()) {
        PtrValue V = pointerValue(BO->getLHS());
        shiftTargets(V, affine(BO->getRHS()),
                     BO->getOpcode() == BO_Add ? 1 : -1);
        return V;
      }
    return PtrValue{};
  }

  /// The locations whose storage holds the lvalue \p E, found without
  /// walking it again: a field is in its record, an element in its array or
  /// in what the pointer it is reached through points to.
  llvm::SmallVector<Loc, 2> storageOf(const Expr* E) {
    E = stripNoOpCasts(E)->IgnoreParenImpCasts();
    if (const auto* ME = dyn_cast<MemberExpr>(E)) {
      if (!ME->isArrow())
        return storageOf(ME->getBase());
      return targetsOf(ME->getBase());
    }
    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E)) {
      if (ASE->getBase()->IgnoreParenImpCasts()->getType()->isArrayType())
        return storageOf(ASE->getBase()->IgnoreParenImpCasts());
      return targetsOf(ASE->getBase());
    }
    if (const auto* UO = dyn_cast<UnaryOperator>(E))
      if (UO->getOpcode() == UO_Deref)
        return targetsOf(UO->getSubExpr());
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E))
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
        if (VD->getType()->isReferenceType())
          return targetsOf(DRE);
        return {Loc{Loc::Var, VD}};
      }
    return {Loc{}};
  }

  /// The locations pointer \p P may point into, Unknown included.
  llvm::SmallVector<Loc, 2> targetsOf(const Expr* P) {
    PtrValue V = pointerValue(P);
    llvm::SmallVector<Loc, 2> Out;
    for (const PtrTarget& T : V.Targets)
      Out.push_back(T.L);
    if (V.Unknown)
      Out.push_back(Loc{});
    return Out;
  }

  /// Where a pointer or reference held in \p Holder points: memory reached
  /// through a parameter, its pointee or *this, and Unknown otherwise. The
  /// fields of a local or a global are not tracked.
  [[nodiscard]] Loc reachOf(const Loc& Holder) const {
    switch (Holder.K) {
    case Loc::Var:
      if (isa<ParmVarDecl>(Holder.VD) &&
          !Holder.VD->getType()->isReferenceType())
        return Loc{Loc::Reach, Holder.VD};
      return Loc{};
    case Loc::Pointee:
    case Loc::Reach:
      return Loc{Loc::Reach, Holder.VD};
    // The fields of a heap block are not tracked.
    case Loc::Heap:
    case Loc::Unknown:
      return Loc{};
    }
    return Loc{};
  }

  /// What the pointers and references held in \p Holder may point to: the
  /// tracked fields of a local record, or reachOf.
  llvm::SmallVector<Loc, 2> reachLocs(const Loc& Holder) const {
    if (Holder.K == Loc::Var && Holder.VD && !Holder.Elems) {
      auto It = m_Held.find(Holder.VD);
      if (It != m_Held.end() && !It->second.Unknown) {
        llvm::SmallVector<Loc, 2> Out;
        for (const PtrTarget& T : It->second.Targets)
          Out.push_back(T.L);
        return Out;
      }
    }
    return {reachOf(Holder)};
  }

  /// What the pointer stored in lvalue \p E points to.
  PtrValue reachedThrough(const Expr* E) {
    PtrValue V;
    V.Unknown = false;
    for (const Loc& H : storageOf(E)) {
      // A local pointer variable the function tracks: its targets, which
      // hold wherever it is read.
      if (H.K == Loc::Var && H.VD && !H.Elems && H.VD->hasLocalStorage() &&
          H.VD->getType()->isPointerType()) {
        auto It = m_PointsTo.find(H.VD);
        if (It != m_PointsTo.end() && !It->second.Unknown) {
          V.Targets.append(It->second.Targets);
          continue;
        }
      }
      if (!appendLocs(V, reachLocs(H)))
        return PtrValue{};
    }
    return V;
  }

  /// What `&E` points to, for an lvalue \p E.
  PtrValue addressOf(const Expr* E) {
    E = stripNoOpCasts(E);
    // An element of a container, `v[i]`, before the call it is: the operator
    // returns a reference into the elements, which the body of the operator,
    // reaching them through the pointers of the container, does not say.
    if (const CXXOperatorCallExpr* OCE = elementSubscript(E)) {
      PtrValue V = addressOf(OCE->getArg(0));
      std::optional<Bound> D = affine(OCE->getArg(1));
      for (PtrTarget& T : V.Targets) {
        T.L = elemsOf(T.L);
        T.Off = D;
      }
      return V;
    }
    // A call returning a reference: where the callee says it points.
    if (const auto* CE = dyn_cast<CallExpr>(E))
      if (CE->isGLValue())
        return returnedValue(CE);
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
      if (!VD)
        return PtrValue{};
      if (VD->getType()->isReferenceType())
        return pointerValue(DRE);
      return PtrValue{false, {{Loc{Loc::Var, VD}, Bound{nullptr, 0}}}};
    }
    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E)) {
      PtrValue V = pointerValue(ASE->getBase());
      shiftTargets(V, affine(ASE->getIdx()), 1);
      return V;
    }
    if (const auto* UO = dyn_cast<UnaryOperator>(E))
      if (UO->getOpcode() == UO_Deref)
        return pointerValue(UO->getSubExpr());
    if (const auto* ME = dyn_cast<MemberExpr>(E)) {
      PtrValue V = ME->isArrow() ? pointerValue(ME->getBase())
                                 : addressOf(ME->getBase());
      for (PtrTarget& T : V.Targets)
        T.Off.reset();
      return V;
    }
    return PtrValue{};
  }

  //===--- Index arithmetic ----------------------------------------------===//

  const LoopCtx* loopOf(const VarDecl* VD) const {
    for (const LoopCtx& L : m_Loops)
      if (L.IV == VD)
        return &L;
    return nullptr;
  }

  /// `A + B` in \p Out, or false if it leaves AffineLimit. Each operand is
  /// inside it, so the sum itself cannot overflow.
  static bool smallSum(int64_t A, int64_t B, int64_t& Out) {
    if (!inLimit(A) || !inLimit(B))
      return false;
    Out = A + B;
    return inLimit(Out);
  }

  /// \p E as a constant, or a loop induction variable or unassigned integer
  /// parameter plus a constant.
  std::optional<Bound> affine(const Expr* E) const {
    E = E->IgnoreParenImpCasts();
    if (E->isValueDependent() || E->isTypeDependent())
      return std::nullopt;
    if (auto V = E->getIntegerConstantExpr(m_C)) {
      int64_t Off = 0;
      if (!toSmall(*V, Off))
        return std::nullopt;
      return Bound{nullptr, Off};
    }
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
      if (!VD || !VD->getType()->isIntegerType())
        return std::nullopt;
      if (loopOf(VD))
        return Bound{VD, 0};
      if (isa<ParmVarDecl>(VD) && !m_Assigned.count(VD))
        return Bound{VD, 0};
      return std::nullopt;
    }
    if (const auto* BO = dyn_cast<BinaryOperator>(E)) {
      if (!BO->isAdditiveOp())
        return std::nullopt;
      std::optional<Bound> L = affine(BO->getLHS());
      std::optional<Bound> R = affine(BO->getRHS());
      if (!L || !R || (L->Sym && R->Sym))
        return std::nullopt;
      int64_t Off = 0;
      if (BO->getOpcode() == BO_Sub) {
        // An unsigned difference wraps instead of going below zero, and the
        // sum it is part of is then not what the arithmetic here computes.
        if (R->Sym || BO->getType()->isUnsignedIntegerType() ||
            !smallSum(L->Off, -R->Off, Off))
          return std::nullopt;
        return Bound{L->Sym, Off};
      }
      if (!smallSum(L->Off, R->Off, Off))
        return std::nullopt;
      return Bound{L->Sym ? L->Sym : R->Sym, Off};
    }
    return std::nullopt;
  }

  /// \p V as an int64_t inside AffineLimit, or false.
  static bool toSmall(const llvm::APSInt& V, int64_t& Out) {
    if (V.isSigned() ? !V.isSignedIntN(41) : !V.isIntN(40))
      return false;
    Out = V.getExtValue();
    return inLimit(Out);
  }

  /// The least and the greatest value \p F takes, or false if it names a
  /// variable whose interval is not known here or the values do not stay
  /// inside AffineLimit.
  [[nodiscard]] bool rangeOf(const AffineIndex& F, int64_t& Lo,
                             int64_t& Hi) const {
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
      if (!inLimit(Lo) || !inLimit(Hi))
        return false;
    }
    return true;
  }

  /// Whether every value \p F takes is representable in \p Ty, so the
  /// expression computed it without wrapping and means what the sum says.
  [[nodiscard]] bool fits(const AffineIndex& F, QualType Ty) const {
    int64_t Lo = 0;
    int64_t Hi = 0;
    if (!Ty->isIntegerType() || !rangeOf(F, Lo, Hi))
      return false;
    unsigned W = m_C.getIntWidth(Ty);
    if (W >= 64)
      return Ty->isSignedIntegerOrEnumerationType() || Lo >= 0;
    if (!Ty->isSignedIntegerOrEnumerationType())
      return Lo >= 0 && Hi < (static_cast<int64_t>(1) << W);
    return Lo >= -(static_cast<int64_t>(1) << (W - 1)) &&
           Hi < (static_cast<int64_t>(1) << (W - 1));
  }

  /// `F += K * G`, or false if a coefficient leaves AffineLimit.
  static bool addScaled(AffineIndex& F, const AffineIndex& G, int64_t K) {
    auto mulAdd = [K](int64_t& Acc, int64_t X) {
      int64_t P = 0;
      if (llvm::MulOverflow(X, K, P) || llvm::AddOverflow(Acc, P, Acc))
        return false;
      return inLimit(Acc);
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
    if (!E->HasSideEffects(m_C) && E->EvaluateAsInt(R, m_C)) {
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
        OK = addScaled(F, L, /*K=*/1) &&
             addScaled(F, Rt, /*K=*/Op == BO_Sub ? -1 : 1);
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
                       [&](const IndexRange& IR) { return IR.Var == VD; })) {
        F.Terms.push_back({VD, 1});
      } else {
        auto It = m_LocalForms.find(VD);
        if (It == m_LocalForms.end())
          return false;
        F = It->second;
      }
      return fits(F, E->getType());
    }
    return false;
  }

  /// The constant interval [Lo, Hi] of the values \p Idx takes over the
  /// enclosing loops on m_Ranges, for an index affine() does not read: one
  /// with several loop indices, a product, or a local computed from them.
  /// The interval holds every value, not the one of the current iteration,
  /// so a region made from it contains the access but is never exact.
  std::optional<std::pair<int64_t, int64_t>> span(const Expr* Idx) const {
    AffineIndex F;
    int64_t Lo = 0;
    int64_t Hi = 0;
    if (!affineOf(Idx, F) || !rangeOf(F, Lo, Hi))
      return std::nullopt;
    return std::make_pair(Lo, Hi);
  }

  /// Elements [Off + Lo, Off + Hi + 1) for a span, or the whole object.
  static Region spanRegion(int64_t Off,
                           std::optional<std::pair<int64_t, int64_t>> Sp) {
    int64_t Lo = 0;
    int64_t Hi = 0;
    if (!Sp || llvm::AddOverflow(Off, Sp->first, Lo) ||
        llvm::AddOverflow(Off, Sp->second, Hi) || Hi == INT64_MAX)
      return Region::whole();
    return Region::range(Bound{nullptr, Lo}, Bound{nullptr, Hi + 1});
  }

  /// \p R with the induction variables of the loops being walked replaced by
  /// the range they take. Used for the function-level summary.
  Region widen(Region R) const {
    if (R.Empty || R.Whole)
      return R;
    for (auto It = m_Loops.rbegin(); It != m_Loops.rend(); ++It) {
      const LoopCtx& L = *It;
      bool LoIV = R.Lo.Sym == L.IV, HiIV = R.Hi.Sym == L.IV;
      if (!LoIV && !HiIV)
        continue;
      // Elements [i+a, i+b) for i in [Lo, Hi) are [Lo+a, Hi-1+b). An end
      // that does not move with i stays: [i+a, c) is [Lo+a, c), as an inner
      // loop from `i + 1` to the outer bound has it.
      int64_t Off = 0;
      if ((LoIV && !L.LoKnown) || (HiIV && !L.HiKnown))
        return Region::whole();
      if (LoIV) {
        if (!smallSum(L.Lo.Off, R.Lo.Off, Off))
          return Region::whole();
        R.Lo = Bound{L.Lo.Sym, Off};
      }
      if (HiIV) {
        if (!smallSum(L.Hi.Off - 1, R.Hi.Off, Off))
          return Region::whole();
        R.Hi = Bound{L.Hi.Sym, Off};
      }
    }
    for (const LoopCtx& L : m_Loops)
      if (R.Lo.Sym == L.IV || R.Hi.Sym == L.IV)
        return Region::whole();
    return R;
  }

  //===--- Recording -----------------------------------------------------===//

  bool mustCovers(const Loc& L, const Region& R) const {
    auto It = m_Must.find(L);
    if (It == m_Must.end())
      return false;
    for (const MustWrite& MW : It->second)
      if (MW.R.covers(R))
        return true;
    return false;
  }

  /// The pointees of the pointer and reference parameters: what an access
  /// to an unknown location may reach in the caller.
  llvm::SmallVector<Loc, 4> paramPointees(bool NonConstOnly) const {
    llvm::SmallVector<Loc, 4> Out;
    for (const ParmVarDecl* P : m_FD->parameters()) {
      QualType T = P->getType();
      if (!T->isPointerType() && !T->isReferenceType())
        continue;
      if (NonConstOnly && T->getPointeeType().isConstQualified())
        continue;
      Out.push_back(Loc{Loc::Pointee, P});
      if (hasElementAccessor(classOf(T)))
        Out.push_back(Loc{Loc::Pointee, P, /*Elems=*/true});
    }
    // What pointers stored in a parameter, its pointee or the object point
    // to, whatever their constness, and the object itself.
    for (const ParmVarDecl* P : m_FD->parameters())
      if (hasReach(P))
        Out.push_back(Loc{Loc::Reach, P});
    if (const auto* MD = dyn_cast<CXXMethodDecl>(m_FD))
      if (MD->isInstance()) {
        if (!NonConstOnly || !MD->isConst())
          Out.push_back(Loc{Loc::Pointee, nullptr});
        if (hasThisReach(MD))
          Out.push_back(Loc{Loc::Reach, nullptr});
      }
    return Out;
  }

  /// Records a read. \p EntryCheck is false for a callee's non-entry reads,
  /// which the callee itself covers with its own writes.
  void read(const Loc& L, const Region& R, bool EntryCheck = true) {
    if (R.Empty)
      return;
    if (L.K == Loc::Unknown) {
      m_S.HasUnknown = true;
      for (const Loc& P : paramPointees(/*NonConstOnly=*/false))
        read(P, Region::whole(), EntryCheck);
    }
    Region W = widen(R);
    m_S.Read[L].join(W);
    m_ReadsSoFar[L].join(W);
    for (RegionMap& LR : m_LoopReads)
      LR[L].join(W);
    for (CallSite& CS : m_S.Calls)
      (m_ReturnedWhole ? CS.ReturnReads : CS.ReadsAfter)[L].join(W);
    bool FromEntry = EntryCheck && !mustCovers(L, R);
    if (FromEntry)
      m_S.In[L].join(W);
    // A callee's other reads see its own writes.
    if (EntryCheck)
      noteUse(L, R, W, FromEntry);
  }

  /// Records a write. \p Definite is false for a write that may not happen:
  /// one through an unknown pointer, one a callee or constructor may make.
  /// Only a definite write covers a later read.
  void write(const Loc& L, const Region& R, bool Definite = true) {
    if (R.Empty)
      return;
    if (L.K == Loc::Unknown) {
      m_S.HasUnknown = true;
      m_S.WritesUnknown = true;
      llvm::SaveAndRestore<AnalysisMiss> Why(m_Why, AnalysisMiss::OpaqueWrite);
      for (const Loc& P : paramPointees(/*NonConstOnly=*/true))
        write(P, Region::whole(), /*Definite=*/false);
      Definite = false;
    }
    Region W = widen(R);
    if (L.K == Loc::Pointee && !L.Elems)
      if (const auto* P = dyn_cast_or_null<ParmVarDecl>(L.VD))
        noteParamWrite(P, R, W);
    m_S.Write[L].join(W);
    noteDef(L, R, W, Definite);
    if (Definite)
      m_Must[L].push_back({R, unsigned(m_S.Events.size() - 1)});
    // A container whose elements are written, by subscript or through a
    // pointer from data(), counts as written for writesVariable.
    if (L.Elems && L.K == Loc::Var)
      m_S.WrittenVars.insert(L.VD);
  }

  /// Records a write of region \p R, \p W over the whole call, to \p P's
  /// pointee in ParamWrites.
  void noteParamWrite(const ParmVarDecl* P, const Region& R, const Region& W) {
    AccessSummary::ParamWrite PW{W, true, m_Why, m_At, m_IdxWhy, m_IdxAt};
    // A region over the index of a loop that can stop early may name
    // elements past the last one it reaches.
    bool OverEarlyExit = false;
    for (const LoopCtx& LC : m_Loops)
      if (LC.ExitsEarly && (R.Lo.Sym == LC.IV || R.Hi.Sym == LC.IV))
        OverEarlyExit = true;
    if (W.Whole || m_CalleeWrite || OverEarlyExit) {
      PW.R = Region::whole();
      PW.Bounded = false;
      // An index the region was widened over that does not stay in a range,
      // most often for a bound that is not a parameter or a constant.
      if (W.Whole && !R.Whole) {
        PW.Why = AnalysisMiss::IndexNotCounted;
        for (const LoopCtx& LC : m_Loops)
          if ((!LC.LoKnown || !LC.HiKnown) &&
              (R.Lo.Sym == LC.IV || R.Hi.Sym == LC.IV))
            PW.Why = AnalysisMiss::BoundNotUsable;
      }
      if (PW.Why != AnalysisMiss::OpaqueWrite)
        PW.At = m_IdxAt;
    }
    auto& Ws = m_S.ParamWrites[P];
    for (const AccessSummary::ParamWrite& Old : Ws)
      if (Old.Bounded == PW.Bounded && Old.R.covers(PW.R) && PW.R.covers(Old.R))
        return;
    Ws.push_back(PW);
  }

  void noteGlobal(const VarDecl* VD, bool IsWrite) {
    if (!VD->hasGlobalStorage() || VD->getType().isConstQualified())
      return;
    (IsWrite ? m_S.GlobalWrites : m_S.GlobalReads).insert(VD);
    (IsWrite ? m_S.OwnGlobalWrites : m_S.OwnGlobalReads).insert(VD);
  }

  /// collectWrittenVars' rule for the variable an lvalue writes: through
  /// non-arrow members and member arrays, but not elements of an array
  /// variable or anything behind a pointer.
  void markWrittenVar(const Expr* E) {
    while (true) {
      E = E->IgnoreParenImpCasts();
      if (const CXXOperatorCallExpr* OCE = elementSubscript(E)) {
        E = OCE->getArg(0);
        continue;
      }
      if (const auto* ME = dyn_cast<MemberExpr>(E)) {
        if (ME->isArrow())
          return;
        E = ME->getBase();
      } else if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E)) {
        const Expr* Base = ASE->getBase()->IgnoreParenImpCasts();
        if (!Base->getType()->isArrayType() || !isa<MemberExpr>(Base))
          return;
        E = Base;
      } else {
        break;
      }
    }
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E))
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
        m_S.WrittenVars.insert(VD);
  }

  /// \p E past what leaves the object it names the same: parentheses,
  /// default arguments, and casts that change no value.
  static const Expr* stripNoOpCasts(const Expr* E) {
    while (true) {
      E = E->IgnoreParens();
      if (const auto* DAE = dyn_cast<CXXDefaultArgExpr>(E)) {
        E = DAE->getExpr();
        continue;
      }
      // Implicit, or written as static_cast<T&&>(x) as std::move does: the
      // same object.
      const auto* CE = dyn_cast<CastExpr>(E);
      if (!CE ||
          (!isa<ImplicitCastExpr>(CE) && !isa<CXXStaticCastExpr>(CE) &&
           !isa<CXXFunctionalCastExpr>(CE) && !isa<CStyleCastExpr>(CE)) ||
          (CE->getCastKind() != CK_NoOp &&
           CE->getCastKind() != CK_DerivedToBase &&
           CE->getCastKind() != CK_UncheckedDerivedToBase))
        return E;
      if (!isa<ImplicitCastExpr>(CE) && !CE->isGLValue())
        return E;
      E = CE->getSubExpr();
    }
  }

  /// The regions the lvalue \p E names, recorded in the summary's Lvalues.
  /// Also records the reads it makes to find them: indices and pointer
  /// variables.
  llvm::SmallVector<Target, 2> resolve(const Expr* E) {
    llvm::SmallVector<Target, 2> Out = resolveTargets(E);
    // Under the node as written and without its parentheses: `(*p)` is the
    // operand of a load, `*p` what an analysis walking it may ask about.
    for (const Expr* K : {E, E->IgnoreParens()})
      m_S.Lvalues[K] = Out;
    return Out;
  }

  llvm::SmallVector<Target, 2> resolveTargets(const Expr* E) {
    E = stripNoOpCasts(E);
    llvm::SmallVector<Target, 2> Out;
    auto fromPointer = [&](const Expr* Ptr, std::optional<Bound> Idx,
                           const Expr* IdxE = nullptr) {
      expr(Ptr, /*Used=*/true);
      std::optional<std::pair<int64_t, int64_t>> Sp;
      if (!Idx && IdxE)
        Sp = span(IdxE);
      PtrValue V = pointerValue(Ptr);
      if (V.Unknown) {
        Out.push_back(Target::of(Loc{}, Region::whole(), /*Exact=*/false));
        return;
      }
      for (const PtrTarget& T : V.Targets) {
        Region R = Region::whole();
        bool Exact = false;
        if (std::optional<Bound> B = addBound(T.Off, Idx, 1)) {
          R = Region::element(*B);
          // With two targets the access touches one of them, not both.
          Exact = V.Targets.size() == 1;
        } else if (Sp && T.Off && !T.Off->Sym) {
          R = spanRegion(T.Off->Off, Sp);
        }
        Out.push_back(Target::of(T.L, R, Exact));
      }
    };
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      const auto* VD = dyn_cast<VarDecl>(DRE->getDecl());
      if (!VD)
        return Out;
      if (VD->getType()->isReferenceType()) {
        PtrValue V = pointerValue(DRE);
        if (V.Unknown)
          Out.push_back(Target::of(Loc{}, Region::whole(), /*Exact=*/false));
        // A reference parameter names all of what it is bound to, and so does
        // a reference bound to all of a variable: element 0 of a variable of
        // the type it refers to. Any other may be bound to a part of the
        // object, e.g. an element.
        QualType Referred = VD->getType().getNonReferenceType();
        for (const PtrTarget& T : V.Targets) {
          bool Whole = T.L.K == Loc::Pointee && T.L.VD == VD;
          if (T.L.K == Loc::Var && T.L.VD && !T.L.Elems && T.Off &&
              !T.Off->Sym && T.Off->Off == 0)
            Whole = m_C.hasSameUnqualifiedType(T.L.VD->getType(), Referred);
          Out.push_back(
              Target::of(T.L, Region::whole(), V.Targets.size() == 1 && Whole));
        }
        return Out;
      }
      Out.push_back(
          Target::of(Loc{Loc::Var, VD}, Region::whole(), /*Exact=*/true));
      return Out;
    }
    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E)) {
      expr(ASE->getIdx(), /*Used=*/true);
      std::optional<Bound> Idx = affine(ASE->getIdx());
      const Expr* Base = ASE->getBase()->IgnoreParenImpCasts();
      if (Base->getType()->isArrayType()) {
        // An element of an array object: of a member array, the record.
        llvm::SmallVector<Target, 2> In = resolve(Base);
        for (Target& T : In) {
          if (T.L.K == Loc::Var && isa<DeclRefExpr>(Base) && Idx) {
            T.R = Region::element(*Idx);
          } else {
            if (T.L.K == Loc::Var && isa<DeclRefExpr>(Base))
              T.R = spanRegion(/*Off=*/0, span(ASE->getIdx()));
            T.Exact = false;
          }
          Out.push_back(T);
        }
        return Out;
      }
      fromPointer(ASE->getBase(), Idx, ASE->getIdx());
      return Out;
    }
    if (const auto* UO = dyn_cast<UnaryOperator>(E))
      if (UO->getOpcode() == UO_Deref) {
        fromPointer(UO->getSubExpr(), Bound{nullptr, 0});
        return Out;
      }
    if (const CXXOperatorCallExpr* OCE = elementSubscript(E)) {
      // Modeled as an element access, but still a call: TBR looks up the
      // summary of each direct callee.
      m_S.Callees.push_back(OCE->getDirectCallee());
      expr(OCE->getArg(1), /*Used=*/true);
      std::optional<Bound> Idx = affine(OCE->getArg(1));
      const Expr* Obj = OCE->getArg(0);
      // The object's own storage holds the pointer to the elements.
      llvm::SmallVector<Target, 2> Objs = resolve(Obj);
      for (const Target& T : Objs) {
        read(T.L, Region::whole());
        Region R = Idx ? Region::element(*Idx)
                       : spanRegion(/*Off=*/0, span(OCE->getArg(1)));
        Out.push_back(
            Target::of(elemsOf(T.L), R, Idx && Objs.size() == 1 && T.Exact));
      }
      return Out;
    }
    if (const auto* ME = dyn_cast<MemberExpr>(E)) {
      const auto* FD = dyn_cast<FieldDecl>(ME->getMemberDecl());
      if (ME->isArrow()) {
        // The member of the element the pointer points to: `p->x` is in
        // (*p), element p of it.
        fromPointer(ME->getBase(), Bound{nullptr, 0});
        for (Target& T : Out) {
          if (FD && !FD->getType()->isReferenceType()) {
            T.Fields.push_back(FD);
            T.FieldExact = T.Exact;
          }
          T.Exact = false;
        }
        return Out;
      }
      // A reference member names memory outside the record: the access goes
      // through it, to a target this walk does not track.
      if (ME->getMemberDecl()->getType()->isReferenceType()) {
        (void)resolve(ME->getBase());
        for (const Loc& H : storageOf(ME->getBase()))
          for (const Loc& R : reachLocs(H))
            Out.push_back(Target::of(R, Region::whole(), /*Exact=*/false));
        return Out;
      }
      for (Target T : resolve(ME->getBase())) {
        // A member of an element is inside that element; the element of a
        // variable that is not an array is all of it.
        if (!T.L.Elems &&
            !(T.L.K == Loc::Var && T.L.VD && T.L.VD->getType()->isArrayType()))
          T.R = Region::whole();
        if (FD) {
          T.FieldExact = T.Fields.empty() ? T.Exact : T.FieldExact;
          T.Fields.push_back(FD);
        }
        T.Exact = false;
        Out.push_back(T);
      }
      return Out;
    }
    // A call returning a reference: what the callee says it points into.
    if (const auto* CE = dyn_cast<CallExpr>(E)) {
      expr(E, /*Used=*/true);
      for (const Loc& L : returnedLocs(CE))
        Out.push_back(Target::of(L, Region::whole(), /*Exact=*/false));
      return Out;
    }
    // A conditional lvalue, and so on.
    expr(E, /*Used=*/true);
    Out.push_back(Target::of(Loc{}, Region::whole(), /*Exact=*/false));
    return Out;
  }

  enum Mode { Read = 1, Write = 2, ReadWrite = 3 };

  /// Why an access to \p E that resolves to a whole object is not bounded,
  /// and where: at its index when it has one.
  void noteWhy(const Expr* E) {
    E = stripNoOpCasts(E);
    const Expr* Idx = nullptr;
    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E))
      Idx = ASE->getIdx();
    else if (const CXXOperatorCallExpr* OCE = elementSubscript(E))
      Idx = OCE->getArg(1);
    m_At = m_IdxAt = E->getBeginLoc();
    m_Why = m_IdxWhy = AnalysisMiss::OpaqueWrite;
    m_CalleeWrite = false;
    if (!Idx)
      return;
    m_IdxAt = Idx->getBeginLoc();
    m_IdxWhy = isa<DeclRefExpr>(Idx->IgnoreParenImpCasts())
                   ? AnalysisMiss::IndexNotCounted
                   : AnalysisMiss::IndexNotUnderstood;
    // An index the domain reads is not what leaves the write unbounded; the
    // object it indexes is.
    if (!affine(Idx) && !span(Idx))
      m_Why = m_IdxWhy;
  }

  /// Records in UncondEnd the elements of parameter pointees that the
  /// body's own top-level assignments write before anything that may leave
  /// early. Every complete run makes those writes.
  void noteUnconditionalWrites(const Stmt* Body) {
    const auto* CS = dyn_cast_or_null<CompoundStmt>(Body);
    if (!CS)
      return;
    for (const Stmt* S : CS->body()) {
      if (mayLeave(S))
        return;
      const auto* BO = dyn_cast_or_null<BinaryOperator>(S);
      if (!BO || !BO->isAssignmentOp())
        continue;
      auto It = m_S.Lvalues.find(BO->getLHS());
      if (It == m_S.Lvalues.end() || It->second.size() != 1)
        continue;
      const LvalueTarget& T = It->second.front();
      const auto* P = dyn_cast_or_null<ParmVarDecl>(T.L.VD);
      if (!P || T.L.K != Loc::Pointee || T.L.Elems || !T.Exact || T.R.Empty ||
          T.R.Whole || T.R.Lo.Sym || T.R.Hi.Sym || T.R.Lo.Off < 0)
        continue;
      auto [Ins, New] = m_S.UncondEnd.try_emplace(P, T.R.Hi.Off);
      if (!New)
        Ins->second = std::max(Ins->second, T.R.Hi.Off);
    }
  }

  /// The caller's locations holding what the callee's \p CL is reached
  /// through: the object for the callee's own object, the argument's
  /// pointee for a pointer or reference parameter, the argument itself for
  /// one taken by value.
  llvm::SmallVector<Loc, 2> reachHolders(const Loc& CL, const CallArgs& CA) {
    if (!CL.VD) {
      if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CA.CE)) {
        const Expr* Obj = MCE->getImplicitObjectArgument();
        return Obj->getType()->isPointerType() ? targetsOf(Obj)
                                               : storageOf(Obj);
      }
      if (CA.Shift)
        return storageOf(CA.CE->getArg(0));
      return {Loc{}};
    }
    const auto* CP = dyn_cast<ParmVarDecl>(CL.VD);
    const Expr* Arg = CP ? CA.argFor(CP) : nullptr;
    if (!Arg)
      return {Loc{}};
    QualType T = CP->getType();
    if (T->isPointerType())
      return targetsOf(Arg);
    // By value: the copy holds the argument's pointers.
    const Expr* A = Arg->IgnoreParenImpCasts();
    if (const auto* CCE = dyn_cast<CXXConstructExpr>(A))
      if (CCE->getNumArgs() == 1 && CCE->getConstructor() &&
          CCE->getConstructor()->isCopyOrMoveConstructor())
        A = CCE->getArg(0);
    return storageOf(A);
  }

  /// Applies to the caller what the callee \p Sum reads and writes through
  /// pointers stored in its parameters and its object.
  void mapReach(const AccessSummary& Sum, const CallArgs& CA, CallSite& CS) {
    noteCallWrite(CA.CE);
    auto apply = [&](const RegionMap& M, auto Fn) {
      for (const auto& [CL, R] : M) {
        if (CL.K != Loc::Reach || R.Empty)
          continue;
        for (const Loc& H : reachHolders(CL, CA))
          for (const Loc& R : reachLocs(H))
            Fn(R);
      }
    };
    apply(Sum.In, [&](const Loc& L) {
      read(L, Region::whole());
      CS.EntryReads[L].join(Region::whole());
    });
    apply(Sum.Read, [&](const Loc& L) {
      read(L, Region::whole(), /*EntryCheck=*/false);
      CS.Reads[L].join(Region::whole());
    });
    apply(Sum.Write, [&](const Loc& L) {
      write(L, Region::whole(), /*Definite=*/false);
      CS.Writes[L].join(Region::whole());
    });
  }

  /// Records where the returned pointer or reference \p RV points.
  void noteReturn(const Expr* RV) {
    QualType RT = m_FD->getReturnType();
    if (!RV || (!RT->isPointerType() && !RT->isReferenceType()))
      return;
    PtrValue V = RT->isReferenceType() ? addressOf(RV) : pointerValue(RV);
    if (V.Unknown)
      m_S.ReturnUnknown = true;
    for (const PtrTarget& T : V.Targets) {
      // A local does not outlive the call; anything else that is not the
      // caller's, as seen through a parameter or the object, is not known.
      bool Known = T.L.K == Loc::Pointee || T.L.K == Loc::Reach ||
                   (T.L.K == Loc::Var && T.L.VD->hasGlobalStorage());
      if (!Known)
        m_S.ReturnUnknown = true;
      else if (!llvm::is_contained(m_S.ReturnTargets, T.L))
        m_S.ReturnTargets.push_back(T.L);
    }
  }

  /// The caller's locations a callee location \p CL of a pointer or
  /// reference parameter, of the object, or of what they reach, stands for
  /// at call \p CE.
  llvm::SmallVector<Loc, 2> calleeLocs(const Loc& CL, const CallArgs& CA) {
    llvm::SmallVector<Loc, 2> Out;
    if (CL.K == Loc::Var) {
      Out.push_back(CL);
      return Out;
    }
    if (CL.K == Loc::Unknown)
      return {Loc{}};
    if (CL.K == Loc::Reach) {
      for (const Loc& H : reachHolders(CL, CA))
        Out.append(reachLocs(H));
      return Out;
    }
    // A pointee: of the object, or of a pointer or reference parameter.
    llvm::SmallVector<Loc, 2> Holders;
    if (!CL.VD) {
      Holders = reachHolders(CL, CA);
    } else {
      const auto* CP = dyn_cast<ParmVarDecl>(CL.VD);
      const Expr* Arg = CP ? CA.argFor(CP) : nullptr;
      if (!Arg)
        return {Loc{}};
      Holders =
          CP->getType()->isPointerType() ? targetsOf(Arg) : storageOf(Arg);
    }
    for (const Loc& H : Holders)
      Out.push_back(CL.Elems ? elemsOf(H) : H);
    return Out;
  }

  /// \p A moved by \p Sign times \p D, or nothing where that is not known:
  /// either is unknown, both are symbolic, or a symbol is subtracted.
  static std::optional<Bound> addBound(const std::optional<Bound>& A,
                                       const std::optional<Bound>& D,
                                       int Sign) {
    if (!A || !D || (A->Sym && D->Sym) || (D->Sym && Sign < 0))
      return std::nullopt;
    return Bound{A->Sym ? A->Sym : D->Sym, A->Off + Sign * D->Off};
  }

  /// The targets of \p V moved by \p Sign times \p D, as `p + d` or
  /// `&p[d]` moves them.
  static void shiftTargets(PtrValue& V, const std::optional<Bound>& D,
                           int Sign) {
    for (PtrTarget& T : V.Targets)
      T.Off = addBound(T.Off, D, Sign);
  }

  /// Adds \p Ls to \p V's targets, with no element; false at an Unknown.
  static bool appendLocs(PtrValue& V, llvm::ArrayRef<Loc> Ls) {
    for (const Loc& L : Ls) {
      if (L.K == Loc::Unknown)
        return false;
      V.Targets.push_back({L, std::nullopt});
    }
    return true;
  }

  /// returnedLocs as a pointer value.
  PtrValue returnedValue(const CallExpr* CE) {
    PtrValue V;
    V.Unknown = false;
    if (!appendLocs(V, returnedLocs(CE)))
      return PtrValue{};
    return V;
  }

  /// Where the pointer or reference call \p CE returns may point, in the
  /// caller's locations: Unknown where the callee does not say.
  llvm::SmallVector<Loc, 2> returnedLocs(const CallExpr* CE) {
    CallArgs CA(CE);
    const FunctionDecl* Def = CA.Callee ? CA.Callee->getDefinition() : nullptr;
    if (!Def || !Def->hasBody())
      return {Loc{}};
    const AccessSummary& Sum = m_AA.get(Def);
    if (Sum.Recursive || Sum.ReturnUnknown)
      return {Loc{}};
    llvm::SmallVector<Loc, 2> Out;
    for (const Loc& CL : Sum.ReturnTargets)
      for (const Loc& L : calleeLocs(CL, CA))
        if (!llvm::is_contained(Out, L))
          Out.push_back(L);
    if (Out.empty())
      Out.push_back(Loc{});
    return Out;
  }

  /// Whether method \p MD may write its object: what its summary \p Sum
  /// says, or, without one, whether it is non-const.
  static bool writesObject(const AccessSummary* Sum, const CXXMethodDecl* MD) {
    if (!MD)
      return true;
    if (!Sum || Sum->Recursive)
      return !MD->isConst();
    return llvm::any_of(Sum->Write, [](const auto& E) {
      return E.first.K == Loc::Pointee && !E.first.VD && !E.second.Empty;
    });
  }

  /// A constructor's const reference or pointer argument \p Arg, for its
  /// parameter of type \p T: the constructor reads, and writes if not
  /// const, what the argument names or points to. With a summary \p Sum of
  /// the constructor and its parameter \p CP, only what the summary says.
  /// What the pointer \p E points to, or, \p ByRef, what the lvalue \p E
  /// names, with Unknown as a target of its own. E is walked for the
  /// accesses it makes itself.
  llvm::SmallVector<PtrTarget, 2> evalTargets(const Expr* E, bool ByRef) {
    PtrValue V = ByRef ? addressOf(E) : pointerValue(E);
    if (ByRef)
      (void)resolve(E);
    else
      expr(E, /*Used=*/true);
    llvm::SmallVector<PtrTarget, 2> Ts = V.Targets;
    if (V.Unknown)
      Ts.push_back({Loc{}, std::nullopt});
    return Ts;
  }

  /// Records a callee's accesses at \p L as the call's: \p In of what it
  /// reads before writing, \p Rd of all it reads, and \p Wr, which it may
  /// write. Into the walk and into the call site \p CS.
  void calleeEffect(CallSite& CS, const Loc& L, const Region& In,
                    const Region& Rd, const Region& Wr) {
    read(L, In);
    read(L, Rd, /*EntryCheck=*/false);
    CS.Reads[L].join(widen(Rd));
    CS.EntryReads[L].join(widen(In));
    if (!Wr.Empty) {
      write(L, Wr, /*Definite=*/false);
      CS.Writes[L].join(widen(Wr));
    }
  }

  /// The object \p Obj of a member call or member operator, named in place:
  /// the callee reads it, and \p Writes it, as the walk and the call site
  /// \p CS record.
  void objectEffect(CallSite& CS, const Expr* Obj, bool Writes) {
    access(Obj, Writes ? ReadWrite : Read, /*Definite=*/false);
    for (const Target& T : resolve(Obj)) {
      CS.Reads[T.L].join(widen(T.R));
      CS.EntryReads[T.L].join(widen(T.R));
      if (Writes)
        CS.Writes[T.L].join(widen(T.R));
    }
  }

  void ctorArg(const Expr* Arg, QualType T, const ParmVarDecl* CP,
               const AccessSummary* Sum) {
    bool ConstPointee = T->getPointeeType().isConstQualified();
    llvm::SmallVector<PtrTarget, 2> Ts = evalTargets(Arg, T->isReferenceType());
    bool Reads = true;
    bool Writes = !ConstPointee;
    if (Sum && CP && !Sum->Recursive) {
      Reads = !Sum->pointee(Sum->Read, CP).Empty;
      Writes = !Sum->pointee(Sum->Write, CP).Empty;
    }
    noteArgTargets(Arg, Ts);
    noteCallWrite(Arg);
    for (const PtrTarget& PT : Ts) {
      if (Reads)
        read(PT.L, Region::whole());
      if (Writes)
        write(PT.L, Region::whole(), /*Definite=*/false);
    }
  }

  /// Records in ArgTargets the memory \p Arg hands its callee, under the
  /// argument as written and without its implicit conversions.
  void noteArgTargets(const Expr* Arg, llvm::ArrayRef<PtrTarget> Ts) {
    for (const Expr* K : {Arg, Arg->IgnoreParenImpCasts()}) {
      llvm::SmallVector<LvalueTarget, 2>& Rec = m_S.ArgTargets[K];
      Rec.clear();
      for (const PtrTarget& PT : Ts)
        Rec.push_back(Target::of(PT.L, Region::whole(), /*Exact=*/false));
    }
  }

  /// What the pointer and reference fields of the object \p E builds point
  /// to, for a braced or functional-cast temporary such as `View{&y}`:
  /// Unknown where a field's initializer is not traced.
  llvm::SmallVector<PtrTarget, 2> fieldTargets(const Expr* E) {
    llvm::SmallVector<PtrTarget, 2> Out;
    E = E->IgnoreParenImpCasts();
    if (const auto* FC = dyn_cast<CXXFunctionalCastExpr>(E))
      E = FC->getSubExpr()->IgnoreParenImpCasts();
    const auto* ILE = dyn_cast<InitListExpr>(E);
    if (!ILE) {
      Out.push_back({Loc{}, std::nullopt});
      return Out;
    }
    for (const Expr* Init : ILE->inits()) {
      QualType T = Init->getType();
      PtrValue V;
      if (T->isPointerType())
        V = pointerValue(Init);
      else if (Init->isGLValue() && !T->isRecordType())
        V = addressOf(Init);
      else if (T->isRecordType()) {
        for (const PtrTarget& PT : fieldTargets(Init))
          Out.push_back(PT);
        continue;
      } else {
        continue;
      }
      Out.append(V.Targets.begin(), V.Targets.end());
      if (V.Unknown)
        Out.push_back({Loc{}, std::nullopt});
    }
    return Out;
  }

  /// A callee's write is reported at the argument it goes through.
  void noteCallWrite(const Expr* Arg) {
    m_At = m_IdxAt = Arg->getBeginLoc();
    m_Why = m_IdxWhy = AnalysisMiss::OpaqueWrite;
    m_CalleeWrite = true;
  }

  void access(const Expr* E, Mode M, bool Definite = true) {
    llvm::SaveAndRestore<const Stmt*> SaveAnchor(m_Anchor, E);
    if (M & Write)
      noteWhy(E);
    for (const Target& T : resolve(E)) {
      // A plain store into a global does not read it.
      if (M & Read) {
        if (T.L.K == Loc::Var)
          noteGlobal(T.L.VD, false);
        read(T.L, T.R);
      }
      if (M & Write) {
        if (T.L.K == Loc::Var)
          noteGlobal(T.L.VD, true);
        write(T.L, T.R, Definite && T.Exact);
      }
    }
    if (M & Write)
      markWrittenVar(E);
  }

  //===--- Calls ---------------------------------------------------------===//

  /// \p B, a bound in the callee's terms, in the caller's: callee parameters
  /// replaced by the caller's arguments.
  std::optional<Bound> substitute(const Bound& B, const CallArgs& CA) {
    if (!B.Sym)
      return B;
    const auto* P = dyn_cast<ParmVarDecl>(B.Sym);
    if (!P || P->getDeclContext() != CA.Callee)
      return std::nullopt;
    const Expr* Arg = CA.argFor(P);
    std::optional<Bound> A = Arg ? affine(Arg) : std::nullopt;
    if (!A)
      return std::nullopt;
    return Bound{A->Sym, A->Off + B.Off};
  }

  /// The callee's region \p R of a pointee, moved to target \p T.
  Region mapRegion(const Region& R, const PtrTarget& T, const CallArgs& CA) {
    if (R.Empty || R.Whole || !T.Off)
      return R.Empty ? R : Region::whole();
    std::optional<Bound> Lo = substitute(R.Lo, CA);
    std::optional<Bound> Hi = substitute(R.Hi, CA);
    if (!Lo || !Hi || (Lo->Sym && T.Off->Sym) || (Hi->Sym && T.Off->Sym))
      return Region::whole();
    const ValueDecl* LS = Lo->Sym ? Lo->Sym : T.Off->Sym;
    const ValueDecl* HS = Hi->Sym ? Hi->Sym : T.Off->Sym;
    return Region::range(Bound{LS, Lo->Off + T.Off->Off},
                         Bound{HS, Hi->Off + T.Off->Off});
  }

  /// The summary of \p Callee, null without a body or callee, after taking
  /// in what of it holds for the caller too: the globals, recursion, writes
  /// through unknown pointers and calls the layer cannot see into.
  const AccessSummary* takeCallee(const FunctionDecl* Callee) {
    const FunctionDecl* Def = Callee ? Callee->getDefinition() : nullptr;
    if (!Def || !Def->hasBody()) {
      if (!Callee)
        m_S.CallsIndirectly = true;
      else if (!Callee->isTrivial() && !noSideEffects(Callee))
        m_S.CallsBodiless = true;
      return nullptr;
    }
    const AccessSummary& Sum = m_AA.get(Def);
    m_S.Recursive |= Sum.Recursive;
    m_S.WritesUnknown |= Sum.WritesUnknown;
    m_S.CallsIndirectly |= Sum.CallsIndirectly;
    m_S.CallsBodiless |= Sum.CallsBodiless;
    m_S.GlobalReads.insert(Sum.GlobalReads.begin(), Sum.GlobalReads.end());
    m_S.GlobalWrites.insert(Sum.GlobalWrites.begin(), Sum.GlobalWrites.end());
    return &Sum;
  }

  /// Whether \p FD is a builtin that changes nothing the layer does not see:
  /// one that only computes its value, such as sqrt, errno aside, or one
  /// that only writes what its pointer arguments point to, such as memcpy,
  /// as the walk of a call without a body has it.
  bool noSideEffects(const FunctionDecl* FD) const {
    switch (unsigned ID = FD->getBuiltinID()) {
    case 0:
      return false;
    case Builtin::BImemcpy:
    case Builtin::BI__builtin_memcpy:
    case Builtin::BImemmove:
    case Builtin::BI__builtin_memmove:
    case Builtin::BImemset:
    case Builtin::BI__builtin_memset:
      return true;
    default:
#if CLANG_VERSION_MAJOR < 16
      return m_C.BuiltinInfo.isConstWithoutErrno(ID) ||
#else
      return m_C.BuiltinInfo.isConstWithoutErrnoAndExceptions(ID) ||
#endif
             m_C.BuiltinInfo.isPure(ID) || m_C.BuiltinInfo.isConst(ID);
    }
  }

  /// The arguments of \p CE bound to parameters its callee puts back what it
  /// writes in, when they do not overlap, as restoredParams assumes: the
  /// function's own parameters passed back to it in their places, or locals
  /// it keeps no pointer or reference to, each passed once. The callee
  /// leaves what these point to as it found it.
  llvm::SmallVector<unsigned, 4> restoredArgs(const CallExpr* CE,
                                              const CallArgs& CA) {
    const FunctionDecl* Def = CA.Callee ? CA.Callee->getDefinition() : nullptr;
    if (!Def || !Def->hasBody())
      return {};
    const std::set<const ParmVarDecl*>& R = m_AA.restoredParamsOf(Def);
    if (R.empty())
      return {};
    bool Self = Def->getCanonicalDecl() == m_FD->getCanonicalDecl();
    llvm::SmallVector<unsigned, 4> Out;
    llvm::SmallPtrSet<const VarDecl*, 4> Passed;
    for (unsigned I = CA.Shift, N = CE->getNumArgs(); I != N; ++I) {
      unsigned P = I - CA.Shift;
      if (P >= Def->getNumParams() || !R.count(Def->getParamDecl(P)))
        continue;
      const auto* DRE =
          dyn_cast<DeclRefExpr>(CE->getArg(I)->IgnoreParenImpCasts());
      const auto* VD = DRE ? dyn_cast<VarDecl>(DRE->getDecl()) : nullptr;
      if (!VD)
        return {};
      bool Apart = Self ? VD == m_FD->getParamDecl(P)
                        : VD->hasLocalStorage() && !isa<ParmVarDecl>(VD) &&
                              !VD->getType()->isReferenceType() &&
                              !VD->getType()->isPointerType() &&
                              onlyNamedInPlace(m_FD->getBody(), VD);
      if (!Apart || !Passed.insert(VD).second)
        return {};
      Out.push_back(I);
    }
    // Nor passed in another place of the same call.
    std::function<bool(const Stmt*)> names = [&](const Stmt* S) {
      if (const auto* DRE = dyn_cast<DeclRefExpr>(S))
        if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
          if (Passed.contains(VD))
            return true;
      return llvm::any_of(S->children(),
                          [&](const Stmt* C) { return C && names(C); });
    };
    for (unsigned I = 0, N = CE->getNumArgs(); I != N; ++I)
      if (!llvm::is_contained(Out, I) && names(CE->getArg(I)))
        return {};
    if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE))
      if (names(MCE->getImplicitObjectArgument()))
        return {};
    return Out;
  }

  void call(const CallExpr* CE) {
    // A pseudo or trivial destructor does nothing to memory.
    if (utils::isNoOpDestructorCall(CE)) {
      children(CE);
      return;
    }
    CallArgs CA(CE);
    const FunctionDecl* Callee = CA.Callee;
    unsigned Shift = CA.Shift;
    // What the callee writes may come from any of its arguments.
    llvm::SaveAndRestore<unsigned> Feed(m_FeedFrom, m_S.Events.size());
    CallSite CS;
    CS.Call = CE;
    CS.Callee = Callee;
    if (Callee)
      m_S.Callees.push_back(Callee);
    CS.ResultUsed = m_Used;
    CS.ReadsBefore = m_ReadsSoFar;

    const AccessSummary* Sum = takeCallee(Callee);
    if (const auto* MD = dyn_cast_or_null<CXXMethodDecl>(Callee)) {
      const auto* ME = dyn_cast<MemberExpr>(CE->getCallee()->IgnoreParens());
      if (MD->isVirtual() && !MD->hasAttr<FinalAttr>() &&
          !(ME && ME->hasQualifier()))
        m_S.CallsIndirectly = true;
    }

    // The object of a member call.
    if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE)) {
      const auto* MD = dyn_cast_or_null<CXXMethodDecl>(Callee);
      const Expr* Obj = MCE->getImplicitObjectArgument();
      bool Writes = !MD || !MD->isConst();
      const CXXRecordDecl* RD = classOf(Obj->getType());
      if (RD && hasElementAccessor(RD)) {
        // A container: data() reads the pointer to the elements; a const
        // method that loads through no pointer (size(), empty()) reads no
        // element; any other const method reads them all, and any other
        // non-const one may write them all.
        bool Pointer = isElementPointerMethod(MD);
        bool NoElems =
            Pointer || (MD && MD->isConst() && readsNoPointee(MD, m_NoPointee));
        if (Pointer)
          Writes = false;
        // Reading no element, the method writes none: it is const.
        Region Wr = Writes ? Region::whole() : Region();
        for (const PtrTarget& T :
             evalTargets(Obj, !Obj->getType()->isPointerType())) {
          if (T.L.K == Loc::Var) {
            noteGlobal(T.L.VD, false);
            if (Writes)
              noteGlobal(T.L.VD, true);
          }
          if (Writes)
            noteCallWrite(Obj);
          calleeEffect(CS, T.L, Region::whole(), Region::whole(), Wr);
          if (!NoElems)
            calleeEffect(CS, elemsOf(T.L), Region::whole(), Region::whole(),
                         Wr);
          if (Writes && !Obj->getType()->isPointerType())
            markWrittenVar(Obj);
        }
      } else if (Obj->getType()->isPointerType()) {
        Writes = writesObject(Sum, MD);
        for (const PtrTarget& T : evalTargets(Obj, /*ByRef=*/false)) {
          if (T.L.K == Loc::Var) {
            noteGlobal(T.L.VD, false);
            if (Writes)
              noteGlobal(T.L.VD, true);
          }
          if (Writes)
            noteCallWrite(Obj);
          calleeEffect(CS, T.L, Region::whole(), Region::whole(),
                       Writes ? Region::whole() : Region());
        }
      } else {
        objectEffect(CS, Obj, writesObject(Sum, MD));
      }
    } else if (Shift) {
      objectEffect(CS, CE->getArg(0),
                   writesObject(Sum, cast<CXXMethodDecl>(Callee)));
    } else {
      expr(CE->getCallee(), true);
    }

    llvm::SmallVector<unsigned, 4> Restored = restoredArgs(CE, CA);
    CS.PutBack.assign(Restored.begin(), Restored.end());
    for (unsigned I = Shift, N = CE->getNumArgs(); I != N; ++I) {
      const Expr* Arg = CE->getArg(I);
      unsigned P = I - Shift;
      const ParmVarDecl* PVD = CA.paramFor(I);
      QualType T = PVD ? PVD->getType() : Arg->getType();
      // A by-value object holding pointers hands its callee what they point
      // to: recorded for the analyses that ask about the argument.
      if (PVD && T->isRecordType() && hasReach(PVD))
        noteArgTargets(Arg, fieldTargets(Arg));
      if (!PVD && !T->isPointerType()) {
        // A variadic argument, or an argument of an indirect call. The
        // latter has no parameter type to rule out a reference.
        if (!Callee)
          markWrittenVar(Arg);
        expr(Arg, true);
        continue;
      }
      if (T->isReferenceType() || T->isPointerType()) {
        bool ConstPointee = T->getPointeeType().isConstQualified();
        if (T->isLValueReferenceType() && !ConstPointee)
          markWrittenVar(Arg);
        llvm::SmallVector<PtrTarget, 2> Ts =
            evalTargets(Arg, T->isReferenceType());
        noteArgTargets(Arg, Ts);
        const ParmVarDecl* CPVD =
            Sum && PVD ? Callee->getDefinition()->getParamDecl(P) : nullptr;
        noteCallWrite(Arg);
        // A callee with a proven extent for the parameter writes inside it,
        // and its caller's buffer has its elements, so the region mapped
        // here bounds the call's write as the extent bounds the callee's.
        // A reference parameter names one object, which a write covers.
        if (CPVD && !Sum->Recursive) {
          auto It = Sum->Extents.find(CPVD);
          m_CalleeWrite = CPVD->getType()->isPointerType() &&
                          (It == Sum->Extents.end() || !It->second.isProven());
        }
        for (const PtrTarget& PT : Ts) {
          Region In = Region::whole(), Rd = Region::whole(),
                 Wr = ConstPointee ? Region() : Region::whole();
          if (Sum && CPVD) {
            In = mapRegion(Sum->pointee(Sum->In, CPVD), PT, CA);
            Rd = mapRegion(Sum->pointee(Sum->Read, CPVD), PT, CA);
            Wr = mapRegion(Sum->pointee(Sum->Write, CPVD), PT, CA);
            // The callee puts back what it writes there.
            bool PutBack = llvm::is_contained(Restored, I);
            if (PutBack)
              Wr = Region();
            // The elements of a container the parameter refers to.
            Loc CE_{Loc::Pointee, CPVD, /*Elems=*/true};
            auto get = [&](const RegionMap& M) {
              auto It = M.find(CE_);
              return It == M.end() ? Region() : It->second;
            };
            if (PT.L.K != Loc::Unknown && !PT.L.Elems) {
              PtrTarget E{elemsOf(PT.L), Bound{nullptr, 0}};
              Region EIn = mapRegion(get(Sum->In), E, CA);
              Region ERd = mapRegion(get(Sum->Read), E, CA);
              Region EWr =
                  PutBack ? Region() : mapRegion(get(Sum->Write), E, CA);
              calleeEffect(CS, E.L, EIn, ERd, EWr);
            }
          } else if (PT.L.K != Loc::Unknown && !PT.L.Elems &&
                     hasElementAccessor(classOf(T))) {
            // No summary: a container passed by reference may have any of its
            // elements read, and written unless it is const.
            calleeEffect(CS, elemsOf(PT.L), Region::whole(), Region::whole(),
                         ConstPointee ? Region() : Region::whole());
          }
          if (PT.L.K == Loc::Var) {
            noteGlobal(PT.L.VD, false);
            if (!Wr.Empty)
              noteGlobal(PT.L.VD, true);
          }
          calleeEffect(CS, PT.L, In, Rd, Wr);
        }
        continue;
      }
      expr(Arg, true);
    }
    if (Sum)
      mapReach(*Sum, CA, CS);
    // The callee writes after it has all its arguments. A write of the
    // call's own is at the call, or, for the object, where it is named; any
    // other is of an argument's evaluation.
    const Expr* Object = nullptr;
    if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE))
      Object = MCE->getImplicitObjectArgument();
    else if (Shift)
      Object = CE->getArg(0);
    for (unsigned I = m_FeedFrom, N = m_S.Events.size(); I != N; ++I) {
      AccessEvent& E = m_S.Events[I];
      if (!E.Write)
        continue;
      E.FeedEnd = N;
      if (E.At != CE && (!Object || E.At != Object))
        CS.ArgsWrite = true;
    }
    for (const VarDecl* VD : m_RefCaptured)
      for (bool Elems : {false, true})
        CS.ReadsAfter[Loc{Loc::Var, VD, Elems}].join(Region::whole());
    m_S.Calls.push_back(std::move(CS));
  }

  //===--- Expressions ---------------------------------------------------===//

  void children(const Stmt* S) {
    for (const Stmt* Child : S->children())
      if (Child) {
        if (const auto* E = dyn_cast<Expr>(Child))
          expr(E, true);
        else
          stmt(Child);
      }
  }

  void expr(const Expr* E, bool Used) {
    if (!E)
      return;
    llvm::SaveAndRestore<bool> SaveUsed(m_Used, Used);
    E = E->IgnoreParens();
    llvm::SaveAndRestore<const Stmt*> SaveAnchor(m_Anchor, E);
    if (const auto* EWC = dyn_cast<ExprWithCleanups>(E))
      return expr(EWC->getSubExpr(), Used);
    if (const auto* MTE = dyn_cast<MaterializeTemporaryExpr>(E))
      return expr(MTE->getSubExpr(), Used);
    if (E->isValueDependent() || E->isTypeDependent()) {
      children(E);
      return;
    }
    if (const auto* DAE = dyn_cast<CXXDefaultArgExpr>(E))
      return expr(DAE->getExpr(), Used);
    if (const auto* DIE = dyn_cast<CXXDefaultInitExpr>(E))
      return expr(DIE->getExpr(), Used);
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
        noteGlobal(VD, false);
      return;
    }
    if (isa<UnaryExprOrTypeTraitExpr>(E) || E->isIntegerConstantExpr(m_C))
      return;
    if (const auto* ICE = dyn_cast<ImplicitCastExpr>(E)) {
      if (ICE->getCastKind() == CK_LValueToRValue) {
        access(ICE->getSubExpr(), Read);
        return;
      }
      if (ICE->getCastKind() == CK_ArrayToPointerDecay) {
        (void)resolve(ICE->getSubExpr());
        return;
      }
      return expr(ICE->getSubExpr(), Used);
    }
    if (const auto* BO = dyn_cast<BinaryOperator>(E)) {
      if (BO->isAssignmentOp()) {
        llvm::SaveAndRestore<unsigned> Feed(m_FeedFrom, m_S.Events.size());
        expr(BO->getRHS(), true);
        access(BO->getLHS(), BO->getOpcode() == BO_Assign ? Write : ReadWrite);
        return;
      }
      if (BO->isLogicalOp()) {
        expr(BO->getLHS(), true);
        MayNotRun Keep(*this);
        expr(BO->getRHS(), true);
        return;
      }
      if (BO->getOpcode() == BO_Comma) {
        expr(BO->getLHS(), false);
        expr(BO->getRHS(), Used);
        return;
      }
      expr(BO->getLHS(), true);
      expr(BO->getRHS(), true);
      return;
    }
    if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
      if (UO->isIncrementDecrementOp()) {
        llvm::SaveAndRestore<unsigned> Feed(m_FeedFrom, m_S.Events.size());
        access(UO->getSubExpr(), ReadWrite);
        return;
      }
      if (UO->getOpcode() == UO_AddrOf) {
        // A taken address is a write that can happen anywhere later.
        markWrittenVar(UO->getSubExpr());
        // A global whose address is taken is read here. A write through the
        // pointer later is not attributed to it; touchesActiveGlobal warns
        // about such pointers instead.
        for (const Target& T : resolve(UO->getSubExpr()))
          if (T.L.K == Loc::Var)
            noteGlobal(T.L.VD, false);
        return;
      }
      if (UO->getOpcode() == UO_Deref) {
        expr(UO->getSubExpr(), true);
        return;
      }
      expr(UO->getSubExpr(), true);
      return;
    }
    if (const auto* CO = dyn_cast<AbstractConditionalOperator>(E)) {
      expr(CO->getCond(), true);
      MayNotRun Keep(*this);
      expr(CO->getTrueExpr(), Used);
      Keep.branch();
      expr(CO->getFalseExpr(), Used);
      return;
    }
    if (elementSubscript(E)) {
      // Used as an lvalue (bound to a reference, address taken): its parts
      // are evaluated, the element is accessed by whoever uses it.
      (void)resolve(E);
      return;
    }
    if (const auto* CE = dyn_cast<CallExpr>(E)) {
      call(CE);
      return;
    }
    if (const auto* CCE = dyn_cast<CXXConstructExpr>(E)) {
      const CXXConstructorDecl* Ctor = CCE->getConstructor();
      noteCallWrite(CCE);
      if (Ctor)
        m_S.Callees.push_back(Ctor);
      const AccessSummary* CSum = takeCallee(Ctor);
      for (unsigned I = 0, N = CCE->getNumArgs(); I != N; ++I) {
        const Expr* Arg = CCE->getArg(I);
        if (Ctor && I < Ctor->getNumParams()) {
          QualType T = Ctor->getParamDecl(I)->getType();
          if (T->isLValueReferenceType() &&
              !T.getNonReferenceType().isConstQualified()) {
            access(Arg, ReadWrite, /*Definite=*/false);
            continue;
          }
          if (T->isReferenceType() && hasElementAccessor(classOf(T))) {
            // Copying a container reads it and all its elements.
            for (const PtrTarget& PT : evalTargets(Arg, /*ByRef=*/true)) {
              read(PT.L, Region::whole());
              read(elemsOf(PT.L), Region::whole());
            }
            continue;
          }
          if (T->isReferenceType() || T->isPointerType()) {
            ctorArg(Arg, T,
                    CSum ? Ctor->getDefinition()->getParamDecl(I) : nullptr,
                    CSum);
            continue;
          }
        }
        expr(Arg, true);
      }
      return;
    }
    if (const auto* LE = dyn_cast<LambdaExpr>(E)) {
      // The body runs when the lambda is called, which may be anywhere.
      MayNotRun Keep(*this);
      stmt(LE->getBody());
      // So what it captures by reference, a later call may read.
      for (const LambdaCapture& LC : LE->captures())
        if (LC.capturesVariable() && LC.getCaptureKind() == LCK_ByRef)
          if (const auto* VD = dyn_cast<VarDecl>(LC.getCapturedVar()))
            m_RefCaptured.insert(VD);
      return;
    }
    if (isa<MemberExpr>(E) || isa<ArraySubscriptExpr>(E)) {
      // An lvalue used as such: its address or a reference to it.
      (void)resolve(E);
      return;
    }
    children(E);
  }

  //===--- Statements ----------------------------------------------------===//

  /// Whether \p Inc adds one to \p IV: `++i`, `i++` or `i += 1`, possibly
  /// beside other steps joined with a comma, as in `i++, p++`.
  bool stepsByOne(const Expr* Inc, const VarDecl* IV) const {
    if (!Inc)
      return false;
    Inc = Inc->IgnoreParenImpCasts();
    auto isIV = [IV](const Expr* E) {
      const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
      return DRE && DRE->getDecl() == IV;
    };
    if (const auto* UO = dyn_cast<UnaryOperator>(Inc))
      return UO->isIncrementOp() && isIV(UO->getSubExpr());
    if (const auto* CA = dyn_cast<CompoundAssignOperator>(Inc)) {
      auto V = CA->getRHS()->getIntegerConstantExpr(m_C);
      return CA->getOpcode() == BO_AddAssign && V && *V == 1 &&
             isIV(CA->getLHS());
    }
    if (const auto* BO = dyn_cast<BinaryOperator>(Inc))
      if (BO->getOpcode() == BO_Comma)
        return stepsByOne(BO->getLHS(), IV) || stepsByOne(BO->getRHS(), IV);
    return false;
  }

  /// Recognizes `for (i = a; i < b; ++i)` with i not assigned in the body.
  std::optional<LoopCtx> countedLoop(const ForStmt* FS) {
    const VarDecl* IV = nullptr;
    std::optional<Bound> Lo;
    if (const auto* DS = dyn_cast_or_null<DeclStmt>(FS->getInit())) {
      if (DS->isSingleDecl())
        if (const auto* VD = dyn_cast<VarDecl>(DS->getSingleDecl()))
          if (VD->getInit() && VD->getType()->isIntegerType()) {
            IV = VD;
            Lo = affine(VD->getInit());
          }
    } else if (const auto* BO =
                   dyn_cast_or_null<BinaryOperator>(FS->getInit())) {
      if (BO->getOpcode() == BO_Assign)
        if (const auto* DRE =
                dyn_cast<DeclRefExpr>(BO->getLHS()->IgnoreParenImpCasts())) {
          IV = dyn_cast<VarDecl>(DRE->getDecl());
          Lo = affine(BO->getRHS());
        }
    }
    if (!IV)
      return std::nullopt;
    const auto* Cond = dyn_cast_or_null<BinaryOperator>(FS->getCond());
    if (!Cond)
      return std::nullopt;
    const auto* CL =
        dyn_cast<DeclRefExpr>(Cond->getLHS()->IgnoreParenImpCasts());
    if (!CL || CL->getDecl() != IV)
      return std::nullopt;
    std::optional<Bound> Hi = affine(Cond->getRHS());
    if (Cond->getOpcode() == BO_LE) {
      if (Hi && !smallSum(Hi->Off, /*B=*/1, Hi->Off))
        Hi.reset();
    } else if (Cond->getOpcode() != BO_LT && Cond->getOpcode() != BO_NE)
      return std::nullopt;
    if (!stepsByOne(FS->getInc(), IV))
      return std::nullopt;
    AssignedVars AV;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    AV.TraverseStmt(const_cast<Stmt*>(FS->getBody()));
    if (AV.Vars.count(IV))
      return std::nullopt;
    LoopCtx L{IV, Lo.value_or(Bound()), Hi.value_or(Bound()),
              findEarlyExit(FS->getBody()) != nullptr};
    L.LoKnown = Lo.has_value();
    L.HiKnown = Hi.has_value();
    return L;
  }

  /// Records the writes reaching here as reaching the exit.
  void noteExit() {
    for (const auto& [L, Ds] : m_Reach.Defs)
      for (unsigned D : Ds)
        if (!llvm::is_contained(m_S.ExitDefs, D))
          m_S.ExitDefs.push_back(D);
  }

  static void joinReach(Reaching& Into, const Reaching& From) {
    auto join = [](ReachMap& To, const ReachMap& Fr) {
      for (const auto& [L, Ds] : Fr) {
        llvm::SmallVector<unsigned, 4>& T = To[L];
        for (unsigned D : Ds)
          if (!llvm::is_contained(T, D))
            T.push_back(D);
      }
    };
    join(Into.Defs, From.Defs);
    join(Into.Reads, From.Reads);
  }

  /// Adds write \p D to read \p U's definitions.
  void addDef(unsigned U, unsigned D) {
    llvm::SmallVector<unsigned, 2>& Ds = m_S.Events[U].Defs;
    if (!llvm::is_contained(Ds, D))
      Ds.push_back(D);
  }

  /// Whether write \p D may have stored what read \p U reads.
  bool mayFeed(unsigned D, unsigned U) const {
    const AccessEvent& W = m_S.Events[D];
    const AccessEvent& R = m_S.Events[U];
    if (W.L.K == Loc::Unknown || R.L.K == Loc::Unknown)
      return true;
    return W.L == R.L && W.R.mayOverlap(R.R);
  }

  /// The edges around a loop: a read in it may see any write in it from an
  /// earlier iteration, and a write in it may come after a read in it from
  /// an earlier iteration.
  /// Events from \p First on are the loop's, and \p End is what reaches the
  /// end of its body or a continue in it.
  void carryAround(unsigned First, const Reaching& End) {
    for (unsigned U = First, N = m_S.Events.size(); U != N; ++U) {
      AccessEvent& E = m_S.Events[U];
      if (!E.Write) {
        for (unsigned D = First; D != N; ++D)
          if (m_S.Events[D].Write && mayFeed(D, U))
            addDef(U, D);
        continue;
      }
      // A read still reaching the end of the body comes before the write in
      // the next iteration, unless the iteration has written over its region
      // already before it.
      if (E.CoveredBy >= int(First))
        continue;
      for (const auto& [RL, Rs] : End.Reads)
        for (unsigned Rd : Rs)
          if (mayFeed(U, Rd) && !llvm::is_contained(E.ReadsBefore, Rd))
            E.ReadsBefore.push_back(Rd);
    }
  }

  /// A new event of the walk, where it is now, of region \p R of \p L, \p W
  /// widened.
  unsigned addEvent(const Loc& L, const Region& R, const Region& W,
                    bool Write) {
    AccessEvent E;
    E.At = m_Anchor;
    E.L = L;
    E.R = W;
    E.Write = Write;
    E.Dead = m_Dead != 0;
    E.ReturnedWhole = !Write && (m_ReturnedWhole || m_ReturnedParts);
    m_S.Events.push_back(std::move(E));
    m_EventRegion.push_back(R);
    return m_S.Events.size() - 1;
  }

  /// Records a read of \p L, \p W widened: it may see the writes reaching
  /// it, and, \p FromEntry, the value from before the call.
  void noteUse(const Loc& L, const Region& R, const Region& W, bool FromEntry) {
    unsigned Id = addEvent(L, R, W, /*Write=*/false);
    m_S.Events[Id].FromEntry = FromEntry;
    m_S.Events[Id].Output = m_InReturn;
    for (const auto& [DL, Ds] : m_Reach.Defs)
      for (unsigned D : Ds)
        if (mayFeed(D, Id))
          addDef(Id, D);
    m_Reach.Reads[L].push_back(Id);
  }

  /// Records a write of \p L, \p W widened. A definite one kills the
  /// writes it covers.
  void noteDef(const Loc& L, const Region& R, const Region& W, bool Definite) {
    unsigned Id = addEvent(L, R, W, /*Write=*/true);
    m_S.Events[Id].FeedBegin = std::min(m_FeedFrom, Id);
    if (auto It = m_Must.find(L); It != m_Must.end())
      for (const MustWrite& MW : It->second)
        if (MW.R.covers(R))
          m_S.Events[Id].CoveredBy =
              std::max(m_S.Events[Id].CoveredBy, int(MW.Ev));
    // The reads since the write before it, of what it overwrites.
    for (const auto& [RL, Rs] : m_Reach.Reads)
      for (unsigned Rd : Rs)
        if (mayFeed(Id, Rd))
          m_S.Events[Id].ReadsBefore.push_back(Rd);
    bool Kills = Definite && !m_NoKill && L.K != Loc::Unknown;
    auto covered = [&](unsigned E) { return R.covers(m_EventRegion[E]); };
    llvm::SmallVector<unsigned, 4>& Ds = m_Reach.Defs[L];
    if (Kills) {
      llvm::erase_if(Ds, covered);
      auto It = m_Reach.Reads.find(L);
      if (It != m_Reach.Reads.end())
        llvm::erase_if(It->second, covered);
    }
    Ds.push_back(Id);
  }

  /// A part of the code that may not run: on leaving it, what reached its
  /// start still may, and what is written for sure before it is all that is
  /// after it. branch() starts another part that runs instead.
  class MayNotRun {
    Walker& m_W;
    llvm::SaveAndRestore<MustMap> m_Keep;
    Reaching m_Before;
    Reaching m_Seen;

  public:
    explicit MayNotRun(Walker& W)
        : m_W(W), m_Keep(W.m_Must), m_Before(W.m_Reach), m_Seen(W.m_Reach) {}
    void branch() {
      joinReach(m_Seen, m_W.m_Reach);
      m_W.m_Reach = m_Before;
      m_W.m_Must = m_Keep.get();
    }
    ~MayNotRun() { joinReach(m_W.m_Reach, m_Seen); }
    MayNotRun(const MayNotRun&) = delete;
    MayNotRun& operator=(const MayNotRun&) = delete;
    MayNotRun(MayNotRun&&) = delete;
    MayNotRun& operator=(MayNotRun&&) = delete;
  };

  /// A loop or switch: a break leaves it, and a continue in a loop goes to
  /// the next iteration; what reaches either reaches past it.
  class JumpScope {
    Walker& m_W;

  public:
    JumpScope(Walker& W, bool IsLoop) : m_W(W) {
      m_W.m_Jumps.push_back({IsLoop, {}});
    }
    ~JumpScope() {
      joinReach(m_W.m_Reach, m_W.m_Jumps.back().Out);
      m_W.m_Jumps.pop_back();
    }
    JumpScope(const JumpScope&) = delete;
    JumpScope& operator=(const JumpScope&) = delete;
    JumpScope(JumpScope&&) = delete;
    JumpScope& operator=(JumpScope&&) = delete;
  };

  /// A loop's condition and body. What is written for sure before it is
  /// what is after it: the body may not run. A call in it runs after the
  /// reads of earlier iterations.
  class LoopScope {
    Walker& m_W;
    MayNotRun m_Runs;
    unsigned m_First;
    JumpScope m_Jumps;
    /// The events of the condition, which the walk sees once, before the
    /// body, and which also run after it: last, as the loop exits.
    unsigned m_CondBegin = 0, m_CondEnd = 0;

  public:
    /// Walks the condition \p Cond, a condition variable \p CondVar first.
    void cond(const Stmt* CondVar, const Expr* Cond) {
      m_CondBegin = m_W.m_S.Events.size();
      m_W.stmt(CondVar);
      m_W.expr(Cond, true);
      m_CondEnd = m_W.m_S.Events.size();
      for (unsigned I = m_CondBegin; I != m_CondEnd; ++I)
        m_W.m_S.Events[I].LoopCond = true;
    }
    explicit LoopScope(Walker& W)
        : m_W(W), m_Runs(W), m_First(W.m_S.Events.size()),
          m_Jumps(W, /*IsLoop=*/true) {
      m_W.enterLoop();
    }
    ~LoopScope() {
      m_W.exitLoop();
      // The condition's reads, again after the body.
      for (unsigned I = m_CondBegin; I != m_CondEnd; ++I)
        if (!m_W.m_S.Events[I].Write) {
          llvm::SmallVector<unsigned, 4>& Rs =
              m_W.m_Reach.Reads[m_W.m_S.Events[I].L];
          if (!llvm::is_contained(Rs, I))
            Rs.push_back(I);
        }
      Reaching End = m_W.m_Reach;
      joinReach(End, m_W.m_Jumps.back().Out);
      m_W.carryAround(m_First, End);
    }
    LoopScope(const LoopScope&) = delete;
    LoopScope& operator=(const LoopScope&) = delete;
    LoopScope(LoopScope&&) = delete;
    LoopScope& operator=(LoopScope&&) = delete;
  };

  void enterLoop() {
    m_LoopReads.emplace_back();
    m_LoopFirstCall.push_back(m_S.Calls.size());
  }
  /// A call in a loop runs after the reads of earlier iterations.
  void exitLoop() {
    RegionMap Reads = std::move(m_LoopReads.back());
    size_t First = m_LoopFirstCall.back();
    m_LoopReads.pop_back();
    m_LoopFirstCall.pop_back();
    for (size_t I = First; I < m_S.Calls.size(); ++I)
      for (const auto& E : Reads) {
        m_S.Calls[I].ReadsBefore[E.first].join(E.second);
        m_S.Calls[I].ReadsAfter[E.first].join(E.second);
      }
  }

  void stmt(const Stmt* S) {
    if (!S)
      return;
    llvm::SaveAndRestore<unsigned> Feed(m_FeedFrom, m_S.Events.size());
    if (const auto* E = dyn_cast<Expr>(S)) {
      expr(E, /*Used=*/false);
      return;
    }
    if (const auto* CS = dyn_cast<CompoundStmt>(S)) {
      for (const Stmt* Child : CS->body())
        stmt(Child);
      return;
    }
    if (const auto* DS = dyn_cast<DeclStmt>(S)) {
      for (const Decl* D : DS->decls()) {
        const auto* VD = dyn_cast<VarDecl>(D);
        if (!VD)
          continue;
        llvm::SaveAndRestore<unsigned> Feed(m_FeedFrom, m_S.Events.size());
        if (const Expr* Init = VD->getInit()) {
          QualType T = VD->getType();
          if (T->isReferenceType()) {
            if (!T.getNonReferenceType().isConstQualified())
              markWrittenVar(Init);
            (void)resolve(Init);
          } else {
            expr(Init, true);
          }
        }
        if (!VD->getType()->isReferenceType()) {
          llvm::SaveAndRestore<const Stmt*> SaveAnchor(m_Anchor, DS);
          write(Loc{Loc::Var, VD}, Region::whole());
          // A container's construction writes its elements too, from what
          // it is given: vector(n, value).
          if (hasElementAccessor(classOf(VD->getType())))
            write(elemsOf(Loc{Loc::Var, VD}), Region::whole());
        }
        AffineIndex F;
        if (VD->getInit() && VD->hasLocalStorage() &&
            VD->getType()->isIntegerType() &&
            !VD->getType().isVolatileQualified() && !m_Assigned.contains(VD) &&
            affineOf(VD->getInit(), F) && fits(F, VD->getType()))
          m_LocalForms[VD] = F;
      }
      return;
    }
    if (const auto* RS = dyn_cast<ReturnStmt>(S)) {
      {
        llvm::SaveAndRestore<bool> InReturn(m_InReturn, true);
        // `return x;`, a variable read whole as a number.
        const Expr* RV = RS->getRetValue();
        const auto* Whole =
            RV ? dyn_cast<DeclRefExpr>(RV->IgnoreParenImpCasts()) : nullptr;
        llvm::SaveAndRestore<bool> Returned(
            m_ReturnedWhole, Whole && isa<VarDecl>(Whole->getDecl()) &&
                                 RV->getType()->isArithmeticType());
        // `return {x, y};`, the value and the pushforward of a pushforward.
        const auto* Parts =
            RV ? dyn_cast<InitListExpr>(RV->IgnoreImplicit()) : nullptr;
        llvm::SaveAndRestore<bool> ReturnedParts(
            m_ReturnedParts,
            Parts && llvm::all_of(Parts->inits(), [](const Expr* E) {
              const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
              return DRE && isa<VarDecl>(DRE->getDecl()) &&
                     E->getType()->isArithmeticType();
            }));
        expr(RV, /*Used=*/true);
      }
      noteReturn(RS->getRetValue());
      noteExit();
      return;
    }
    if (const auto* IS = dyn_cast<IfStmt>(S)) {
      stmt(IS->getInit());
      if (IS->getConditionVariableDeclStmt())
        stmt(IS->getConditionVariableDeclStmt());
      else
        expr(IS->getCond(), true);
      auto Before = m_Must;
      // A condition known at compile time leaves one branch that never
      // runs: its writes reach nothing after the if.
      bool Known = false, Value = false;
      if (!IS->getConditionVariableDeclStmt() && !IS->isConsteval()) {
        bool B = false;
        if (IS->getCond()->EvaluateAsBooleanCondition(B, m_C)) {
          Known = true;
          Value = B;
        }
      }
      Reaching ReachBefore = m_Reach;
      {
        llvm::SaveAndRestore<unsigned> Dead(m_Dead, m_Dead + (Known && !Value));
        stmt(IS->getThen());
      }
      auto AfterThen = std::move(m_Must);
      m_Must = Before;
      Reaching ReachThen = std::move(m_Reach);
      m_Reach = std::move(ReachBefore);
      {
        llvm::SaveAndRestore<unsigned> Dead(m_Dead, m_Dead + (Known && Value));
        stmt(IS->getElse());
      }
      if (!Known)
        joinReach(m_Reach, ReachThen);
      else if (Value)
        m_Reach = std::move(ReachThen);
      // Written on both paths.
      MustMap Both;
      for (const auto& E : AfterThen)
        for (const MustWrite& R : E.second)
          if (mustCovers(E.first, R.R))
            Both[E.first].push_back(R);
      m_Must = std::move(Both);
      return;
    }
    if (const auto* FS = dyn_cast<ForStmt>(S)) {
      stmt(FS->getInit());
      std::optional<LoopCtx> L = countedLoop(FS);
      if (L)
        m_Loops.push_back(*L);
      // The index takes values in [Lo, Hi - 1] while the body runs when the
      // loop declares it, so nothing before the loop holds its address.
      // A loop that can stop early need not reach Hi - 1.
      bool Ranged = L && !L->ExitsEarly && L->LoKnown && L->HiKnown &&
                    !L->Lo.Sym && !L->Hi.Sym && L->Lo.Off < L->Hi.Off &&
                    L->Lo.Off > -AffineLimit && L->Hi.Off < AffineLimit &&
                    isa_and_nonnull<DeclStmt>(FS->getInit());
      if (Ranged)
        m_Ranges.push_back({L->IV, L->Lo.Off, L->Hi.Off - 1});
      LoopScope Loop(*this);
      Loop.cond(FS->getConditionVariableDeclStmt(), FS->getCond());
      stmt(FS->getBody());
      expr(FS->getInc(), false);
      if (Ranged)
        m_Ranges.pop_back();
      if (L)
        m_Loops.pop_back();
      return;
    }
    if (const auto* WS = dyn_cast<WhileStmt>(S)) {
      LoopScope Loop(*this);
      Loop.cond(WS->getConditionVariableDeclStmt(), WS->getCond());
      stmt(WS->getBody());
      return;
    }
    if (const auto* DS = dyn_cast<DoStmt>(S)) {
      LoopScope Loop(*this);
      stmt(DS->getBody());
      expr(DS->getCond(), true);
      return;
    }
    if (const auto* RFS = dyn_cast<CXXForRangeStmt>(S)) {
      stmt(RFS->getInit());
      stmt(RFS->getRangeStmt());
      stmt(RFS->getBeginStmt());
      stmt(RFS->getEndStmt());
      LoopScope Loop(*this);
      Loop.cond(nullptr, RFS->getCond());
      stmt(RFS->getLoopVarStmt());
      stmt(RFS->getBody());
      expr(RFS->getInc(), false);
      return;
    }
    if (const auto* SS = dyn_cast<SwitchStmt>(S)) {
      stmt(SS->getInit());
      if (SS->getConditionVariableDeclStmt())
        stmt(SS->getConditionVariableDeclStmt());
      expr(SS->getCond(), true);
      MayNotRun Keep(*this);
      JumpScope Jumps(*this, /*IsLoop=*/false);
      llvm::SaveAndRestore<unsigned> NoKill(m_NoKill, m_NoKill + 1);
      stmt(SS->getBody());
      return;
    }
    // A break or continue: what reaches it reaches past the loop or switch,
    // and the next iteration, which the loop's carried edges stand for.
    if (isa<BreakStmt>(S) || isa<ContinueStmt>(S)) {
      for (auto It = m_Jumps.rbegin(); It != m_Jumps.rend(); ++It)
        if (isa<BreakStmt>(S) || It->IsLoop) {
          joinReach(It->Out, m_Reach);
          break;
        }
      return;
    }
    // try, labels and the like: their parts may not run, and may be entered
    // anywhere.
    MayNotRun Keep(*this);
    llvm::SaveAndRestore<unsigned> NoKill(m_NoKill, m_NoKill + 1);
    children(S);
  }
};

} // namespace

//===----------------------------------------------------------------------===//
// AccessAnalysis
//===----------------------------------------------------------------------===//

AccessAnalysis::AccessAnalysis() = default;
AccessAnalysis::~AccessAnalysis() = default;

std::set<const VarDecl*> AccessAnalysis::writtenVarsIn(const FunctionDecl* FD,
                                                       const Stmt* S) {
  TimedAnalysisRegion Timer(
      [FD] { return "Access written vars " + FD->getNameAsString(); });
  AccessSummary Part;
  Walker(forContext(FD->getASTContext()), FD, Part).run(S);
  return Part.WrittenVars;
}

AccessAnalysis& AccessAnalysis::forContext(const ASTContext& C) {
  static std::map<const ASTContext*, std::unique_ptr<AccessAnalysis>> All;
  std::unique_ptr<AccessAnalysis>& A = All[&C];
  if (!A)
    A = std::make_unique<AccessAnalysis>();
  return *A;
}

static bool sameMap(const RegionMap& A, const RegionMap& B) {
  if (A.size() != B.size())
    return false;
  for (auto I = A.begin(), J = B.begin(); I != A.end(); ++I, ++J)
    if (!(I->first == J->first) || !(I->second == J->second))
      return false;
  return true;
}

/// Whether two summaries of the same function say the same.
static bool sameSummary(const AccessSummary& A, const AccessSummary& B) {
  return sameMap(A.Read, B.Read) && sameMap(A.Write, B.Write) &&
         sameMap(A.In, B.In) && A.WrittenVars == B.WrittenVars &&
         A.GlobalReads == B.GlobalReads && A.GlobalWrites == B.GlobalWrites &&
         A.OwnGlobalReads == B.OwnGlobalReads &&
         A.OwnGlobalWrites == B.OwnGlobalWrites &&
         A.CallsIndirectly == B.CallsIndirectly &&
         A.CallsBodiless == B.CallsBodiless &&
         A.WritesUnknown == B.WritesUnknown;
}

const AccessSummary& AccessAnalysis::get(const FunctionDecl* FD) {
  const FunctionDecl* Def = FD->getDefinition();
  if (Def)
    FD = Def;
  bool OnCycle = m_InProgress.count(FD) != 0;
  if (OnCycle) {
    m_CycleHits.insert(FD);
    // A function iterated to a fixpoint: its self-calls use the current
    // approximation.
    auto It = m_Approx.find(FD);
    if (It != m_Approx.end())
      return It->second;
  } else {
    auto It = m_Cache.find(FD);
    if (It != m_Cache.end())
      return It->second;
  }
  if (!Def || !Def->hasBody() || OnCycle) {
    // No body, or a call cycle: everything a pointer or reference parameter
    // reaches may be read and written, the elements of a container
    // included.
    AccessSummary& S = m_Provisional[FD];
    S = AccessSummary();
    S.Recursive = OnCycle;
    S.HasUnknown = true;
    // What pointers stored in a parameter or in the object point to.
    llvm::SmallVector<Loc, 4> Reached;
    for (const ParmVarDecl* P : FD->parameters())
      if (hasReach(P))
        Reached.push_back(Loc{Loc::Reach, P});
    if (const auto* MD = dyn_cast<CXXMethodDecl>(FD))
      if (MD->isInstance() && hasThisReach(MD))
        Reached.push_back(Loc{Loc::Reach, nullptr});
    S.ReturnUnknown = true;
    for (const Loc& L : Reached) {
      S.Read[L] = Region::whole();
      S.In[L] = Region::whole();
      S.Write[L] = Region::whole();
    }
    for (const ParmVarDecl* P : FD->parameters())
      if (P->getType()->isPointerType() || P->getType()->isReferenceType()) {
        bool Writes = !P->getType()->getPointeeType().isConstQualified();
        llvm::SmallVector<Loc, 2> Ls{Loc{Loc::Pointee, P}};
        if (hasElementAccessor(classOf(P->getType())))
          Ls.push_back(Loc{Loc::Pointee, P, /*Elems=*/true});
        for (const Loc& L : Ls) {
          S.Read[L] = Region::whole();
          S.In[L] = Region::whole();
          if (Writes)
            S.Write[L] = Region::whole();
        }
      }
    return S;
  }
  TimedAnalysisRegion Timer([FD] { return "Access " + FD->getNameAsString(); });
  auto SavedHits = std::move(m_CycleHits);
  m_CycleHits.clear();
  AccessSummary S;
  m_InProgress.insert(FD);
  Walker(*this, FD, S).run(Def->getBody());
  // A function that calls itself, and no other function on its cycle:
  // start its self-calls from an empty summary and walk again until the
  // summary stops growing. Each walk only joins regions, so this ends; if
  // it has not after a few walks, the conservative result stays.
  if (m_CycleHits.size() == 1 && m_CycleHits.count(FD)) {
    m_Approx[FD] = AccessSummary();
    for (int Iter = 0; Iter < 6; ++Iter) {
      m_CycleHits.clear();
      AccessSummary Next;
      Walker(*this, FD, Next).run(Def->getBody());
      bool Settled = sameSummary(Next, m_Approx[FD]);
      bool Alone = m_CycleHits.size() <= 1;
      m_Approx[FD] = Next;
      if (Settled && Alone && !Next.Recursive) {
        S = std::move(Next);
        break;
      }
    }
    m_Approx.erase(FD);
  }
  m_InProgress.erase(FD);
  for (const FunctionDecl* H : m_CycleHits)
    if (H != FD)
      SavedHits.insert(H);
  m_CycleHits = std::move(SavedHits);
  // A summary built on a stand-in for a function on the current call cycle
  // is only valid as a stand-in: it is recomputed on the next request.
  AccessSummary& Slot = S.Recursive ? m_Provisional[FD] : m_Cache[FD];
  Slot = std::move(S);
  return Slot;
}

std::set<const VarDecl*> AccessAnalysis::usefulVars(const AccessSummary& S) {
  std::vector<bool> Useful(S.Events.size(), false);
  std::vector<unsigned> Work;
  auto add = [&](unsigned I) {
    if (!Useful[I] && !S.Events[I].Dead) {
      Useful[I] = true;
      Work.push_back(I);
    }
  };
  for (unsigned I = 0, N = S.Events.size(); I != N; ++I)
    if (!S.Events[I].Write && S.Events[I].Output)
      add(I);
  // Memory the caller sees: what a parameter or the object points to or
  // reaches, globals, blocks from new, which a pointer may return, and
  // memory not known.
  for (unsigned D : S.ExitDefs) {
    const Loc& L = S.Events[D].L;
    if (L.K != Loc::Var || L.VD->hasGlobalStorage())
      add(D);
  }
  while (!Work.empty()) {
    unsigned I = Work.back();
    Work.pop_back();
    const AccessEvent& E = S.Events[I];
    if (E.Write) {
      for (unsigned R = E.FeedBegin, End = E.FeedEnd ? E.FeedEnd : I; R < End;
           ++R)
        if (!S.Events[R].Write)
          add(R);
    } else {
      for (unsigned D : E.Defs)
        add(D);
    }
  }
  std::set<const VarDecl*> Out;
  std::set<Loc> UsefulLocs;
  for (unsigned I = 0, N = S.Events.size(); I != N; ++I)
    if (Useful[I]) {
      UsefulLocs.insert(S.Events[I].L);
      if (S.Events[I].L.VD)
        Out.insert(S.Events[I].L.VD);
    }
  closeOverPointers(S, UsefulLocs, Out);
  return Out;
}

void AccessAnalysis::closeOverPointers(const AccessSummary& S,
                                       std::set<Loc>& Marked,
                                       std::set<const VarDecl*>& Vars) {
  for (bool Grew = true; Grew;) {
    Grew = false;
    for (const auto& [VD, Targets] : S.PointsTo) {
      if (Vars.count(VD))
        continue;
      for (const Loc& T : Targets)
        if (T.K == Loc::Unknown ? !Marked.empty() : Marked.count(T)) {
          Vars.insert(VD);
          Marked.insert(Loc{Loc::Var, VD});
          Grew = true;
          break;
        }
    }
  }
}

std::vector<bool>
AccessAnalysis::variedEvents(const AccessSummary& S,
                             llvm::function_ref<bool(const Loc&)> Seeded) {
  unsigned N = S.Events.size();
  // Each write's readers and each read's writes fed.
  std::vector<llvm::SmallVector<unsigned, 2>> Seeing(N), Feeds(N);
  for (unsigned I = 0; I != N; ++I) {
    const AccessEvent& E = S.Events[I];
    if (!E.Write) {
      for (unsigned D : E.Defs)
        Seeing[D].push_back(I);
      continue;
    }
    for (unsigned R = E.FeedBegin, End = E.FeedEnd ? E.FeedEnd : I; R < End;
         ++R)
      if (!S.Events[R].Write)
        Feeds[R].push_back(I);
  }
  std::vector<bool> Varied(N, false);
  std::vector<unsigned> Work;
  auto add = [&](unsigned I) {
    if (!Varied[I] && !S.Events[I].Dead) {
      Varied[I] = true;
      Work.push_back(I);
    }
  };
  for (unsigned I = 0; I != N; ++I)
    if (!S.Events[I].Write && S.Events[I].FromEntry && Seeded(S.Events[I].L))
      add(I);
  while (!Work.empty()) {
    unsigned I = Work.back();
    Work.pop_back();
    for (unsigned J : S.Events[I].Write ? Seeing[I] : Feeds[I])
      add(J);
  }
  return Varied;
}

/// Whether \p M has a region at \p L that may overlap \p R.
static bool overlapsAt(const RegionMap& M, const Loc& L, const Region& R) {
  auto It = M.find(L);
  return It != M.end() && It->second.mayOverlap(R);
}

bool AccessAnalysis::callNeedsState(const CallSite& CS) {
  // The callee overwrites what the caller's earlier statements read: their
  // reverse runs after the pullback and needs the old values.
  for (const auto& W : CS.Writes) {
    if (W.first.K == Loc::Unknown)
      return true;
    if (overlapsAt(CS.ReadsBefore, W.first, W.second))
      return true;
    // A pullback that re-runs the callee needs the values it read on entry.
    if (overlapsAt(CS.EntryReads, W.first, W.second))
      return true;
  }
  return false;
}

bool AccessAnalysis::callOverwritesWhatItReads(const FunctionDecl* Caller,
                                               const CallExpr* CE) {
  const FunctionDecl* Def = Caller->getDefinition();
  if (!Def || !Def->hasBody())
    return true;
  const AccessSummary& S = get(Def);
  for (const CallSite& CS : S.Calls) {
    if (CS.Call != CE)
      continue;
    for (const auto& W : CS.Writes) {
      if (W.first.K == Loc::Unknown)
        return true;
      if (overlapsAt(CS.EntryReads, W.first, W.second))
        return true;
    }
    return false;
  }
  // The call was not seen in the caller's walk.
  return true;
}

const std::set<const ParmVarDecl*>&
AccessAnalysis::restoredParamsOf(const FunctionDecl* Def) {
  auto It = m_Restored.find(Def);
  if (It == m_Restored.end())
    It = m_Restored.emplace(Def, restoredParams(Def)).first;
  return It->second;
}

/// The statements in \p S, itself included.
static void statementsIn(const Stmt* S,
                         llvm::SmallPtrSetImpl<const Stmt*>& Out) {
  if (!S || !Out.insert(S).second)
    return;
  for (const Stmt* C : S->children())
    statementsIn(C, Out);
}

/// Whether \p VD is a number of the function's own, used in \p Body only as
/// one: read, assigned, incremented or declared, never bound to a reference
/// or a pointer that could read it elsewhere.
static bool isPlainLocal(const VarDecl* VD, const Stmt* Body) {
  if (!VD->isLocalVarDecl() || VD->isStaticLocal() ||
      !VD->getType()->isArithmeticType())
    return false;
  bool Plain = true;
  std::function<void(const Stmt*, const Stmt*)> walk = [&](const Stmt* S,
                                                           const Stmt* Parent) {
    if (!S || !Plain)
      return;
    if (const auto* DRE = dyn_cast<DeclRefExpr>(S);
        DRE && DRE->getDecl() == VD) {
      const auto* ICE = dyn_cast_or_null<ImplicitCastExpr>(Parent);
      const auto* BO = dyn_cast_or_null<BinaryOperator>(Parent);
      const auto* UO = dyn_cast_or_null<UnaryOperator>(Parent);
      Plain = (ICE && ICE->getCastKind() == CK_LValueToRValue) ||
              (BO && BO->isAssignmentOp() && BO->getLHS() == DRE) ||
              (UO && UO->isIncrementDecrementOp());
    }
    for (const Stmt* C : S->children())
      walk(C, S);
  };
  walk(Body, nullptr);
  return Plain;
}

void AccessAnalysis::unreadStatements(const FunctionDecl* Def,
                                      llvm::SmallVectorImpl<const Stmt*>& Out) {
  const auto* Body = dyn_cast_or_null<CompoundStmt>(Def->getBody());
  if (!Body)
    return;
  const AccessSummary& S = get(Def);
  /// A statement of the body: whether it is still taken to be unread, and
  /// the writes made in it, as indices into the events.
  struct Top {
    const Stmt* St;
    bool Unread;
    llvm::SmallVector<unsigned, 4> Writes;
  };
  std::vector<Top> Tops;
  Tops.reserve(Body->size());
  // Which statement of the body each statement is in.
  llvm::DenseMap<const Stmt*, Top*> Owner;
  for (const Stmt* St : Body->body()) {
    Tops.push_back({St, !isa<NullStmt>(St), {}});
    llvm::SmallPtrSet<const Stmt*, 32> In;
    statementsIn(St, In);
    for (const Stmt* Sub : In) {
      Owner.try_emplace(Sub, &Tops.back());
      if (isa<CallExpr, CXXConstructExpr, CXXNewExpr, CXXDeleteExpr, LambdaExpr,
              ReturnStmt, GotoStmt, CXXThrowExpr>(Sub))
        Tops.back().Unread = false;
    }
  }
  // The writes each makes, each to a plain local; and the reads of each.
  llvm::DenseMap<unsigned, llvm::SmallVector<const AccessEvent*, 4>> ReadsOf;
  for (unsigned E = 0, N = S.Events.size(); E != N; ++E) {
    const AccessEvent& Ev = S.Events[E];
    if (!Ev.Write) {
      for (unsigned D : Ev.Defs)
        ReadsOf.try_emplace(D).first->second.push_back(&Ev);
      continue;
    }
    Top* T = Ev.At ? Owner.lookup(Ev.At) : nullptr;
    if (!T)
      continue;
    T->Writes.push_back(E);
    if (Ev.L.K != Loc::Var || Ev.L.Elems || !Ev.L.VD ||
        !isPlainLocal(Ev.L.VD, Body))
      T->Unread = false;
  }
  // Unread unless something read reads what it writes: one of them, then,
  // only if nothing else does.
  for (bool Changed = true; Changed;) {
    Changed = false;
    for (Top& T : Tops) {
      if (!T.Unread)
        continue;
      auto readByOther = [&](unsigned W) {
        return llvm::any_of(ReadsOf.lookup(W), [&](const AccessEvent* Rd) {
          if (Rd->Dead || Rd->ReturnedWhole)
            return false;
          const Top* By = Rd->At ? Owner.lookup(Rd->At) : nullptr;
          return !By || (By != &T && !By->Unread);
        });
      };
      if (llvm::any_of(T.Writes, readByOther)) {
        T.Unread = false;
        Changed = true;
      }
    }
  }
  for (const Top& T : Tops)
    if (T.Unread)
      Out.push_back(T.St);
}

bool AccessAnalysis::callIsDead(const CallSite& CS, bool Pullback,
                                AnalysisMiss* Why, bool ReturnUnread) {
  if (Why)
    *Why = AnalysisMiss::None;
  if (CS.ResultUsed || CS.ArgsWrite)
    return false;
  bool WritesUnknown = false;
  for (const auto& W : CS.Writes) {
    const Loc& L = W.first;
    if (L.K == Loc::Unknown) {
      WritesUnknown = true;
      continue;
    }
    // Memory the caller's caller can see. It does not see a parameter
    // passed by value, nor, from a pullback, what one passed by reference
    // holds: the pullback's reverse sweep puts that back.
    bool Own = L.K == Loc::Var && !L.VD->hasGlobalStorage() &&
               !(isa<ParmVarDecl>(L.VD) && L.VD->getType()->isReferenceType());
    bool Restored = Pullback && L.K == Loc::Pointee && L.VD &&
                    isa<ParmVarDecl>(L.VD) &&
                    L.VD->getType()->isReferenceType();
    if (!Own && !Restored)
      return false;
    if (overlapsAt(CS.ReadsAfter, L, W.second) ||
        (!ReturnUnread && overlapsAt(CS.ReturnReads, L, W.second)))
      return false;
  }
  // Nothing reads what the call writes. It may still do what the layer does
  // not see: write a global anyone may read, or print.
  AnalysisMiss Miss = AnalysisMiss::None;
  const FunctionDecl* Def = CS.Callee ? CS.Callee->getDefinition() : nullptr;
  const AccessSummary* Sum = Def && Def->hasBody() ? &get(Def) : nullptr;
  if (WritesUnknown)
    Miss = AnalysisMiss::CallWritesUnknown;
  else if (CS.Callee && !Sum)
    Miss = AnalysisMiss::UnreadCalleeHasNoBody;
  else if (Sum && !Sum->GlobalWrites.empty())
    Miss = AnalysisMiss::CalleeWritesGlobal;
  else if (Sum && Sum->WritesUnknown)
    Miss = AnalysisMiss::CalleeWritesUnknown;
  else if (!Sum || Sum->CallsIndirectly)
    Miss = AnalysisMiss::CalleeCallsIndirectly;
  else if (Sum->CallsBodiless)
    Miss = AnalysisMiss::CalleeCallsBodiless;
  if (Miss == AnalysisMiss::None)
    return true;
  // A call that writes nothing, here or in a global, is there for what the
  // layer does not see, such as printing: nothing to say about it.
  if (Why && (!CS.Writes.empty() || Miss == AnalysisMiss::CalleeWritesGlobal ||
              Miss == AnalysisMiss::CalleeWritesUnknown))
    *Why = Miss;
  return false;
}

} // namespace clad
