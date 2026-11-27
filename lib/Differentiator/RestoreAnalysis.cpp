//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang Automatic Differentiator
//----------------------------------------------------------------------------//

#include "RestoreAnalysis.h"

#include "clad/Differentiator/CladUtils.h"

#include "clang/AST/Decl.h"
#include "clang/AST/DeclCXX.h"
#include "clang/AST/Expr.h"
#include "clang/AST/ExprCXX.h"
#include "clang/AST/OperationKinds.h"
#include "clang/AST/ParentMap.h"
#include "clang/AST/Stmt.h"
#include "clang/AST/StmtCXX.h"
#include "clang/Basic/LLVM.h"
#include "clang/Basic/OperatorKinds.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <tuple>
#include <utility>
#include <vector>

using namespace clang;

namespace clad {
namespace {

/// A value, as a term built only once: two values are known equal when
/// they are the same term.
using Val = unsigned;

/// What a parameter points to: what it held at a point the proof starts
/// from, Base, then the stores made since, in order.
struct Mem {
  unsigned Base = 0;
  std::vector<std::pair<Val, Val>> Stores;
  bool operator==(const Mem& O) const {
    return Base == O.Base && Stores == O.Stores;
  }
};

struct State {
  std::map<const VarDecl*, Val> Locals;
  std::map<const ParmVarDecl*, Mem> Mems;
  /// Whether this path has returned.
  bool Returned = false;
};

class Restorer {
  const FunctionDecl* m_FD;
  /// The parameters whose elements the body writes.
  std::set<const ParmVarDecl*> m_Written;
  /// What each of them held on entry.
  std::map<const ParmVarDecl*, unsigned> m_Entry;
  unsigned m_Loops = 0;
  bool m_Failed = false;

  enum class Kind : uint8_t { Const, Var, Load, Op, Fresh };
  struct Term {
    Kind K;
    int64_t A;
    const void* P;
    Val X, Y;
  };
  std::vector<Term> m_Terms;
  std::map<std::tuple<int, int64_t, const void*, Val, Val>, Val> m_Ids;
  unsigned m_Epochs = 0;

  Val term(Kind K, int64_t A, const void* P = nullptr, Val X = 0, Val Y = 0) {
    auto [It, New] =
        m_Ids.try_emplace(std::make_tuple(static_cast<int>(K), A, P, X, Y),
                          static_cast<Val>(m_Terms.size()));
    if (New)
      m_Terms.push_back({K, A, P, X, Y});
    return It->second;
  }
  /// A value nothing is known about, equal to no other.
  Val fresh() {
    return term(Kind::Fresh, static_cast<int64_t>(m_Terms.size()));
  }
  bool fail() {
    m_Failed = true;
    return false;
  }

  /// Whether two indices may name the same element: unless they are the
  /// same value, only two different constants are known apart.
  [[nodiscard]] bool mayAlias(Val I, Val J) const {
    if (I == J)
      return true;
    return m_Terms.at(I).K != Kind::Const || m_Terms.at(J).K != Kind::Const;
  }

  static const ParmVarDecl* paramOf(const Expr* E) {
    const auto* DRE = dyn_cast<DeclRefExpr>(E->IgnoreParenImpCasts());
    return DRE ? dyn_cast<ParmVarDecl>(DRE->getDecl()) : nullptr;
  }

  /// The parameter and the index of `p[i]` or `v[i]`, if \p E is one.
  static std::pair<const ParmVarDecl*, const Expr*> element(const Expr* E) {
    E = E->IgnoreParens();
    if (const auto* ASE = dyn_cast<ArraySubscriptExpr>(E))
      return {paramOf(ASE->getBase()), ASE->getIdx()};
    if (const auto* OCE = dyn_cast<CXXOperatorCallExpr>(E))
      if (OCE->getOperator() == OO_Subscript && OCE->getNumArgs() == 2)
        if (const auto* MD =
                dyn_cast_or_null<CXXMethodDecl>(OCE->getDirectCallee()))
          if (MD->getReturnType()->isLValueReferenceType() &&
              utils::hasElementAccessor(MD->getParent()))
            return {paramOf(OCE->getArg(0)), OCE->getArg(1)};
    return {nullptr, nullptr};
  }

  bool isSelf(const FunctionDecl* FD) const {
    return FD && FD->getCanonicalDecl() == m_FD->getCanonicalDecl();
  }

  //===--- Memory -----------------------------------------------------===//

  Val load(State& S, const ParmVarDecl* P, Val I) {
    const Mem& M = S.Mems[P];
    for (auto It = M.Stores.rbegin(), E = M.Stores.rend(); It != E; ++It) {
      if (It->first == I)
        return It->second;
      if (mayAlias(It->first, I))
        return fresh();
    }
    return term(Kind::Load, M.Base, P, I);
  }

  void store(State& S, const ParmVarDecl* P, Val I, Val V) {
    Mem& M = S.Mems[P];
    // A later store to the same element hides an earlier one.
    llvm::erase_if(M.Stores, [I](const auto& St) { return St.first == I; });
    // Storing back what the element held changes nothing, unless an earlier
    // store may have been to it as well.
    if (V == term(Kind::Load, M.Base, P, I) &&
        llvm::none_of(M.Stores,
                      [&](const auto& St) { return mayAlias(St.first, I); }))
      return;
    M.Stores.emplace_back(I, V);
  }

  Val value(State& S, const VarDecl* VD) {
    auto It = S.Locals.find(VD);
    if (It != S.Locals.end())
      return It->second;
    if (isa<ParmVarDecl>(VD))
      return term(Kind::Var, /*A=*/0, VD);
    return fresh();
  }

  //===--- Expressions -------------------------------------------------===//

  /// The value of the lvalue \p E.
  Val loadLvalue(State& S, const Expr* E) {
    E = E->IgnoreParens();
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl())) {
        if (VD->getType()->isReferenceType())
          return fail(), 0;
        if (VD->hasLocalStorage())
          return value(S, VD);
      }
      return fresh();
    }
    auto [P, Idx] = element(E);
    if (P) {
      Val I = rvalue(S, Idx);
      if (m_Written.count(P))
        return load(S, P, I);
      return fresh();
    }
    if (E->HasSideEffects(m_FD->getASTContext()))
      return fail(), 0;
    return fresh();
  }

  /// Stores \p V in the lvalue \p E: a local of the function or an element
  /// of a parameter it writes.
  void assign(State& S, const Expr* E, Val V) {
    E = E->IgnoreParens();
    if (const auto* DRE = dyn_cast<DeclRefExpr>(E))
      if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
        if (VD->hasLocalStorage() && !VD->getType()->isReferenceType()) {
          S.Locals[VD] = V;
          return;
        }
    auto [P, Idx] = element(E);
    if (P && m_Written.count(P)) {
      store(S, P, rvalue(S, Idx), V);
      return;
    }
    fail();
  }

  /// The value of an assignment's target before it, for `x += e`.
  Val current(State& S, const Expr* E) {
    State Copy = S;
    return loadLvalue(Copy, E);
  }

  Val rvalue(State& S, const Expr* E) {
    if (m_Failed)
      return 0;
    E = E->IgnoreParens();
    if (const auto* EWC = dyn_cast<ExprWithCleanups>(E))
      return rvalue(S, EWC->getSubExpr());
    if (const auto* ICE = dyn_cast<ImplicitCastExpr>(E)) {
      if (ICE->getCastKind() == CK_LValueToRValue)
        return loadLvalue(S, ICE->getSubExpr());
      if (ICE->getCastKind() == CK_NoOp)
        return rvalue(S, ICE->getSubExpr());
    }
    // A conversion is a value of its own: a narrowing one does not give back
    // what it converts.
    if (const auto* CE = dyn_cast<CastExpr>(E)) {
      Val V = rvalue(S, CE->getSubExpr());
      return term(Kind::Op, 1000 + CE->getCastKind(),
                  CE->getType().getCanonicalType().getAsOpaquePtr(), V);
    }
    if (const auto* IL = dyn_cast<IntegerLiteral>(E)) {
      if (IL->getValue().getActiveBits() > 62)
        return fresh();
      return term(Kind::Const,
                  static_cast<int64_t>(IL->getValue().getZExtValue()));
    }
    if (const auto* BO = dyn_cast<BinaryOperator>(E)) {
      BinaryOperatorKind Opc = BO->getOpcode();
      if (Opc == BO_Comma) {
        rvalue(S, BO->getLHS());
        return rvalue(S, BO->getRHS());
      }
      if (BO->isAssignmentOp()) {
        Val R = rvalue(S, BO->getRHS());
        Val V = R;
        if (Opc != BO_Assign)
          V = term(Kind::Op, BinaryOperator::getOpForCompoundAssignment(Opc),
                   BO->getType().getCanonicalType().getAsOpaquePtr(),
                   current(S, BO->getLHS()), R);
        assign(S, BO->getLHS(), V);
        return V;
      }
      if (BO->isLogicalOp()) {
        // The right side may not run.
        rvalue(S, BO->getLHS());
        State Right = S;
        rvalue(Right, BO->getRHS());
        merge(S, Right);
        return fresh();
      }
      Val L = rvalue(S, BO->getLHS());
      Val R = rvalue(S, BO->getRHS());
      return term(Kind::Op, Opc,
                  BO->getType().getCanonicalType().getAsOpaquePtr(), L, R);
    }
    if (const auto* UO = dyn_cast<UnaryOperator>(E)) {
      if (UO->isIncrementDecrementOp()) {
        Val Old = current(S, UO->getSubExpr());
        Val New = term(Kind::Op, 2000 + UO->getOpcode(),
                       UO->getType().getCanonicalType().getAsOpaquePtr(), Old);
        assign(S, UO->getSubExpr(), New);
        return UO->isPrefix() ? New : Old;
      }
      if (UO->getOpcode() == UO_AddrOf || UO->getOpcode() == UO_Deref) {
        if (E->HasSideEffects(m_FD->getASTContext()))
          return fail(), 0;
        return fresh();
      }
      Val V = rvalue(S, UO->getSubExpr());
      return term(Kind::Op, 2000 + UO->getOpcode(),
                  UO->getType().getCanonicalType().getAsOpaquePtr(), V);
    }
    if (const auto* CO = dyn_cast<AbstractConditionalOperator>(E)) {
      rvalue(S, CO->getCond());
      State False = S;
      Val T = rvalue(S, CO->getTrueExpr());
      Val F = rvalue(False, CO->getFalseExpr());
      merge(S, False);
      return T == F ? T : fresh();
    }
    if (const auto* CE = dyn_cast<CallExpr>(E))
      return call(S, CE);
    if (const auto* CCE = dyn_cast<CXXConstructExpr>(E))
      return construct(S, CCE);
    if (E->HasSideEffects(m_FD->getASTContext()))
      return fail(), 0;
    // Reads something not followed, such as a string literal.
    return fresh();
  }

  /// The arguments \p Args passed to \p FD, which writes nothing of the
  /// function's but its locals passed to it by reference.
  void arguments(State& S, const FunctionDecl* FD,
                 llvm::ArrayRef<const Expr*> Args, unsigned Shift = 0) {
    for (unsigned I = 0, N = Args.size(); I != N; ++I) {
      const Expr* Arg = Args[I];
      if (m_Failed)
        return;
      const ParmVarDecl* PVD = FD && I + Shift < FD->getNumParams()
                                   ? FD->getParamDecl(I + Shift)
                                   : nullptr;
      QualType T = PVD ? PVD->getType() : Arg->getType();
      bool Writable = (T->isReferenceType() || T->isPointerType()) &&
                      !T->getPointeeType().isConstQualified();
      if (!Writable) {
        rvalue(S, Arg);
        continue;
      }
      // A local scalar the callee may change.
      if (const auto* DRE = dyn_cast<DeclRefExpr>(Arg->IgnoreParenImpCasts()))
        if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
          if (VD->hasLocalStorage() && !isa<ParmVarDecl>(VD) &&
              !VD->getType()->isReferenceType() &&
              VD->getType()->isScalarType() && T->isReferenceType()) {
            S.Locals[VD] = fresh();
            continue;
          }
      fail();
    }
  }

  Val call(State& S, const CallExpr* CE) {
    const FunctionDecl* FD = CE->getDirectCallee();
    if (isSelf(FD)) {
      // A call of the function itself puts back what it writes in the
      // parameters it is given in the same places, and writes no other.
      if (isa<CXXOperatorCallExpr>(CE))
        return fail(), 0;
      for (unsigned I = 0, N = CE->getNumArgs(); I != N && !m_Failed; ++I) {
        const ParmVarDecl* Own = m_FD->getParamDecl(I);
        if (paramOf(CE->getArg(I)) == Own)
          continue;
        if (m_Written.count(Own))
          return fail(), 0;
        arguments(S, FD, {CE->getArg(I)}, I);
      }
      return fresh();
    }
    if (const auto* MCE = dyn_cast<CXXMemberCallExpr>(CE)) {
      const auto* MD = MCE->getMethodDecl();
      const Expr* Obj = MCE->getImplicitObjectArgument()->IgnoreParenImpCasts();
      // A method that changes nothing of its object: size() of a parameter.
      if (!MD || !MD->isConst() || !(isa<DeclRefExpr>(Obj)))
        return fail(), 0;
      arguments(S, FD, llvm::ArrayRef(CE->getArgs(), CE->getNumArgs()));
      return fresh();
    }
    if (!FD || isa<CXXMethodDecl>(FD))
      return fail(), 0;
    arguments(S, FD, llvm::ArrayRef(CE->getArgs(), CE->getNumArgs()));
    return fresh();
  }

  Val construct(State& S, const CXXConstructExpr* CCE) {
    arguments(S, CCE->getConstructor(),
              llvm::ArrayRef(CCE->getArgs(), CCE->getNumArgs()));
    return fresh();
  }

  //===--- Statements --------------------------------------------------===//

  /// Joins the state of another path, \p O, into \p S.
  void merge(State& S, const State& O) {
    if (O.Returned)
      return;
    if (S.Returned) {
      S = O;
      return;
    }
    if (S.Mems != O.Mems) {
      fail();
      return;
    }
    for (auto& [VD, V] : S.Locals) {
      auto It = O.Locals.find(VD);
      if (It == O.Locals.end() || It->second != V)
        V = fresh();
    }
    for (const auto& [VD, V] : O.Locals)
      if (!S.Locals.count(VD))
        S.Locals[VD] = fresh();
  }

  /// Whether every parameter holds what it held on entry.
  [[nodiscard]] bool asOnEntry(const State& S) const {
    for (const auto& [P, M] : S.Mems)
      if (M.Base != m_Entry.at(P) || !M.Stores.empty())
        return false;
    return true;
  }

  void stmt(State& S, const Stmt* St) {
    if (m_Failed || S.Returned || !St)
      return;
    if (const auto* CS = dyn_cast<CompoundStmt>(St)) {
      for (const Stmt* C : CS->body())
        stmt(S, C);
      return;
    }
    if (isa<NullStmt>(St))
      return;
    if (const auto* DS = dyn_cast<DeclStmt>(St)) {
      for (const Decl* D : DS->decls()) {
        const auto* VD = dyn_cast<VarDecl>(D);
        if (!VD) {
          if (!isa<TypedefNameDecl>(D))
            fail();
          continue;
        }
        if (VD->getType()->isReferenceType() || !VD->hasLocalStorage() ||
            VD->isStaticLocal()) {
          fail();
          return;
        }
        S.Locals[VD] = VD->getInit() ? rvalue(S, VD->getInit()) : fresh();
      }
      return;
    }
    if (const auto* E = dyn_cast<Expr>(St)) {
      rvalue(S, E);
      return;
    }
    if (const auto* RS = dyn_cast<ReturnStmt>(St)) {
      if (RS->getRetValue())
        rvalue(S, RS->getRetValue());
      if (m_Loops || !asOnEntry(S))
        fail();
      S.Returned = true;
      return;
    }
    if (const auto* IS = dyn_cast<IfStmt>(St)) {
      if (IS->getInit() || IS->getConditionVariable()) {
        fail();
        return;
      }
      rvalue(S, IS->getCond());
      State Else = S;
      stmt(S, IS->getThen());
      stmt(Else, IS->getElse());
      merge(S, Else);
      return;
    }
    if (const auto* FS = dyn_cast<ForStmt>(St)) {
      if (FS->getConditionVariable()) {
        fail();
        return;
      }
      stmt(S, FS->getInit());
      loop(S, FS->getCond(), FS->getBody(), FS->getInc());
      return;
    }
    if (const auto* WS = dyn_cast<WhileStmt>(St)) {
      if (WS->getConditionVariable()) {
        fail();
        return;
      }
      loop(S, WS->getCond(), WS->getBody(), /*Inc=*/nullptr);
      return;
    }
    fail();
  }

  //===--- Loops -------------------------------------------------------===//

  /// The locals \p St assigns or declares, and the parameters whose
  /// elements it writes.
  void writes(const Stmt* St, std::set<const VarDecl*>& Locals,
              std::set<const ParmVarDecl*>& Params) {
    if (!St)
      return;
    auto target = [&](const Expr* E) {
      E = E->IgnoreParens();
      if (const auto* DRE = dyn_cast<DeclRefExpr>(E)) {
        if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
          Locals.insert(VD);
      } else if (const ParmVarDecl* P = element(E).first) {
        Params.insert(P);
      }
    };
    if (const auto* BO = dyn_cast<BinaryOperator>(St)) {
      if (BO->isAssignmentOp())
        target(BO->getLHS());
    } else if (const auto* UO = dyn_cast<UnaryOperator>(St)) {
      if (UO->isIncrementDecrementOp())
        target(UO->getSubExpr());
    } else if (const auto* DS = dyn_cast<DeclStmt>(St)) {
      for (const Decl* D : DS->decls())
        if (const auto* VD = dyn_cast<VarDecl>(D))
          Locals.insert(VD);
    } else if (const auto* CE = dyn_cast<CallExpr>(St)) {
      // A local scalar passed by reference may change.
      for (const Expr* Arg : CE->arguments())
        if (const auto* DRE = dyn_cast<DeclRefExpr>(Arg->IgnoreParenImpCasts()))
          if (const auto* VD = dyn_cast<VarDecl>(DRE->getDecl()))
            if (!isa<ParmVarDecl>(VD))
              Locals.insert(VD);
    }
    for (const Stmt* C : St->children())
      writes(C, Locals, Params);
  }

  /// `p[k] = l` in \p St with k and l locals: l == p[k] may hold where the
  /// loop starts an iteration.
  void
  restoringStores(const Stmt* St,
                  std::vector<std::tuple<const ParmVarDecl*, const VarDecl*,
                                         const VarDecl*>>& Out) {
    if (!St)
      return;
    if (const auto* BO = dyn_cast<BinaryOperator>(St))
      if (BO->getOpcode() == BO_Assign) {
        auto [P, Idx] = element(BO->getLHS());
        const auto* K =
            Idx ? dyn_cast<DeclRefExpr>(Idx->IgnoreParenImpCasts()) : nullptr;
        const auto* L =
            dyn_cast<DeclRefExpr>(BO->getRHS()->IgnoreParenImpCasts());
        if (P && K && L && isa<VarDecl>(K->getDecl()) &&
            isa<VarDecl>(L->getDecl()))
          Out.emplace_back(P, cast<VarDecl>(K->getDecl()),
                           cast<VarDecl>(L->getDecl()));
      }
    for (const Stmt* C : St->children())
      restoringStores(C, Out);
  }

  /// A loop: each iteration must leave the parameters it writes as it found
  /// them. Locals it assigns are not known after it.
  void loop(State& S, const Expr* Cond, const Stmt* Body, const Expr* Inc) {
    std::set<const VarDecl*> Assigned;
    std::set<const ParmVarDecl*> Written;
    writes(Cond, Assigned, Written);
    writes(Body, Assigned, Written);
    writes(Inc, Assigned, Written);
    std::vector<std::tuple<const ParmVarDecl*, const VarDecl*, const VarDecl*>>
        Hyps;
    restoringStores(Body, Hyps);
    llvm::erase_if(Hyps, [&](const auto& H) {
      return !Assigned.count(std::get<2>(H)) ||
             !m_Written.count(std::get<0>(H));
    });
    // With the invariants first, then without.
    for (bool WithHyps : {true, false}) {
      if (!WithHyps && Hyps.empty())
        break;
      if (iteration(S, Cond, Body, Inc, Assigned, Written,
                    WithHyps ? Hyps : decltype(Hyps)()))
        return;
      if (m_Failed)
        return;
    }
    fail();
  }

  /// Whether one iteration from where the loop starts one, under \p Hyps,
  /// leaves the parameters as they were and keeps \p Hyps. On success, \p S
  /// is the state after the loop.
  bool
  iteration(State& S, const Expr* Cond, const Stmt* Body, const Expr* Inc,
            const std::set<const VarDecl*>& Assigned,
            const std::set<const ParmVarDecl*>& Written,
            const std::vector<std::tuple<const ParmVarDecl*, const VarDecl*,
                                         const VarDecl*>>& Hyps) {
    State Head = S;
    for (const VarDecl* VD : Assigned)
      Head.Locals[VD] = fresh();
    for (const ParmVarDecl* P : Written)
      Head.Mems[P] = Mem{++m_Epochs, {}};
    for (const auto& [P, K, L] : Hyps)
      Head.Locals[L] = load(Head, P, value(Head, K));
    // The invariants hold on entry.
    for (const auto& [P, K, L] : Hyps) {
      State Entry = S;
      if (value(Entry, L) != load(Entry, P, value(Entry, K)))
        return false;
    }
    State Iter = Head;
    ++m_Loops;
    if (Cond)
      rvalue(Iter, Cond);
    stmt(Iter, Body);
    if (Inc)
      rvalue(Iter, Inc);
    --m_Loops;
    if (m_Failed || Iter.Returned)
      return false;
    // The iteration put back what it wrote, and keeps the invariants.
    for (const ParmVarDecl* P : Written)
      if (!(Iter.Mems[P] == Head.Mems[P]))
        return false;
    for (const auto& [P, K, L] : Hyps)
      if (value(Iter, L) != load(Iter, P, value(Iter, K)))
        return false;
    // After the loop, the parameters are as before it; its locals are not
    // known.
    for (const VarDecl* VD : Assigned)
      S.Locals[VD] = fresh();
    return true;
  }

public:
  explicit Restorer(const FunctionDecl* FD) : m_FD(FD) {}

  std::set<const ParmVarDecl*> run() {
    const Stmt* Body = m_FD->getBody();
    std::set<const VarDecl*> Assigned;
    writes(Body, Assigned, m_Written);
    // Only parameters pointing to elements, a pointer, or a reference to a
    // container with an element accessor, neither to const; a pointer moved
    // would have its elements somewhere else.
    for (const ParmVarDecl* P : m_Written) {
      QualType T = P->getType();
      if (!T->isPointerType() && !T->isReferenceType())
        return {};
      if (T->getPointeeType().isConstQualified() || Assigned.count(P))
        return {};
    }
    if (m_Written.empty())
      return {};
    State S;
    for (const ParmVarDecl* P : m_Written) {
      m_Entry[P] = ++m_Epochs;
      S.Mems[P] = Mem{m_Entry[P], {}};
    }
    stmt(S, Body);
    if (m_Failed || (!S.Returned && !asOnEntry(S)))
      return {};
    return m_Written;
  }
};

} // namespace

bool onlyNamedInPlace(const Stmt* Body, const VarDecl* VD) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
  ParentMap PM(const_cast<Stmt*>(Body));
  bool Ok = true;
  std::function<void(const Stmt*)> Walk = [&](const Stmt* S) {
    if (!S || !Ok)
      return;
    if (const auto* LE = dyn_cast<LambdaExpr>(S))
      for (const LambdaCapture& LC : LE->captures())
        if (LC.capturesVariable() && LC.getCapturedVar() == VD)
          Ok = false;
    const auto* DRE = dyn_cast<DeclRefExpr>(S);
    if (DRE && DRE->getDecl() == VD) {
      // Past array-to-pointer decay and no-op casts.
      const Stmt* Child = DRE;
      const Stmt* P = PM.getParent(Child);
      while (const auto* ICE = dyn_cast_or_null<ImplicitCastExpr>(P)) {
        if (ICE->getCastKind() == CK_LValueToRValue)
          return;
        if (ICE->getCastKind() != CK_NoOp &&
            ICE->getCastKind() != CK_ArrayToPointerDecay)
          break;
        Child = P;
        P = PM.getParent(P);
      }
      while (isa_and_nonnull<ParenExpr>(P)) {
        Child = P;
        P = PM.getParent(P);
      }
      if (const auto* CE = dyn_cast_or_null<CallExpr>(P)) {
        // Indexed, its element read or assigned: `v[i]`.
        if (const auto* OCE = dyn_cast<CXXOperatorCallExpr>(CE))
          if (OCE->getOperator() == OO_Subscript && OCE->getArg(0) == Child) {
            const Stmt* Use = PM.getParentIgnoreParens(OCE);
            const auto* ICE = dyn_cast_or_null<ImplicitCastExpr>(Use);
            const auto* BO = dyn_cast_or_null<BinaryOperator>(Use);
            const auto* UO = dyn_cast_or_null<UnaryOperator>(Use);
            if ((ICE && ICE->getCastKind() == CK_LValueToRValue) ||
                (BO && BO->isAssignmentOp() &&
                 BO->getLHS()->IgnoreParens() == OCE) ||
                (UO && UO->isIncrementDecrementOp()))
              return;
            Ok = false;
            return;
          }
        // Passed to a call: the callee sees it, but keeps nothing of it the
        // layer would not see.
        if (llvm::is_contained(CE->arguments(), Child))
          return;
      }
      // The object of a const method returning a value: `v.size()`.
      if (const auto* ME = dyn_cast_or_null<MemberExpr>(P))
        if (const auto* MD = dyn_cast<CXXMethodDecl>(ME->getMemberDecl()))
          if (MD->isConst() && !MD->getReturnType()->isPointerType() &&
              !MD->getReturnType()->isReferenceType())
            return;
      // Indexed as an array, its element read or assigned.
      if (const auto* ASE = dyn_cast_or_null<ArraySubscriptExpr>(P))
        if (ASE->getBase() == Child) {
          const Stmt* Use = PM.getParentIgnoreParens(ASE);
          const auto* ICE = dyn_cast_or_null<ImplicitCastExpr>(Use);
          const auto* BO = dyn_cast_or_null<BinaryOperator>(Use);
          const auto* UO = dyn_cast_or_null<UnaryOperator>(Use);
          if ((ICE && ICE->getCastKind() == CK_LValueToRValue) ||
              (BO && BO->isAssignmentOp() &&
               BO->getLHS()->IgnoreParens() == ASE) ||
              (UO && UO->isIncrementDecrementOp()))
            return;
        }
      Ok = false;
      return;
    }
    for (const Stmt* C : S->children())
      Walk(C);
  };
  Walk(Body);
  return Ok;
}

std::set<const ParmVarDecl*> restoredParams(const FunctionDecl* FD) {
  const FunctionDecl* Def = FD->getDefinition();
  if (!Def || !Def->hasBody())
    return {};
  return Restorer(Def).run();
}

} // namespace clad
