//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang-based Automatic Differentiator
//
// Builds the checked clone clad::check_access runs: the function itself, with
// each load and store reported to the runtime in AccessCheck.h.
//------------------------------------------------------------------------------

#ifndef CLAD_DIFFERENTIATOR_ACCESSCHECKVISITOR_H
#define CLAD_DIFFERENTIATOR_ACCESSCHECKVISITOR_H

#include "clad/Differentiator/VisitorBase.h"

#include "clang/AST/Type.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/StringRef.h"

#include <map>
#include <tuple>

namespace clang {
class Expr;
class FunctionDecl;
class ParmVarDecl;
class Stmt;
class VarDecl;
} // namespace clang

namespace clad {
struct AccessSummary;
/// Builds `f_access_check`, a copy of a free function `f` with the same
/// signature and the same results. Its body registers a frame holding f's
/// access summary and where each of its locations is, reports every load
/// and store, registers each local for its scope, and calls the checked
/// clones of the functions the user's code defines.
/// \ingroup visitors
/// Whether a checked clone of \p FD can be built: a function, not a method,
/// with a body clad can clone, outside system headers. The planner plans one
/// for each such callee of a checked clone, and the clone calls it.
bool isCheckableCallee(const clang::FunctionDecl* FD,
                       const clang::SourceManager& SM);

class AccessCheckVisitor : public VisitorBase {
  /// The clone's frame variable.
  clang::VarDecl* m_Frame = nullptr;
  /// The location id of each local of the clone that the summary names.
  llvm::DenseMap<const clang::VarDecl*, unsigned> m_LocalIds;
  /// The id the frame gives each location it registers, keyed by the
  /// location's kind, variable and whether it is a container's elements.
  std::map<std::tuple<int, const clang::VarDecl*, bool>, unsigned> m_Ids;
  /// The summary of the function being cloned.
  const AccessSummary* m_Sum = nullptr;
  /// The original variable of each of the clone's.
  llvm::DenseMap<const clang::VarDecl*, clang::VarDecl*> m_Vars;
  /// The original node of each node of the clone.
  llvm::DenseMap<const clang::Stmt*, const clang::Stmt*> m_Orig;
  /// The def-use graph's nodes, by the original expression they are
  /// attributed to: the definition site of its writes, and the id of its
  /// reads.
  llvm::DenseMap<const clang::Stmt*, int> m_DefSites;
  llvm::DenseMap<const clang::Stmt*, int> m_UseIds;
  /// Wraps the hooked access \p W of the clone's \p E for the def-use check.
  clang::Expr* hookDefUse(llvm::StringRef Hook, clang::Expr* E, clang::Expr* W);

public:
  AccessCheckVisitor(DerivativeBuilder& Builder, const DiffRequest& Request)
      : VisitorBase(Builder, Request) {}
  ~AccessCheckVisitor() override = default;
  AccessCheckVisitor(const AccessCheckVisitor&) = delete;
  AccessCheckVisitor& operator=(const AccessCheckVisitor&) = delete;
  AccessCheckVisitor(AccessCheckVisitor&&) = delete;
  AccessCheckVisitor& operator=(AccessCheckVisitor&&) = delete;

  DerivativeAndOverload Derive() override;

private:
  /// Declares the frame and describes the summary of \p Def to it, with
  /// \p Map taking the original's variables to the clone's.
  void
  emitFrame(const clang::FunctionDecl* Def,
            const llvm::DenseMap<const clang::VarDecl*, clang::VarDecl*>& Map);
  /// Rewrites \p S in place, returning what replaces it: loads, stores and
  /// read-modify-writes reported, locals registered, calls redirected.
  clang::Stmt* instrument(clang::Stmt* S);
  /// Pairs each node of clone \p C with its original \p O, as long as the
  /// two have the same shape.
  void pairNodes(const clang::Stmt* O, clang::Stmt* C);
  /// \p Hook ("rd", "wr" or "rw") applied to \p E, a node of the clone.
  /// Where the analysis resolved E to one location the frame knows, the
  /// variant that also checks the access lands there.
  clang::Expr* hookAccess(llvm::StringRef Hook, clang::Expr* E);
  /// The registration of local \p VD of the clone for its scope, or null.
  clang::Stmt* guardFor(clang::VarDecl* VD);
  /// A call to clad::access_check::\p Name.
  clang::Expr* hook(llvm::StringRef Name,
                    llvm::MutableArrayRef<clang::Expr*> Args);
  /// The type clad::access_check::\p Name.
  clang::QualType runtimeType(llvm::StringRef Name);
  /// The checked clone of \p FD, if the user's code defines it.
  clang::FunctionDecl* checkedCallee(const clang::FunctionDecl* FD);
  clang::Expr* intLit(long long V);
  clang::Expr* sizeLit(clang::QualType T);
  /// The size of one element of an object of type \p T: of its first
  /// dimension for an array, of the whole object otherwise.
  clang::Expr* elemSizeLit(clang::QualType T);
};
} // namespace clad

#endif // CLAD_DIFFERENTIATOR_ACCESSCHECKVISITOR_H
