//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang Automatic Differentiator
//----------------------------------------------------------------------------//

#ifndef CLAD_DIFFERENTIATOR_RESTOREANALYSIS_H
#define CLAD_DIFFERENTIATOR_RESTOREANALYSIS_H

#include <set>

namespace clang {
class FunctionDecl;
class ParmVarDecl;
class Stmt;
class VarDecl;
} // namespace clang

namespace clad {

/// The parameters of \p FD, pointers or references to containers with an
/// element accessor, whose elements \p FD writes and puts back before it
/// returns: on every return, each element holds what it held on entry, as
/// det_of_minor puts back the rows and columns it takes out. Empty when
/// \p FD writes no such parameter, or when it cannot be shown to put back
/// every one it writes.
///
/// The proof follows the values symbolically: what an element is loaded
/// from, through what locals it travels, and where it is stored back. A
/// loop must leave the parameters as it found them, each iteration; an
/// invariant tying a local to an element, `Cj == c[Cj1]`, is tried where an
/// iteration stores the local back to the element. It assumes what the
/// parameters point to does not overlap, which the caller has to make sure
/// of, and that a call of \p FD itself, given the same parameters in the
/// same places, puts them back too. It gives up on anything else that
/// writes memory other than the function's locals.
std::set<const clang::ParmVarDecl*>
restoredParams(const clang::FunctionDecl* FD);

/// Whether \p Body names the local \p VD only to index it, its element read
/// or assigned, to call a const method returning a value on it, or to pass
/// it to a call: no pointer or reference to it, or to one of its elements,
/// is kept anywhere, so a callee reaches it only through its argument.
bool onlyNamedInPlace(const clang::Stmt* Body, const clang::VarDecl* VD);

} // namespace clad

#endif // CLAD_DIFFERENTIATOR_RESTOREANALYSIS_H
