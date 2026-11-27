//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang-based Automatic Differentiator
//
// -fcheck-tbr: an external source of the reverse-mode visitor that checks, at
// run time, the stores TBR decided on.
//------------------------------------------------------------------------------

#ifndef CLAD_DIFFERENTIATOR_TBRCHECKHANDLER_H
#define CLAD_DIFFERENTIATOR_TBRCHECKHANDLER_H

#include "clad/Differentiator/ExternalRMVSource.h"

#include <cstddef>
#include <vector>

namespace clad {
class ReverseModeVisitor;

/// For each statement S with no statements inside it, collects the primal
/// values the reverse of S reads. The forward sweep records them just before
/// S runs (clad::tbr_snap), and the reverse checks them once the reverse of S
/// is done (clad::tbr_compare). The reverse of S has to see the memory S saw: a
/// value TBR did not store and something overwrote, or a wrong restore, is a
/// mismatch, reported at the read.
class TBRCheckHandler : public ExternalRMVSource {
  ReverseModeVisitor* m_RMV = nullptr;
  /// For each statement being differentiated, innermost last, where its
  /// forward code starts in the enclosing forward block: a statement such as
  /// `(t *= x) *= y` is emitted in parts, and its records go before all of
  /// them.
  std::vector<std::size_t> m_ForwardStart;

public:
  void InitialiseRMV(ReverseModeVisitor& RMV) override { m_RMV = &RMV; }
  void ForgetRMV() override { m_RMV = nullptr; }
  void ActOnStartOfDifferentiateSingleStmt() override;
  void ActBeforeFinalizingDifferentiateSingleStmt(const direction& d) override;
};
} // namespace clad

#endif // CLAD_DIFFERENTIATOR_TBRCHECKHANDLER_H
