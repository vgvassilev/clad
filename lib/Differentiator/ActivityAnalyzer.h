#ifndef CLAD_DIFFERENTIATOR_ACTIVITYANALYZER_H
#define CLAD_DIFFERENTIATOR_ACTIVITYANALYZER_H

#include "clang/AST/Stmt.h"
#include "clang/Analysis/AnalysisDeclContext.h"

#include "clad/Differentiator/DiffPlanner.h"

#include <set>

/// @file
/// This file provides the varied (activity) analysis: which values of a
/// function depend on the inputs it is differentiated with respect to.

namespace clad {

/// Forward activity analysis on the access layer's def-use graph: what the
/// inputs a request is seeded with reach, through the writes each read
/// feeds and the reads that see each write. It fills the request's varied
/// declarations, its varied expressions, and, in forward mode, which calls
/// need a pushforward.
/// \ingroup analyses
class VariedAnalyzer {
  DiffRequest& m_DiffReq;
  std::set<const clang::Stmt*>& m_ResSet;

public:
  VariedAnalyzer(clang::AnalysisDeclContext* /*AnalysisDC*/,
                 DiffRequest& request, std::set<const clang::Stmt*>& resset)
      : m_DiffReq(request), m_ResSet(resset) {}

  /// Runs the analysis on the request's function.
  void Analyze();
};

} // namespace clad
#endif // CLAD_DIFFERENTIATOR_ACTIVITYANALYZER_H
