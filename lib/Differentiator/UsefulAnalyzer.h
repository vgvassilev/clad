#ifndef CLAD_DIFFERENTIATOR_USEFULANALYZER_H
#define CLAD_DIFFERENTIATOR_USEFULANALYZER_H

#include "clang/AST/Decl.h"
#include "clang/Analysis/AnalysisDeclContext.h"

#include <set>

namespace clad {

struct DiffRequest;

/// Backward usefulness analysis on the access layer's def-use graph: the
/// variables whose values reach the function's outputs, whole.
/// \ingroup analyses
class UsefulAnalyzer {
  std::set<const clang::VarDecl*>& m_UsefulDecls;
  /// Where to file why a variable is taken to be useful without the graph
  /// showing it; none to file nothing.
  const DiffRequest* m_Request;

public:
  UsefulAnalyzer(clang::AnalysisDeclContext* /*AnalysisDC*/,
                 std::set<const clang::VarDecl*>& Decls,
                 const DiffRequest* Request = nullptr)
      : m_UsefulDecls(Decls), m_Request(Request) {}

  /// Runs useful analysis on FD.
  void Analyze(const clang::FunctionDecl* FD);
};
} // namespace clad
#endif // CLAD_DIFFERENTIATOR_USEFULANALYZER_H
