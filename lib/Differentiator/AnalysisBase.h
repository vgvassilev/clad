#ifndef CLAD_DIFFERENTIATOR_ANALYSISBASE_H
#define CLAD_DIFFERENTIATOR_ANALYSISBASE_H

#include "clang/AST/Decl.h"
#include "clang/AST/Expr.h"
#include "clang/Analysis/AnalysisDeclContext.h"
#include "clang/Analysis/CFG.h"

#include <set>

namespace clad {

/// What the analyses that walk a function's CFG share: the function and its
/// analysis context, and the queue of blocks still to visit. What each
/// analysis knows of memory comes from the access layer.
class AnalysisBase {
protected:
  clang::AnalysisDeclContext* m_AnalysisDC;
  /// The blocks still to visit, by ID.
  std::set<unsigned> m_CFGQueue;
  /// The block being visited.
  unsigned m_CurBlockID{};
  const clang::FunctionDecl* m_Function = nullptr;

  static clang::CFGBlock* getCFGBlockByID(clang::AnalysisDeclContext* ADC,
                                          unsigned ID);
  explicit AnalysisBase(clang::AnalysisDeclContext* AnalysisDC)
      : m_AnalysisDC(AnalysisDC) {}

  /// The variables \p E names, its indices aside, and null for `this`.
  static void getDependencySet(const clang::Expr* E,
                               std::set<const clang::VarDecl*>& vars);
};

} // namespace clad
#endif // CLAD_DIFFERENTIATOR_ANALYSISBASE_H
