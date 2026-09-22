// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify 2>&1

// A custom pullback without a custom reverse_forw does not put back what the
// call wrote. An argument that cannot be copied cannot be taped instead, so
// its pullback would see the value after the call.

#include "clad/Differentiator/Differentiator.h"

struct NC {
  double v = 0;
  NC() = default;
  NC(const NC&) = delete;
  NC& operator=(const NC&) = delete;
};

void sq(NC& n) { n.v = n.v * n.v; }

namespace clad {
namespace custom_derivatives {
void sq_pullback(NC& n, NC* d_n) { d_n->v = 2 * n.v * d_n->v; }
} // namespace custom_derivatives
} // namespace clad

double f(double x) {
  NC n;
  n.v = x;
  sq(n); // expected-error {{cannot restore 'NC', which cannot be copied, around a custom pullback without a custom reverse_forw; its gradient would be wrong}}
  return n.v;
}

int main() { clad::gradient(f); }
