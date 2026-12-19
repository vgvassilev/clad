// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify

#include "clad/Differentiator/Differentiator.h"

struct Pair {
  double a, b;
};

// Returning a const reference triggers a reverse_forw call, while passing a
// temporary Pair{x, 1.0} causes Sema to reject binding the non-const adjoint
// reference parameter. Falling back to recreating the primal call must not
// leave reverse_forw arguments attached to CallArgs.
const double& pick(const Pair& p) { return p.a; }

double f(double x) {
  // expected-error@* {{non-const lvalue reference to type 'Pair' cannot bind to an initializer list temporary}}
  // expected-note@* {{passing argument to parameter '_d_p' here}}
  // expected-note@+1 {{in the code clad generated for this statement}}
  return pick(Pair{x, 1.0});
}

int main() {
  // expected-note@+1 {{in the derivative of 'f' requested here}}
  auto df = clad::gradient(f);
  double dx = 0;
  df.execute(2.0, &dx);
  return 0;
}
