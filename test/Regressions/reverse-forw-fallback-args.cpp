// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify

#include "clad/Differentiator/Differentiator.h"

struct Holder {
  const double a;
};

// Returning a const reference triggers a reverse_forw call, while passing a
// const member's lvalue causes Sema to reject binding the non-const adjoint
// reference parameter. Falling back to recreating the primal call must not
// leave reverse_forw arguments attached to CallArgs.
const double& pick(const double& v) { return v; }

double f(double x) {
  Holder h{x};
  // expected-error@* {{cannot initialize a parameter of type 'double *' with an rvalue of type 'const double *'}}
  // expected-error@* {{binding reference of type 'double' to value of type 'const double' drops 'const' qualifier}}
  // expected-note@* 2{{passing argument to parameter '_d_v' here}}
  // expected-note@+1 {{in the code clad generated for this statement}}
  double y = pick(h.a);
  return y;
}

struct Pair {
  double a, b;
};

const double& pickPair(const Pair& p) { return p.a; }

double g(double x) { return pickPair(Pair{x, 1.0}); }

int main() {
  // expected-note@+1 {{in the derivative of 'f' requested here}}
  clad::gradient(f);
  auto dg = clad::gradient(g);
  double dx = 0;
  dg.execute(2.0, &dx);
  return 0;
}
