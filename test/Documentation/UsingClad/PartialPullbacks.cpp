// RUN: %cladclang %s -I%S/../../../include -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_prints %s

// docs-begin-partial-pullbacks
#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double product(const double& x, const double& y) { return x * y; }

namespace clad::custom_derivatives {
void product_pullback(const double&, const double& y, double seed,
                      double* dx, clad::no_adjoint) {
  *dx += y * seed;
}
void product_pullback(const double& x, const double&, double seed,
                      clad::no_adjoint, double* dy) {
  *dy += x * seed;
}
} // namespace clad::custom_derivatives

double f(double x) {
  double fixed = 3;
  return product(x, fixed) + product(fixed, x);
}

int main() {
  auto grad = clad::gradient<clad::opts::enable_va>(f);
  double dx = 0;
  grad.execute(2, &dx);
  std::printf("df/dx = %g\n", dx); // prints: df/dx = 6
}
// docs-end-partial-pullbacks

// CHECK-DAG: clad::custom_derivatives::product_pullback(x, fixed, 1, _d_x, clad::no_adjoint());
// CHECK-DAG: clad::custom_derivatives::product_pullback(fixed, x, 1, clad::no_adjoint(), _d_x);
