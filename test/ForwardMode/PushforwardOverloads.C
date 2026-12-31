// RUN: %cladclang %s -I%S/../../include -o %t -Xclang -verify 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s
// RUN: %cladclang %s -I%S/../../include -DMISMATCH -fsyntax-only -Xclang -verify=bad
// expected-no-diagnostics

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

namespace model {
template <class T> double scale(double x, T n) { return x * x * n; }
}

namespace clad::custom_derivatives::model {
template <class T>
ValueAndPushforward<double, double> scale_pushforward(double x, T n, double dx,
                                                      T dn) {
  return {x * x * n, 2 * x * dx * n + x * x * dn};
}

#ifdef MISMATCH
using V = ValueAndPushforward<double, double>;
ValueAndPushforward<V, V> scale_pushforward_pushforward( // bad-note {{expected 'double' but has 'int'}}
    double, int, double, int, double, int, double, int) {
  return {{0., 0.}, {0., 71.}};
}
// bad-error@* {{user-defined derivative for 'scale_pushforward<double>' was provided but not used}}
#endif
}

// Generate the int overload before planning the second derivative of scaled.
double slope(double x) {
  return clad::custom_derivatives::model::scale_pushforward(x, 3, 1., 0)
      .pushforward;
}
double scaled(double x, double n) { return model::scale(x, n); }

int main() {
  auto a = clad::differentiate(slope, 0);
  auto b = clad::differentiate<2>(scaled, 0);
  std::printf("%.2f %.2f\n", a.execute(4.), b.execute(2., 1.25));
  // CHECK-EXEC: 6.00 2.50
}

// CHECK-LABEL: scale_pushforward_pushforward(double x, int n,
// CHECK-LABEL: double slope_darg0(double x)
// CHECK: model::scale_pushforward_pushforward(x, 3,
// CHECK-LABEL: scale_pushforward_pushforward(double x, double n,
// CHECK-LABEL: double scaled_d2arg0(double x, double n)
// CHECK: model::scale_pushforward_pushforward(x, n,
