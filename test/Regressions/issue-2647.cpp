// RUN: %cladclang -I%S/../../include %s -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// The pullback already adds the seed to the adjoint referenced by the
// returned const reference so it must not be added a second time.

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

const double& pick(const double& a) { return a; }

double direct(double x) { return pick(x) * 3; }

// CHECK: void direct_grad(double x, double *_d_x) {
// CHECK-NEXT:     clad::ValueAndAdjoint<const double &, double &> _t0 = pick_reverse_forw(x, *_d_x);
// CHECK-NEXT:     pick_pullback(x, 1 * 3, _d_x);
// CHECK-NEXT: }

const double& first(const double& a, const double& b) { return a; }

double twoArgs(double x, double y) { return first(x, y) * y; }

struct S {
  double v;
  const double& get(double k) const { return v; }
};

double method(double x, double y) {
  S s{x};
  return s.get(y) * 3;
}

// CHECK: void method_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     S _d_s = {0.};
// CHECK-NEXT:     S s{x};
// CHECK-NEXT:     clad::ValueAndAdjoint<const double &, double &> _t0 = get_reverse_forw(&s, y, &_d_s, 0.);
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         get_pullback(&s, y, 1 * 3, &_d_s, &_r0);
// CHECK-NEXT:         *_d_y += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += _d_s.v;
// CHECK-NEXT: }

double inLoop(double x) {
  double s = 0;
  for (int i = 0; i < 3; ++i)
    s += pick(x) * x;
  return s;
}

double bound(double x) {
  const double& r = pick(x);
  return r * 3;
}

int main() {
  double dx = 0, dy = 0;
  clad::gradient(direct).execute(2, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 3.00

  dx = 0;
  clad::gradient(twoArgs).execute(2, 5, &dx, &dy);
  printf("%.2f %.2f\n", dx, dy); // CHECK-EXEC: 5.00 2.00

  dx = 0, dy = 0;
  clad::gradient(method).execute(2, 5, &dx, &dy);
  printf("%.2f %.2f\n", dx, dy); // CHECK-EXEC: 3.00 0.00

  dx = 0;
  clad::gradient(inLoop).execute(2, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 12.00

  dx = 0;
  clad::gradient(bound).execute(2, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 3.00
}
