// RUN: %cladclang %s -I%S/../../include -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// A variable of the user's keeps its name in the derivative, also when it
// starts with an underscore; only clad's own temporaries are numbered (#958).

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double fn(double x) {
  double __b = x;
  return __b;
}

// CHECK: double fn_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1.;
// CHECK-NEXT:     double _d___b = _d_x;
// CHECK-NEXT:     double __b = x;
// CHECK-NEXT:     return _d___b;
// CHECK-NEXT: }

// CHECK: void fn_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_b = 0.;
// CHECK-NEXT:     double __b = x;
// CHECK-NEXT:     _d_b += 1.;
// CHECK-NEXT:     *_d_x += _d_b;
// CHECK-NEXT: }

// The user's _t0 and clad's loop counter must not collide.
double cube(double x) {
  double _t0 = x;
  for (int _i = 0; _i < 2; ++_i)
    _t0 *= x;
  return _t0;
}

int main() {
  auto d = clad::differentiate(fn, "x");
  printf("%.2f\n", d.execute(3.)); // CHECK-EXEC: 1.00

  double dx = 0;
  clad::gradient(fn).execute(3., &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 1.00

  printf("%.2f\n", clad::differentiate(cube, "x").execute(2.)); // CHECK-EXEC: 12.00

  dx = 0;
  clad::gradient(cube).execute(2., &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 12.00
}
