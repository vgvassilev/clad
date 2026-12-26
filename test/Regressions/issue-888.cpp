// RUN: %cladclang %s -I%S/../../include -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s -I%S/../../include -o%t
// RUN: %t | %filecheck_exec %s

// A gradient adds to the adjoints the caller passes, also for a parameter the
// function writes, whose adjoint the reverse sweep resets (#888).

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double noWrite(double x) { double y = -x; return y; }

double assign(double x) { x = -x; return x; }

// CHECK: void assign_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:     x = -x;
// CHECK-NEXT:     *_d_x += 1.;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = *_d_x;
// CHECK-NEXT:         *_d_x = 0.;
// CHECK-NEXT:         *_d_x += -_r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT: }

double compound(double x) { x *= x; return x; }

void negate(double& v) { v = -v; }
double byRef(double x) { negate(x); return x; }

double alias(double x) { double& r = x; r = -r; return x; }

double early(double x) {
  if (x > 0) {
    x = -x;
    return x;
  }
  return 2 * x;
}

double loop(double x, int n) {
  for (int i = 0; i < n; ++i)
    x *= 2;
  return x;
}

// A reference parameter's adjoint is the caller's seed, not an accumulator.
void out(double x, double& res) { res = x * x; }

int main() {
  double dx = 0;
  auto g1 = clad::gradient(noWrite);
  g1.execute(1., &dx);
  g1.execute(1., &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: -2.00

  dx = 0;
  auto g2 = clad::gradient(assign);
  g2.execute(1., &dx);
  g2.execute(1., &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: -2.00

  dx = 0;
  auto g3 = clad::gradient(compound);
  g3.execute(3., &dx);
  g3.execute(3., &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 12.00

  dx = 0;
  auto g4 = clad::gradient(byRef);
  g4.execute(1., &dx);
  g4.execute(1., &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: -2.00

  dx = 0;
  auto g5 = clad::gradient(alias);
  g5.execute(1., &dx);
  g5.execute(1., &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: -2.00

  dx = 0;
  auto g6 = clad::gradient(early);
  g6.execute(1., &dx);
  g6.execute(1., &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: -2.00

  dx = 0;
  auto g7 = clad::gradient(loop, "x");
  g7.execute(1., 3, &dx);
  g7.execute(1., 3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 16.00

  dx = 0;
  double res = 0, dres = 1;
  clad::gradient(out).execute(3., res, &dx, &dres);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
}
