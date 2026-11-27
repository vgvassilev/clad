// RUN: %cladclang %s -I%S/../../include -oLoopRecomputeCalls.out 2>&1 | %filecheck %s
// RUN: ./LoopRecomputeCalls.out | %filecheck_exec %s

// A loop local whose initializer reads only memory the function leaves
// alone is computed again when the reverse sweep enters an iteration,
// instead of taped. The function may call others: the access layer sees
// that half writes only its own local.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

double half(double v) {
  double t = v / 2;
  return t;
}

double fn(const double* x, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) {
    double y = x[i] * 3;
    s += y * y + half(y);
  }
  return s;
}

// CHECK: void fn_grad_0(const double *x, int n, double *_d_x) {
// CHECK-NOT: clad::push({{.*}}, y)
// CHECK: for (_t0 = {{.*}}; _t0; _t0--) {
// CHECK-NEXT: i--;
// CHECK-NEXT: y = x[i] * 3;

int main() {
  double x[3] = {1, 2, 3}, dx[3] = {0, 0, 0};
  clad::gradient(fn, "x").execute(x, 3, dx);
  // d/dx (9 x^2 + 1.5 x) = 18 x + 1.5
  printf("%.2f %.2f %.2f\n", dx[0], dx[1], dx[2]); // CHECK-EXEC: 19.50 37.50 55.50
}
