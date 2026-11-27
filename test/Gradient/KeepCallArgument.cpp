// RUN: %cladclang %s -I%S/../../include -oKeepCallArgument.out 2>&1 | %filecheck %s
// RUN: ./KeepCallArgument.out | %filecheck_exec %s

// The pullback of a call takes its arguments' values again in the reverse
// sweep. An argument that is a call of a function that loops, as dist here,
// is kept from the forward sweep rather than called once more. A getter is
// called again: cheaper than a kept number.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"

#include <algorithm>
#include <cstdio>

double dist(const double* a, int n) {
  double s = 0;
  for (int i = 0; i < n; i++)
    s += a[i] * a[i];
  return s;
}

struct Pt {
  double v;
  double get() const { return v; }
};

double f(const double* x) {
  Pt p{x[0]};
  return std::min(10.0, dist(x, 2)) + std::min(10.0, p.get());
}

// CHECK: void f_grad(const double *x, double *_d_x) {
// CHECK: double _t0 = dist(x, 2);
// CHECK-NOT: dist(x, 2)
// CHECK: std::min_pullback(10., _t0,
// CHECK: dist_pullback(x, 2,
// CHECK: std::min_pullback(10., p.get(),

int main() {
  double x[2] = {1, 2}, dx[2] = {0, 0};
  clad::gradient(f, "x").execute(x, dx);
  // f = x0^2 + x1^2 + x0: (3, 4).
  printf("%.2f %.2f\n", dx[0], dx[1]); // CHECK-EXEC: 3.00 4.00
}
