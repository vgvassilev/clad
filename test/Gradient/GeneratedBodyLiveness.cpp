// RUN: %cladclang %s -I%S/../../include -oGeneratedBodyLiveness.out 2>&1 | %filecheck %s
// RUN: ./GeneratedBodyLiveness.out | %filecheck_exec %s

// The forward sweep leaves out a call nothing reads the results of, in a
// body clad generates after the static walk too: f_darg0's gradient is
// planned when it is derived.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

void cost(const double* x, double t, double* err) {
  double s = 0;
  for (int i = 0; i < 3; i++)
    s += (x[i] - t) * (x[i] - t);
  *err = s;
}

double f(double t, const double* x) {
  double unused, err;
  cost(x, t, &unused);
  cost(x, t, &err);
  return err;
}

double f_darg0(double t, const double* x);

// CHECK: void f_darg0_grad_1(double t, const double *x, double *_d_x) {
// CHECK-NOT: {{^ *}}cost_pushforward(x, t, &unused,
// CHECK: cost_pushforward_pullback(x, t, &err,

int main() {
  double x[3] = {1, 2, 4}, dx[3] = {0, 0, 0};
  clad::differentiate(f, "t");
  clad::gradient(f_darg0, "x").execute(1.5, x, dx);
  printf("%.2f %.2f %.2f\n", dx[0], dx[1], dx[2]); // CHECK-EXEC: -2.00 -2.00 -2.00
}
