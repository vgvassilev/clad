// RUN: %cladclang %s -I%S/../../include -oTBRConstPointerArg.out 2>&1 | %filecheck %s
// RUN: ./TBRConstPointerArg.out | %filecheck_exec %s

// The pullback of f reads what y points to, through a pointer to const. g
// overwrites it between two calls: TBR keeps the values the first call's
// pullback reads, as in the reduced form of GradBench ode.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"

#include <cstdio>
#include <vector>

void f(std::size_t n, const double* __restrict x, const double* __restrict y,
       double* __restrict z) {
  z[0] = x[0];
  for (std::size_t i = 1; i < n; i++)
    z[i] = x[i] * y[i - 1];
}

void g(std::size_t n, const double* __restrict x, double* __restrict out) {
  std::vector<double> k1(n), k2(n), y(n);
  for (std::size_t i = 0; i < n; i++)
    y[i] = x[i];
  f(n, x, y.data(), k1.data());
  for (std::size_t i = 0; i < n; i++)
    y[i] = x[i] + k1[i];
  f(n, x, y.data(), k2.data());
  for (std::size_t i = 0; i < n; i++)
    out[i] = k2[i];
}

// CHECK: void g_grad_1_2(std::size_t n, const double *__restrict x, double *__restrict out, double *_d_x, double *_d_out) {
// CHECK: f(n, x, _t1.value, _t2.value);
// CHECK: for (i0 = 0; i0 < n; i0++) {
// CHECK-NEXT: clad::push(_t4, y[i0]);
// CHECK-NEXT: y[i0] = x[i0] + k1[i0];

int main() {
  double x[3] = {0.5, 1.5, 2.0}, out[3], dout[3] = {0, 0, 1};
  double dx[3] = {0, 0, 0};
  auto grad = clad::gradient(g, "x, out");
  grad.execute(3, x, out, dx, dout);
  // out[2] = x[2] * (x[1] + x[1] * x[0]).
  printf("%.2f %.2f %.2f\n", dx[0], dx[1], dx[2]); // CHECK-EXEC: 3.00 3.00 2.25
}
