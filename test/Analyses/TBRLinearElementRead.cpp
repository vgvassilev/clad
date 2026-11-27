// RUN: %cladclang %s -I%S/../../include -oTBRLinearElementRead.out 2>&1 | %filecheck %s
// RUN: ./TBRLinearElementRead.out | %filecheck_exec %s

// g reads what f writes in k only as a term of a sum, whose reverse needs no
// value of it: nothing keeps the old k, and f's reverse_forw records nothing
// for its caller to put back, as in the reduced form of GradBench ode.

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

// CHECK: void f_reverse_forw(std::size_t n, const double *__restrict x, const double *__restrict y, double *__restrict z, std::size_t _d_n, double *_d_x, double *_d_y, double *__restrict _d_z) {

void g(std::size_t n, const double* __restrict x, double* __restrict out) {
  std::vector<double> k(n);
  for (std::size_t s = 0; s < 3; s++) {
    f(n, x, out, k.data());
    for (std::size_t i = 0; i < n; i++)
      out[i] += k[i];
  }
}

int main() {
  double x[3] = {0.5, 1.5, 2.0}, out[3] = {0, 0, 0}, dout[3] = {0, 0, 1};
  double dx[3] = {0, 0, 0};
  auto grad = clad::gradient(g, "x, out");
  grad.execute(3, x, out, dx, dout);
  printf("%.4f %.4f %.4f\n", dx[0], dx[1], dx[2]); // CHECK-EXEC: 3.0000 1.0000 0.7500
  // Central finite differences of out[2] from zero.
  for (int j = 0; j < 3; j++) {
    double xp[3] = {x[0], x[1], x[2]}, xm[3] = {x[0], x[1], x[2]};
    double op[3] = {0, 0, 0}, om[3] = {0, 0, 0};
    xp[j] += 1e-6;
    xm[j] -= 1e-6;
    g(3, xp, op);
    g(3, xm, om);
    printf("%.4f ", (op[2] - om[2]) / 2e-6);
  }
  printf("\n"); // CHECK-EXEC-NEXT: 3.0000 1.0000 0.7500
}
