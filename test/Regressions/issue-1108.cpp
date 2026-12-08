// RUN: %cladclang %s -I%S/../../include -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// A local the function never reads has a zero adjoint. Propagating it through
// an initializer whose derivative is not finite gave 0 * NaN = NaN.

#include "clad/Differentiator/Differentiator.h"
#include <cmath>
#include <cstdio>

double f(double C, double A) {
  double a = std::acos(-C / A); // -C / A is outside [-1, 1] below
  return 2 * C * C * A;
}

// CHECK: void f_grad(double C, double A, double *_d_C, double *_d_A) {
// CHECK-NEXT:     double a = std::acos(-C / A);
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_C += 2 * 1 * A * C;
// CHECK-NEXT:         *_d_C += 2 * C * 1 * A;
// CHECK-NEXT:         *_d_A += 2 * C * C * 1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double g(double x) {
  double s = 0;
  for (int i = 0; i < 3; ++i) {
    double unused = std::log(-x); // NaN for x > 0
    s += x * i;
  }
  return s;
}

double set(double v, double& u) {
  u = v;
  return 0;
}

// The call still writes y, so its pullback is kept for that.
double h(double x) {
  double y = 0;
  double unused = set(x * x, y);
  return y;
}

int main() {
  auto f_grad = clad::gradient(f);
  double dC = 0, dA = 0;
  f_grad.execute(5, 3, &dC, &dA);
  printf("%.2f %.2f\n", dC, dA); // CHECK-EXEC: 60.00 50.00

  auto g_grad = clad::gradient(g);
  double dx = 0;
  g_grad.execute(2, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 3.00

  auto h_grad = clad::gradient(h);
  dx = 0;
  h_grad.execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
}
