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
// CHECK-NEXT:         *_d_C += 2 * 1. * A * C;
// CHECK-NEXT:         *_d_C += 2 * C * 1. * A;
// CHECK-NEXT:         *_d_A += 2 * C * C * 1.;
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

// CHECK: void g_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double unused = 0.;
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; ++i) {
// CHECK-NEXT:         unused = std::log(-x);
// CHECK-NEXT:         s += x * i;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1.;
// CHECK-NEXT:     for (_t0 = 3U; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_x += _d_s * i;
// CHECK-NEXT:             _d_i += x * _d_s;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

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

// CHECK: void h_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_y = 0.;
// CHECK-NEXT:     double y = 0;
// CHECK-NEXT:     double unused = set(x * x, y);
// CHECK-NEXT:     _d_y += 1.;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         set_pullback(x * x, y, 0., &_r0, &_d_y);
// CHECK-NEXT:         *_d_x += _r0 * x;
// CHECK-NEXT:         *_d_x += x * _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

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
