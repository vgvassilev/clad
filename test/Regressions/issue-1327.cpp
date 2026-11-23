// RUN: %cladclang -I%S/../../include %s -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double sum(double u, double v) {
  clad::array<double> p = {u, v};
  return p[0] + p[1];
}

double product(double u, double v) {
  clad::array<double> p = {u, v, u};
  return p[0] * p[1] * p[2];
}

double loop(double u, double v) {
  double s = 0;
  for (int i = 0; i < 3; ++i) {
    clad::array<double> p = {u * i, v};
    s += p[0] * p[1];
  }
  return s;
}

float single(float u, float v) {
  clad::array<float> p = {u, v, u};
  return p[0] * p[1] + p[2];
}

double constant(double u, double v) {
  clad::array<double> c = {1.0, 2.0};
  return c[0] * u + c[1] * v;
}

double copy(double u, double v) {
  clad::array<double> p = {u, v};
  clad::array<double> q = p;
  return q[0] + 2 * q[1];
}

// CHECK: void sum_grad(double u, double v, double *_d_u, double *_d_v) {
// CHECK-NEXT:     clad::array<double> p = {u, v};
// CHECK-NEXT:     clad::array<double> _d_p = {0., 0.};
// CHECK:     clad::array<double> _r0 = {{2U|2UL|2ULL}};
// CHECK-NEXT:     clad::custom_derivatives::class_functions::constructor_pullback({u, v}, &_d_p, &_r0);
// CHECK-NEXT:     *_d_u += _r0[0];
// CHECK-NEXT:     *_d_v += _r0[1];
// CHECK-NEXT: }
// CHECK-NEXT: }

// CHECK: void loop_grad(double u, double v, double *_d_u, double *_d_v) {
// CHECK:     for (i = 0; i < 3; ++i) {
// CHECK-NEXT:         clad::push(_t1, std::move(_d_p));
// CHECK-NEXT:         clad::push(_t2, std::move(p)) , p = {u * i, v};
// CHECK-NEXT:         _d_p = {0., 0.};
// CHECK:     for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
// CHECK:         clad::array<double> _r0 = {{2U|2UL|2ULL}};
// CHECK-NEXT:         clad::custom_derivatives::class_functions::constructor_pullback({u * i, v}, &_d_p, &_r0);
// CHECK-NEXT:         *_d_u += _r0[0] * i;
// CHECK-NEXT:         _d_i += u * _r0[0];
// CHECK-NEXT:         *_d_v += _r0[1];

// CHECK: void copy_grad(double u, double v, double *_d_u, double *_d_v) {
// CHECK-NEXT:     clad::array<double> p = {u, v};
// CHECK-NEXT:     clad::array<double> _d_p = {0., 0.};
// CHECK-NEXT:     clad::ValueAndAdjoint<clad::array<double>, clad::array<double> > _t0 = clad::custom_derivatives::class_functions::constructor_reverse_forw(clad::Tag<clad::array<double> >(), p, _d_p);
// CHECK-NEXT:     clad::array<double> q = _t0.value;
// CHECK-NEXT:     clad::array<double> _d_q = _t0.adjoint;
// CHECK:     clad::constructor_pullback(p, &_d_q, &_d_p);

int main() {
  double du = 0, dv = 0;
  clad::gradient(sum).execute(3, 5, &du, &dv);
  printf("%.2f %.2f\n", du, dv); // CHECK-EXEC: 1.00 1.00

  du = dv = 0;
  clad::gradient(product).execute(3, 5, &du, &dv);
  printf("%.2f %.2f\n", du, dv); // CHECK-EXEC: 30.00 9.00

  du = dv = 0;
  clad::gradient(loop).execute(3, 5, &du, &dv);
  printf("%.2f %.2f\n", du, dv); // CHECK-EXEC: 15.00 9.00

  float fu = 0, fv = 0;
  clad::gradient(single).execute(3, 5, &fu, &fv);
  printf("%.2f %.2f\n", fu, fv); // CHECK-EXEC: 6.00 3.00

  du = dv = 0;
  clad::gradient(constant).execute(3, 5, &du, &dv);
  printf("%.2f %.2f\n", du, dv); // CHECK-EXEC: 1.00 2.00

  du = dv = 0;
  clad::gradient(copy).execute(3, 5, &du, &dv);
  printf("%.2f %.2f\n", du, dv); // CHECK-EXEC: 1.00 2.00
}
