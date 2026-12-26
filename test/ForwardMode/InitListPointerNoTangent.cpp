// RUN: %cladclang %s -I%S/../../include -oInitListPointerNoTangent.out 2>&1 \
// RUN:   | %filecheck %s
// RUN: ./InitListPointerNoTangent.out | %filecheck_exec %s

// A pointer that has no tangent, such as a const pointer parameter, derives to
// no expression. An initializer list of such pointers has no tangent either,
// and neither does the array it initializes; reads through it derive to zero.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

double f(double x, const double* a) {
  const double* ptrs[1] = {a};
  return x * *ptrs[0];
}

// CHECK: double f_darg0(double x, const double *a) {
// CHECK-NEXT: double _d_x = 1;
// CHECK-NEXT: const double *ptrs[1] = {a};
// CHECK-NEXT: return _d_x * *ptrs[0];
// CHECK-NEXT: }

double g(double x, const double* a) {
  const double* ptrs[2] = {a + 1, a};
  return x * *ptrs[0] + x * ptrs[1][0] * x;
}

// CHECK: double g_darg0(double x, const double *a) {
// CHECK-NEXT: double _d_x = 1;
// CHECK-NEXT: const double *ptrs[2] = {a + 1, a};
// CHECK-NEXT: double _t0 = x * ptrs[1][0];
// CHECK-NEXT: return _d_x * *ptrs[0] + (_d_x * ptrs[1][0]) * x + _t0 * _d_x;
// CHECK-NEXT: }

// Pointers that do have a tangent keep it.
double h(double x) {
  double y = x * x;
  double* ptrs[2] = {&x, &y};
  return *ptrs[0] * *ptrs[1];
}

// CHECK: double h_darg0(double x) {
// CHECK: double *_d_ptrs[2] = {&_d_x, &_d_y};
// CHECK: double *ptrs[2] = {&x, &y};

int main() {
  double a[2] = {3, 4};
  auto df = clad::differentiate(f, "x");
  printf("%.2f\n", df.execute(2, a)); // CHECK-EXEC: 3.00
  auto dg = clad::differentiate(g, "x");
  printf("%.2f\n", dg.execute(2, a)); // CHECK-EXEC: 16.00
  auto dh = clad::differentiate(h, "x");
  printf("%.2f\n", dh.execute(2)); // CHECK-EXEC: 12.00
}
