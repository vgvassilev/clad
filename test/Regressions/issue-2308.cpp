// RUN: %cladclang -std=c++17 -I%S/../../include %s -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

struct T {
  double x;
};

// Differentiating with respect to a field of the const parameter: seeding
// _d_t.x = 1 must compile and succeed.
double f(const T t) {
  return t.x * t.x;
}

// CHECK: double f_darg0_x(const T t) {
// CHECK: T _d_t
// CHECK: _d_t.x = 1;
// CHECK: return

// Differentiating with respect to a field of a const reference parameter:
// seeding _d_t.x = 1 must compile and succeed.
double f_ref(const T& t) {
  return t.x * t.x;
}

// CHECK: double f_ref_darg0_x(const T &t) {
// CHECK: T _d_t
// CHECK: _d_t.x = 1;
// CHECK: return

struct Point {
  double x;
  double y;
};

double h(const Point p) {
  return p.x * p.x + p.y * p.y;
}

// CHECK: double h_darg0_x(const Point p) {
// CHECK-NOT: const Point _d_p
// CHECK: Point _d_p
// CHECK: _d_p.x = 1;
// CHECK: return

// CHECK: double h_darg0_y(const Point p) {
// CHECK-NOT: const Point _d_p
// CHECK: Point _d_p
// CHECK: _d_p.y = 1;
// CHECK: return

int main() {
  auto d_f = clad::differentiate(f, "t.x");
  printf("Result f: %g\n", d_f.execute(T{4})); // CHECK-EXEC: Result f: 8

  T t4{4};
  auto d_f_ref = clad::differentiate(f_ref, "t.x");
  printf("Result f_ref: %g\n",
         d_f_ref.execute(t4)); // CHECK-EXEC: Result f_ref: 8

  auto d_hx = clad::differentiate(h, "p.x");
  printf("Result hx: %g\n",
         d_hx.execute(Point{3, 4})); // CHECK-EXEC: Result hx: 6

  auto d_hy = clad::differentiate(h, "p.y");
  printf("Result hy: %g\n",
         d_hy.execute(Point{3, 4})); // CHECK-EXEC: Result hy: 8
}
