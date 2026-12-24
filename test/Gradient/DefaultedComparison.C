// RUN: %cladclang -std=c++20 %s -I%S/../../include -o%t -Xclang -verify 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <compare>
#include <cstdio>

// expected-no-diagnostics

struct S {
  double v;
  auto operator<=>(const S&) const = default;
};

double f(double x) {
  S a{x}, b{1.0};
  return (a < b) ? x : x * 2;
}

// CHECK-LABEL: void f_grad(double x, double *_d_x) {
// CHECK-NEXT:     S _d_a = {0.}, _d_b = {0.};
// CHECK-NEXT:     S a{x}, b{1.};
// CHECK-NEXT:     bool _cond0 = a < b;
// CHECK-NEXT:     if (_cond0)
// CHECK-NEXT:         *_d_x += 1.;
// CHECK-NEXT:     else
// CHECK-NEXT:         *_d_x += 1. * 2;
// CHECK-NEXT:     *_d_x += _d_a.v;
// CHECK-NEXT: }

struct T {
  double v;
  T(double d) : v(d) {}
  auto operator<=>(const T&) const = default;
};

double reversed(double x) {
  T a(x);
  return (2.0 < a) ? x : x * 2;
}

struct E {
  double v;
  bool operator==(const E& o) const { return v == o.v; }
};

double notEqual(double x) {
  E a{x}, b{1.0};
  return (a != b) ? x * x : x * 5;
}

#define TEST(F, a, b)                                                          \
  {                                                                            \
    auto grad = clad::gradient(F);                                             \
    double da = 0, db = 0;                                                     \
    grad.execute(a, &da);                                                      \
    grad.execute(b, &db);                                                      \
    printf("%.1f %.1f\n", da, db);                                             \
  }

int main() {
  TEST(f, 0.5, 2);      // CHECK-EXEC: 1.0 2.0
  TEST(reversed, 0.5, 3); // CHECK-EXEC: 2.0 1.0
  TEST(notEqual, 3, 1); // CHECK-EXEC: 6.0 5.0
}
