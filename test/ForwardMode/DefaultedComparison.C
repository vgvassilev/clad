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

// CHECK-LABEL: double f_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     S _d_a{_d_x};
// CHECK-NEXT:     S a{x};
// CHECK-NEXT:     S _d_b{0.};
// CHECK-NEXT:     S b{1.};
// CHECK-NEXT:     bool _t0 = (a < b);
// CHECK-NEXT:     return _t0 ? _d_x : _d_x * 2;
// CHECK-NEXT: }

double g(double x) {
  S a{x}, b{1.0};
  bool c = a < b;
  return c ? x : x * 2;
}

// CHECK-LABEL: double g_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     S _d_a{_d_x};
// CHECK-NEXT:     S a{x};
// CHECK-NEXT:     S _d_b{0.};
// CHECK-NEXT:     S b{1.};
// CHECK-NEXT:     bool _d_c = false;
// CHECK-NEXT:     bool c = a < b;
// CHECK-NEXT:     return c ? _d_x : _d_x * 2;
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

int main() {
  auto df = clad::differentiate(f, "x");
  printf("%.1f %.1f\n", df.execute(0.5), df.execute(2)); // CHECK-EXEC: 1.0 2.0
  auto dg = clad::differentiate(g, "x");
  printf("%.1f %.1f\n", dg.execute(0.5), dg.execute(2)); // CHECK-EXEC: 1.0 2.0
  auto dr = clad::differentiate(reversed, "x");
  printf("%.1f %.1f\n", dr.execute(0.5), dr.execute(3)); // CHECK-EXEC: 2.0 1.0
  auto dn = clad::differentiate(notEqual, "x");
  printf("%.1f %.1f\n", dn.execute(3), dn.execute(1)); // CHECK-EXEC: 6.0 5.0
}
