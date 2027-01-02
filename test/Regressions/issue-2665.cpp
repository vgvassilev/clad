// RUN: %cladclang %s -I%S/../../include -oissue-2665.out 2>&1 | %filecheck %s
// RUN: ./issue-2665.out | %filecheck_exec %s

// A floating-point value converted to an integer is truncated: the integer is
// constant wherever it has a derivative, however the conversion is spelled.

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double assigned(double u) {
  int i = 0;
  i = u;
  return i * u;
}

// CHECK: double assigned_darg0(double u) {
// CHECK-NEXT:   double _d_u = 1;
// CHECK-NEXT:   int _d_i = 0;
// CHECK-NEXT:   int i = 0;
// CHECK-NEXT:   _d_i = 0;
// CHECK-NEXT:   i = u;
// CHECK-NEXT:   return _d_i * u + i * _d_u;
// CHECK-NEXT: }

double initialized(double u) {
  int i = u;
  return u - i;
}

double toBool(double u) {
  bool b = u;
  return b * u;
}

double explicitCasts(double u) {
  return (int)u * u + int(u) * u + static_cast<int>(u) * u;
}

double scale(int n, double x) { return n * x; }
double passed(double u) { return scale(u, u); }

// The conversion back to an integer is not a cast in the AST.
double compound(double u) {
  int i = 1;
  i += u;
  i *= u;
  return i * u;
}

// What the operand changes is kept: `r` still has a tangent.
double sideEffect(double u) {
  double r = u;
  int i = (r = r * r);
  return i + r;
}

// CHECK: double sideEffect_darg0(double u) {
// CHECK-NEXT:   double _d_u = 1;
// CHECK-NEXT:   double _d_r = _d_u;
// CHECK-NEXT:   double r = u;
// CHECK-NEXT:   int _d_i = ((void)(_d_r = _d_r * r + r * _d_r) , 0);
// CHECK-NEXT:   int i = (r = r * r);
// CHECK-NEXT:   return _d_i + _d_r;
// CHECK-NEXT: }

// So it is where the conversion is to a bool, as in a condition.
double inCondition(double u) {
  double r = 0, s = 0;
  bool b = (r = u * u) && !(s = 3 * u);
  return b + r + s;
}

#define TEST(F)                                                                \
  {                                                                            \
    double v = 0;                                                              \
    clad::differentiate<clad::opts::vector_mode>(F).execute(2.5, &v);          \
    printf("%.2f %.2f\n", clad::differentiate(F, "u").execute(2.5), v);        \
  }

int main() {
  TEST(assigned);      // CHECK-EXEC: 2.00 2.00
  TEST(initialized);   // CHECK-EXEC-NEXT: 1.00 1.00
  TEST(toBool);        // CHECK-EXEC-NEXT: 1.00 1.00
  TEST(explicitCasts); // CHECK-EXEC-NEXT: 6.00 6.00
  TEST(passed);        // CHECK-EXEC-NEXT: 2.00 2.00
  TEST(compound);      // CHECK-EXEC-NEXT: 7.00 7.00
  TEST(sideEffect);    // CHECK-EXEC-NEXT: 5.00 5.00
  TEST(inCondition);   // CHECK-EXEC-NEXT: 8.00 8.00
}
