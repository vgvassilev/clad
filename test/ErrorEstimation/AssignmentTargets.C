// RUN: %cladclang %s -I%S/../../include -oAssignmentTargets.out 2>&1 | %filecheck %s
// RUN: ./AssignmentTargets.out | %filecheck_exec %s

// An assignment to something other than a variable or an element of an array
// variable, such as a[i][j], *p or s.v, has an error like any other.

#include "clad/Differentiator/Differentiator.h"

#include <cmath>
#include <cstdio>

namespace clad {
double getErrorVal(double dx, double x, const char* name) {
  return std::abs(dx * x);
}
} // namespace clad

double element(double x) {
  double a[2][2] = {};
  a[0][1] = x * x;
  return a[0][1];
}

// CHECK: void element_grad(double x, double *_d_x, double &_final_error) {
// CHECK-NEXT:     double _ret_value0 = 0.;
// CHECK-NEXT:     double _d_a[2][2] = {};
// CHECK-NEXT:     double a[2][2] = {};
// CHECK-NEXT:     double _t0 = a[0][1];
// CHECK-NEXT:     a[0][1] = x * x;
// CHECK-NEXT:     _ret_value0 = a[0][1];
// CHECK-NEXT:     _d_a[0][1] += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         _final_error += clad::getErrorVal(_d_a[0][1], a[0][1], "a");
// CHECK-NEXT:         a[0][1] = _t0;
// CHECK-NEXT:         double _r_d0 = _d_a[0][1];
// CHECK-NEXT:         _d_a[0][1] = 0.;
// CHECK-NEXT:         *_d_x += _r_d0 * x;
// CHECK-NEXT:         *_d_x += x * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     _final_error += clad::getErrorVal(*_d_x, x, "x");
// CHECK-NEXT:     _final_error += clad::getErrorVal(1., _ret_value0, "return_expr");
// CHECK-NEXT: }

double deref(double* p) {
  *p = *p * 2;
  return *p;
}

// CHECK: void deref_grad(double *p, double *_d_p, double &_final_error) {
// CHECK-NEXT:     double _ret_value0 = 0.;
// CHECK-NEXT:     double _t0 = *p;
// CHECK-NEXT:     *p = *p * 2;
// CHECK-NEXT:     _ret_value0 = *p;
// CHECK-NEXT:     *_d_p += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         _final_error += clad::getErrorVal(*_d_p, *p, "p");
// CHECK-NEXT:         *p = _t0;
// CHECK-NEXT:         double _r_d0 = *_d_p;
// CHECK-NEXT:         *_d_p = 0.;
// CHECK-NEXT:         *_d_p += _r_d0 * 2;
// CHECK-NEXT:     }
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     for (; i <= {{0U|0UL|0ULL}}; i++)
// CHECK-NEXT:         _final_error += clad::getErrorVal(_d_p[i], p[i], "p");
// CHECK-NEXT:     _final_error += clad::getErrorVal(1., _ret_value0, "return_expr");
// CHECK-NEXT: }

struct S {
  double v;
};

double member(double x) {
  S s;
  s.v = x * x;
  return s.v;
}

// CHECK: void member_grad(double x, double *_d_x, double &_final_error) {
// CHECK-NEXT:     double _ret_value0 = 0.;
// CHECK-NEXT:     S _d_s = {0.};
// CHECK-NEXT:     S s;
// CHECK-NEXT:     double _t0 = s.v;
// CHECK-NEXT:     s.v = x * x;
// CHECK-NEXT:     _ret_value0 = s.v;
// CHECK-NEXT:     _d_s.v += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         _final_error += clad::getErrorVal(_d_s.v, s.v, "v");
// CHECK-NEXT:         s.v = _t0;
// CHECK-NEXT:         double _r_d0 = _d_s.v;
// CHECK-NEXT:         _d_s.v = 0.;
// CHECK-NEXT:         *_d_x += _r_d0 * x;
// CHECK-NEXT:         *_d_x += x * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     _final_error += clad::getErrorVal(*_d_x, x, "x");
// CHECK-NEXT:     _final_error += clad::getErrorVal(1., _ret_value0, "return_expr");
// CHECK-NEXT: }

// Only the assignment to *(q + 1) has an error: n[0][1] is an integer and q is
// a pointer.
double notFloat(double x) {
  int n[1][2] = {};
  double a[3] = {};
  double* q = a;
  n[0][1] = 1 + 1;
  q = q + 1;
  *(q + 1) = x * n[0][1];
  return a[2];
}

// CHECK: void notFloat_grad(double x, double *_d_x, double &_final_error) {
// CHECK-NOT: getErrorVal
// CHECK: _final_error += clad::getErrorVal(*(_d_q + 1), *(q + 1), "assign_expr");
// CHECK-NOT: getErrorVal
// CHECK: _final_error += clad::getErrorVal(*_d_x, x, "x");
// CHECK-NEXT: }

int main() {
  double dx = 0, error = 0;
  auto elementError = clad::estimate_error(element);
  elementError.execute(3, &dx, error);
  printf("%.2f %.2f\n", dx, error); // CHECK-EXEC: 6.00 36.00

  double p = 3, dp = 0;
  error = 0;
  auto derefError = clad::estimate_error(deref);
  derefError.execute(&p, &dp, error);
  printf("%.2f %.2f\n", dp, error); // CHECK-EXEC-NEXT: 2.00 18.00

  dx = error = 0;
  auto memberError = clad::estimate_error(member);
  memberError.execute(3, &dx, error);
  printf("%.2f %.2f\n", dx, error); // CHECK-EXEC-NEXT: 6.00 36.00

  dx = error = 0;
  auto notFloatError = clad::estimate_error(notFloat);
  notFloatError.execute(3, &dx, error);
  printf("%.2f %.2f\n", dx, error); // CHECK-EXEC-NEXT: 2.00 12.00
}
