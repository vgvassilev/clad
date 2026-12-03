// RUN: %cladclang %s -I%S/../../include -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double f(double x, double y) {
  double p = x * y, q = p * x;
  return q;
}

// CHECK: double f_darg0(double x, double y) {
// CHECK-NEXT: double _d_x = 1;
// CHECK-NEXT: double _d_y = 0;
// CHECK-NEXT: double _d_p = _d_x * y + x * _d_y;
// CHECK-NEXT: double p = x * y;
// CHECK-NEXT: double _d_q = _d_p * x + p * _d_x;
// CHECK-NEXT: double q = p * x;
// CHECK-NEXT: return _d_q;
// CHECK-NEXT: }

// A later declarator's initializer may itself emit statements; they must
// still come after the earlier declarator's pair.
double f_call(double x) {
  auto l = [](double v) { return v * 2; };
  double i = x, j = l(i);
  return j;
}

// CHECK: double f_call_darg0(double x) {
// CHECK-NEXT: double _d_x = 1;
// CHECK: auto l =
// CHECK: double _d_i = _d_x;
// CHECK-NEXT: double i = x;
// CHECK: _t0 = l.operator_call_pushforward(i, _d_i);
// CHECK-NEXT: double _d_j = _t0.pushforward;
// CHECK-NEXT: double j = _t0.value;
// CHECK-NEXT: return _d_j;
// CHECK-NEXT: }

// for-init and if-init declarations have the same ordering requirement.
double f_loops(double x) {
  double s = 0;
  for (double i = x, j = i * 2; i < x + 2; i += 1)
    s += j;
  if (double a = x * 2, b = a + 1; b > 0)
    s += b;
  return s;
}

// CHECK: double f_loops_darg0(double x) {
// CHECK-NEXT: double _d_x = 1;
// CHECK-NEXT: double _d_s = 0;
// CHECK-NEXT: double s = 0;
// CHECK: double _d_i = _d_x;
// CHECK-NEXT: double i = x;
// CHECK-NEXT: double _d_j = _d_i * 2;
// CHECK-NEXT: for (double j = i * 2;
// CHECK: double _d_a = _d_x * 2;
// CHECK-NEXT: double a = x * 2;
// CHECK-NEXT: double _d_b = _d_a + 0;
// CHECK-NEXT: if (double b = a + 1;
// CHECK: return _d_s;
// CHECK-NEXT: }

// Mixed value and pointer declarators where the pointer takes the address of
// the earlier declarator.
double f_ptr(double x) {
  double a = x, *p = &a;
  return *p * x;
}

// CHECK: double f_ptr_darg0(double x) {
// CHECK-NEXT: double _d_x = 1;
// CHECK-NEXT: double _d_a = _d_x;
// CHECK-NEXT: double a = x;
// CHECK-NEXT: double *_d_p = &_d_a;
// CHECK-NEXT: double *p = &a;
// CHECK-NEXT: return *_d_p * x + *p * _d_x;
// CHECK-NEXT: }

int main() {
  auto d = clad::differentiate(f, "x");
  printf("Result is = %.2f\n", d.execute(2, 3)); // CHECK-EXEC: Result is = 12.00
  auto dc = clad::differentiate(f_call, "x");
  printf("Call is = %.2f\n", dc.execute(3));    // CHECK-EXEC: Call is = 2.00
  auto dl = clad::differentiate(f_loops, "x");
  printf("Loops is = %.2f\n", dl.execute(1));   // CHECK-EXEC: Loops is = 6.00
  auto dp = clad::differentiate(f_ptr, "x");
  printf("Ptr is = %.2f\n", dp.execute(3));     // CHECK-EXEC: Ptr is = 6.00
}
