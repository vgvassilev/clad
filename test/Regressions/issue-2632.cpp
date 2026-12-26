// RUN: %cladclang -I%S/../../include %s -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// a for loop whose body is `;` gets an empty block as its derived body rather than none

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double emptyBody(double x) {
  double r = x;
  int i;
  for (i = 0; i < 3; i++);
  return r * x;
}

// CHECK: double emptyBody_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1.;
// CHECK-NEXT:     double _d_r = _d_x;
// CHECK-NEXT:     double r = x;
// CHECK-NEXT:     int _d_i;
// CHECK-NEXT:     int i;
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_i = 0;
// CHECK-NEXT:         for (i = 0; i < 3; i++) {
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return _d_r * x + r * _d_x;
// CHECK-NEXT: }

double nestedEmptyBody(double x) {
  double r = x;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < i; j++);
  return r * x * x;
}

// CHECK: double nestedEmptyBody_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1.;
// CHECK-NEXT:     double _d_r = _d_x;
// CHECK-NEXT:     double r = x;
// CHECK-NEXT:     {
// CHECK-NEXT:         int _d_i = 0;
// CHECK-NEXT:         for (int i = 0; i < 3; i++) {
// CHECK-NEXT:             int _d_j = 0;
// CHECK-NEXT:             for (int j = 0; j < i; j++) {
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     double _t0 = r * x;
// CHECK-NEXT:     return (_d_r * x + r * _d_x) * x + _t0 * _d_x;
// CHECK-NEXT: }

int main() {
  printf("%.2f\n", clad::differentiate(emptyBody, "x").execute(2));       // CHECK-EXEC: 4.00
  printf("%.2f\n", clad::differentiate(nestedEmptyBody, "x").execute(2)); // CHECK-EXEC: 12.00
}
