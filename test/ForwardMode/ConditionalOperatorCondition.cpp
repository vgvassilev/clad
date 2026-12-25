// RUN: %cladclang %s -I%S/../../include -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double f_mulassign_gt0(double x) {
  return (x *= 2) > 0 ? x * x : 0;
}

// CHECK: double f_mulassign_gt0_darg0(double x) {
// CHECK-NEXT: double _d_x = 1;
// CHECK-NEXT: bool _t0 = ((_d_x = _d_x * 2) , (x *= 2)) > 0;
// CHECK-NEXT: return _t0 ? _d_x * x + x * _d_x : 0;
// CHECK-NEXT: }

double f_assign_gt0(double x) {
  return (x = x * x) > 0 ? x : 0;
}

// CHECK: double f_assign_gt0_darg0(double x) {
// CHECK-NEXT: double _d_x = 1;
// CHECK-NEXT: bool _t0 = ((_d_x = _d_x * x + x * _d_x) , (x = x * x)) > 0;
// CHECK-NEXT: return _t0 ? _d_x : 0;
// CHECK-NEXT: }

double f_addassign_gt0(double x) {
  return (x += 1) > 0 ? x * x : 0;
}

double f_pure_cond(double x) {
  return x > 0 ? x * x : 0;
}

// CHECK: double f_pure_cond_darg0(double x) {
// CHECK-NEXT: double _d_x = 1;
// CHECK-NEXT: bool _t0 = x > 0;
// CHECK-NEXT: return _t0 ? _d_x * x + x * _d_x : 0;
// CHECK-NEXT: }

double f_nested_cond(double x) {
  return ((x *= 2) > 0 ? x : -x) + 1;
}

double f_bare_mulassign(double x) {
  return (x *= 2) ? x : 0;
}

// CHECK: double f_bare_mulassign_darg0(double x) {
// CHECK-NEXT: double _d_x = 1;
// CHECK-NEXT: double &_t0 = (_d_x = _d_x * 2) , (x *= 2);
// CHECK-NEXT: return _t0 ? _d_x : 0;
// CHECK-NEXT: }

int main() {
  auto dA = clad::differentiate(f_mulassign_gt0, "x");
  printf("A: %.2f\n", dA.execute(3)); // CHECK-EXEC: A: 24.00
  auto dB = clad::differentiate(f_assign_gt0, "x");
  printf("B: %.2f\n", dB.execute(2)); // CHECK-EXEC: B: 4.00
  auto dC = clad::differentiate(f_addassign_gt0, "x");
  printf("C: %.2f\n", dC.execute(2)); // CHECK-EXEC: C: 6.00
  auto dD = clad::differentiate(f_pure_cond, "x");
  printf("D: %.2f\n", dD.execute(2)); // CHECK-EXEC: D: 4.00
  auto dE = clad::differentiate(f_nested_cond, "x");
  printf("E: %.2f\n", dE.execute(3)); // CHECK-EXEC: E: 2.00
  auto dF = clad::differentiate(f_bare_mulassign, "x");
  printf("F: %.2f\n", dF.execute(3)); // CHECK-EXEC: F: 2.00
}
