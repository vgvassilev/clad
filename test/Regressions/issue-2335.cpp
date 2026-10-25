// RUN: %cladclang -std=c++17 -I%S/../../include %s -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double b_asinh(double x) { return __builtin_asinh(x); }
double b_erf(double x) { return __builtin_erf(x); }
double b_exp2(double x) { return __builtin_exp2(x); }
double b_expm1(double x) { return __builtin_expm1(x); }
double b_log1p(double x) { return __builtin_log1p(x); }
double b_lgamma(double x) { return __builtin_lgamma(x); }
double b_floor(double x) { return __builtin_floor(x); }
double b_fma(double x, double y, double z) { return __builtin_fma(x, y, z); }

// CHECK: void b_asinh_dvec(
// CHECK: void b_erf_dvec(
// CHECK: void b_exp2_dvec(
// CHECK: void b_expm1_dvec(
// CHECK: void b_log1p_dvec(
// CHECK: void b_lgamma_dvec(
// CHECK: double b_floor_darg0(
// CHECK: double b_fma_darg0(

int main() {
  double dx = 0, dy = 0, dz = 0;

  clad::differentiate<clad::opts::vector_mode>(b_asinh).execute(0.0, &dx);
  printf("asinh: %.2f\n", dx); // CHECK-EXEC: asinh: 1.00

  dx = 0;
  clad::differentiate<clad::opts::vector_mode>(b_erf).execute(0.0, &dx);
  printf("erf: %.2f\n", dx); // CHECK-EXEC: erf: 1.13

  dx = 0;
  clad::differentiate<clad::opts::vector_mode>(b_exp2).execute(0.0, &dx);
  printf("exp2: %.2f\n", dx); // CHECK-EXEC: exp2: 0.69

  dx = 0;
  clad::differentiate<clad::opts::vector_mode>(b_expm1).execute(0.0, &dx);
  printf("expm1: %.2f\n", dx); // CHECK-EXEC: expm1: 1.00

  dx = 0;
  clad::differentiate<clad::opts::vector_mode>(b_log1p).execute(0.0, &dx);
  printf("log1p: %.2f\n", dx); // CHECK-EXEC: log1p: 1.00

  dx = 0;
  clad::differentiate<clad::opts::vector_mode>(b_lgamma).execute(1.0, &dx);
  printf("lgamma: %.2f\n", dx); // CHECK-EXEC: lgamma: -0.58

  printf("floor: %.2f\n", clad::differentiate(b_floor, "x").execute(1.5)); // CHECK-EXEC: floor: 0.00

  printf("fma: %.2f\n", clad::differentiate(b_fma, "x").execute(2.0, 3.0, 4.0)); // CHECK-EXEC: fma: 3.00
}
