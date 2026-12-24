// RUN: %cladclang -std=c++20 %s -I%S/../../include -oRangeForInit.out 2>&1 | %filecheck %s
// RUN: ./RangeForInit.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

double initDeclaration(double x) {
  double result = 0;
  for (double values[] = {x * x, x * x, x * x}; double value : values)
    result += value;
  return result;
}

// CHECK-LABEL: void initDeclaration_grad(double x, double *_d_x) {
// CHECK:         clad::move({x * x, x * x, x * x}, values);
// CHECK-NEXT:    double (&__range1)[3] = values;
// CHECK:         for (; __begin1 != __end1; ++__begin1 , ++_d_begin1) {
// CHECK:             *_d_x += _d_values[0] * x;

double bodyReadsInit(double x) {
  double values[] = {x, 2 * x};
  double result = 0;
  for (double factor = x; double value : values)
    result += factor * value;
  return result;
}

// CHECK-LABEL: void bodyReadsInit_grad(double x, double *_d_x) {
// CHECK:         factor = x;
// CHECK-NEXT:    double (&__range1)[2] = values;
// CHECK:                 _d_factor += _d_result * value;
// CHECK:         *_d_x += _d_factor;

double expressionInit(double x) {
  double values[] = {x, 2 * x};
  double factor = 0;
  double result = 0;
  for (factor = x; double value : values)
    result += factor * value;
  return result;
}

// CHECK-LABEL: void expressionInit_grad(double x, double *_d_x) {
// CHECK:         factor = x;
// CHECK-NEXT:    double (&__range1)[2] = values;
// CHECK:             *_d_x += _d_factor;
// CHECK-NEXT:        _d_factor = 0.;

double nestedRangeFor(double x) {
  double result = 0;
  for (int i = 0; i < 2; ++i)
    for (double values[] = {x, x * x}; double value : values)
      result += value;
  return result;
}

// CHECK-LABEL: void nestedRangeFor_grad(double x, double *_d_x) {
// CHECK:         for (i = 0; i < 2; ++i) {
// CHECK:             clad::move({x, x * x}, values);
// CHECK:             for (; __begin2 != __end2; ++__begin2 , ++_d_begin2) {
// CHECK:         for (_t0 = 2{{U|UL|ULL}}; _t0; _t0--) {

double repeatedInitName(double x) {
  double result = 0;
  for (double values[] = {x, x}; double value : values)
    result += value;
  for (double values[] = {x * x}; double value : values)
    result += value;
  return result;
}

// CHECK-LABEL: void repeatedInitName_grad(double x, double *_d_x) {
// CHECK:         double _d_values[2] = {0.};
// CHECK:         double _d_values0[1] = {0.};
// CHECK:         clad::move({x, x}, values);
// CHECK:         clad::move({x * x}, values0);

int main() {
  auto g0 = clad::gradient(initDeclaration);
  double dx0 = 0;
  g0.execute(2, &dx0);
  std::printf("%.2f\n", dx0);
  // CHECK-EXEC: 12.00

  auto g1 = clad::gradient(bodyReadsInit);
  double dx1 = 0;
  g1.execute(2, &dx1);
  std::printf("%.2f\n", dx1);
  // CHECK-EXEC-NEXT: 12.00

  auto g2 = clad::gradient(expressionInit);
  double dx2 = 0;
  g2.execute(2, &dx2);
  std::printf("%.2f\n", dx2);
  // CHECK-EXEC-NEXT: 12.00

  auto g3 = clad::gradient(nestedRangeFor);
  double dx3 = 0;
  g3.execute(2, &dx3);
  std::printf("%.2f\n", dx3);
  // CHECK-EXEC-NEXT: 10.00

  auto g4 = clad::gradient(repeatedInitName);
  double dx4 = 0;
  g4.execute(2, &dx4);
  std::printf("%.2f\n", dx4);
  // CHECK-EXEC-NEXT: 6.00
}
