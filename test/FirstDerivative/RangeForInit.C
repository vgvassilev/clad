// RUN: %cladclang -std=c++20 %s -I%S/../../include -oRangeForInit.out 2>&1 | %filecheck %s
// RUN: ./RangeForInit.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

double initDeclaration(double x) {
  double result = 0;
  for (double values[] = {x * x, x * x, x * x}; double value : values) {
    result += value;
  }
  return result;
}

// CHECK-LABEL: double initDeclaration_darg0(double x) {
// CHECK:         double _d_values[3] = {
// CHECK-NEXT:    double values[3] = {
// CHECK:         for (; __begin1 != __end1; ++_d___begin1 , ++__begin1) {
// CHECK:             _d_result += _d_value;

double bodyReadsInit(double x) {
  double values[] = {x, 2 * x};
  double result = 0;
  for (double factor = x; double value : values) {
    result += factor * value;
  }
  return result;
}

// CHECK-LABEL: double bodyReadsInit_darg0(double x) {
// CHECK:         double _d_factor = _d_x;
// CHECK-NEXT:    double factor = x;
// CHECK:         double (&_d___range1)[2] = _d_values;
// CHECK:             _d_result += _d_factor * value + factor * _d_value;

double expressionInit(double x) {
  double values[] = {x, 2 * x};
  double factor = 0;
  double result = 0;
  for (factor = x; double value : values) {
    result += factor * value;
  }
  return result;
}

// CHECK-LABEL: double expressionInit_darg0(double x) {
// CHECK:         _d_factor = _d_x;
// CHECK-NEXT:    factor = x;
// CHECK-NEXT:    double (&_d___range1)[2] = _d_values;
// CHECK:             _d_result += _d_factor * value + factor * _d_value;

double nestedRangeFor(double x) {
  double result = 0;
  for (int i = 0; i < 2; ++i)
    for (double values[] = {x, x * x}; double value : values) {
      result += value;
    }
  return result;
}

// CHECK-LABEL: double nestedRangeFor_darg0(double x) {
// CHECK:         for (int i = 0; i < 2; ++i) {
// CHECK-NEXT:        double _d_values[2] = {
// CHECK:             for (; __begin2 != __end2; ++_d___begin2 , ++__begin2) {
// CHECK:                 _d_result += _d_value;

double repeatedInitName(double x) {
  double result = 0;
  for (double values[] = {x, x}; double value : values) {
    result += value;
  }
  for (double values[] = {x * x}; double value : values) {
    result += value;
  }
  return result;
}

// CHECK-LABEL: double repeatedInitName_darg0(double x) {
// CHECK:         {
// CHECK-NEXT:        double _d_values[2] = {
// CHECK:         double _d_values[1] = {

int main() {
  auto d0 = clad::differentiate(initDeclaration, "x");
  std::printf("%.2f\n", d0.execute(2));
  // CHECK-EXEC: 12.00

  auto d1 = clad::differentiate(bodyReadsInit, "x");
  std::printf("%.2f\n", d1.execute(2));
  // CHECK-EXEC-NEXT: 12.00

  auto d2 = clad::differentiate(expressionInit, "x");
  std::printf("%.2f\n", d2.execute(2));
  // CHECK-EXEC-NEXT: 12.00

  auto d3 = clad::differentiate(nestedRangeFor, "x");
  std::printf("%.2f\n", d3.execute(2));
  // CHECK-EXEC-NEXT: 10.00

  auto d4 = clad::differentiate(repeatedInitName, "x");
  std::printf("%.2f\n", d4.execute(2));
  // CHECK-EXEC-NEXT: 6.00
}
