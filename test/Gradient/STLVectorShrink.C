// RUN: %cladclang %s -I%S/../../include -oSTLVectorShrink.out 2>&1 | %filecheck %s
// RUN: ./STLVectorShrink.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s -I%S/../../include -oSTLVectorShrinkWithoutTBR.out
// RUN: ./STLVectorShrinkWithoutTBR.out | %filecheck_exec %s

// The adjoint of an element that pop_back or clear removed starts at zero when
// the reverse sweep puts the element back.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"
#include "../TestUtils.h"

#include <vector>

// y takes the slot x was in.
double fn1(double x, double y) {
  std::vector<double> v;
  v.push_back(x);
  v.pop_back();
  v.push_back(y);
  return v[0];
}

// CHECK: void fn1_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK: {{.*}}class_functions::pop_back_reverse_forw(&v, &_d_v);
// CHECK: {{.*}}class_functions::pop_back_pullback(&v, &_d_v);

// Nothing is added after the call.
double fn2(double x, double y) {
  std::vector<double> v;
  v.push_back(x);
  v.push_back(y);
  double s = v[0] * v[1];
  v.pop_back();
  return s;
}

double fn3(double x, double y) {
  std::vector<double> v;
  double r = 0;
  for (int i = 0; i < 3; ++i) {
    v.push_back(x * i);
    r += v[0] * y;
    v.pop_back();
  }
  return r;
}

// A stack: both operands are popped and the result is pushed.
double fn4(double x, double y) {
  std::vector<double> v;
  v.push_back(x);
  v.push_back(y);
  double b = v[1];
  v.pop_back();
  double a = v[0];
  v.pop_back();
  v.push_back(a * b);
  return v[0];
}

// The vector grows past the capacity it had at the call.
double fn5(double x, double y) {
  std::vector<double> v;
  v.push_back(x);
  v.pop_back();
  for (int i = 0; i < 5; ++i)
    v.push_back(y);
  return v[0] + v[4];
}

double fn6(double x, double y) {
  std::vector<double> v;
  v.push_back(x);
  v.clear();
  v.push_back(y);
  return v[0];
}

// CHECK: void fn6_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK: {{.*}}class_functions::clear_reverse_forw(&v, &_d_v);
// CHECK: {{.*}}class_functions::clear_pullback(&v, &_d_v);

// The elements are used before the call, and there are fewer after it.
double fn7(double x, double y) {
  std::vector<double> v;
  double r = 0;
  for (int i = 0; i < 2; ++i) {
    v.push_back(x);
    v.push_back(y);
    r += v[0] * v[1];
    v.clear();
  }
  v.push_back(y);
  return r + v[0];
}

int main() {
  double d_i, d_j;
  INIT_GRADIENT(fn1);
  INIT_GRADIENT(fn2);
  INIT_GRADIENT(fn3);
  INIT_GRADIENT(fn4);
  INIT_GRADIENT(fn5);
  INIT_GRADIENT(fn6);
  INIT_GRADIENT(fn7);

  TEST_GRADIENT(fn1, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {0.00, 1.00}
  TEST_GRADIENT(fn2, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {5.00, 3.00}
  TEST_GRADIENT(fn3, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {15.00, 9.00}
  TEST_GRADIENT(fn4, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {5.00, 3.00}
  TEST_GRADIENT(fn5, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {0.00, 2.00}
  TEST_GRADIENT(fn6, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {0.00, 1.00}
  TEST_GRADIENT(fn7, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {10.00, 7.00}
}
