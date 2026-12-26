// std::min, std::max and std::clamp return a `const T&`, so in vector mode the
// tangents of their arguments and of their result are `const clad::array<T>&`,
// of another type than the values. Their pushforwards must be found all the
// same, both in vector mode and in the vectorized jacobian.
// RUN: %cladclang -std=c++17 %s -I%S/../../include -oVectorModeMinMax.out 2>&1 | %filecheck %s
// RUN: ./VectorModeMinMax.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

#include <algorithm>
#include <cstdio>

double maxOf(double x, double y) { return std::max(x, y); }
// CHECK: void maxOf_dvec(double x, double y, double *_d_x, double *_d_y) {
// CHECK: clad::ValueAndPushforward<double, clad::array<double> > _t0 = clad::custom_derivatives::std::max_pushforward(x, y, _d_vector_x, _d_vector_y);
// CHECK-NEXT: {
// CHECK-NEXT:     clad::array<double> _d_vector_return(_t0.pushforward);

double minOf(double x, double y) { return std::min(x, y); }

double clampOf(double x, double y) { return std::clamp(x, y, 5.0); }

// The result is used in a larger expression, and in another call.
double nested(double x, double y) {
  double m = std::max(x * x, y);
  return y * std::min(m, x * y);
}

void jac(double x, double y, double* out) {
  out[0] = std::max(x, y);
  out[1] = std::min(x, y) * x;
  out[2] = std::clamp(x, y, 5.0);
}

#define TEST(F, X, Y)                                                          \
  {                                                                            \
    auto d = clad::differentiate<clad::opts::vector_mode>(F, "x,y");           \
    double dx = -1, dy = -1;                                                   \
    d.execute(X, Y, &dx, &dy);                                                 \
    printf("{%.2f, %.2f}\n", dx, dy);                                          \
  }

int main() {
  TEST(maxOf, 3, 2); // CHECK-EXEC: {1.00, 0.00}
  TEST(maxOf, 2, 3); // CHECK-EXEC-NEXT: {0.00, 1.00}
  TEST(minOf, 3, 2); // CHECK-EXEC-NEXT: {0.00, 1.00}
  TEST(minOf, 2, 3); // CHECK-EXEC-NEXT: {1.00, 0.00}

  TEST(clampOf, 3, 2); // CHECK-EXEC-NEXT: {1.00, 0.00}
  TEST(clampOf, 1, 2); // CHECK-EXEC-NEXT: {0.00, 1.00}
  TEST(clampOf, 6, 2); // CHECK-EXEC-NEXT: {0.00, 0.00}

  // m = x * x = 9 and x * y = 6: x * y * y, {y * y, 2 * x * y}.
  TEST(nested, 3, 2); // CHECK-EXEC-NEXT: {4.00, 12.00}
  // m = x * x = 4 and x * y = 6: x * x * y, {2 * x * y, x * x}.
  TEST(nested, 2, 3); // CHECK-EXEC-NEXT: {12.00, 4.00}

  auto j = clad::jacobian(jac);
  double out[3] = {0};
  clad::matrix<double> dOut(3, 5);
  j.execute(3, 2, out, &dOut);
  for (int i = 0; i < 3; ++i)
    printf("{%.2f, %.2f}\n", dOut[i][0], dOut[i][1]);
  // CHECK-EXEC-NEXT: {1.00, 0.00}
  // min(x, y) * x = x * y: {y, x}.
  // CHECK-EXEC-NEXT: {2.00, 3.00}
  // CHECK-EXEC-NEXT: {1.00, 0.00}
}
