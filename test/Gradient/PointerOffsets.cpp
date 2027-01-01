// RUN: %cladclang %s -I%S/../../include -oPointerOffsets.out 2>&1 | %filecheck %s
// RUN: ./PointerOffsets.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr -Xclang -plugin-arg-clad -Xclang -enable-va %s -I%S/../../include -oPointerOffsets.out
// RUN: ./PointerOffsets.out | %filecheck_exec %s

// `*(a + i)` is `a[i]`: the reverse sweep reaches the adjoint of the element
// the forward sweep read, whatever happens to `i` afterwards, and evaluates the
// side effects of the offset once.

#include "clad/Differentiator/Differentiator.h"

// The offset changes after the read.
double changedLater(double x) {
  double a[2] = {x, x * x};
  int i = 1;
  double t = *(a + i);
  i = 0;
  return t;
}

// CHECK: void changedLater_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_a[2] = {0};
// CHECK-NEXT:     double a[2] = {x, x * x};
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 1;
// CHECK-NEXT:     double _d_t = 0.;
// CHECK-NEXT:     double t = *(a + i);
// CHECK-NEXT:     int _t0 = i;
// CHECK-NEXT:     i = 0;
// CHECK-NEXT:     _d_t += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         i = _t0;
// CHECK-NEXT:         _d_i = 0;
// CHECK-NEXT:     }
// CHECK-NEXT:     *(_d_a + i) += _d_t;

// The offset steps as it is read, and the element has a factor.
double postStep(double x) {
  double a[3] = {x, x * x, x * x * x};
  int i = 0;
  double s = *(a + i++);
  s += 10 * *(a + i++);
  return s;
}

// CHECK: void postStep_grad(double x, double *_d_x) {
// CHECK:     double s = *(a + i++);
// CHECK-NEXT:     s += 10 * *(a + i++);
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_s;
// CHECK-NEXT:         i--;
// CHECK-NEXT:         *(_d_a + i) += 10 * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         *(_d_a + i) += _d_s;
// CHECK-NEXT:     }

double preStep(double x) {
  double a[3] = {x, x * x, x * x * x};
  int i = 3;
  double s = *(a + --i);
  s += 10 * *(a + --i);
  return s;
}

// The adjoint pointer takes the offset the pointer does.
double steppedInit(double x) {
  double a[3] = {x, x * x, x * x * x};
  int i = 0;
  double* p = a + i++;
  double t = *p;
  p = a + i++;
  t += 10 * *p;
  return t;
}

// CHECK: void steppedInit_grad(double x, double *_d_x) {
// CHECK:     double *_d_p = _d_a + i;
// CHECK-NEXT:     double *p = a + i++;
// CHECK:     _d_p = _d_a + i;
// CHECK-NEXT:     p = a + i++;

double whileLoop(double x) {
  double a[3] = {x, x * x, x * x * x};
  double s = 0;
  int i = 0;
  while (i < 3) {
    s += *(a + i);
    i++;
  }
  return s;
}

double steppingLoop(double x) {
  double a[3] = {x, x * x, x * x * x};
  double s = 0;
  int i = 0;
  while (i < 3)
    s += *(a + i++);
  return s;
}

double stepsInDenominator(double x) {
  double a[3] = {x, x * x, x * x * x};
  double s = 0;
  int i = 0;
  while (i < 3)
    s += x / *(a + i++);
  return s;
}

// The element is written through the pointer.
double writeElement(double x) {
  double a[2] = {x, x * x};
  int i = 1;
  *(a + i) = 3 * x;
  i = 0;
  return a[1];
}

double offsetFirst(double x) {
  double a[3] = {x, x * x, x * x * x};
  int i = 1;
  double t = *(i + a);
  i = 2;
  return t;
}

double subtracted(double x) {
  double a[3] = {x, x * x, x * x * x};
  int i = 1;
  double t = *(a + 2 - i);
  i = 0;
  return t;
}

double nestedPointers(double x) {
  double m[2][2] = {{x, x * x}, {x * x * x, x}};
  int i = 1, j = 0;
  double t = *(*(m + i) + j);
  i = 0;
  j = 1;
  return t;
}

// The moved pointer is the base of a subscript or of a member access.
double subscriptBase(double x) {
  double a[3] = {x, x * x, x * x * x};
  int i = 0;
  double s = (a + i++)[1];
  s += (a + i)[1];
  i = 5;
  return s;
}

struct Pair {
  double u;
  double v;
};

double memberBase(double x) {
  Pair s[2] = {{x, x * x}, {x * x, x * x * x}};
  int i = 1;
  double t = (s + i)->v + (*(s + i)).u;
  i = 0;
  return t;
}

double pointerParam(const double* p, double x) {
  int i = 1;
  double t = *(p + i);
  i = 0;
  return t * x;
}

#define TEST(F)                                                                \
  {                                                                            \
    auto grad = clad::gradient(F);                                             \
    double dx = 0;                                                             \
    grad.execute(3, &dx);                                                      \
    printf(#F ": %.2f\n", dx);                                                 \
  }

int main() {
  TEST(changedLater);       // CHECK-EXEC: changedLater: 6.00
  TEST(postStep);           // CHECK-EXEC: postStep: 61.00
  TEST(preStep);            // CHECK-EXEC: preStep: 87.00
  TEST(steppedInit);        // CHECK-EXEC: steppedInit: 61.00
  TEST(whileLoop);          // CHECK-EXEC: whileLoop: 34.00
  TEST(steppingLoop);       // CHECK-EXEC: steppingLoop: 34.00
  TEST(stepsInDenominator); // CHECK-EXEC: stepsInDenominator: -0.19
  TEST(writeElement);       // CHECK-EXEC: writeElement: 3.00
  TEST(offsetFirst);        // CHECK-EXEC: offsetFirst: 6.00
  TEST(subtracted);         // CHECK-EXEC: subtracted: 6.00
  TEST(nestedPointers);     // CHECK-EXEC: nestedPointers: 27.00
  TEST(subscriptBase);      // CHECK-EXEC: subscriptBase: 33.00
  TEST(memberBase);         // CHECK-EXEC: memberBase: 33.00

  auto grad = clad::gradient(pointerParam);
  double p[2] = {4, 5};
  double dp[2] = {0, 0};
  double dx = 0;
  grad.execute(p, 2, dp, &dx);
  printf("pointerParam: %.2f %.2f %.2f\n", dp[0], dp[1], dx);
  // CHECK-EXEC: pointerParam: 0.00 2.00 5.00
}
