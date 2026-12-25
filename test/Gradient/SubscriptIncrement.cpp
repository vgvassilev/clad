// RUN: %cladclang -I%S/../../include %s -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr -I%S/../../include %s -o %t.notbr
// RUN: %t.notbr | %filecheck_exec %s

// An assignment whose left side steps the index it reads, such as `a[i++] = x`.

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double postInc(double x, double y) {
  double a[2] = {0, 0};
  int i = 0;
  a[i++] = x * y;
  return a[0];
}

// CHECK: void postInc_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     double _d_a[2] = {0};
// CHECK-NEXT:     double a[2] = {0, 0};
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     a[i++] = x * y;
// CHECK-NEXT:     _d_a[0] += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         double _r_d0 = _d_a[i];
// CHECK-NEXT:         _d_a[i] = 0.;
// CHECK-NEXT:         *_d_x += _r_d0 * y;
// CHECK-NEXT:         *_d_y += x * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double preInc(double x, double y) {
  double a[2] = {0, 0};
  int i = 0;
  a[++i] = x * y;
  return a[1];
}

// CHECK: void preInc_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     double _d_a[2] = {0};
// CHECK-NEXT:     double a[2] = {0, 0};
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     a[++i] = x * y;
// CHECK-NEXT:     _d_a[1] += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         double _r_d0 = _d_a[(i + 1)];
// CHECK-NEXT:         _d_a[(i + 1)] = 0.;
// CHECK-NEXT:         *_d_x += _r_d0 * y;
// CHECK-NEXT:         *_d_y += x * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double postDec(double x, double y) {
  double a[2] = {0, 0};
  int i = 1;
  a[i--] = x * y;
  return a[1];
}

double preDec(double x, double y) {
  double a[2] = {0, 0};
  int i = 1;
  a[--i] = x * y;
  return a[0];
}

double twoWrites(double x, double y) {
  double a[2] = {0, 0};
  int i = 0;
  a[i++] = x;
  a[i++] = y;
  return a[0] * a[1];
}

// The right side reads the index before the left side steps it.
double indexOnRight(double x, double y) {
  double w[2] = {2, 5};
  double a[2] = {0, 0};
  int i = 0;
  a[i++] = x * w[1];
  a[i] = y * w[i];
  return a[0] * a[1];
}

double addAssign(double x, double y) {
  double a[2] = {x, y};
  int i = 0;
  a[i++] += x * y;
  return a[0] * a[1];
}

double subAssign(double x, double y) {
  double a[2] = {x, y};
  int i = 0;
  a[i++] -= x * y;
  return a[0] * a[1];
}

double mulAssign(double x, double y) {
  double a[2] = {x, y};
  int i = 0;
  a[i++] *= y;
  return a[0] * a[1];
}

// CHECK: void mulAssign_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     double _d_a[2] = {0};
// CHECK-NEXT:     double a[2] = {x, y};
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double &_ref0 = a[i++];
// CHECK-NEXT:     double _t0 = _ref0;
// CHECK-NEXT:     _ref0 *= y;
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_a[0] += 1 * a[1];
// CHECK-NEXT:         _d_a[1] += a[0] * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         a[i] = _t0;
// CHECK-NEXT:         double _r_d0 = _d_a[i];
// CHECK-NEXT:         _d_a[i] = 0.;
// CHECK-NEXT:         _d_a[i] += _r_d0 * y;
// CHECK-NEXT:         *_d_y += a[i] * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_y += _d_a[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

double divAssign(double x, double y) {
  double a[2] = {x, y};
  int i = 0;
  a[i++] /= y;
  return a[0] * a[1];
}

// The overwritten element is read before the write, so it is restored.
double overwrite(double x, double y) {
  double a[2] = {x, y};
  int i = 0;
  double s = a[0] * a[0];
  a[i++] = y;
  return s * a[0];
}

double loop(double x, double y) {
  double a[3] = {0, 0, 0};
  int i = 0;
  while (i < 3)
    a[i++] = x * y;
  return a[0] + a[1] * a[2];
}

double loopMul(double x, double y) {
  double a[3] = {x, y, x};
  int i = 0;
  for (int k = 0; k < 3; k++)
    a[i++] *= x;
  return a[0] * a[1] * a[2];
}

double valueUsed(double x, double y) {
  double a[2] = {0, 0};
  int i = 0;
  double b = (a[i++] = x * y);
  return a[0] * b;
}

double matrix(double x, double y) {
  double a[2][2] = {{0, 0}, {0, 0}};
  int i = 0, j = 0;
  a[i++][j++] = x;
  a[i][j] = y;
  return a[0][0] * a[1][1];
}

#define TEST(F)                                                                \
  {                                                                            \
    double dx = 0, dy = 0;                                                     \
    clad::gradient(F).execute(3, 4, &dx, &dy);                                 \
    printf("%s %.2f %.2f\n", #F, dx, dy);                                      \
  }

int main() {
  TEST(postInc);      // CHECK-EXEC: postInc 4.00 3.00
  TEST(preInc);       // CHECK-EXEC: preInc 4.00 3.00
  TEST(postDec);      // CHECK-EXEC: postDec 4.00 3.00
  TEST(preDec);       // CHECK-EXEC: preDec 4.00 3.00
  TEST(twoWrites);    // CHECK-EXEC: twoWrites 4.00 3.00
  TEST(indexOnRight); // CHECK-EXEC: indexOnRight 100.00 75.00
  TEST(addAssign);    // CHECK-EXEC: addAssign 20.00 27.00
  TEST(subAssign);    // CHECK-EXEC: subAssign -12.00 -21.00
  TEST(mulAssign);    // CHECK-EXEC: mulAssign 16.00 24.00
  TEST(divAssign);    // CHECK-EXEC: divAssign 1.00 0.00
  TEST(overwrite);    // CHECK-EXEC: overwrite 24.00 9.00
  TEST(loop);         // CHECK-EXEC: loop 100.00 75.00
  TEST(loopMul);      // CHECK-EXEC: loopMul 1620.00 243.00
  TEST(valueUsed);    // CHECK-EXEC: valueUsed 96.00 72.00
  TEST(matrix);       // CHECK-EXEC: matrix 4.00 3.00
}
