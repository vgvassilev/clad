// RUN: %cladclang %s -I%S/../../include -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

extern "C" int printf(const char*, ...);

// An unselected reference can still carry an adjoint across a call.
void store(double x, double& scratch) { scratch = x * x; }
double overwritten(double x, double& scratch) {
  store(x, scratch);
  return scratch;
}

// A parameter marked non-differentiable has no local adjoint to pass.
double multiply(const double& x, const double& y) { return x * y; }
double loss(CLAD_NONDIFFERENTIABLE double x, double y) {
  return multiply(x, y);
}

int main() {
  double scratch = 0, dx = 0;
  clad::gradient(overwritten, "x").execute(3, scratch, &dx);
  printf("overwritten: %.0f\n", dx); // CHECK-EXEC: overwritten: 6
  double dy = 0;
  clad::gradient(loss, "y").execute(3, 2, &dy);
  printf("loss: %.0f\n", dy); // CHECK-EXEC: loss: 3
}

// CHECK-LABEL: void overwritten_grad_0(
// CHECK: store_pullback(x, scratch, &_r{{[0-9]+}}, &_d_scratch);
// CHECK-LABEL: void multiply_pullback(
// CHECK-NOT: double *_d_x
// CHECK-SAME: double *_d_y)
// CHECK-LABEL: void loss_grad_1(
// CHECK-NOT: double _r
// CHECK: multiply_pullback(x, y, 1.,
// CHECK-SAME: _d_y);
