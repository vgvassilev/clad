// RUN: %cladclang %s -I%S/../../include -oConditionReadParams.out 2>&1 | %filecheck %s
// RUN: ./ConditionReadParams.out | %filecheck_exec %s

// step's pullback evaluates the condition on mode again as it replays step,
// to take the same path: it reads the object, which step writes, so the
// caller puts the object back before the pullback runs. Without that the
// replay sees mode == 1 and takes the other branch.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

struct C {
  int mode;
  // The object is read only in the condition.
  void step(double& out, double x) {
    if (mode == 0)
      out = 2 * x;
    else
      out = 3 * x;
    mode = 1;
  }
};

double f(double x) {
  C c{0};
  double o = 0;
  c.step(o, x);
  return 2 * o;
}

// CHECK: void f_grad(double x, double *_d_x) {
// CHECK: step_reverse_forw(&c, o, x, &_d_c, _d_o, 0., _tracker0);
// CHECK: _tracker0.restore();
// CHECK-NEXT: double _r0 = 0.;
// CHECK-NEXT: step_pullback(&c, o, x, &_d_c, &_d_o, &_r0);

int main() {
  double dx = 0;
  clad::gradient(f).execute(5, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 4.00
}
