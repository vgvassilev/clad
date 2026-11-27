// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=activity \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 \
// RUN:   | %filecheck --check-prefix=CHECK-OFF %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=activity \
// RUN:   -Xclang -plugin-arg-clad -Xclang -fenable-analysis=activity \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 \
// RUN:   | %filecheck --check-prefix=CHECK-ON %s

// The activity analysis leaves out adjoints no derivative asked for. Where
// it does not run on a derivative with a reverse sweep, -Rclad-analysis says
// so, and why.

#include "clad/Differentiator/Differentiator.h"

void cost(const double* x, double t, double* err) {
  double s = 0;
  for (int i = 0; i < 3; i++)
    s += (x[i] - t) * (x[i] - t);
  *err = s;
}

double f(double t, const double* x) {
  double err;
  cost(x, t, &err);
  return err;
}

double f_darg0(double t, const double* x);

void derivatives() {
  clad::gradient(f, "x");
  clad::differentiate(f, "t");
  clad::gradient(f_darg0, "x");
}

// Not asked for: each derivative with a reverse sweep says it is off, the
// pullback of cost, the gradient of f, the pullback of cost_pushforward,
// asked for by the call in the body clad generated for f_darg0, and the
// gradient of f_darg0. A callee's derivative comes before its caller's. No
// pushforward is reported, as every note is matched: it has no adjoints to
// leave out.
// CHECK-OFF: remark: the activity analysis did not run on this derivative
// CHECK-OFF: note: it is off unless asked for (-fenable-analysis=activity)
// CHECK-OFF: note: in the derivative of 'cost' requested here
// CHECK-OFF: remark: the activity analysis did not run on this derivative
// CHECK-OFF: note: it is off unless asked for (-fenable-analysis=activity)
// CHECK-OFF: note: in the derivative of 'f' requested here
// CHECK-OFF: remark: the activity analysis did not run on this derivative
// CHECK-OFF: note: it is off unless asked for (-fenable-analysis=activity)
// CHECK-OFF: <clad generated code>:{{[0-9]+}}:{{[0-9]+}}: note: in the derivative of 'cost_pushforward' requested here
// CHECK-OFF-NEXT: cost_pushforward(x, t, &err, nullptr, _d_t, &_d_err);
// CHECK-OFF: remark: the activity analysis did not run on this derivative
// CHECK-OFF: note: it is off unless asked for (-fenable-analysis=activity)
// CHECK-OFF: note: in the derivative of 'f_darg0' requested here

// Asked for, it runs on the gradient of f and on cost's pullback, which the
// planner sees in the source. It plans the gradient of f_darg0, and the
// pullback of cost_pushforward under it, after it generates f_darg0, and
// runs neither analysis there.
// CHECK-ON-NOT: note: in the derivative of 'f' requested here
// CHECK-ON: remark: the activity analysis did not run on this derivative
// CHECK-ON-NEXT: cost_pushforward_pullback(
// CHECK-ON: note: clad does not yet run it on a derivative it plans after it generates the function it differentiates
// CHECK-ON: note: in the derivative of 'cost_pushforward' requested here
// CHECK-ON: remark: the activity analysis did not run on this derivative
// CHECK-ON-NEXT: void f_darg0_grad_1(
// CHECK-ON: note: clad does not yet run it on a derivative it plans after it generates the function it differentiates
// CHECK-ON: note: in the derivative of 'f_darg0' requested here
// CHECK-ON-NOT: remark:
