// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=liveness \
// RUN:   -Xclang -plugin-arg-clad -Xclang -fdump-derived-fn \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 | %filecheck %s
// RUN: %cladclang %s -I%S/../../include -oLivenessCapture.out
// RUN: ./LivenessCapture.out | %filecheck_exec %s
// UNSUPPORTED: clang-14, clang-15, clang-16

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

struct S {
  double a, b;
};

void step(S& s, double k) {
  s.a = s.a * s.b;
  s.b = s.b * k;
}

// A lambda that captures s by reference reads it without naming it, when
// it is called after the call: the forward sweep keeps the call.
double captured(double x) {
  S s{x, 2};
  auto peek = [&s]() { return s.a; };
  double r = s.a * x;
  step(s, x);
  return r + peek();
}

// CHECK-NOT: remark: clad runs this
// CHECK: void captured_grad(double x, double *_d_x) {
// CHECK: double r = s.a * x;
// CHECK: {{step|step_reverse_forw}}(s, x

int main() {
  double d = 0;
  clad::gradient(captured).execute(1.5, &d);
  // r + peek() is x * x + 2 * x.
  printf("%.2f\n", d); // CHECK-EXEC: 5.00
}
