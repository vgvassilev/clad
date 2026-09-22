// RUN: %cladclang %s -I%S/../../include -oNonCopyableRefArg.out 2>&1 | %filecheck %s
// RUN: ./NonCopyableRefArg.out | %filecheck_exec %s

// An object that cannot be copied, passed by reference to a function that
// writes it, cannot be taped by value at the call.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"

#include <cstdio>
#include <functional>

struct NC {
  double v = 0;
  NC() = default;
  NC(const NC&) = delete;
  NC& operator=(const NC&) = delete;
};

void sq(NC& n) { n.v = n.v * n.v; }

double once(double x) {
  NC n;
  n.v = x;
  sq(n);
  return n.v;
}

// The callee's reverse_forw records what it writes in a restore_tracker, which
// puts it back around the pullback instead.
// CHECK: void once_grad(double x, double *_d_x) {
// CHECK-NOT: NC _t
// CHECK: sq_reverse_forw(n, _d_n, _tracker0);
// CHECK: _tracker0.restore();
// CHECK-NEXT: sq_pullback(n, &_d_n);
// CHECK-NEXT: _tracker0.restore();

double twice(double x) {
  NC n;
  n.v = x;
  sq(n);
  sq(n);
  return n.v;
}

double after(double x) {
  NC n;
  n.v = x;
  double y = n.v * n.v;
  sq(n);
  return y * n.v;
}

void scale(NC& n, double x) { n.v = n.v * x; }

// std::ref has a custom reverse_forw, which writes nothing.
double through_ref(double x) {
  NC n;
  n.v = x;
  std::reference_wrapper<NC> r = std::ref(n);
  scale(r, x);
  return n.v;
}

int main() {
  double dx = 0;
  auto d_once = clad::gradient(once);
  d_once.execute(3, &dx);
  printf("once: %.4f\n", dx); // CHECK-EXEC: once: 6.0000

  dx = 0;
  auto d_twice = clad::gradient(twice);
  d_twice.execute(3, &dx);
  printf("twice: %.4f\n", dx); // CHECK-EXEC: twice: 108.0000

  dx = 0;
  auto d_after = clad::gradient(after);
  d_after.execute(3, &dx);
  printf("after: %.4f\n", dx); // CHECK-EXEC: after: 108.0000

  dx = 0;
  auto d_through_ref = clad::gradient(through_ref);
  d_through_ref.execute(3, &dx);
  printf("through_ref: %.4f\n", dx); // CHECK-EXEC: through_ref: 6.0000
}
