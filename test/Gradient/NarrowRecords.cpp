// RUN: %cladclang %s -I%S/../../include -oNarrowRecords.out 2>&1 | %filecheck %s
// RUN: ./NarrowRecords.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s \
// RUN:   -I%S/../../include -oNarrowRecords.out
// RUN: ./NarrowRecords.out | %filecheck_exec %s

// The reverse sweep passes a pullback zero for a parameter of a number TBR
// found it does not read, and a ValueAndPushforward whose pushforward the
// reverse sweep then does not read is kept without it: what computed it has
// no other use, and the compiler can drop it. Its value alone goes on a tape
// of its own, and the reverse sweep restores the value from there.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"

#include <algorithm>
#include <cstdio>

// The second derivative of a minimum over a loop, as kmeans takes it. The
// pullback of std::min's pushforward reads the values it compares, not their
// pushforwards: it is passed zero for those, and the record of the value the
// loop overwrites keeps only its value. The count is not a literal, so the
// loop records on a tape; the distance comes from a call, as in kmeans,
// so its pushforward is a ValueAndPushforward.
double sq(double a, double b) { return (a - b) * (a - b); }

double closest(double t, const double* x, int n) {
  double c = __builtin_inf();
  for (int j = 0; j < n; j++)
    c = std::min(c, sq(x[j], t));
  return c;
}

// CHECK: void closest_pushforward_pullback(
// CHECK-NOT: clad::tape<clad::ValueAndPushforward<
// CHECK: clad::push({{_t[0-9]+}}, [[V:_t[0-9]+]].value)
// CHECK: min_pushforward_pullback({{.*}}, 0., 0.,
// CHECK: [[V]].value = clad::pop(

double g(double t, const double* x) { return closest(t, x, 3); }
double g_darg0(double t, const double* x);

int main() {
  // d/dt of the minimum is -2 (x[j] - t) at the closest j, here j = 1; its
  // gradient in x is -2 there.
  double x[3] = {3, 1, 2}, gx[3] = {0, 0, 0};
  clad::differentiate(g, "t");
  clad::gradient(g_darg0, "x").execute(0, x, gx);
  printf("%.2f %.2f %.2f\n", gx[0], gx[1], gx[2]); // CHECK-EXEC: 0.00 -2.00 0.00
}
