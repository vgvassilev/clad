// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -fdump-analysis=access \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 | %filecheck %s

// The def-use graph the access layer builds: each read with the writes it
// may see, by line:column, and `entry` where it may see the value from
// before the call.

#include "clad/Differentiator/Differentiator.h"

double f(double x, int n) {
  double s = 0;
  double t = x;
  for (int i = 0; i < n; ++i) {
    s += t * x;
    t = s;
    if (s > 10)
      break;
  }
  double y = t;
  y = 2 * y;
  return y + s;
}

// The loop's reads see the writes before it and, from the iteration before,
// the writes in it.
// CHECK-DAG: def-use: f 14:10 t <- 12:3 15:5
// CHECK-DAG: def-use: f 14:5 s <- 11:3 14:5
// CHECK-DAG: def-use: f 13:19 i <- 13:8 13:28
// After the loop: its writes, by the end of the body or the break, and the
// writes before it, which hold when the body does not run.
// CHECK-DAG: def-use: f 19:14 t <- 12:3 15:5
// A write that covers the whole variable kills what was there.
// CHECK-DAG: def-use: f 21:10 y <- 20:3
// CHECK-DAG: def-use: f 12:14 x <- entry

double g(double x, bool c) {
  double r = x;
  if (c)
    r = 2 * x;
  return r;
}

// Either branch's write: the one that ran.
// CHECK-DAG: def-use: g 40:10 r <- 37:3 39:5

int main() {
  clad::gradient(f, "x");
  clad::gradient(g, "x");
}
