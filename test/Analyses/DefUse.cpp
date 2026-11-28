// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -fdump-analysis=access \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 | %filecheck %s
// RUN: %cladclang %s -I%S/../../include -oDefUse.out
// RUN: ./DefUse.out | %filecheck_exec %s

// The def-use graph the access layer builds: each read with the writes it
// may see, by line:column, and `entry` where it may see the value from
// before the call. The check of it runs each read of a checked clone and
// fails one that sees a write the graph does not list for it, or the value
// from before the call where the graph does not allow that.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/AccessCheck.h"

#include <cstdio>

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
// CHECK-DAG: def-use: f 21:10 t <- 19:3 22:5
// CHECK-DAG: def-use: f 21:5 s <- 18:3 21:5
// CHECK-DAG: def-use: f 20:19 i <- 20:8 20:28
// After the loop: its writes, by the end of the body or the break, and the
// writes before it, which hold when the body does not run.
// CHECK-DAG: def-use: f 26:14 t <- 19:3 22:5
// A write that covers the whole variable kills what was there.
// CHECK-DAG: def-use: f 28:10 y <- 27:3
// CHECK-DAG: def-use: f 19:14 x <- entry

double g(double x, bool c) {
  double r = x;
  if (c)
    r = 2 * x;
  return r;
}

// Either branch's write: the one that ran.
// CHECK-DAG: def-use: g 47:10 r <- 44:3 46:5

double sweep(double* p, int n) {
  double s = 0;
  double t = p[0];
  for (int i = 0; i < n; ++i) {
    s += t * p[i];
    t = s;
    if (s > 10)
      break;
  }
  p[0] = s;
  double y = t;
  y = 2 * y;
  return y + s + p[0];
}

void scale(double* p, int n, double k) {
  for (int i = 0; i < n; ++i)
    p[i] *= k;
}

double caller(double* p, int n) {
  double a = p[1];
  scale(p, n, a);
  return p[0] + a;
}

int main() {
  clad::gradient(f, "x");
  clad::gradient(g, "x");
  double v[4] = {1, 2, 3, 4};
  auto c1 = clad::check_access(sweep);
  c1.execute(v, 4);
  auto c2 = clad::check_access(caller);
  c2.execute(v, 4);
  std::printf("checked=%d violations=%zu\n",
              clad::access_check::du::Checked > 0,
              clad::access_check::du::Violations);
  // CHECK-EXEC: checked=1 violations=0
}
