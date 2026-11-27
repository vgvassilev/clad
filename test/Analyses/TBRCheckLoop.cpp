// RUN: %cladclang %s -I%S/../../include -Xclang -plugin-arg-clad -Xclang -fcheck-tbr -oTBRCheckLoop.out 2>&1 | %filecheck %s
// RUN: ./TBRCheckLoop.out 2>&1 | %filecheck_exec %s

// With -fcheck-tbr the forward sweep records, before each statement, the
// values its reverse reads, and the reverse compares them once it has undone
// the statement. A store TBR leaves out shows as a value the forward sweep
// had changed.

#include "clad/Differentiator/TBRCheck.h"
#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

// y and a[i] are overwritten and read again in reverse: TBR stores both.
double f(double x, double* a, int n) {
  double y = x;
  for (int i = 0; i < n; ++i) {
    a[i] = a[i] * y;
    y = y * x;
  }
  return y * a[n - 1];
}

// The record before `a[i] = a[i] * y;`, and its check after the restore.
// CHECK: clad::tbr_snap(a[i]);
// CHECK: a[i] = clad::pop(_t{{[0-9]+}});
// CHECK: clad::tbr_compare(a[i], "a[i] (line [[@LINE-9]])");

int main() {
  double a[3] = {1, 2, 3}, da[3] = {0, 0, 0}, dx = 0;
  clad::gradient(f, "x, a").execute(1.5, a, 3, &dx, da);
  std::printf("%.4f %zu %zu\n", dx, clad::tbr_check::Violations,
              clad::tbr_check::Checked);
  // CHECK-EXEC-NOT: clad tbr check
  // CHECK-EXEC: 239.2031 0 18
}
