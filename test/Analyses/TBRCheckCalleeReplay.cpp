// RUN: %cladclang %s -I%S/../../include -Xclang -plugin-arg-clad -Xclang -fcheck-tbr -oTBRCheckCalleeReplay.out 2>&1 | %filecheck %s
// RUN: ./TBRCheckCalleeReplay.out 2>&1 | %filecheck_exec %s

// What -fcheck-tbr reports for a store the gradient is missing. skip's
// pullback replays `i += 2` on the caller's loop index, which the caller puts
// back before the pullback but not after it, so the next iteration of the
// reverse loop reads out[i] at the wrong index: with x = 1.5 the gradient is
// 111 where it should be 135 (as with -disable-tbr), and the check reports
// the read of i that sees the changed value. The test expects the right
// gradient and no report, and fails until TBR restores i after the pullback.
// XFAIL: *

#include "clad/Differentiator/TBRCheck.h"
#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

void skip(int& i) { i += 2; }

void viaCallee(double* out) {
  for (int i = 0; i < 4; i++) {
    skip(i);
    out[i] = out[i] * out[i];
  }
}

double f(double x) {
  double a[8] = {x, 2 * x, 3 * x, 4 * x, 5 * x, 6 * x, 7 * x, 8 * x};
  viaCallee(a);
  return a[2] + a[5];
}

int main() {
  double dx = 0;
  clad::gradient(f).execute(1.5, &dx);
  std::printf("%.4f %zu\n", dx, clad::tbr_check::Violations);
  // CHECK-EXEC-NOT: clad tbr check
  // CHECK-EXEC: 135.0000 0
}
