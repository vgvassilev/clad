// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=loop \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 \
// RUN:   | grep -E "keeps this value on a tape|loop around it|CLAD1007" \
// RUN:   | %filecheck %s

// Clad computes a loop local again in the reverse sweep only where it is
// declared directly in the body of a counted loop whose bounds stay put.
// -Rclad-analysis=loop says which of these a local it keeps on a tape missed.

#include "clad/Differentiator/Differentiator.h"

double g(const double* x, int n) {
  double s = 0;
  int k = n;
  // A while loop is not counted.
  while (k > 0) {
    double a = x[k - 1] * x[k - 1];
    // CHECK: RecomputeReasons.cpp:[[@LINE-1]]:5: remark: clad keeps this value on a tape at every iteration, instead of computing it again in the reverse sweep
    // CHECK: note: the loop around it is not a counted loop whose bounds stay put, so clad cannot tell which iterations ran it
    // CHECK: note: to avoid this, make it a value the reverse sweep computes again (CLAD1007)
    s += a * a;
    k--;
  }
  for (int i = 0; i < n; i++) {
    // In a block of its own, which not every iteration enters.
    if (x[i] > 0) {
      double b = x[i] * 2;
      // CHECK: RecomputeReasons.cpp:[[@LINE-1]]:7: remark: clad keeps this value on a tape at every iteration, instead of computing it again in the reverse sweep
      // CHECK: note: it is not declared directly in the body of the loop around it, so not every iteration runs it
      // CHECK: note: to avoid this, make it a value the reverse sweep computes again (CLAD1007)
      s += b * b;
    }
  }
  return s;
}

int main() { auto d = clad::gradient(g, "x"); }
