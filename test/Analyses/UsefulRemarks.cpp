// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -fenable-analysis=useful \
// RUN:   -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=useful \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 \
// RUN:   | grep -E "no output may depend|reach an output|CLAD1011" \
// RUN:   | %filecheck %s

// The useful analysis leaves out, in forward mode, the tangent of what no
// output depends on. Where it takes a variable to reach an output only
// because it cannot follow it, -Rclad-analysis=useful says why.

#include "clad/Differentiator/Differentiator.h"

double g(double x) {
  double tmp = 0;
  double& r = tmp;
  // CHECK: UsefulRemarks.cpp:[[@LINE-1]]:3: remark: clad keeps the tangent of this, although no output may depend on it
  // CHECK: note: it is a local reference or pointer that may be written through, which clad takes to reach an output
  // CHECK: note: to avoid this, make it a value no output uses (CLAD1011)
  r = x * 3;
  return x * x;
}

int main() { auto dg = clad::differentiate(g, "x"); }
