// RUN: %cladclang %s -std=c++17 -I%S/../../include -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// [[fallthrough]] has no derivative and must not be reported as an
// unsupported statement in either forward or reverse mode.

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double f(double x, int i) {
  double r = 0;
  switch (i) {
  case 0:
    r += x * x;
    [[fallthrough]];
  case 1:
    r += 3 * x;
    break;
  default:
    r = x;
  }
  return r;
}

int main() {
  auto df = clad::differentiate(f, "x");
  auto gf = clad::gradient(f, "x");
  for (int i : {0, 1, 2}) {
    double d = 0;
    gf.execute(2., i, &d);
    std::printf("%.0f %.0f\n", df.execute(2., i), d);
  }
}

// CHECK-NOT: unsupported

// CHECK-EXEC: 7 7
// CHECK-EXEC-NEXT: 3 3
// CHECK-EXEC-NEXT: 1 1
