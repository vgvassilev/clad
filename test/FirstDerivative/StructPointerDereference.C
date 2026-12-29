// RUN: %cladclang %s -I%S/../../include -o%t
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

struct S {
  double x;
  double y;
};

double f(double x, const S* p) {
  S s = *p;
  return x * s.x;
}

int main() {
  S obj{3.0, 4.0};

  auto df = clad::differentiate(f, "x");

  std::printf("%.2f\n", df.execute(2.0, &obj));
  // CHECK-EXEC: 3.00

  return 0;
}