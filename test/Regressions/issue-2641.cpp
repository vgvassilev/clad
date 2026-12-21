// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -enable-ua %s -I%S/../../include -o %t
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cmath>
#include <cstdio>

double f(double C, double A) {
  double a = std::acos(-C / A);
  double b = a * 2; // unused
  return 2 * C * C * A;
}

int main() {
  double dC = 0, dA = 0;
  clad::gradient(f).execute(5, 3, &dC, &dA);
  printf("%.0f %.0f\n", dC, dA); // CHECK-EXEC: 60 50
}
