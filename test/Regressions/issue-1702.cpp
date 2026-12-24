// RUN: %cladclang %s -I%S/../../include -o%t
// RUN: %t | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -enable-va %s -I%S/../../include -o%t
// RUN: %t | %filecheck_exec %s
// UNSUPPORTED: clang-14, clang-15, clang-16

// The varied analysis looks into a lambda's body as into a function of its
// own, and sees what the lambda writes through its by-reference captures
// (#1702).

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

// The lambda's parameters vary; what it computes from them has to as well.
double params(double i, double j) {
  auto f = [](double t, double k) { double a = t * k; return a; };
  return f(i, j);
}

// A by-copy capture that varies.
double byCopy(double x, double y) {
  double c = x * x;
  auto f = [c](double t) { return c * t; };
  return f(y);
}

// c varies only because the lambda writes it, and so does what is computed
// from it after the call.
double byRefWrite(double x, double y) {
  double c = 1.;
  auto f = [&c](double t) { c *= t; };
  f(y);
  double e = c * 2.;
  return e * x;
}

int main() {
  double di = 0, dj = 0;
  clad::gradient(params).execute(2., 3., &di, &dj);
  printf("%.2f %.2f\n", di, dj); // CHECK-EXEC: 3.00 2.00

  di = dj = 0;
  clad::gradient(byCopy).execute(2., 3., &di, &dj);
  printf("%.2f %.2f\n", di, dj); // CHECK-EXEC: 12.00 4.00

  di = dj = 0;
  clad::gradient(byRefWrite).execute(2., 3., &di, &dj);
  printf("%.2f %.2f\n", di, dj); // CHECK-EXEC: 6.00 4.00
}
