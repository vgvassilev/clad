// RUN: %cladclang %s -I%S/../../include -oAccessCheckRegressions.out 2>&1 | %filecheck %s
// RUN: ./AccessCheckRegressions.out 2>&1 | %filecheck_exec %s

// clad::check_access runs a function with every load and store it makes
// checked against its access summary. Each case here is one where the
// summary was wrong, and a gradient computed from it with it: the check
// reports the access the summary did not account for.

#include "clad/Differentiator/AccessCheck.h"
#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

// The write to p[k % 2] may miss p[1], so p[1] is read as it was on entry:
// p's IN region has to hold it. It did not while an inexact write counted as
// covering what it might write.
void squareSecond(double* p, int k) {
  p[k % 2] = 1;
  p[1] = p[1] * p[1];
}

// The constructor reads q[0]: p's READ and IN regions have to hold it. They
// did not while a constructor's pointer arguments were walked as values.
struct Snap {
  double v;
  explicit Snap(const double* q) : v(q[0]) {}
};
void squareInPlace(double* p) {
  Snap s(p);
  p[0] = s.v * s.v;
}

// A local reference to *b writes *b: b's WRITE region has to hold it.
struct Pair {
  double v[2];
};
void viaLocalReference(double k, Pair* b) {
  Pair& r = *b;
  r.v[1] = k * r.v[1];
}

int main() {
  double a[2] = {3, 4};
  clad::check_access(squareSecond).execute(a, 0);
  double c[1] = {3};
  clad::check_access(squareInPlace).execute(c);
  Pair p = {{1, 2}};
  clad::check_access(viaLocalReference).execute(2.0, &p);
  std::printf("%.1f %.1f %.1f %zu\n", a[1], c[0], p.v[1],
              clad::access_check::Violations);
  // CHECK-EXEC-NOT: clad access check
  // CHECK-EXEC: 16.0 9.0 4.0 0
}
