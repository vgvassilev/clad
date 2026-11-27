// RUN: %cladclang %s -I%S/../../include -oDefUseCheck.out
// RUN: ./DefUseCheck.out | %filecheck_exec %s

// The def-use check: each read in the checked clone must see a write the
// def-use graph lists for it, or the value from before the call where the
// graph allows that.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/AccessCheck.h"

#include <cstdio>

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
