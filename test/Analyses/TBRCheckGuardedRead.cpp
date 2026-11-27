// RUN: %cladclang %s -I%S/../../include -Xclang -plugin-arg-clad -Xclang -fcheck-tbr -oTBRCheckGuardedRead.out 2>&1 | %filecheck %s
// RUN: ./TBRCheckGuardedRead.out 2>&1 | %filecheck_exec %s

// -fcheck-tbr on second-order code. The pullback of a pushforward reads a
// tangent pointer that may be null only under a guard, `_d_x ? _d_x[i] :
// 0.`: the check reads through it only where the guard holds. It reads pick's
// pullback's arguments only for the parameters TBR found it reads: _d_c,
// passed for its tangent, it does not.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/TBRCheck.h"

#include <cstdio>

double pick(double a, double b) { return a < b ? a : b; }

void smallest(const double* __restrict x, double t, double* __restrict out) {
  double c = 1e9;
  for (int i = 0; i < 3; i++)
    c = pick(c, 2 * x[i] * t);
  *out = c;
}

double f(double t, const double* x) {
  double c;
  smallest(x, t, &c);
  return c;
}

double f_darg0(double t, const double* x);
static auto d = clad::differentiate(f, "t");

// CHECK: clad::tbr_snap_if(_d_x ? &_d_x[i] : nullptr);
// CHECK: clad::tbr_compare_if(_d_x ? &_d_x[i] : nullptr, "_d_x[i] (line {{[0-9]+}})");

int main() {
  double x[3] = {3, 1, 2}, dx[3] = {0, 0, 0};
  clad::gradient(f_darg0, "x").execute(1.5, x, dx);
  printf("%.2f %.2f %.2f\n", dx[0], dx[1], dx[2]);
  // CHECK-EXEC-NOT: clad tbr check
  // CHECK-EXEC: 0.00 2.00 0.00
}
