// RUN: %cladclang %s -I%S/../../include -oCalleePullbackReads.out 2>&1 | %filecheck %s
// RUN: ./CalleePullbackReads.out | %filecheck_exec %s
// RUN: %cladclang %s -I%S/../../include -fsyntax-only 2>&1 \
// RUN:   | %filecheck --check-prefix=CHECK-RATIO %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=tbr \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 | grep -m1 "method reads" \
// RUN:   | %filecheck --check-prefix=CHECK-REMARK %s
// RUN: %cladclang %s -I%S/../../include -Xclang -plugin-arg-clad -Xclang -fcheck-tbr \
// RUN:   -oCalleePullbackReads.tbr.out 2>&1 | %filecheck --check-prefix=CHECK-TBR %s
// RUN: ./CalleePullbackReads.tbr.out 2>&1 | %filecheck_exec %s

// The pullback of a pushforward clad generates is planned when it is asked
// for, after the static walk: what the pullback of each function it calls
// reads of its arguments is worked out then. pick_pushforward's pullback
// reads a and b, in the condition it evaluates again, and not the tangents
// it returns, so the caller keeps c and not _d_c. The pushforward of
// Scale::apply is a function like any other, whose pullback is worked out
// too. The pullback of a method called from the source it does not work out
// yet: the call says why.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/TBRCheck.h"

#include <cstdio>

double pick(double a, double b) { return a < b ? a : b; }

struct Scale {
  double k;
  double apply(double v) const { return k * v; }
};

void smallest(const double* __restrict x, double t, double* __restrict out) {
  double c = 1e9;
  Scale s{2};
  for (int i = 0; i < 3; i++)
    c = pick(c, s.apply(x[i] * t));
  *out = c;
}

// CHECK: inline void smallest_pushforward_pullback(const double *__restrict x, double t, double *__restrict out, const double *__restrict _d_x, double _d_t, double *__restrict _d_out, double *_d_x0, double *_d_t0, double *_d_out0, double *_d_d_x, double *_d_d_t, double *_d_d_out) {
// CHECK-NOT: _d_c;
// CHECK: _t10 = pick_pushforward(c, _t00.value, _d_c, _t00.pushforward);
// CHECK-NEXT: _d_c = _t10.pushforward;
// CHECK-NEXT: _t2[i] = c;
// CHECK-NEXT: c = _t10.value;

double f(double t, const double* x) {
  double c;
  smallest(x, t, &c);
  return c;
}

double f_darg0(double t, const double* x);
static auto d = clad::differentiate(f, "t");

double scaledTop(double x) {
  Scale s{2};
  return s.apply(x);
  // CHECK-REMARK: :[[@LINE-1]]:10: note: clad does not yet work out what the pullback of a method reads
}

// Under -fcheck-tbr, the pullback of the pushforward reads a tangent pointer
// that may be null only under a guard, `_d_x ? _d_x[i] : 0.`: the check reads
// through it only where the guard holds, and reports no store missing.
// CHECK-TBR: clad::tbr_snap_if(_d_x ? &_d_x[i] : nullptr);
// CHECK-TBR: clad::tbr_compare_if(_d_x ? &_d_x[i] : nullptr, "_d_x[i] (line {{[0-9]+}})");

// The pullback of ratio stores n - 1, the divisor, and reads the copy in its
// reverse sweep: it makes that copy from n, so it reads n, from the gradient
// of ratioTop and from the pullback of ratioOut alike. i it reads linearly.
double ratio(double i, double n) { return 2 * i / (n - 1); }
double ratioTop(double x, double n) { return ratio(x, n); }
void ratioOut(double x, double n, double* out) { *out = ratio(x, n); }
double ratioNested(double x, double n) {
  double o;
  ratioOut(x, n, &o);
  return o;
}
// CHECK-RATIO: void ratioTop_grad_0(double x, double n, double *_d_x) {
// CHECK-RATIO: ratio_pullback(x, n, 1, &_r0, &_r1);
// CHECK-RATIO: void ratioOut_pullback(
// CHECK-RATIO: ratio_pullback(x, n, _r_d0, &_r0, &_r1);

int main() {
  // f_darg0 = 2 * min(x): its gradient is 2 at the smallest x.
  double x[3] = {3, 1, 2}, dx[3] = {0, 0, 0};
  clad::gradient(f_darg0, "x").execute(1.5, x, dx);
  // CHECK-EXEC-NOT: clad tbr check
  printf("%.2f %.2f %.2f\n", dx[0], dx[1], dx[2]); // CHECK-EXEC: 0.00 2.00 0.00
  // d/dx of 2 x / (n - 1) at n = 5.
  double r = 0;
  clad::gradient(ratioTop, "x").execute(3, 5, &r);
  printf("%.2f\n", r); // CHECK-EXEC: 0.50
  r = 0;
  clad::gradient(ratioNested, "x").execute(3, 5, &r);
  printf("%.2f\n", r); // CHECK-EXEC: 0.50
  double ds = 0;
  clad::gradient(scaledTop).execute(1.5, &ds);
  printf("%.2f\n", ds); // CHECK-EXEC: 2.00
  // CHECK-EXEC-NOT: clad tbr check
}
