// RUN: %cladclang %s -I%S/../../include -oDeadOutputStores.out 2>&1 | %filecheck %s
// RUN: ./DeadOutputStores.out | %filecheck_exec %s

// The forward sweep of a pullback leaves out a store of an output nothing
// reads: a caller that needs what the output points to after the pullback
// puts it back itself.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

// out[i] is only ever read as a term of a later out store.
void chain(const double* __restrict x, double* __restrict out, int n) {
  for (int i = 0; i < n; i++) {
    out[i] = 2 * x[i];
  }
  for (int i = 1; i < n; i++) {
    out[i] = out[i] + out[i - 1];
  }
}
// The caller reads out before the call in its reverse: it puts out back.
// CHECK: inline void chain_pullback(const double *__restrict x, double *__restrict out, int n, double *_d_x, double *_d_out, int *_d_n) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     int _d_i0 = 0;
// CHECK-NEXT:     int i0 = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < n; i++) {
// CHECK-NEXT:     }
// CHECK-NEXT:     unsigned int _t1;
// CHECK-NEXT:     for (i0 = 1; i0 < n; i0++) {
// CHECK-NEXT:     }

double fChain(double* x) {
  double out[3] = {x[0], 0, 0};
  double y = out[0] * out[0];
  chain(x, out, 3);
  return y + out[0] * out[1] + out[2];
}

// Not restrict: another pointer may read what it writes.
void notRestrict(const double* x, double* out, int n) {
  for (int i = 0; i < n; i++) {
    out[i] = 2 * x[i];
  }
}
// CHECK: inline void notRestrict_pullback(const double *x, double *out, int n, double *_d_x, double *_d_out, int *_d_n) {
// CHECK: out[i] = 2 * x[i];

double fNotRestrict(double* x) {
  double out[3];
  notRestrict(x, out, 3);
  return out[0] * out[1] + out[2];
}

// out[0] is read under a product: its reverse needs the value.
void squared(const double* __restrict x, double* __restrict out) {
  out[0] = x[0] * x[1];
  out[1] = out[0] * x[0];
}
// CHECK: inline void squared_pullback(const double *__restrict x, double *__restrict out, double *_d_x, double *_d_out) {
// CHECK-NEXT:     out[0] = x[0] * x[1];
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d1 = _d_out[1];

double fSquared(double* x) {
  double out[2];
  squared(x, out);
  return out[0] + out[1];
}

// A store through the pointer itself, as kmeans' objective writes its error.
void total(const double* __restrict x, int n, double* __restrict err) {
  double s = 0;
  for (int i = 0; i < n; i++)
    s += x[i] * x[i];
  *err = s;
}
// CHECK: inline void total_pullback(const double *__restrict x, int n, double *__restrict err, double *_d_x, int *_d_n, double *_d_err) {
// CHECK-NOT: *err = s;
// CHECK: }

double fTotal(double* x) {
  double e;
  total(x, 3, &e);
  return e;
}

int main() {
  double x[3] = {1, 2, 3}, dx[3] = {0, 0, 0};
  clad::gradient(fChain).execute(x, dx);
  printf("%.2f %.2f %.2f\n", dx[0], dx[1], dx[2]); // CHECK-EXEC: 20.00 6.00 2.00
  double dy[3] = {0, 0, 0};
  clad::gradient(fNotRestrict).execute(x, dy);
  printf("%.2f %.2f %.2f\n", dy[0], dy[1], dy[2]); // CHECK-EXEC: 8.00 4.00 2.00
  double dz[3] = {0, 0, 0};
  clad::gradient(fSquared).execute(x, dz);
  printf("%.2f %.2f %.2f\n", dz[0], dz[1], dz[2]); // CHECK-EXEC: 6.00 2.00 0.00
  double dt[3] = {0, 0, 0};
  clad::gradient(fTotal).execute(x, dt);
  printf("%.2f %.2f %.2f\n", dt[0], dt[1], dt[2]); // CHECK-EXEC: 2.00 4.00 6.00
}
