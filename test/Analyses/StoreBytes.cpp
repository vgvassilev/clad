// RUN: env CLAD_STORE_BYTES=1 %cladclang %s -I%S/../../include \
// RUN:   -oStoreBytes.out 2>&1 | %filecheck %s
// RUN: ./StoreBytes.out 2>&1 | %filecheck_exec %s

// With CLAD_STORE_BYTES set when clad runs, each site that keeps a value per
// iteration on a tape counts what it keeps, of any type, and the run prints
// that per site, largest first, and in all: where the memory a derivative
// keeps goes. The derivative computes what it does without it.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

double f(const double* x, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) {
    const double* p = &x[i];
    double t = *p * *p;
    t = t * t;
    s += t;
  }
  return s;
}

// CHECK: void f_grad_0(const double *x, int n, double *_d_x) {
// CHECK: clad::counted_store(

int main() {
  double x[3] = {1, 2, 3}, dx[3] = {0, 0, 0};
  clad::gradient(f, "x").execute(x, 3, dx);
  printf("%.2f %.2f %.2f\n", dx[0], dx[1], dx[2]); // CHECK-EXEC: 4.00 32.00 108.00
  // Ahead of the counts, which are printed at exit.
  fflush(stdout);
}

// The value t has before t * t, three of eight bytes; the pointer and its
// adjoint are computed again, and kept on no tape.
// CHECK-EXEC-NOT: tape in f reverse: p
// CHECK-EXEC: clad store bytes: 24 bytes, 3 values: tape in f reverse: t (double)
// CHECK-EXEC-NEXT: clad store bytes: 24 bytes in all
