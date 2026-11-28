// RUN: %cladclang %s -I%S/../../include -oLoopRecompute.out 2>&1 | %filecheck %s
// RUN: ./LoopRecompute.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s \
// RUN:   -I%S/../../include -oLoopRecompute.out
// RUN: ./LoopRecompute.out | %filecheck_exec %s

// A loop local whose initializer reads only memory the function leaves
// alone is computed again where the reverse sweep enters an iteration,
// instead of taped, and so is its adjoint.

// A pointer of a counted loop's body that is an address in a parameter
// nothing writes, as kmeans' rows of points and centroids, loads nothing:
// the reverse sweep computes it again where it enters the iteration, and its
// adjoint, instead of keeping both on tapes. What the function writes does
// not matter to an address.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

// Writes its result through a pointer: memory other than its locals.
void rowsums(const double* x, int n, int d, double* out) {
  double s = 0;
  for (int i = 0; i < n; i++) {
    const double* row = &x[i * d];
    s += row[0] * row[1];
  }
  *out = s;
}

// CHECK: void rowsums_pullback(const double *x, int n, int d, double *out, double *_d_x, int *_d_n, int *_d_d, double *_d_out) {
// CHECK-NOT: clad::push({{_t[0-9]+}}, row)
// CHECK-NOT: clad::push({{_t[0-9]+}}, _d_row)
// CHECK: _d_row = &_d_x[i * d];
// CHECK-NEXT: row = &x[i * d];

double f(const double* x) {
  double s;
  rowsums(x, 3, 2, &s);
  return s;
}

// Loaded from memory, which the reverse sweep may see changed: kept.
double g(const double* const* rows, double* x) {
  double s = 0;
  for (int i = 0; i < 2; i++) {
    const double* r = rows[i];
    s += r[0] * x[i];
  }
  return s;
}

// CHECK: void g_grad_1(const double *const *rows, double *x, double *_d_x) {
// CHECK: r = rows[i];

// The function may call others: the access layer sees that half writes only
// its own local.
double half(double v) {
  double t = v / 2;
  return t;
}

double fn(const double* x, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) {
    double y = x[i] * 3;
    s += y * y + half(y);
  }
  return s;
}

// CHECK: void fn_grad_0(const double *x, int n, double *_d_x) {
// CHECK-NOT: clad::push({{.*}}, y)
// CHECK: for (_t0 = {{.*}}; _t0; _t0--) {
// CHECK-NEXT: i--;
// CHECK-NEXT: y = x[i] * 3;

int main() {
  double x[6] = {1, 2, 3, 4, 5, 6}, dx[6] = {0};
  clad::gradient(f).execute(x, dx);
  // d/dx of sum of x[2i] * x[2i + 1].
  printf("%.2f %.2f %.2f %.2f %.2f %.2f\n", dx[0], dx[1], dx[2], dx[3], dx[4],
         dx[5]); // CHECK-EXEC: 2.00 1.00 4.00 3.00 6.00 5.00
  double r0[1] = {7}, r1[1] = {9};
  const double* rows[2] = {r0, r1};
  double y[2] = {1, 1}, dy[2] = {0, 0};
  clad::gradient(g, "x").execute(rows, y, dy);
  printf("%.2f %.2f\n", dy[0], dy[1]); // CHECK-EXEC: 7.00 9.00
  double z[3] = {1, 2, 3}, dz[3] = {0, 0, 0};
  clad::gradient(fn, "x").execute(z, 3, dz);
  // d/dx (9 x^2 + 1.5 x) = 18 x + 1.5
  printf("%.2f %.2f %.2f\n", dz[0], dz[1], dz[2]); // CHECK-EXEC: 19.50 37.50 55.50
}
