// RUN: %cladclang %s -I%S/../../include -oRestoreParams.out 2>&1 | %filecheck %s
// RUN: ./RestoreParams.out | %filecheck_exec %s

// A callee that puts back what it writes through a parameter leaves its
// callers nothing to put back: its reverse_forw needs no restore_tracker,
// provided each call passes it arguments that do not overlap.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

double restores(double* p, double x) {
  double s = p[0];
  p[0] = x * s;
  double r = p[0] * x;
  p[0] = s;
  return r;
}

// CHECK: inline double restores_reverse_forw(double *p, double x, double *_d_p, double _d_x) {

double fRestores(double x) {
  double a[2] = {x, 2};
  double r = restores(a, x);
  return r + a[0];
}

// Leaves its write: the caller puts it back.
double keeps(double* p, double x) {
  double s = p[0];
  p[0] = x * s;
  return p[0];
}

// CHECK: inline double keeps_reverse_forw(double *p, double x, double *_d_p, double _d_x, clad::restore_tracker &_tracker0) {

double fKeeps(double x) {
  double a[2] = {x, 2};
  double r = keeps(a, x);
  return r + a[0];
}

// Puts back p and q when they do not overlap; one call passes the same
// array for both.
double both(double* p, double* q, double x) {
  double s = p[0];
  p[0] = x;
  double t = q[0];
  q[0] = 2 * x;
  double r = p[0] * q[0];
  p[0] = s;
  q[0] = t;
  return r;
}

// CHECK: inline double both_reverse_forw(double *p, double *q, double x, double *_d_p, double *_d_q, double _d_x, clad::restore_tracker &_tracker0) {

double fBoth(double x) {
  double a[1] = {x};
  double r = both(a, a, x);
  return r * a[0];
}

double bothApart(double* p, double* q, double x) {
  double s = p[0];
  p[0] = x;
  double t = q[0];
  q[0] = 2 * x;
  double r = p[0] * q[0];
  p[0] = s;
  q[0] = t;
  return r;
}

// CHECK: inline double bothApart_reverse_forw(double *p, double *q, double x, double *_d_p, double *_d_q, double _d_x) {

double fBothApart(double x) {
  double a[1] = {x}, b[1] = {x};
  double r = bothApart(a, b, x);
  return r * a[0] * b[0];
}

// The caller keeps a pointer to what it passes.
double restoresToo(double* p, double x) {
  double s = p[0];
  p[0] = x * s;
  double r = p[0] * x;
  p[0] = s;
  return r;
}

// CHECK: inline double restoresToo_reverse_forw(double *p, double x, double *_d_p, double _d_x, clad::restore_tracker &_tracker0) {

double fEscapes(double x) {
  double a[2] = {x, 2};
  double* e = a;
  double r = restoresToo(a, x);
  return r + e[0];
}

// As det_of_minor does: c[Cj1] is put back each iteration, and Cj == c[Cj1]
// where an iteration starts.
double minor(double* x, int* c, int n, int m) {
  if (m == 0)
    return 1;
  double s = 0;
  int Cj1 = n;
  int Cj = c[n];
  for (int j = 0; j < m; j++) {
    double v = x[Cj];
    c[Cj1] = c[Cj];
    s += v * minor(x, c, n, m - 1);
    c[Cj1] = Cj;
    Cj1 = Cj;
    Cj = c[Cj];
  }
  return s;
}

// CHECK: inline double minor_reverse_forw(double *x, int *c, int n, int m, double *_d_x, int *_d_c, int _d_n, int _d_m) {

double fMinor(double* x) {
  int c[4] = {1, 2, 3, 0};
  return minor(x, c, 3, 3);
}

// The pullback has to put back what the call does, as a caller reads it
// after: the store before the first write, which its own reverse does not
// need, too.
double firstUnneeded(double* p, double x) {
  double s = p[0];
  p[0] = 5;
  double r = p[0] * x;
  p[0] = s;
  return r;
}

// CHECK: inline void firstUnneeded_pullback(double *p, double x, double _d_y, double *_d_p, double *_d_x) {
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = p[0];
// CHECK-NEXT:     double _t0 = p[0];
// CHECK-NEXT:     p[0] = 5;

double fFirstUnneeded(double x) {
  double a[1] = {x};
  double y = a[0] * a[0];
  double r = firstUnneeded(a, x);
  return y + r;
}

// Puts back through a narrowing conversion: not the same value in general.
double narrows(double* p, double x) {
  float s = p[0];
  p[0] = x;
  double r = p[0] * x;
  p[0] = s;
  return r;
}

// CHECK: inline double narrows_reverse_forw(double *p, double x, double *_d_p, double _d_x, clad::restore_tracker &_tracker0) {

double fNarrows(double x) {
  double a[1] = {x};
  double r = narrows(a, x);
  return r + a[0];
}

int main() {
  double dx = 0;
  clad::gradient(fRestores).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 28.00
  dx = 0;
  clad::gradient(fKeeps).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 12.00
  dx = 0;
  clad::gradient(fBoth).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 108.00
  dx = 0;
  clad::gradient(fBothApart).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 216.00
  dx = 0;
  clad::gradient(fEscapes).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 28.00
  double x[3] = {1, 2, 3}, dxs[3] = {0, 0, 0};
  clad::gradient(fMinor).execute(x, dxs);
  printf("%.2f %.2f %.2f\n", dxs[0], dxs[1], dxs[2]); // CHECK-EXEC: 36.00 18.00 12.00
  dx = 0;
  clad::gradient(fFirstUnneeded).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 11.00
  dx = 0;
  clad::gradient(fNarrows).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 7.00
}
