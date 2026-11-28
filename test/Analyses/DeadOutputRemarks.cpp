// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=liveness \
// RUN:   -Xclang -plugin-arg-clad -Xclang -fdump-derived-fn -fsyntax-only %s -I%S/../../include 2>&1 \
// RUN:   | grep -E "nothing reads what it writes|__restrict|side effect|CLAD1009|^(inline )?void |(^| )out\[0\] = " \
// RUN:   | %filecheck %s

// A pullback runs the function forward before its reverse sweep, and leaves
// out a store into an output parameter nothing reads after it. Where it
// cannot show that, -Rclad-analysis=liveness says what stopped it.

#include "clad/Differentiator/Differentiator.h"

// Left out: the parameter is __restrict and the value is plain.
void restrictOut(const double* __restrict x, double* __restrict out) {
  out[0] = x[0] * x[1];
}


// Kept: another pointer may read what out points to.
void plainOut(const double* x, double* out) { out[0] = x[0] * x[1]; }
// CHECK: DeadOutputRemarks.cpp:[[@LINE-1]]:47: remark: clad keeps this store in the forward sweep of the pullback, although nothing reads what it writes
// CHECK: note: the pointer parameter is not __restrict, so another one may read what this writes
// CHECK: note: to avoid this, make it a store into an output nothing reads (CLAD1009)

double bump(double v) { return v + 1; }

// Kept: the value calls a function.
void callOut(const double* __restrict x, double* __restrict out) {
  out[0] = bump(x[0]) * x[1];
  // CHECK: DeadOutputRemarks.cpp:[[@LINE-1]]:3: remark: clad keeps this store in the forward sweep of the pullback, although nothing reads what it writes
  // CHECK: note: the value stored, or its index, calls a function or has a side effect
  // CHECK: note: to avoid this, make it a store into an output nothing reads (CLAD1009)
}

// CHECK: void restrictOut_pullback(const double *__restrict x, double *__restrict out, double *_d_x, double *_d_out) {
// CHECK-NEXT: void {{[A-Za-z0-9_]+}}(
// CHECK: void plainOut_pullback(const double *x, double *out, double *_d_x, double *_d_out) {
// CHECK: out[0] = x[0] * x[1];

double f1(double a) {
  double x[2] = {a, a}, o[1];
  restrictOut(x, o);
  return o[0] * a;
}
double f2(double a) {
  double x[2] = {a, a}, o[1];
  plainOut(x, o);
  return o[0] * a;
}
double f3(double a) {
  double x[2] = {a, a}, o[1];
  callOut(x, o);
  return o[0] * a;
}

int main() {
  auto g1 = clad::gradient(f1);
  auto g2 = clad::gradient(f2);
  auto g3 = clad::gradient(f3);
}
