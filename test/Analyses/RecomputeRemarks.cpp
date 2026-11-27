// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=loop \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 | %filecheck %s

// A local of a counted loop's body the reverse sweep needs at every
// iteration is kept on a tape, unless clad computes it again where the
// reverse sweep enters the iteration. -Rclad-analysis=loop says why it does
// not.

#include "clad/Differentiator/Differentiator.h"

double f(const double* x, const double* const* rows, int n) {
  double s = 0;
  for (int i = 0; i < n; i++) {
    // Computed again, and so is its adjoint: an address in a parameter
    // nothing writes.
    const double* p = &x[i];
    // The adjoint of r is read through, first reported.
    // CHECK: :[[@LINE+26]]:19: remark: clad adds to this adjoint in memory on every iteration, which keeps the loop from vectorising
    // CHECK: :[[@LINE+25]]:19: note: this is declared inside the loop, so each iteration gets a fresh one and its adjoint starts again
    // CHECK: :[[@LINE+24]]:19: note: to avoid this, make it a broadcast read (CLAD1002)
    // Loaded from memory: what the function writes could change it. Its
    // base is not differentiated, so it has no adjoint.
    const double* r = rows[i];
    // CHECK: :[[@LINE-1]]:5: remark: clad keeps this value on a tape at every iteration, instead of computing it again in the reverse sweep
    // CHECK: :[[@LINE-2]]:5: note: its initializer is not a few operations on parameters nothing writes and on loop indices
    // CHECK: :[[@LINE-3]]:5: note: to avoid this, make it a value the reverse sweep computes again (CLAD1007)
    // Written again after its declaration, and so is its adjoint taped.
    const double* w = &x[i];
    w = w + 0;
    // CHECK: :[[@LINE-2]]:5: remark: clad keeps this value on a tape at every iteration, instead of computing it again in the reverse sweep
    // CHECK: :[[@LINE-3]]:5: note: it is the adjoint of a pointer, which clad keeps on a tape
    // CHECK: :[[@LINE-4]]:5: note: to avoid this, make it a value the reverse sweep computes again (CLAD1007)
    // CHECK: :[[@LINE-5]]:5: remark: clad keeps this value on a tape at every iteration, instead of computing it again in the reverse sweep
    // CHECK: :[[@LINE-6]]:5: note: it is written again after its declaration
    // CHECK: :[[@LINE-7]]:5: note: to avoid this, make it a value the reverse sweep computes again (CLAD1007)
    // Computed again: a few operations on what nothing writes.
    double q = 2 * x[i];
    // Written again after its declaration.
    double t = q * q;
    t = t * t;
    // CHECK: :[[@LINE-2]]:5: remark: clad keeps this value on a tape at every iteration, instead of computing it again in the reverse sweep
    // CHECK: :[[@LINE-3]]:5: note: it is written again after its declaration
    // CHECK: :[[@LINE-4]]:5: note: to avoid this, make it a value the reverse sweep computes again (CLAD1007)
    s += t * *p * r[0] * *w;
  }
  return s;
}

void grad() { clad::gradient(f, "x"); }

// The loop's own count, not a literal, is reported as well.
// CHECK: remark: clad pushes what this loop stores onto a tape and pops it back, instead of keeping it in an array indexed by the loop
// CHECK: note: the start or the bound is not a literal, so the count is not known until run time
// CHECK: note: to avoid this, make it a loop with a literal count (CLAD1005)
// CHECK-NOT: remark: clad keeps this value on a tape
