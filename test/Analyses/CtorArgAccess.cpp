// RUN: %cladclang %s -I%S/../../include -Xclang -plugin-arg-clad -Xclang -fdump-analysis=access -oCtorArgAccess.out 2>&1 | FileCheck %s
// RUN: ./CtorArgAccess.out | %filecheck_exec %s

// A constructor reads what its pointer and reference arguments point to. A call
// that constructs from a buffer and then overwrites it reads the buffer
// before writing it, so its pullback, which replays it, needs the old value.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

struct Snap {
  double v;
  explicit Snap(const double* q) : v(q[0]) {}
};

void squareInPlace(double* p) {
  Snap s(p);
  p[0] = s.v * s.v;
}

double viaPointer(double x) {
  double a[1] = {x};
  squareInPlace(a);
  return a[0];
}
// CHECK: call-edge: viaPointer -> squareInPlace: state=needed dead=no

int main() {
  double d = 0;
  clad::gradient(viaPointer).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 3.00
}
