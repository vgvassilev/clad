// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -fenable-analysis=activity \
// RUN:   -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=activity \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 \
// RUN:   | grep -E "may not vary|takes to make it vary|member call|CLAD1010" \
// RUN:   | %filecheck %s

// The activity analysis leaves out the adjoint of what no input varies. Where
// it takes a variable to vary only because it cannot follow it,
// -Rclad-analysis=activity says why.

#include "clad/Differentiator/Differentiator.h"

void fill(double* p) { p[0] = 1; }

struct Acc {
  double v = 0;
  void add(double d) { v += d; }
};

struct Box {
  double v;
  Box(double& x) : v(x) {}
};

double f(double x) {
  double buf[1] = {0};
  fill(buf);
  // CHECK: ActivityRemarks.cpp:[[@LINE-1]]:8: remark: clad keeps the adjoint of this, although it may not vary with any input
  // CHECK: note: it is handed to a function that may write through it, which clad takes to make it vary
  // CHECK: note: to avoid this, make it a value no input varies (CLAD1010)
  Acc a;
  a.add(1.0);
  // CHECK: ActivityRemarks.cpp:[[@LINE-1]]:3: remark: clad keeps the adjoint of this, although it may not vary with any input
  // CHECK: note: it is the object of a member call, whose adjoint the call works with
  // CHECK: note: to avoid this, make it a value no input varies (CLAD1010)
  double k = 2;
  Box b(k);
  // CHECK: ActivityRemarks.cpp:[[@LINE-1]]:9: remark: clad keeps the adjoint of this, although it may not vary with any input
  // CHECK: note: a constructor takes it by pointer or reference, which clad takes to make it vary
  // CHECK: note: to avoid this, make it a value no input varies (CLAD1010)
  return x * x + buf[0] + a.v + b.v;
}

int main() { auto df = clad::gradient(f); }
