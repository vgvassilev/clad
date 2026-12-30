// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify

// Side effects of the left side of an assignment that the reverse sweep cannot
// undo ahead of its adjoint are reported.

#include "clad/Differentiator/Differentiator.h"

double supported(double x) {
  double a[3] = {x, x, x};
  double* p = a;
  int i = 0;
  a[i++] = x;
  *p++ *= x;
  double t;
  (x > 1 ? (t = x) : (t = 2 * x)) *= x;
  return a[0] * a[1] * t;
}

// The index has two values within the left side.
double steppedTwice(double x) {
  double a[3][3] = {};
  int i = 0;
  a[i++][i++] = x; // expected-warning {{the side effects of the left-hand side of this assignment are not supported in reverse mode; the derivative may be incorrect}}
  return a[0][1];
}

double steppedOnBothSides(double x) {
  double a[3] = {x, x, x};
  int i = 0;
  a[i++] = x * i++; // expected-warning {{the side effects of the left-hand side}}
  return a[1];
}

double nestedAssignment(double x) {
  double a[2] = {x, x};
  int i = 0;
  (a[i++] = x) *= x; // expected-warning {{the side effects of the left-hand side}}
  return a[0];
}

double conditional(double x) {
  double a[2] = {x, x}, b = x;
  int i = 0;
  (x > 1 ? a[i++] : b) *= x; // expected-warning {{the side effects of the left-hand side}}
  return a[0] * b;
}

struct Vec {
  double d[2];
  double& operator[](int i) { return d[i]; }
};

double accessor(double x) {
  Vec v;
  int i = 0;
  v[i++] = x; // expected-warning {{the side effects of the left-hand side}}
  return v[0];
}

int main() {
  clad::gradient(supported);
  clad::gradient(steppedTwice);
  clad::gradient(steppedOnBothSides);
  clad::gradient(nestedAssignment);
  clad::gradient(conditional);
  clad::gradient(accessor);
}
