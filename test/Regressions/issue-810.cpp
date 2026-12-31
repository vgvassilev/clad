// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify

// A forward declaration of a derivative must match what clad generates. A
// mismatch in the return type used to crash in CodeGen; it has to stay an
// error that points at the user's declaration (#810).

#include "clad/Differentiator/Differentiator.h"

double f(double x, double y) { return x * y; }

double f_grad(double x, double y, double* _d_x, double* _d_y); // expected-note {{previous declaration is here}}

// expected-error@* {{functions that differ only in their return type cannot be overloaded}}

void g(double x, double y, double* dx, double* dy) {
  clad::gradient(f).execute(x, y, dx, dy);
}
