// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify 2>&1

// An initializer list that mixes pointers with and without a tangent is
// diagnosed instead of crashing Clad.

#include "clad/Differentiator/Differentiator.h"

double f(double x, const double* a) {
  const double* ptrs[2] = {a, &x}; // expected-error {{forward-mode differentiation of an initializer list that mixes pointers with and without a tangent is not supported yet}}
  return x * *ptrs[0] + *ptrs[1];
}

int main() {
  auto df = clad::differentiate(f, "x");
  (void)df;
}
