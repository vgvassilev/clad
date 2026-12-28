// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify 2>&1

#include "clad/Differentiator/Differentiator.h"

double func1(double x, double y) {
  return x * x + y * y;
}

int main() {
  auto func1_dx = clad::differentiate(func1, "x");

  func1_dx.execute(1., 2., 3.);
  // expected-error@clad/Differentiator/FunctionTraits.h:* {{Too many arguments passed to execute()}}
  // expected-note@clad/Differentiator/FunctionTraits.h:* {{expression evaluates to '3 <= 2'}}
  // expected-note@clad/Differentiator/FunctionTraits.h:* {{in instantiation of template class 'clad::CheckedDropArgs<3, double (*)(double, double)>'}}
  // expected-note@clad/Differentiator/Differentiator.h:* {{in instantiation of template type alias 'CheckedDropArgs_t'}}
  // expected-note@clad/Differentiator/Differentiator.h:* {{in instantiation of function template specialization 'clad::CladFunction<double (*)(double, double), clad::NoObject}}
  // expected-note@TooManyArgsError.C:12 {{in instantiation of function template specialization 'clad::CladFunction<double (*)(double, double), clad::NoObject}}
}
