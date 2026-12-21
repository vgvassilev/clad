// RUN: %cladclang -std=c++17 -I%S/../../include %s -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// A pointer declared as the condition variable of a loop has an adjoint that
// the forward sweep saves so the reverse sweep can restore it. That save was
// recorded in the loop body's reverse block, which does not exist yet while
// the condition is differentiated, so clad crashed. The adjoint is also
// assigned from the condition's initializer, which has to happen on every
// evaluation of the condition and not once ahead of the loop.

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double forCond(double x) {
  double s = 0;
  int i = 0;
  for (; double* p = &x; ++i) {
    s += *p * *p;
    if (i == 2)
      break;
  }
  return s;
}

// CHECK: void forCond_grad(double x, double *_d_x) {
// CHECK: for (; clad::push(_t{{[0-9]+}}, p) , p = &x , _d_p = _d_x , clad::push(_t{{[0-9]+}}, _d_p) , p; ++i) {

double whileCond(double x) {
  double s = 0;
  int i = 0;
  while (double* p = &x) {
    s += *p * *p;
    if (++i == 3)
      break;
  }
  return s;
}

// CHECK: void whileCond_grad(double x, double *_d_x) {
// CHECK: while ((clad::push(_t{{[0-9]+}}, p) , p = &x , _d_p = _d_x , clad::push(_t{{[0-9]+}}, _d_p) , p))

int main() {
  auto dFor = clad::gradient(forCond);
  auto dWhile = clad::gradient(whileCond);
  double d = 0;
  dFor.execute(2., &d);
  printf("{%.2f}\n", d); // CHECK-EXEC: {12.00}
  d = 0;
  dWhile.execute(2., &d);
  printf("{%.2f}\n", d); // CHECK-EXEC: {12.00}
}
