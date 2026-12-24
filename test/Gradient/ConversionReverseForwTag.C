// RUN: %cladclang %s -I%S/../../include -oConversionReverseForwTag.out 2>&1 | %filecheck %s
// RUN: ./ConversionReverseForwTag.out | %filecheck_exec %s

// A custom reverse_forw of a conversion operator takes the tag first, as clad
// looks it up: (Tag, obj, d_obj).

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

struct Box {
  double* p;
  Box(double* p) : p(p) {}
  operator double&() const { return *p; }
};

struct ElidableBox {
  double* p;
  ElidableBox(double* p) : p(p) {}
  operator double&() const { return *p; }
};

int boxCalls = 0;

namespace clad {
namespace custom_derivatives {
namespace class_functions {
clad::ValueAndAdjoint<double&, double&>
conversion_operator_reverse_forw(clad::Tag<double&>, const ::Box* b,
                                 const ::Box* d_b) {
  ++boxCalls;
  return {*b->p, *d_b->p};
}

CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<double&, double&>
conversion_operator_reverse_forw(clad::Tag<double&>, const ::ElidableBox* b,
                                 const ::ElidableBox* d_b);
} // namespace class_functions
} // namespace custom_derivatives
} // namespace clad

double f(double x) {
  Box b(&x);
  double& r = b;
  r = r * x;
  return x;
}

// CHECK: void f_grad(double x, double *_d_x) {
// CHECK: clad::ValueAndAdjoint<double &, double &> _t{{[0-9]+}} = clad::custom_derivatives::class_functions::conversion_operator_reverse_forw(clad::Tag<double &>(), &b, &_d_b);

double g(double x) {
  ElidableBox b(&x);
  double& r = b;
  r = r * x;
  return x;
}

// The elidable custom is found, so clad converts the object and its adjoint
// itself instead of deriving a reverse_forw of its own.
// CHECK: void g_grad(double x, double *_d_x) {
// CHECK-NOT: conversion_operator_reverse_forw
// CHECK: double &_d_r = _d_b;
// CHECK-NEXT: double &r = b;
// CHECK-NOT: conversion_operator_reverse_forw
// CHECK: }

int main() {
  double dx = 0;
  auto df = clad::gradient(f);
  df.execute(3.0, &dx);
  printf("f: %.4f %d\n", dx, boxCalls); // CHECK-EXEC: f: 6.0000 1

  dx = 0;
  auto dg = clad::gradient(g);
  dg.execute(3.0, &dx);
  printf("g: %.4f\n", dx); // CHECK-EXEC: g: 6.0000
}
