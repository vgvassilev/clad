// RUN: %cladclang %s -I%S/../../include -oAddressofGlobal.out 2>&1 | %filecheck %s
// RUN: ./AddressofGlobal.out | %filecheck_exec %s

// The address of an object whose derivative is no object, such as a global
// constant, has no derivative either. Not run with -enable-va: the varied
// analysis crashes on the address of a global, with `&` as well.

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>
#include <memory>

const double addressofScale = 2;

double viaAddressofOfConst(double x) {
  const double* s = std::addressof(addressofScale);
  return *s * x;
}

// CHECK: void viaAddressofOfConst_grad(double x, double *_d_x) {
// CHECK-NEXT:     const double *s = std::addressof(addressofScale);
// CHECK-NEXT:     *_d_x += *s * 1.;
// CHECK-NEXT: }

int main() {
  double d_x = 0;
  clad::gradient(viaAddressofOfConst).execute(3, &d_x);
  printf("%.2f\n", d_x); // CHECK-EXEC: 2.00
}
