// RUN: %cladclang -std=c++17 %s -I%S/../../include -Xclang -verify -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// Cloning a statement that declares local variables (such as a GNU StmtExpr)
// must remap DeclRefExprs inside the cloned subtree to the cloned VarDecls,
// and ReferencesUpdater must not rebind those inner locals to homonymous outer
// variables in the current scope.

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double f_local(double x) {
  // expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
  double k = ({ double t = x * x; t + 1.0; });
  return k * x;
}
// CHECK: double f_local_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_k = 0.;
// CHECK-NEXT:     double k = ({
// CHECK-NEXT:         double t = x * x;
// CHECK-NEXT:         t + 1.;
// CHECK-NEXT:     });
// CHECK-NEXT:     return _d_k * x + k * _d_x;
// CHECK-NEXT: }

double f_shadow(double x) {
  double t = 100.0;
  // expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
  double k = ({ double t = x * x; t + 1.0; });
  return k * x + 0.0 * t;
}

double f_chain(double x) {
  // expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
  double k = ({ double a = x + 1.0; double b = a * 2.0; b; });
  return k * x;
}

int main() {
  printf("%.2f %.2f %.2f\n",
         clad::differentiate(f_local, "x").execute(3.0),
         clad::differentiate(f_shadow, "x").execute(3.0),
         clad::differentiate(f_chain, "x").execute(3.0));
  // CHECK-EXEC: 10.00 10.00 8.00
}
