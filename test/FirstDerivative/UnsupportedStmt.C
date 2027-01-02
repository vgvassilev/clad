// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify 2>&1 | %filecheck %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -enable-tbr %s -I%S/../../include -fsyntax-only -Xclang -verify

#include "clad/Differentiator/Differentiator.h"


double fn_StmtExpr(double x, double y) {
  double val = ({ double z = y; x + z; }); // expected-warning {{statement kind 'StmtExpr' is not supported}} // expected-warning {{statement kind 'StmtExpr' is not supported}}
  return 0;
}

// The tangent of a variable whose initializer has none must not be left
// uninitialized.
double fn_StmtExpr_used(double x) {
  double val = ({ double z = 1; z; }); // expected-warning {{statement kind 'StmtExpr' is not supported}}
  return val + x;
}

// CHECK: double fn_StmtExpr_used_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_val = 0.;
// CHECK-NEXT:     double val = ({
// CHECK-NEXT:         double z = 1;
// CHECK-NEXT:         z;
// CHECK-NEXT:     });
// CHECK-NEXT:     return _d_val + _d_x;
// CHECK-NEXT: }

// A copied lambda keeps its closure type: the body it shares with the original
// is not reported as a clad bug.
double fn_StmtExpr_lambda(double x) {
  double val = ({ double z = 1; [z] { return z; }(); }); // expected-warning {{statement kind 'StmtExpr' is not supported}}
  return val + x;
}

// CHECK: double fn_StmtExpr_lambda_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_val = 0.;
// CHECK-NEXT:     double val = ({
// CHECK-NEXT:         double z = 1;
// CHECK-NEXT:         [z] {
// CHECK-NEXT:             return z;
// CHECK-NEXT:         }();
// CHECK-NEXT:     });
// CHECK-NEXT:     return _d_val + _d_x;
// CHECK-NEXT: }

double fn_indirect_call_init(double x, double (*fp)(double)) {
  double r = fp(x); // expected-warning {{differentiation of indirect calls is not supported}}
  return r + x;
}

// CHECK: double fn_indirect_call_init_darg0(double x, double (*fp)(double)) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_r = 0.;
// CHECK-NEXT:     double r = fp(x);
// CHECK-NEXT:     return _d_r + _d_x;
// CHECK-NEXT: }

double id(double x) {
   return x;
}

double (*id_ptr)(double) = id; // expected-warning {{gradient uses a global variable 'id_ptr'; rerunning the gradient requires 'id_ptr' to be reset}}

double fn_indirect_call(double x, double y) {
  y = id_ptr(x); // expected-warning {{differentiation of indirect calls is not supported}}
  return 1;
}

int main() {
    clad::gradient(fn_StmtExpr);
    clad::differentiate(fn_StmtExpr, "x");
    clad::differentiate(fn_StmtExpr_used, "x");
    clad::differentiate(fn_StmtExpr_lambda, "x");
    clad::differentiate(fn_indirect_call_init, "x");
    clad::gradient<clad::opts::disable_tbr>(fn_indirect_call);
}
