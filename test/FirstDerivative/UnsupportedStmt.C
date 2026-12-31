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

double fn_mul_assign(double x) {
  double r = x;
  r *= (x ?: 2.0); // expected-warning {{statement kind 'BinaryConditionalOperator' is not supported}}
  return r;
}

// CHECK: double fn_mul_assign_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_r = _d_x;
// CHECK-NEXT:     double r = x;
// CHECK-NEXT:     double _t0 = x ?: 2.;
// CHECK-NEXT:     _d_r = _d_r * _t0;
// CHECK-NEXT:     r *= _t0;
// CHECK-NEXT:     return _d_r;
// CHECK-NEXT: }

double fn_div_assign(double x) {
  double r = x;
  r /= (x ?: 2.0); // expected-warning {{statement kind 'BinaryConditionalOperator' is not supported}}
  return r;
}

double fn_div(double x) {
  return x / (x ?: 2.0); // expected-warning {{statement kind 'BinaryConditionalOperator' is not supported}}
}

double fn_div_left(double x) {
  return (x ?: 2.0) / x; // expected-warning {{statement kind 'BinaryConditionalOperator' is not supported}}
}

// A pointer has no zero tangent to give: reading through it would be invalid.
double fn_pointer(double x) {
  double a[2] = {x, 2 * x};
  double* p = a;
  return *(p ?: a) * x; // expected-warning {{statement kind 'BinaryConditionalOperator' is not supported}}
}

double fn_vector(double x) {
  double r = 3;
  r = (x ?: 2.0); // expected-warning {{statement kind 'BinaryConditionalOperator' is not supported}}
  return r * x;
}

int main() {
    clad::gradient(fn_StmtExpr);
    clad::differentiate(fn_StmtExpr, "x");
    clad::differentiate(fn_StmtExpr_used, "x");
    clad::differentiate(fn_indirect_call_init, "x");
    clad::gradient<clad::opts::disable_tbr>(fn_indirect_call);
    clad::differentiate(fn_mul_assign, "x");
    clad::differentiate(fn_div_assign, "x");
    clad::differentiate(fn_div, "x");
    clad::differentiate(fn_div_left, "x");
    clad::differentiate(fn_pointer, "x");
    clad::differentiate<clad::opts::vector_mode>(fn_vector, "x");
}
