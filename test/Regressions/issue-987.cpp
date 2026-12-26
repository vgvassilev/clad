// RUN: %cladclang -I%S/../../include %s -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// Verify generated constant literals use the target expression/variable type
// rather than hardcoded int (issue #987).

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

// 1. Templated custom pullback: fails to compile on master because m_Pullback
//    used int 1, causing conflicting template deduction for T (double vs int).
double scaled_op(double x, double y) { return x * 3.0 + y * 5.0; }

namespace clad {
namespace custom_derivatives {
template <typename T>
void scaled_op_pullback(T x, T y, T d_out, T* d_x, T* d_y) {
  *d_x += 3 * d_out;
  *d_y += 5 * d_out;
}
} // namespace custom_derivatives
} // namespace clad

double use_templated_pullback(double x, double y) { return scaled_op(x, y); }

// CHECK: void use_templated_pullback_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         double _r1 = 0.;
// CHECK-NEXT:         clad::custom_derivatives::scaled_op_pullback(x, y, 1., &_r0, &_r1);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:         *_d_y += _r1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// 2. Class-returning non_differentiable call: fails to compile on master
//    because VisitCallExpr returned int 0 as the derivative of Box / NonAgg.
struct Box {
  double v;
};

struct NonAgg {
  double v;
  NonAgg() : v(0.0) {}
  explicit NonAgg(double x) : v(x) {}
};

Box __attribute__((annotate("non_differentiable"))) make_box(double x) {
  return {x};
}

NonAgg __attribute__((annotate("non_differentiable"))) make_nonagg(double x) {
  return NonAgg(x);
}

double use_nondiff_class(double x) {
  Box b = make_box(x);
  NonAgg n = make_nonagg(x);
  return (b.v + n.v) * x;
}

// CHECK: double use_nondiff_class_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1.;
// CHECK-NEXT:     Box _d_b = {0.};
// CHECK-NEXT:     Box b = make_box(x);
// CHECK-NEXT:     NonAgg _d_n = {};
// CHECK-NEXT:     NonAgg n = make_nonagg(x);
// CHECK-NEXT:     double _t0 = (b.v + n.v);
// CHECK-NEXT:     return (_d_b.v + _d_n.v) * x + _t0 * _d_x;
// CHECK-NEXT: }

struct Holder {
  Box __attribute__((annotate("non_differentiable"))) b;
};

double use_nondiff_member(Holder h, double x) {
  Box local = h.b;
  return local.v * x;
}

// CHECK: double use_nondiff_member_darg1(Holder h, double x) {
// CHECK-NEXT:     Holder _d_h = {{[{][{]0\.[}][}]}};
// CHECK-NEXT:     double _d_x = 1.;
// CHECK-NEXT:     Box _d_local = {0.};
// CHECK-NEXT:     Box local = h.b;
// CHECK-NEXT:     double &_t0 = local.v;
// CHECK-NEXT:     return _d_local.v * x + _t0 * _d_x;
// CHECK-NEXT: }

double use_nondiff_call_member(double x) { return make_box(x).v * x; }

// CHECK: double use_nondiff_call_member_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1.;
// CHECK-NEXT:     double _t0 = make_box(x).v;
// CHECK-NEXT:     return _t0 * _d_x;
// CHECK-NEXT: }

// 3. Void left operand of a comma operator in reverse mode: getZeroInit(void)
//    returns nullptr instead of int 0.
void touch(double& x) { x *= 2.0; }

double void_comma(double x) {
  return (touch(x), x);
}

// CHECK: void void_comma_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += 1.;
// CHECK-NEXT:         touch_pullback(x, _d_x);
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT: }

// 4. Typed forward/reverse seeds and bool/non_differentiable scalar literals.
double __attribute__((annotate("non_differentiable"))) non_diff_double(double x) {
  return x * 2.0;
}

float __attribute__((annotate("non_differentiable"))) non_diff_float(float x) {
  return x * 2.0f;
}

double forward_nondiff_double(double x) { return non_diff_double(x); }

// CHECK: double forward_nondiff_double_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1.;
// CHECK-NEXT:     return 0.;
// CHECK-NEXT: }

float forward_nondiff_float(float x) { return non_diff_float(x); }

// CHECK: float forward_nondiff_float_darg0(float x) {
// CHECK-NEXT:     float _d_x = 1.F;
// CHECK-NEXT:     return 0.F;
// CHECK-NEXT: }

bool forward_bool(double x) { return true; }

// CHECK: clad::ValueAndPushforward<bool, bool> forward_bool_pushforward(double x, double _d_x) {
// CHECK-NEXT:     return {true, false};
// CHECK-NEXT: }

double call_bool(double x) { return forward_bool(x) ? x : 0.0; }

// 5. PredefinedExpr (__func__) in forward and reverse mode, including in a
//    conditional operator alongside a string literal.
double use_predefined_fwd(double x) {
  const char* name = __func__;
  return name[0] ? x * 2.0 : 0.0;
}

double use_predefined_cond(double x, bool b) {
  const char* s = b ? __func__ : "y";
  (void)s;
  return x;
}

double use_predefined_rev(double x) {
  const char* name = __func__;
  return name[0] ? x * 2.0 : 0.0;
}

int main() {
  double dx = 0.0, dy = 0.0;
  clad::gradient(use_templated_pullback).execute(2.0, 4.0, &dx, &dy);
  printf("%.2f %.2f\n", dx, dy); // CHECK-EXEC: 3.00 5.00

  printf("%.2f\n", clad::differentiate(use_nondiff_class, "x").execute(3.0)); // CHECK-EXEC: 6.00
  printf("%.2f\n", clad::differentiate(use_nondiff_member, "x").execute(Holder{{4.0}}, 3.0)); // CHECK-EXEC: 4.00
  printf("%.2f\n", clad::differentiate(use_nondiff_call_member, "x").execute(3.0)); // CHECK-EXEC: 3.00

  dx = 0.0;
  clad::gradient(void_comma).execute(3.0, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 2.00

  printf("%.2f\n", clad::differentiate(forward_nondiff_double, "x").execute(3.0)); // CHECK-EXEC: 0.00
  printf("%.2f\n", clad::differentiate(forward_nondiff_float, "x").execute(3.0f)); // CHECK-EXEC: 0.00
  printf("%.2f\n", clad::differentiate(call_bool, "x").execute(2.0)); // CHECK-EXEC: 1.00
  printf("%.2f\n", clad::differentiate(use_predefined_fwd, "x").execute(2.0)); // CHECK-EXEC: 2.00
  printf("%.2f\n", clad::differentiate(use_predefined_cond, "x").execute(2.0, true)); // CHECK-EXEC: 1.00

  dx = 0.0;
  clad::gradient(use_predefined_rev).execute(2.0, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 2.00
}
