// RUN: %cladclang -std=c++17 %s -I%S/../../include -Xclang -verify -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// Returning an expression without a derivative (such as an unsupported GNU
// StmtExpr) leaves Expr_dx null. VisitReturnStmt must emit a zero tangent in
// forward and pushforward modes and handle void return expressions cleanly.

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

struct Point {
  double a;
};

struct DefCtor {
  double a;
  DefCtor() : a(0) {}
  DefCtor(double v) : a(v) {}
};

double g = 1.0;

// expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
double f_stmt(double x) { return ({ double t = x * x; t + 1; }); }
// CHECK: double f_stmt_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     return 0.;
// CHECK-NEXT: }

// expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
auto f_auto(double x) { return ({ x * x + 1.0; }); }

// expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
Point f_struct(double x) { return ({ Point{x}; }); }
// CHECK: Point f_struct_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     return {0.};
// CHECK-NEXT: }

// expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
DefCtor f_defctor(double x) { return ({ DefCtor{x}; }); }
// CHECK: DefCtor f_defctor_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     return {};
// CHECK-NEXT: }

// expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
double* f_ptr(double x) { return ({ &g; }); }
// CHECK: double *f_ptr_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     return nullptr;
// CHECK-NEXT: }

// expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
double helper_pf(double x) { return ({ x * x + 1.0; }); }
// CHECK: inline clad::ValueAndPushforward<double, double> helper_pf_pushforward(double x, double _d_x) {
// CHECK-NEXT:     return {({
// CHECK-NEXT:         x * x + 1.;
// CHECK-NEXT:     }), 0.};
// CHECK-NEXT: }
double f_push(double x) { return x + 2.0 * helper_pf(x); }

// expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
Point helper_pf_pt(double x) { return ({ Point{x}; }); }
double f_push_pt(double x) { return x + helper_pf_pt(x).a; }

// expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
void helper_void_pf(double x) { return ({ (void)x; }); }
double f_void_pf(double x) {
  helper_void_pf(x);
  return x * x;
}

void f_void(double x, double& out) {
  out = x;
  // expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
  return ({ (void)x; });
}

void f_void_early(double x, double& out) {
  if (x < 0)
    return;
  out = x;
  // expected-warning@+1 {{statement kind 'StmtExpr' is not supported}}
  return ({ (void)x; });
}

int main() {
  printf("%.2f %.2f %.2f %.2f %d\n",
         clad::differentiate(f_stmt, "x").execute(3.0),
         clad::differentiate(f_auto, "x").execute(3.0),
         clad::differentiate(f_struct, "x").execute(3.0).a,
         clad::differentiate(f_defctor, "x").execute(3.0).a,
         clad::differentiate(f_ptr, "x").execute(3.0) == nullptr);
  // CHECK-EXEC: 0.00 0.00 0.00 0.00 1

  printf("%.2f %.2f %.2f\n",
         clad::differentiate(f_push, "x").execute(3.0),
         clad::differentiate(f_push_pt, "x").execute(3.0),
         clad::differentiate(f_void_pf, "x").execute(3.0));
  // CHECK-EXEC: 1.00 1.00 6.00

  double out = 0;
  printf("%.2f %.2f %.2f\n",
         clad::differentiate(f_void, "x").execute(3.0, out),
         clad::differentiate(f_void_early, "x").execute(-3.0, out),
         clad::differentiate(f_void_early, "x").execute(3.0, out));
  // CHECK-EXEC: 1.00 0.00 1.00
}
