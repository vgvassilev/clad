// RUN: %cladclang -fsyntax-only -ferror-limit=0 -std=c++17 \
// RUN:   -Xclang -verify=expected,refused -I%S/../../include %s
// RUN: %cladclang -DACCEPTED -std=c++17 -I%S/../../include %s -o %t \
// RUN:   -Xclang -verify 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

// Reverse mode points the adjoint of a global pointer at the adjoint of an
// object only where the differentiated code assigns the pointer. Until then
// the adjoint is null: what the pointer points to when the gradient starts has
// no adjoint. A derivative that needs it is refused, instead of a gradient that
// dereferences null. The second run builds and executes only the gradients
// that are accepted.

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

struct P { double x; };
P obj, other; // expected-warning {{gradient uses a global variable 'obj'; rerunning the gradient requires 'obj' to be reset}} \
              // refused-warning {{gradient uses a global variable 'other'; rerunning the gradient requires 'other' to be reset}}
P* gp = &obj; // expected-warning {{gradient uses a global variable 'gp'; rerunning the gradient requires 'gp' to be reset}} \
              // refused-note 3 {{'gp' has no derivative to point to until the differentiated code assigns it; assign it before the access, or pass what it points to as a parameter}}
double gd = 0; // expected-warning {{gradient uses a global variable 'gd'; rerunning the gradient requires 'gd' to be reset}}
double* gv = &gd; // expected-warning {{gradient uses a global variable 'gv'; rerunning the gradient requires 'gv' to be reset}} \
                  // refused-note 4 {{'gv' has no derivative to point to until the differentiated code assigns it; assign it before the access, or pass what it points to as a parameter}}
void add_scaled(double* out, double x) {
  *out += *gv * x; // refused-error {{cannot differentiate this access through 'gv': the derivative of what it points to is unknown here}}
}

#ifndef ACCEPTED
//===--- Refused ----------------------------------------------------------===//

// The reproducer from the issue.
double write_read(double a) {
  gp->x = a * a; // refused-error {{cannot differentiate this access through 'gp': the derivative of what it points to is unknown here}}
  return gp->x * a;
}

// The access comes before the assignment.
double assigned_after(double a) {
  double r = gp->x * a; // refused-error {{cannot differentiate this access through 'gp': the derivative of what it points to is unknown here}}
  gp = &obj;
  return r;
}

// The assignment may not have run.
double one_branch(double a) {
  if (a > 0)
    gp = &obj;
  return gp->x * a; // refused-error {{cannot differentiate this access through 'gp': the derivative of what it points to is unknown here}}
}

// The value is followed into a local copy.
double local_copy(double a) {
  double* p = gv; // refused-note {{'p' is copied from 'gv' here}}
  return *p * a; // refused-error {{cannot differentiate this access through 'gv': the derivative of what it points to is unknown here}}
}

// A callee is handed the adjoint as it is, and a derivative clad cannot see
// into is refused where it is handed it.
double square_into(double* p, double x) { // refused-note {{'p' is copied from 'gv' here}}
  return *p * x; // refused-error {{cannot differentiate this access through 'gv': the derivative of what it points to is unknown here}}
}
double passed(double a) {
  return square_into(gv, a); // refused-note {{in the derivative of 'square_into', called here}}
}
double scale_by(double* p, double x);
namespace clad {
namespace custom_derivatives {
void scale_by_pullback(double* p, double x, double d_y, double* d_p,
                       double* d_x) {
  *d_p += d_y * x;
  *d_x += d_y * *p;
}
} // namespace custom_derivatives
} // namespace clad
double custom(double a) {
  return scale_by(gv, a); // refused-error {{cannot differentiate passing 'gv' to 'scale_by': the derivative of what it points to is unknown here}}
}

// The pullback of a callee reads the adjoint the caller left.
double callee_reads(double a) {
  double r = 0;
  add_scaled(&r, a); // refused-note {{in the derivative of 'add_scaled', called here}}
  return r;
}

// A call that may reassign the pointer does so without its adjoint, also in a
// later iteration of a loop.
P* gq = &obj; // refused-warning {{gradient uses a global variable 'gq'; rerunning the gradient requires 'gq' to be reset}}
void point_at_other() { gq = &other; }
double reassigned_in_loop(double a) {
  gq = &obj;
  double r = 0;
  for (int i = 0; i < 2; ++i) {
    r += gq->x * a; // refused-error {{cannot differentiate this access through 'gq': the derivative of what it points to is unknown here}}
    point_at_other(); // refused-note {{'gq' may be reassigned by this call to 'point_at_other', which does not update its derivative}}
  }
  return r;
}
void bind(P*& r) { r = &other; }
double passed_by_reference(double a) {
  gq = &obj;
  bind(gq); // refused-note {{'gq' is passed by reference to 'bind' here, which may reassign it without updating its derivative}}
  return gq->x * a; // refused-error {{cannot differentiate this access through 'gq': the derivative of what it points to is unknown here}}
}

// A global reference cannot be given an adjoint at all.
P& gr = obj; // refused-note {{pass what 'gr' refers to as a parameter instead}}
double reference(double a) {
  gr.x = a; // refused-error {{cannot differentiate this use of the global reference 'gr': clad cannot give a reference a derivative}}
  return a;
}

void refused() {
  clad::gradient(write_read);
  clad::gradient(assigned_after);
  clad::gradient(one_branch);
  clad::gradient(local_copy);
  clad::gradient(passed);
  clad::gradient(custom);
  clad::gradient(callee_reads);
  clad::gradient(reassigned_in_loop);
  clad::gradient(passed_by_reference);
  clad::gradient(reference);
}
#endif // ACCEPTED

//===--- Accepted ---------------------------------------------------------===//

// The adjoint is known once the differentiated code assigns the pointer.
// f = a^3, f' = 3a^2.
double assigned(double a) {
  gp = &obj;
  gp->x = a * a;
  return gp->x * a;
}

// CHECK: void assigned_grad(double a, double *_d_a) {
// CHECK:     _d_gp = &_d_obj;
// CHECK-NEXT:     gp = &obj;

double early_return(double a) {
  if (a < 0)
    return a;
  gp = &obj;
  gp->x = a * a;
  return gp->x * a;
}

double in_each_iteration(double a) {
  double r = 0;
  for (int i = 0; i < 1; ++i) {
    gp = &obj;
    gp->x = a * a;
    r += gp->x * a;
  }
  return r;
}

// A callee reads the adjoint the caller gave the pointer. f = 3a, f' = 3.
double callee_reads_assigned(double a) {
  gv = &gd;
  gd = 3;
  double r = 0;
  add_scaled(&r, a); // expected-warning {{'add_scaled' reads the global 'gv' through a pointer or reference; clad does not differentiate through it}}
  return r;
}

// A pointer tested, compared or copied without being accessed through needs
// no adjoint, nor does a condition, which is not differentiated. f = a^2.
double tested(double a) { return gp && gp == &obj ? a * a : a; }
double copied(double a) {
  P* p = gp;
  (void)p;
  return a * a;
}
double in_condition(double a) { return gp->x > 0 ? a * a : a; }

#define TEST(F, want)                                                          \
  {                                                                            \
    double d = 0;                                                              \
    clad::gradient(F).execute(a, &d);                                          \
    printf("%s %.2f %.2f\n", #F, d, want);                                     \
  }

int main() {
  double a = 2;
  TEST(assigned, 3 * a * a);              // CHECK-EXEC: assigned 12.00 12.00
  TEST(early_return, 3 * a * a);          // CHECK-EXEC: early_return 12.00 12.00
  TEST(in_each_iteration, 3 * a * a);     // CHECK-EXEC: in_each_iteration 12.00 12.00
  TEST(callee_reads_assigned, 3.0);       // CHECK-EXEC: callee_reads_assigned 3.00 3.00
  TEST(tested, 2 * a);                    // CHECK-EXEC: tested 4.00 4.00
  TEST(copied, 2 * a);                    // CHECK-EXEC: copied 4.00 4.00
  obj.x = 1;
  TEST(in_condition, 2 * a);              // CHECK-EXEC: in_condition 4.00 4.00
}
