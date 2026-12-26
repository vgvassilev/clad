// RUN: %cladclang -std=c++17 %s -I%S/../../include -o%t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <utility>

struct S {
  double* p;
  const double& operator[](int i) const { return *(p + i); }
  double* m(double* out, const double& k) const {
    *out += *p * k;
    return out;
  }
};

// CHECK: inline clad::ValueAndAdjoint<const double &, double &> operator_subscript_reverse_forw(const S *self, int i, S *_d_this, int _d_i) {

double* h(double* out, const S& s, const double& k) {
  const double& z = 0.0;
  double v = s[0];
  *out = *out * k + v + z;
  return out;
}

// CHECK: clad::ValueAndAdjoint<double *, double *> h_reverse_forw(double *out, const S &s, const double &k, double *_d_out, S &_d_s, double &_d_k, clad::restore_tracker &_tracker0) {
// CHECK-NOT: const_cast
// CHECK: double _d_z = 0.;
// CHECK: operator_subscript_reverse_forw(&s, 0, &_d_s, 0)
// CHECK: inline clad::ValueAndAdjoint<double *, double *> m_reverse_forw(const S *self, double *out, const double &k, S *_d_this, double *_d_out, double &_d_k, clad::restore_tracker &_tracker0) {

double g(double* out, const S& s) {
  const double c = 2.0;
  double* p = h(out, s, c);
  double* q = h(p, std::move(s), 3.0);
  double* r = s.m(q, 1.0);
  return *r;
}

// CHECK: double g_reverse_forw(double *out, const S &s, double *_d_out, S &_d_s, clad::restore_tracker &_tracker0) {
// CHECK-NOT: const_cast
// CHECK: double _d_c = 0.;
// CHECK: _t0 = h_reverse_forw(out, s, c, _d_out, _d_s, _d_c, _tracker0);
// CHECK: double _r{{[0-9]+}} = 0.;
// CHECK: _t1 = h_reverse_forw(p, {{.*}}, 3., _d_p, _d_s, _r{{[0-9]+}}, _tracker0);
// CHECK: double _r{{[0-9]+}} = 0.;
// CHECK: _t2 = m_reverse_forw(&s, q, 1., &_d_s, _d_q, _r{{[0-9]+}}, _tracker0);

void w(double* out, const S& s) { *out += 5.0 * s.p[0]; }

namespace clad::custom_derivatives {
void w_reverse_forw(double* out, const S& s, double* d_out, S& d_s) {
  w(out, s);
}
void w_pullback(double* out, const S& s, double* d_out, S* d_s) {
  d_s->p[0] += 5.0 * *d_out;
}
} // namespace clad::custom_derivatives

struct A {
  double* ptr;
  double v;
  A(double* p, const double& k) : ptr(p), v(*p * k) { *ptr += k; }
};

// CHECK: inline clad::ValueAndAdjoint<A, A> constructor_reverse_forw(clad::Tag<A>, double *p, const double &k, double *_d_p, double &_d_k) {

double f(double x, double* out) {
  double a[1] = {x};
  S s{a};
  g(out, s);
  w(out, s);
  A r(out, 4.0);
  return r.v + *r.ptr;
}

// CHECK-LABEL: void f_grad(double x, double *out, double *_d_x, double *_d_out) {
// CHECK: g_reverse_forw(out, s, _d_out, _d_s, _tracker0);
// CHECK: w_reverse_forw(out, s, _d_out, _d_s);
// CHECK: constructor_reverse_forw(clad::Tag<A>(), out, 4., _d_out, _r{{[0-9]+}})

int main() {
  double out = 1.0, dx = 0.0, dout = 0.0;
  clad::gradient(f).execute(3.0, &out, &dx, &dout);
  printf("%.2f %.2f\n", dx, dout); // CHECK-EXEC: 50.00 30.00
}
