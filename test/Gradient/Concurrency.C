// RUN: %cladclang %s -I%S/../../include -oConcurrency.out 2>&1 | %filecheck %s
// RUN: ./Concurrency.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"

#include <cstdio>
#include <functional>

// --- helpers ---

double read_ref(std::reference_wrapper<double> r) { return r.get() * r.get(); }

double read_cref(std::reference_wrapper<const double> r) {
  return r.get() * r.get();
}

double read_implicit(std::reference_wrapper<double> r) {
  double& v = r;
  return v * v;
}

double mul_refs(std::reference_wrapper<double> a,
                std::reference_wrapper<double> b) {
  return a.get() * b.get();
}

double read_cref_implicit(std::reference_wrapper<const double> r) {
  const double& v = r;
  return v * v;
}

// Writes the referent through a reference bound to the wrapper passed by value.
void rw(std::reference_wrapper<double> r) {
  double& v = r;
  v = v * v;
}

// Reads the referent, then writes it through a reference bound to the wrapper.
void h(std::reference_wrapper<double> r, double& o) {
  o = r * r;
  double& v = r;
  v = v * v;
}

struct Holder {
  double a;
};

// --- reverse-mode functions ---

double f_ref(double x) { return read_ref(std::ref(x)); }

double f_cref(double x) { return read_cref(std::cref(x)); }

double f_implicit(double x) { return read_implicit(std::ref(x)); }

double f_twice_ref(double x) {
  return read_ref(std::ref(x)) + read_ref(std::ref(x));
}

double f_sum_refs(double x, double y) {
  return read_ref(std::ref(x)) + read_ref(std::ref(y));
}

double f_mul_refs(double x, double y) {
  return mul_refs(std::ref(x), std::ref(y));
}

// A wrapper held in a local variable, rather than passed straight to a callee.
double f_local_ref(double x) {
  auto r = std::ref(x);
  return r.get() * r.get();
}

// Constructing the wrapper directly instead of through std::ref.
double f_direct_ctor(double x) {
  std::reference_wrapper<double> r(x);
  return r.get() * r.get();
}

// Writing through the wrapper, so the adjoint flows back out of it.
double f_write_through(double x) {
  double y = 0;
  std::reference_wrapper<double> r(y);
  r.get() = x * x;
  return y;
}

// Implicit conversion out of a const wrapper.
double f_cref_implicit(double x) { return read_cref_implicit(std::cref(x)); }

// Wrapping a user-defined type rather than a scalar.
double f_struct_ref(double x) {
  Holder h{x};
  std::reference_wrapper<Holder> r(h);
  return r.get().a * r.get().a;
}

double f_rw(double x) {
  rw(std::ref(x));
  return x;
}

double f_rw_twice(double x) {
  rw(std::ref(x));
  rw(std::ref(x));
  return x;
}

double f_rw_loop(double x) {
  for (int i = 0; i < 2; ++i)
    rw(std::ref(x));
  return x;
}

// What is read through the wrapper is saved before the referent is overwritten.
double f_read_then_overwrite(double x) {
  std::reference_wrapper<double> r(x);
  x = r * r;
  return x;
}

double f_read_then_reassign(double x) {
  std::reference_wrapper<double> r(x);
  double z = 2 * x;
  double y = r * z;
  x = 5;
  return y;
}

// A wrapper of a local: the local dies with the call, so it is not recorded.
void k(double* a) {
  double t = *a;
  std::reference_wrapper<double> r(t);
  double& v = r;
  v = v * v;
  *a = v;
}

double f_k(double x) {
  k(&x);
  return x;
}

// A copy of a wrapper of a local designates that local too.
void k_copy(double* a) {
  double t = *a;
  std::reference_wrapper<double> r(t);
  std::reference_wrapper<double> s(r);
  double& v = s;
  v = v * v;
  *a = v;
}

double f_k_copy(double x) {
  k_copy(&x);
  return x;
}

// What a wrapper initialized otherwise refers to is unknown, so it is recorded.
void k_cast(double* a) {
  double t = *a;
  std::reference_wrapper<double> r(t);
  std::reference_wrapper<double> s =
      static_cast<std::reference_wrapper<double>>(r);
  double& v = s;
  v = v * v;
  *a = v;
}

double f_k_cast(double x) {
  k_cast(&x);
  return x;
}

double f_h(double x) {
  double y = 0;
  h(std::ref(x), y);
  return y * x;
}

// CHECK: void read_ref_pullback
// CHECK: get_reverse_forw
// CHECK: void f_ref_grad(double x, double *_d_x) {
// CHECK: clad::custom_derivatives::std::ref_reverse_forw

// CHECK: void read_cref_pullback
// CHECK: get_reverse_forw
// CHECK: void f_cref_grad(double x, double *_d_x) {
// CHECK: clad::custom_derivatives::std::cref_reverse_forw

// CHECK: void f_implicit_grad(double x, double *_d_x) {
// CHECK: clad::custom_derivatives::std::ref_reverse_forw

// CHECK: void f_mul_refs_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK: clad::custom_derivatives::std::ref_reverse_forw

// The adjoint wrapper is copy-initialized from the propagator; reference_wrapper
// has no default constructor to fall back on.
// CHECK: void f_local_ref_grad(double x, double *_d_x) {
// CHECK: {{(std::)?}}reference_wrapper<double> _d_r = _t1.adjoint;

// CHECK: void f_direct_ctor_grad(double x, double *_d_x) {
// CHECK: {{(std::)?}}reference_wrapper<double> _d_r(*_d_x);

// CHECK: void f_write_through_grad(double x, double *_d_x) {
// CHECK: {{(std::)?}}reference_wrapper<double> _d_r(_d_y);

// A const wrapper still hands back a mutable adjoint for the referent.
// CHECK: void read_cref_implicit_pullback
// CHECK: clad::ValueAndAdjoint<const double &, double &> {{.*}} = {{.*}}conversion_operator_reverse_forw(clad::Tag<{{(const double|(.*reference_wrapper<const double>::)?type) &}}>(), &r, _d_r);
// CHECK: void f_cref_implicit_grad(double x, double *_d_x) {
// CHECK: clad::custom_derivatives::std::cref_reverse_forw

// CHECK: void f_struct_ref_grad(double x, double *_d_x) {
// CHECK: {{(std::)?}}reference_wrapper<Holder> _d_r(_d_h);

// The wrapper does not own its referent, though it is passed by value, so what
// is written through v is recorded for the caller.
// CHECK: void rw_reverse_forw(std::reference_wrapper<double> r, std::reference_wrapper<double> _d_r, clad::restore_tracker &_tracker0) {
// CHECK-NEXT: double &v = r;
// CHECK-NEXT: double &_d_v = _d_r;
// CHECK-NEXT: _tracker0.store(v);
// CHECK-NEXT: v = v * v;

// CHECK: void k_reverse_forw(double *a, double *_d_a, clad::restore_tracker &_tracker0) {
// CHECK-NOT: _tracker0.store(v);
// CHECK: _tracker0.store(*a);
// CHECK-NEXT: *a = v;

// CHECK: void k_copy_reverse_forw(double *a, double *_d_a, clad::restore_tracker &_tracker0) {
// CHECK-NOT: _tracker0.store(v);
// CHECK: _tracker0.store(*a);
// CHECK-NEXT: *a = v;

// CHECK: void k_cast_reverse_forw(double *a, double *_d_a, clad::restore_tracker &_tracker0) {
// CHECK: _tracker0.store(v);
// CHECK-NEXT: v = v * v;

int main() {
  double dx = 0;

  auto g_ref = clad::gradient(f_ref);
  g_ref.execute(3.0, &dx);
  printf("ref: %.4f\n", dx); // CHECK-EXEC: ref: 6.0000

  dx = 0;
  auto g_cref = clad::gradient(f_cref);
  g_cref.execute(4.0, &dx);
  printf("cref: %.4f\n", dx); // CHECK-EXEC: cref: 8.0000

  dx = 0;
  auto g_implicit = clad::gradient(f_implicit);
  g_implicit.execute(5.0, &dx);
  printf("implicit: %.4f\n", dx); // CHECK-EXEC: implicit: 10.0000

  dx = 0;
  auto g_twice = clad::gradient(f_twice_ref);
  g_twice.execute(2.0, &dx);
  printf("twice: %.4f\n", dx); // CHECK-EXEC: twice: 8.0000

  dx = 0;
  double dy = 0;
  auto g_sum = clad::gradient(f_sum_refs);
  g_sum.execute(1.0, 2.0, &dx, &dy);
  printf("sum: %.4f %.4f\n", dx, dy); // CHECK-EXEC: sum: 2.0000 4.0000

  dx = 0;
  dy = 0;
  auto g_mul = clad::gradient(f_mul_refs);
  g_mul.execute(3.0, 4.0, &dx, &dy);
  printf("mul: %.4f %.4f\n", dx, dy); // CHECK-EXEC: mul: 4.0000 3.0000

  dx = 0;
  auto g_local = clad::gradient(f_local_ref);
  g_local.execute(3.0, &dx);
  printf("local: %.4f\n", dx); // CHECK-EXEC: local: 6.0000

  dx = 0;
  auto g_ctor = clad::gradient(f_direct_ctor);
  g_ctor.execute(3.0, &dx);
  printf("ctor: %.4f\n", dx); // CHECK-EXEC: ctor: 6.0000

  dx = 0;
  auto g_write = clad::gradient(f_write_through);
  g_write.execute(3.0, &dx);
  printf("write: %.4f\n", dx); // CHECK-EXEC: write: 6.0000

  dx = 0;
  auto g_cref_impl = clad::gradient(f_cref_implicit);
  g_cref_impl.execute(4.0, &dx);
  printf("cref_implicit: %.4f\n", dx); // CHECK-EXEC: cref_implicit: 8.0000

  dx = 0;
  auto g_struct = clad::gradient(f_struct_ref);
  g_struct.execute(3.0, &dx);
  printf("struct: %.4f\n", dx); // CHECK-EXEC: struct: 6.0000

  dx = 0;
  auto g_rw = clad::gradient(f_rw);
  g_rw.execute(3.0, &dx);
  printf("rw: %.4f\n", dx); // CHECK-EXEC: rw: 6.0000

  dx = 0;
  auto g_rw_twice = clad::gradient(f_rw_twice);
  g_rw_twice.execute(3.0, &dx);
  printf("rw_twice: %.4f\n", dx); // CHECK-EXEC: rw_twice: 108.0000

  dx = 0;
  auto g_rw_loop = clad::gradient(f_rw_loop);
  g_rw_loop.execute(3.0, &dx);
  printf("rw_loop: %.4f\n", dx); // CHECK-EXEC: rw_loop: 108.0000

  dx = 0;
  auto g_overwrite = clad::gradient(f_read_then_overwrite);
  g_overwrite.execute(3.0, &dx);
  printf("read_then_overwrite: %.4f\n", dx); // CHECK-EXEC: read_then_overwrite: 6.0000

  dx = 0;
  auto g_reassign = clad::gradient(f_read_then_reassign);
  g_reassign.execute(3.0, &dx);
  printf("read_then_reassign: %.4f\n", dx); // CHECK-EXEC: read_then_reassign: 12.0000

  dx = 0;
  auto g_h = clad::gradient(f_h);
  g_h.execute(3.0, &dx);
  printf("h: %.4f\n", dx); // CHECK-EXEC: h: 108.0000

  dx = 0;
  auto g_k = clad::gradient(f_k);
  g_k.execute(3.0, &dx);
  printf("k: %.4f\n", dx); // CHECK-EXEC: k: 6.0000

  dx = 0;
  auto g_k_copy = clad::gradient(f_k_copy);
  g_k_copy.execute(3.0, &dx);
  printf("k_copy: %.4f\n", dx); // CHECK-EXEC: k_copy: 6.0000

  dx = 0;
  auto g_k_cast = clad::gradient(f_k_cast);
  g_k_cast.execute(3.0, &dx);
  printf("k_cast: %.4f\n", dx); // CHECK-EXEC: k_cast: 6.0000

  return 0;
}
