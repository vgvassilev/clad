// RUN: %cladclang %s -I%S/../../include -lpthread -std=c++17 -oConcurrencyThread.out 2>&1 | %filecheck %s
// RUN: ./ConcurrencyThread.out | %filecheck_exec %s
// XFAIL: valgrind

// Reverse-mode std::thread support.
// Covered: noop+join, pointer / std::ref / std::cref shared workers, named
// and temporary functors (incl. multi-arg), multi-arg free functions, &f,
// workers taking a reference_wrapper, multiple threads, threads in a loop,
// workers that overwrite what they read, joinable.
// Not covered: lambda callables (diagnosed), detach (diagnosed; join required),
// parallel reverse sweeps.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"

#include <cstdio>
#include <functional>
#include <thread>

void thread_noop() {}

double f_thread_noop(double x) {
  std::thread t(thread_noop);
  t.join();
  return x * x;
}

void set_y(double x, double* y) { *y = x * x; }

double f_thread_ptr(double x) {
  double y = 0.0;
  std::thread t(set_y, x, &y);
  t.join();
  return y;
}

void set_y_ref(double x, double& y) { y = x * x; }

double f_thread_ref(double x) {
  double y = 0.0;
  std::thread t(set_y_ref, x, std::ref(y));
  t.join();
  return y;
}

struct SquareTo {
  void operator()(double v, double* out) const { *out = v * v; }
};

double f_thread_functor(double x) {
  double y = 0.0;
  std::thread t(SquareTo{}, x, &y);
  t.join();
  return y;
}

struct ScaleByRef {
  void operator()(double& r) const { r *= 2.0; }
};

double f_thread_functor_ref(double x) {
  std::thread t(ScaleByRef{}, std::ref(x));
  t.join();
  return x;
}

void add2(double a, double b, double* out) { *out = a + b; }

double f_thread_two_args(double x, double y) {
  double z = 0.0;
  std::thread t(add2, x, y, &z);
  t.join();
  return z;
}

void add3_to_first(double& a, double b, double c) { a += b + c; }

double f_thread_three_args(double x, double y, double z) {
  std::thread t(add3_to_first, std::ref(x), y, z);
  t.join();
  return x;
}

void inc_ref(double& r) { r += 1.0; }

double f_thread_two(double x) {
  std::thread t1(inc_ref, std::ref(x));
  t1.join();
  std::thread t2(inc_ref, std::ref(x));
  t2.join();
  return x;
}

double f_thread_parallel(double x, double y) {
  std::thread t1(inc_ref, std::ref(x));
  std::thread t2(inc_ref, std::ref(y));
  t1.join();
  t2.join();
  return x + y;
}

double f_thread_joinable(double x) {
  std::thread t(inc_ref, std::ref(x));
  bool j = t.joinable();
  if (j)
    t.join();
  return x;
}

// A worker that overwrites what it reads: its pullback must start from the
// values the thread found, which its restore_tracker puts back.
void sq(double& r) { r = r * r; }

double f_sq_ref(double x) {
  std::thread t(sq, std::ref(x));
  t.join();
  return x;
}

void sq_ptr(double* p) { *p = *p * *p; }

double f_sq_ptr(double x) {
  std::thread t(sq_ptr, &x);
  t.join();
  return x;
}

struct SqRef {
  void operator()(double& r) const { r = r * r; }
};

double f_sq_functor(double x) {
  std::thread t(SqRef{}, std::ref(x));
  t.join();
  return x;
}

struct SqHeld {
  double* p;
  void operator()() const { *p = *p * *p; }
};

double f_sq_held(double x) {
  SqHeld h{&x};
  std::thread t(h);
  t.join();
  return x;
}

double f_sq_two(double x) {
  std::thread t1(sq, std::ref(x));
  t1.join();
  std::thread t2(sq, std::ref(x));
  t2.join();
  return x;
}

double f_sq_loop(double x) {
  for (int i = 0; i < 2; ++i) {
    std::thread t(sq, std::ref(x));
    t.join();
  }
  return x;
}

double f_sq_after_read(double x) {
  double y = x * x;
  std::thread t(sq, std::ref(x));
  t.join();
  return y * x;
}

void mul(double& a, double b) { a = a * b; }

double f_mul(double x, double y) {
  std::thread t(mul, std::ref(x), y);
  t.join();
  return x * y;
}

void set_sq(const double& a, double& b) { b = a * a; }

double f_set_cref(double x) {
  double b = 0;
  std::thread t(set_sq, std::cref(x), std::ref(b));
  t.join();
  return b;
}

void mul_ref(double& a, double& b) { a = a * b; }

double f_mul_ref(double x, double y) {
  std::thread t(mul_ref, std::ref(x), std::ref(y));
  t.join();
  return x * y;
}

// The worker takes the wrapper itself and writes through a reference to it.
void rw(std::reference_wrapper<double> r) {
  double& v = r;
  v = v * v;
}

double f_rw(double x) {
  std::thread t(rw, std::ref(x));
  t.join();
  return x;
}

double f_rw_loop(double x) {
  for (int i = 0; i < 2; ++i) {
    std::thread t(rw, std::ref(x));
    t.join();
  }
  return x;
}

// Reads the referent, then writes it through a reference bound to the wrapper.
void h(std::reference_wrapper<double> r, double& o) {
  o = r * r;
  double& v = r;
  v = v * v;
}

double f_h(double x) {
  double y = 0;
  std::thread t(h, std::ref(x), std::ref(y));
  t.join();
  return y * x;
}

// A temporary functor in a loop: its pullback needs it in the reverse sweep.
double f_sq_functor_loop(double x) {
  for (int i = 0; i < 2; ++i) {
    std::thread t(SqRef{}, std::ref(x));
    t.join();
  }
  return x;
}

double f_sq_addr(double x) {
  std::thread t(&sq, std::ref(x));
  t.join();
  return x;
}

// A wrapper of the worker's own local, with several threads alive at once:
// recording the local would keep an address on a stack that is gone by the
// reverse sweep.
void k(double* a) {
  double t = *a;
  std::reference_wrapper<double> r(t);
  double& v = r;
  v = v * v;
  *a = v;
}

double f_k_five(double x) {
  double y0 = x, y1 = x, y2 = x, y3 = x, y4 = x;
  std::thread t0(k, &y0);
  std::thread t1(k, &y1);
  std::thread t2(k, &y2);
  std::thread t3(k, &y3);
  std::thread t4(k, &y4);
  t0.join();
  t1.join();
  t2.join();
  t3.join();
  t4.join();
  return y0 + y4;
}

// A rebound wrapper refers to what it was last bound to, so the write through
// it is recorded.
void k2(double* a) {
  double t = 1;
  std::reference_wrapper<double> s(*a);
  std::reference_wrapper<double> r(t);
  r = s;
  double& v = r;
  v = v * v;
}

double f_k2(double x) {
  std::thread t(k2, &x);
  t.join();
  return x;
}

double sq_returns(double& r) {
  r = r * r;
  return r;
}

double f_sq_returns(double x) {
  std::thread t(sq_returns, std::ref(x));
  t.join();
  return x;
}

struct CLAD_NONDIFFERENTIABLE Opaque {
  int v;
};

void sq_opaque(double& r, Opaque* /*o*/) { r = r * r; }

double f_sq_opaque(double x) {
  Opaque o{1};
  std::thread t(sq_opaque, std::ref(x), &o);
  t.join();
  return x;
}

// The functor has no adjoint of its own.
struct FunctorHolder {
  CLAD_NONDIFFERENTIABLE SqRef f;
};

double f_sq_functor_member(double x) {
  FunctorHolder holder;
  std::thread t(holder.f, std::ref(x));
  t.join();
  return x;
}

struct SqInto {
  double* out;
  void operator()(double v) const { *out = v * v; }
};

// A constructor_pullback of std::thread that is not a no-op runs before the
// worker's pullback.
int threadPullbacks = 0;

namespace clad {
namespace custom_derivatives {
namespace class_functions {
void constructor_pullback(::SqInto& /*f*/, double& /*v*/,
                          ::std::thread* /*dthis*/, ::SqInto* /*d_f*/,
                          double* /*d_v*/) noexcept {
  ++threadPullbacks;
}
} // namespace class_functions
} // namespace custom_derivatives
} // namespace clad

double f_sq_into(double x) {
  double out = 0;
  SqInto s{&out};
  std::thread t(s, x);
  t.join();
  return out;
}

// CHECK: void f_thread_noop_grad(double x, double *_d_x) {
// CHECK: clad::custom_derivatives::class_functions::constructor_reverse_forw
// CHECK: clad::custom_derivatives::class_functions::join_reverse_forw

// CHECK: void f_thread_ptr_grad(double x, double *_d_x) {
// CHECK: set_y_pullback

// CHECK: void f_thread_ref_grad(double x, double *_d_x) {
// CHECK: clad::custom_derivatives::std::ref_reverse_forw
// CHECK: set_y_ref_pullback

// CHECK: void f_thread_functor_grad(double x, double *_d_x) {
// CHECK: operator_call_pullback

// CHECK: void f_thread_functor_ref_grad(double x, double *_d_x) {
// CHECK: operator_call_pullback

// CHECK: void f_thread_two_args_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK: add2_pullback

// CHECK: void f_thread_three_args_grad(double x, double y, double z, double *_d_x, double *_d_y, double *_d_z) {
// CHECK: add3_to_first_pullback

// CHECK: void f_thread_two_grad(double x, double *_d_x) {
// CHECK: inc_ref_pullback

// CHECK: void f_thread_parallel_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK: inc_ref_pullback

// CHECK: void f_thread_joinable_grad(double x, double *_d_x) {
// CHECK: t.joinable()
// CHECK: clad::custom_derivatives::class_functions::join_reverse_forw

// CHECK: void f_sq_ref_grad(double x, double *_d_x) {
// CHECK: clad::restore_tracker _tracker0 = {};
// CHECK: _tracker0.clear();
// CHECK-NEXT: {{.*}} = clad::custom_derivatives::class_functions::thread_worker_reverse_forw(sq_reverse_forw, {{.*}}, _tracker0);
// CHECK: _tracker0.restore();
// CHECK-NEXT: sq_pullback(
// CHECK-NEXT: _tracker0.restore();

// The local h is renamed h0 in the derivative, away from the function h.
// CHECK: void f_sq_held_grad(double x, double *_d_x) {
// CHECK: clad::custom_derivatives::class_functions::thread_functor_reverse_forw(operator_call_reverse_forw, h0, &_d_h, _tracker0);
// CHECK: _tracker0.restore();
// CHECK-NEXT: operator_call_pullback(&h0, &_d_h);
// CHECK-NEXT: _tracker0.restore();

// CHECK: void f_sq_loop_grad(double x, double *_d_x) {
// CHECK: clad::tape<clad::restore_tracker> _tracker0 = {};
// CHECK: clad::push(_tracker0, clad::restore_tracker());
// CHECK: clad::back(_tracker0).restore();
// CHECK-NEXT: sq_pullback(
// CHECK-NEXT: clad::back(_tracker0).restore();
// CHECK-NEXT: clad::pop(_tracker0);

// CHECK: void f_sq_functor_loop_grad(double x, double *_d_x) {
// CHECK: clad::tape<SqRef> _t{{[0-9]+}} = {};
// CHECK: clad::push(_t[[F:[0-9]+]], SqRef({}));
// CHECK-NEXT: {{.*}}thread_functor_reverse_forw(operator_call_reverse_forw, clad::back(_t[[F]]),
// CHECK: operator_call_pullback(&clad::back(_t[[F]]),
// CHECK-NEXT: clad::back(_tracker0).restore();
// CHECK-NEXT: clad::pop(_tracker0);
// CHECK-NEXT: clad::pop(_t[[F]]);

// CHECK: void f_sq_returns_grad(double x, double *_d_x) {
// CHECK: sq_returns_pullback({{.*}}, 0.,

// CHECK: void f_sq_opaque_grad(double x, double *_d_x) {
// CHECK: sq_opaque_pullback({{.*}}, &o, &{{.*}});

// CHECK: void f_sq_functor_member_grad(double x, double *_d_x) {
// CHECK: _tracker0.restore();
// CHECK-NEXT: SqRef _r[[D:[0-9]+]] = {};
// CHECK-NEXT: operator_call_pullback(&holder.f, {{.*}}, &_r[[D]],

// CHECK: void f_sq_into_grad(double x, double *_d_x) {
// CHECK: clad::custom_derivatives::class_functions::constructor_pullback(s, x, &_d_t, &_d_s, _d_x);
// CHECK-NEXT: _tracker0.restore();
// CHECK-NEXT: operator_call_pullback(&s, x, &_d_s, _d_x);
// CHECK-NEXT: _tracker0.restore();

int main() {
  double dx = 0;

  auto g_noop = clad::gradient(f_thread_noop);
  g_noop.execute(3.0, &dx);
  printf("thread_noop: %.4f\n", dx); // CHECK-EXEC: thread_noop: 6.0000

  dx = 0;
  auto g_ptr = clad::gradient(f_thread_ptr);
  g_ptr.execute(3.0, &dx);
  printf("thread_ptr: %.4f\n", dx); // CHECK-EXEC: thread_ptr: 6.0000

  dx = 0;
  auto g_ref = clad::gradient(f_thread_ref);
  g_ref.execute(3.0, &dx);
  printf("thread_ref: %.4f\n", dx); // CHECK-EXEC: thread_ref: 6.0000

  dx = 0;
  auto g_fun = clad::gradient(f_thread_functor);
  g_fun.execute(3.0, &dx);
  printf("thread_functor: %.4f\n", dx); // CHECK-EXEC: thread_functor: 6.0000

  dx = 0;
  auto g_fun_ref = clad::gradient(f_thread_functor_ref);
  g_fun_ref.execute(3.0, &dx);
  printf("thread_functor_ref: %.4f\n", dx); // CHECK-EXEC: thread_functor_ref: 2.0000

  dx = 0;
  double dy = 0;
  auto g_two_args = clad::gradient(f_thread_two_args);
  g_two_args.execute(3.0, 4.0, &dx, &dy);
  printf("thread_2arg: %.4f %.4f\n", dx, dy); // CHECK-EXEC: thread_2arg: 1.0000 1.0000

  dx = 0;
  dy = 0;
  double dz = 0;
  auto g_three = clad::gradient(f_thread_three_args);
  g_three.execute(1.0, 2.0, 3.0, &dx, &dy, &dz);
  printf("thread_3arg: %.4f %.4f %.4f\n", dx, dy, dz); // CHECK-EXEC: thread_3arg: 1.0000 1.0000 1.0000

  dx = 0;
  auto g_two = clad::gradient(f_thread_two);
  g_two.execute(3.0, &dx);
  printf("thread_two: %.4f\n", dx); // CHECK-EXEC: thread_two: 1.0000

  dx = 0;
  dy = 0;
  auto g_par = clad::gradient(f_thread_parallel);
  g_par.execute(1.0, 2.0, &dx, &dy);
  printf("thread_par: %.4f %.4f\n", dx, dy); // CHECK-EXEC: thread_par: 1.0000 1.0000

  dx = 0;
  auto g_join = clad::gradient(f_thread_joinable);
  g_join.execute(2.0, &dx);
  printf("thread_joinable: %.4f\n", dx); // CHECK-EXEC: thread_joinable: 1.0000

  dx = 0;
  clad::gradient(f_sq_ref).execute(3.0, &dx);
  printf("sq_ref: %.4f\n", dx); // CHECK-EXEC: sq_ref: 6.0000

  dx = 0;
  clad::gradient(f_sq_ptr).execute(3.0, &dx);
  printf("sq_ptr: %.4f\n", dx); // CHECK-EXEC: sq_ptr: 6.0000

  dx = 0;
  clad::gradient(f_sq_functor).execute(3.0, &dx);
  printf("sq_functor: %.4f\n", dx); // CHECK-EXEC: sq_functor: 6.0000

  dx = 0;
  clad::gradient(f_sq_held).execute(3.0, &dx);
  printf("sq_held: %.4f\n", dx); // CHECK-EXEC: sq_held: 6.0000

  dx = 0;
  clad::gradient(f_sq_two).execute(3.0, &dx);
  printf("sq_two: %.4f\n", dx); // CHECK-EXEC: sq_two: 108.0000

  dx = 0;
  clad::gradient(f_sq_loop).execute(3.0, &dx);
  printf("sq_loop: %.4f\n", dx); // CHECK-EXEC: sq_loop: 108.0000

  dx = 0;
  clad::gradient(f_sq_after_read).execute(3.0, &dx);
  printf("sq_after_read: %.4f\n", dx); // CHECK-EXEC: sq_after_read: 108.0000

  dx = 0;
  dy = 0;
  clad::gradient(f_mul).execute(3.0, 4.0, &dx, &dy);
  printf("mul: %.4f %.4f\n", dx, dy); // CHECK-EXEC: mul: 16.0000 24.0000

  dx = 0;
  clad::gradient(f_set_cref).execute(3.0, &dx);
  printf("set_cref: %.4f\n", dx); // CHECK-EXEC: set_cref: 6.0000

  dx = 0;
  dy = 0;
  clad::gradient(f_mul_ref).execute(3.0, 4.0, &dx, &dy);
  printf("mul_ref: %.4f %.4f\n", dx, dy); // CHECK-EXEC: mul_ref: 16.0000 24.0000

  dx = 0;
  clad::gradient(f_rw).execute(3.0, &dx);
  printf("rw: %.4f\n", dx); // CHECK-EXEC: rw: 6.0000

  dx = 0;
  clad::gradient(f_rw_loop).execute(3.0, &dx);
  printf("rw_loop: %.4f\n", dx); // CHECK-EXEC: rw_loop: 108.0000

  dx = 0;
  clad::gradient(f_h).execute(3.0, &dx);
  printf("h: %.4f\n", dx); // CHECK-EXEC: h: 108.0000

  dx = 0;
  clad::gradient(f_sq_functor_loop).execute(3.0, &dx);
  printf("sq_functor_loop: %.4f\n", dx); // CHECK-EXEC: sq_functor_loop: 108.0000

  dx = 0;
  clad::gradient(f_sq_addr).execute(3.0, &dx);
  printf("sq_addr: %.4f\n", dx); // CHECK-EXEC: sq_addr: 6.0000

  dx = 0;
  clad::gradient(f_k_five).execute(3.0, &dx);
  printf("k_five: %.4f\n", dx); // CHECK-EXEC: k_five: 12.0000

  dx = 0;
  clad::gradient(f_k2).execute(3.0, &dx);
  printf("k2: %.4f\n", dx); // CHECK-EXEC: k2: 6.0000

  dx = 0;
  clad::gradient(f_sq_returns).execute(3.0, &dx);
  printf("sq_returns: %.4f\n", dx); // CHECK-EXEC: sq_returns: 6.0000

  dx = 0;
  clad::gradient(f_sq_opaque).execute(3.0, &dx);
  printf("sq_opaque: %.4f\n", dx); // CHECK-EXEC: sq_opaque: 6.0000

  dx = 0;
  clad::gradient(f_sq_functor_member).execute(3.0, &dx);
  printf("sq_functor_member: %.4f\n", dx); // CHECK-EXEC: sq_functor_member: 6.0000

  dx = 0;
  clad::gradient(f_sq_into).execute(3.0, &dx);
  printf("sq_into: %.4f %d\n", dx, threadPullbacks); // CHECK-EXEC: sq_into: 6.0000 1

  return 0;
}
