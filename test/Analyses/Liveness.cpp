// RUN: %cladclang %s -I%S/../../include -oLiveness.out 2>&1 | %filecheck %s
// RUN: ./Liveness.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -fdisable-analysis=liveness \
// RUN:   %s -I%S/../../include -oLiveness.out 2>&1 \
// RUN:   | %filecheck --check-prefix=CHECK-OFF %s
// RUN: ./Liveness.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=liveness \
// RUN:   -DREMARKS -fsyntax-only %s -I%S/../../include 2>&1 \
// RUN:   | %filecheck --check-prefix=CHECK-REMARK %s

// A call whose results nothing reads need not run in the forward sweep: the
// reverse sweep puts back what it changed before running its pullback.

#include "clad/Differentiator/Differentiator.h"

#include <cmath>
#include <cstdio>

struct S {
  double a, b;
};

void step(S& s, double k) {
  s.a = s.a * s.b;
  s.b = s.b * k;
}

// The second call is the last thing to touch s.
void twice(S& s, double k) {
  step(s, k);
  step(s, k);
}

// The forward call is spelled step or step_reverse_forw, depending on what
// the call records.
// CHECK: void twice_pullback(S &s, double k, S *_d_s, double *_d_k) {
// CHECK: {{step|step_reverse_forw}}(s, k
// CHECK-NOT: {{step|step_reverse_forw}}(s, k
// CHECK: step_pullback(s, k
// CHECK-OFF: void twice_pullback(S &s, double k, S *_d_s, double *_d_k) {
// CHECK-OFF: {{step|step_reverse_forw}}(s, k
// CHECK-OFF: {{step|step_reverse_forw}}(s, k

// The return reads s, so the call stays.
double square(double x) {
  S s{x, 2};
  twice(s, x);
  return s.a * s.a;
}

// CHECK: void square_grad(double x, double *_d_x) {
// CHECK: {{twice|twice_reverse_forw}}(s, x

// Nothing reads s after the call.
double unread(double x) {
  S s{x, 2};
  double r = s.a * x;
  twice(s, x);
  return r;
}

// CHECK: void unread_grad(double x, double *_d_x) {
// CHECK: double r = s.a * x;
// CHECK-NOT: {{twice|twice_reverse_forw}}(s, x
// CHECK: _d_r += 1;

// Leaving a call out would leave out the writes in its arguments.
double sideEffect(double x) {
  S s{x, 2};
  int i = 0;
  double r = s.a * x;
  step(s, x + i++);
  step(s, i = 2);
  return r * i;
}

// CHECK: void sideEffect_grad(double x, double *_d_x) {
// CHECK: {{step|step_reverse_forw}}(s,
// CHECK: {{step|step_reverse_forw}}(s,
// CHECK: step_pullback(s,

// What a call writes is followed through pointers and references: nothing
// reads what these write after the call, so each is left out.
double escapes(double x) {
  S s{x, 2};
  S* p = &s;
  double r = p->a * x;
  step(s, x);
  return r;
}

// CHECK: void escapes_grad(double x, double *_d_x) {
// CHECK: double r = p->a * x;
// CHECK-NOT: {{step|step_reverse_forw}}(s, x
// CHECK: _d_r += 1;

void copyOut(S& s, double* out) { *out = s.a; }
// CHECK-REMARK-DAG: :[[@LINE-1]]:35: remark: clad keeps this store in the forward sweep of the pullback, although nothing reads what it writes
// CHECK-REMARK-DAG: :[[@LINE-2]]:35: note: the pointer parameter is not __restrict, so another one may read what this writes
// CHECK-REMARK-DAG: :[[@LINE-3]]:35: note: to avoid this, make it a store into an output nothing reads (CLAD1009)

double pointer(double x) {
  S s{x, 2};
  double o = 0;
  double* po = &o;
  double r = s.a * x;
  copyOut(s, po);
  return r;
}

// po points to o, which nothing reads after the call.
// CHECK: void pointer_grad(double x, double *_d_x) {
// CHECK: double r = s.a * x;
// CHECK-NOT: copyOut(s, po);
// CHECK: _d_r += 1;

// A builtin that only computes its value, such as sqrt, changes nothing.
void rootStep(S& s) { s.a = std::sqrt(s.a * s.b); }

double builtin(double x) {
  S s{x, 2};
  double r = s.a * x;
  rootStep(s);
  return r;
}

// CHECK: void builtin_grad(double x, double *_d_x) {
// CHECK: double r = s.a * x;
// CHECK-NOT: {{rootStep|rootStep_reverse_forw}}(s
// CHECK: _d_r += 1;

// The assignment of a class with an array member copies it with memcpy,
// which writes only what its arguments point to.
struct Arr {
  double m[2];
};
void copyIn(Arr& a, const Arr& b) { a = b; }

double arrays(double x) {
  Arr a{{x, 2}}, b{{x, 3}};
  double r = a.m[0] * x;
  copyIn(a, b);
  return r;
}

// CHECK: void arrays_grad(double x, double *_d_x) {
// CHECK: double r = a.m[0] * x;
// CHECK-NOT: {{copyIn|copyIn_reverse_forw}}(a, b
// CHECK: _d_r += 1;

// A read through the pointer after the call keeps it.
double escapesRead(double x) {
  S s{x, 2};
  S* p = &s;
  step(s, x);
  return p->a * x;
}

// CHECK: void escapesRead_grad(double x, double *_d_x) {
// CHECK: {{step|step_reverse_forw}}(s, x
// CHECK: *_d_x += p->a * 1;

// Each of these keeps its call, and says why.

// A method called on q may change where q.p points.
struct Q {
  double v;
  double* p;
  void scale(double k) { *p *= k; }
};

double holds(double x) {
  double y = x;
  Q q{x, &y};
  double r = y * x;
  q.scale(x);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: this call writes through a pointer whose target is not known, such as one an object holds
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  return r;
}

void count(S& s) {
  static int calls = 0;
  calls++;
  s.a *= 2;
}

double global(double x) {
  S s{x, 2};
  double r = s.a * x;
  count(s);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the callee, or a function it calls, writes a global
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  return r;
}

// `&o` writes o, as passing o by reference does, and nothing reads o after.
double address(double x) {
  S s{x, 2};
  double o = 0;
  double r = s.a * x;
  copyOut(s, &o);
  return r;
}

// CHECK: void address_grad(double x, double *_d_x) {
// CHECK: double r = s.a * x;
// CHECK-NOT: copyOut(s, &o);
// CHECK: _d_r += 1;

// The address of o is also taken outside the call, and *q reads o after it:
// the call stays.
double addressTwice(double x) {
  S s{x, 2};
  double o = 0;
  double* q = &o;
  double r = s.a * x;
  copyOut(s, &o);
  return r + *q;
}

// CHECK: void addressTwice_grad(double x, double *_d_x) {
// CHECK: copyOut(s, &o);

void cube(double x, double* out) { *out = x * x * x; }
// CHECK-REMARK-DAG: :[[@LINE-1]]:36: remark: clad keeps this store in the forward sweep of the pullback, although nothing reads what it writes
// CHECK-REMARK-DAG: :[[@LINE-2]]:36: note: the pointer parameter is not __restrict, so another one may read what this writes
// CHECK-REMARK-DAG: :[[@LINE-3]]:36: note: to avoid this, make it a store into an output nothing reads (CLAD1009)

// Only the return reads out. A gradient does not use the value returned.
double returned(double x) {
  double out;
  cube(x, &out);
  return out;
}

// CHECK: void returned_grad(double x, double *_d_x) {
// CHECK-NOT: cube(x, &out);
// CHECK: cube_pullback(x, &out

[[clad::non_differentiable]] void runHook(S& s, void (*hook)(S&)) {
  if (hook)
    hook(s);
}
void callHook(S& s) {
  runHook(s, nullptr);
  s.a *= 2;
}

double indirect(double x) {
  S s{x, 2};
  double r = s.a * x;
  callHook(s);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the callee, or a function it calls, calls through a pointer or a virtual function, so what it writes is not known
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  return r;
}

#ifdef REMARKS
void opaque(S& s);
namespace clad::custom_derivatives {
void opaque_pullback(S& s, S* d_s) { d_s->a *= 2; }
} // namespace clad::custom_derivatives

double noBody(double x) {
  S s{x, 2};
  double r = s.a * x;
  opaque(s);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the callee has no body in this file, so what else it changes is not known
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  return r;
}

// A function without a body further down, and a virtual call.
void report(double v);
namespace clad::custom_derivatives {
void report_pullback(double v, double* d_v) {}
} // namespace clad::custom_derivatives
void stepAndReport(S& s) {
  s.a *= 2;
  report(s.a);
}
struct Stepper {
  virtual void run(S& s) { s.a *= 2; }
};
void stepVirtually(Stepper& st, S& s) { st.run(s); }

double unseen(double x) {
  S s{x, 2}, t{x, 2};
  Stepper st;
  double r = s.a * t.a * x;
  stepAndReport(s);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the callee, or a function it calls, calls a function with no body in this file, so what else it does is not known
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  stepVirtually(st, t);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the callee, or a function it calls, calls through a pointer or a virtual function, so what it writes is not known
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  return r;
}

// Through an array, a pointer, a member and a reference argument.
void viaArray(S& s) {
  static double keep[1];
  keep[0] = s.a;
}
void viaPointer(S& s) {
  static double* keep = nullptr;
  *keep = s.a;
}
void viaMember(S& s) {
  static S keep;
  keep.a = s.a;
}
void viaArgument(S& s) {
  static S keep;
  step(keep, s.a);
}

double globals(double x) {
  S a{x, 2}, b{x, 2}, c{x, 2}, d{x, 2};
  double r = a.a * b.a * c.a * d.a * x;
  viaArray(a);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the callee, or a function it calls, writes a global
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  viaPointer(b);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the callee, or a function it calls, writes through a pointer whose target is not known
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  viaMember(c);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the callee, or a function it calls, writes a global
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  viaArgument(d);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the callee, or a function it calls, writes a global
  // CHECK-REMARK-DAG: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  return r;
}

#endif

void sqRef(double& v) { v = v * v; }

// The call writes t through a local reference to it, and t is read after.
double throughLocalRef(double x) {
  double t = 2 * x;
  double& rt = t;
  sqRef(rt);
  return t * x;
}

// The pullback leaves out the stores into out: its reverse sweep reads only Q
// and x, and the caller restores out where it reads it.
void matvec(const double* __restrict__ Q, const double* __restrict__ x,
            double* __restrict__ out) {
  for (int i = 0; i < 2; i++) {
    out[i] = Q[2 * i] * x[0];
    out[i] = out[i] + Q[2 * i + 1] * x[1];
  }
}

double useMatvec(double a) {
  double Q[4] = {a, 1, 2, a};
  double x[2] = {a, 3};
  double out[2];
  matvec(Q, x, out);
  return out[0] * out[1];
}

// CHECK: void matvec_pullback(const double *__restrict Q, const double *__restrict x, double *__restrict out, double *_d_Q, double *_d_x, double *_d_out) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 2; i++) {
// CHECK-NEXT:     }

// Without restrict, out may alias Q or x, which the reverse sweep reads, so
// the stores stay.
void matvecAlias(const double* Q, const double* x, double* out) {
  for (int i = 0; i < 2; i++) {
    out[i] = Q[2 * i] * x[0];
    out[i] = out[i] + Q[2 * i + 1] * x[1];
    // CHECK-REMARK-DAG: :[[@LINE-2]]:5: remark: clad keeps this store in the forward sweep of the pullback, although nothing reads what it writes
    // CHECK-REMARK-DAG: :[[@LINE-3]]:5: note: the pointer parameter is not __restrict, so another one may read what this writes
    // CHECK-REMARK-DAG: :[[@LINE-4]]:5: note: to avoid this, make it a store into an output nothing reads (CLAD1009)
    // CHECK-REMARK-DAG: :[[@LINE-4]]:5: remark: clad keeps this store in the forward sweep of the pullback, although nothing reads what it writes
    // CHECK-REMARK-DAG: :[[@LINE-5]]:5: note: the pointer parameter is not __restrict, so another one may read what this writes
    // CHECK-REMARK-DAG: :[[@LINE-6]]:5: note: to avoid this, make it a store into an output nothing reads (CLAD1009)
  }
}

double useMatvecAlias(double a) {
  double Q[4] = {a, 1, 2, a};
  double x[2] = {a, 3};
  double out[2];
  matvecAlias(Q, x, out);
  return out[0] * out[1];
}

// CHECK: void matvecAlias_pullback(const double *Q, const double *x, double *out, double *_d_Q, double *_d_x, double *_d_out) {
// CHECK:     for (i = 0; i < 2; i++) {
// CHECK-NEXT:         out[i] = Q[2 * i] * x[0];
// CHECK-NEXT:         out[i] = out[i] + Q[2 * i + 1] * x[1];
// CHECK-NEXT:     }

// The reverse sweep of the product reads out, so the stores stay.
void scaleOut(const double* __restrict__ x, double* __restrict__ out) {
  out[0] = x[0];
  out[0] = out[0] * x[1];
}

double useScaleOut(double a) {
  double x[2] = {a, a};
  double out[1];
  scaleOut(x, out);
  return out[0];
}

// CHECK: void scaleOut_pullback(const double *__restrict x, double *__restrict out, double *_d_x, double *_d_out) {
// CHECK-NEXT:     out[0] = x[0];
// CHECK-NEXT:     double _t0 = out[0];
// CHECK-NEXT:     out[0] = out[0] * x[1];

double twice(double v) { return 2 * v; }

// A call or a side effect in a stored value keeps the store. A store with
// neither, which nothing in the pullback reads, is left out.
void callOut(const double* __restrict__ x, double* __restrict__ out) {
  out[0] = twice(x[0]);
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad keeps this store in the forward sweep of the pullback, although nothing reads what it writes
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the value stored, or its index, calls a function or has a side effect
  // CHECK-REMARK-DAG: :[[@LINE-3]]:3: note: to avoid this, make it a store into an output nothing reads (CLAD1009)
}

void stepOut(const double* __restrict__ x, double* __restrict__ out) {
  int k = 1;
  out[0] = x[0] * k++;
  // CHECK-REMARK-DAG: :[[@LINE-1]]:3: remark: clad keeps this store in the forward sweep of the pullback, although nothing reads what it writes
  // CHECK-REMARK-DAG: :[[@LINE-2]]:3: note: the value stored, or its index, calls a function or has a side effect
  // CHECK-REMARK-DAG: :[[@LINE-3]]:3: note: to avoid this, make it a store into an output nothing reads (CLAD1009)
  out[1] = x[1] * k;
}

double useCallOut(double a) {
  double x[1] = {a};
  double out[1];
  callOut(x, out);
  return out[0] * a;
}

double useStepOut(double a) {
  double x[2] = {a, a};
  double out[2];
  stepOut(x, out);
  return out[0] * out[1];
}

// CHECK: void callOut_pullback(const double *__restrict x, double *__restrict out, double *_d_x, double *_d_out) {
// CHECK-NEXT:     out[0] = twice(x[0]);

// CHECK: void stepOut_pullback(const double *__restrict x, double *__restrict out, double *_d_x, double *_d_out) {
// CHECK-NEXT:     int _d_k = 0;
// CHECK-NEXT:     int k = 1;
// CHECK-NEXT:     double _t0 = k++;
// CHECK-NEXT:     out[0] = x[0] * _t0;
// CHECK-NOT:      out[1] = x[1] * k;
// CHECK:          _d_out[1] = 0.;

int main() {
  double dx = 0;
  clad::gradient(square).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 1728.00
  dx = 0;
  clad::gradient(unread).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
  dx = 0;
  clad::gradient(sideEffect).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 12.00
  dx = 0;
  clad::gradient(escapes).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
  dx = 0;
  clad::gradient(holds).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
  dx = 0;
  clad::gradient(global).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
  dx = 0;
  clad::gradient(pointer).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
  dx = 0;
  clad::gradient(builtin).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
  dx = 0;
  clad::gradient(arrays).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
  dx = 0;
  clad::gradient(escapesRead).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 12.00
  dx = 0;
  clad::gradient(address).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
  // 2 x + 1
  dx = 0;
  clad::gradient(addressTwice).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 7.00
  // 3 x^2
  dx = 0;
  clad::gradient(returned).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 27.00
  dx = 0;
  clad::gradient(indirect).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 6.00
  // 4 x^3
  dx = 0;
  clad::gradient(throughLocalRef).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 108.00
  // 15 a^2 + 15
  dx = 0;
  clad::gradient(useMatvec).execute(2, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 75.00
  dx = 0;
  clad::gradient(useMatvecAlias).execute(2, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 75.00
  // 2 a
  dx = 0;
  clad::gradient(useScaleOut).execute(2, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 4.00
  // 4 a
  dx = 0;
  clad::gradient(useCallOut).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 12.00
  // 4 a
  dx = 0;
  clad::gradient(useStepOut).execute(3, &dx);
  printf("%.2f\n", dx); // CHECK-EXEC: 12.00
#ifdef REMARKS
  clad::gradient(noBody);
  clad::gradient(unseen);
  clad::gradient(globals);
#endif
}
