// RUN: %cladclang %s -I%S/../../include -Xclang -verify -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s
// RUN: %cladclang %s -I%S/../../include -Xclang -verify -Xclang -plugin-arg-clad -Xclang -enable-va -o %t
// RUN: %t | %filecheck_exec %s
// RUN: %cladclang %s -I%S/../../include -Xclang -verify -Xclang -plugin-arg-clad -Xclang -disable-tbr -o %t
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

struct DefaultFactor {
  struct Construct {};

  DefaultFactor() = default;
  explicit constexpr DefaultFactor(Construct) {}
};

constexpr DefaultFactor defaultFactor{DefaultFactor::Construct{}};

struct OptionalFactor {
  OptionalFactor() = default;
  OptionalFactor(DefaultFactor, int = 0) {}

  int value_or(int fallback) const { return fallback; }
};

double configured_scale(double value, OptionalFactor factor = defaultFactor) {
  return value * factor.value_or(2);
}

namespace clad::custom_derivatives {

void configured_scale_pullback(
    double /*value*/, OptionalFactor factor, double d_output, double* d_value,
    OptionalFactor* /*d_factor*/) {
  *d_value += factor.value_or(2) * d_output;
}

} // namespace clad::custom_derivatives

double use_default_factor(double value) { return configured_scale(value); }

double global_default = 2.0; // expected-warning {{gradient uses a global variable 'global_default'}}

double scale_with_global_default(double value, double factor = global_default) {
  return value * factor;
}

double use_global_default(double value) {
  global_default = value;
  return scale_with_global_default(value);
}

// CHECK-LABEL: void use_default_factor_grad(double value, double *_d_value) {
// CHECK: OptionalFactor _r1 = {clad::zero_like(defaultFactor), 0};
// CHECK: clad::custom_derivatives::configured_scale_pullback(value, {defaultFactor, 0}, 1., &_r0, &_r1);
// CHECK: *_d_value += _r0;
// CHECK-LABEL: void use_global_default_grad(double value, double *_d_value) {
// CHECK: scale_with_global_default_pullback(value, global_default, 1., &_r0, &_r1);
// CHECK: *_d_value += _r0;
// CHECK: _d_global_default += _r1;
// CHECK: *_d_value += _d_global_default;

namespace temporary {
struct A {
  A() {}
};
double f1(double x, A a = A()) { return 2 * x; }
double use_default_temporary(double x) { return f1(x); }
} // namespace temporary

void check_defaults() {
  auto gradient = clad::gradient(use_default_factor);
  double derivative = 0.0;
  gradient.execute(3.0, &derivative);

  auto globalGradient = clad::gradient(use_global_default);
  double globalDerivative = 0.0;
  globalGradient.execute(3.0, &globalDerivative);

  auto temporaryGradient = clad::gradient(temporary::use_default_temporary);
  double temporaryDerivative = 0.0;
  temporaryGradient.execute(3.0, &temporaryDerivative);
  std::printf("default=%.1f\n", derivative); // CHECK-EXEC: default=2.0
  std::printf("global=%.1f\n", globalDerivative); // CHECK-EXEC: global=6.0
  std::printf("temporary=%.1f\n", temporaryDerivative); // CHECK-EXEC: temporary=2.0
}

namespace scalar {
float b = 2; // expected-warning {{gradient uses a global variable 'b'}}
double f1(double a = b) { return 3 * a; }
double f2(double x) {
  b = x;
  return f1();
}
double f3(double x) {
  b = x;
  return f1(b);
}

// Forward mode treats this global as constant. The omitted argument must
// still supply the same primal value as an explicitly written argument.
double f4(double x) { return x * f1(); }
double f5(double x) { return x * f1(b); }

// CHECK-LABEL: void f2_grad(double x, double *_d_x) {
// CHECK: _d_b += _r0;
// CHECK: *_d_x += scalar::_d_b;

void check() {
  auto d2 = clad::gradient(f2);
  auto d3 = clad::gradient(f3);
  double r2 = 0, r3 = 0;
  d2.execute(2, &r2);
  d3.execute(2, &r3);
  auto d4 = clad::differentiate(f4, "x");
  auto d5 = clad::differentiate(f5, "x");
  b = 2;
  std::printf("scalar f2=%.1f\n", r2); // CHECK-EXEC: scalar f2=3.0
  std::printf("scalar f3=%.1f\n", r3); // CHECK-EXEC: scalar f3=3.0
  std::printf("scalar f4=%.1f\n", d4.execute(2)); // CHECK-EXEC: scalar f4=6.0
  std::printf("scalar f5=%.1f\n", d5.execute(2)); // CHECK-EXEC: scalar f5=6.0
}
} // namespace scalar

namespace record {
struct B {
  double b;
};
B b{2}; // expected-warning {{gradient uses a global variable 'b'}}
struct A {
  double a;
  A(const B& x, int k = 3) : a(k * x.b) {}
};
double f1(A a = b) { return a.a; }
double f2(double x) {
  b.b = x;
  return f1();
}
double f3(double x) {
  b.b = x;
  return f1(b);
}

// CHECK-LABEL: void f2_grad(double x, double *_d_x) {
// CHECK: record::constructor_reverse_forw(clad::Tag<{{(record::)?}}A>(), b, 3, record::_d_b, 0);
// CHECK: record::constructor_pullback(b, 3, &_r0, &record::_d_b, &_r1);
// CHECK: *_d_x += _r_d0;

void check() {
  auto d2 = clad::gradient(f2);
  auto d3 = clad::gradient(f3);
  double r2 = 0, r3 = 0;
  d2.execute(2, &r2);
  d3.execute(2, &r3);
  std::printf("record f2=%.1f\n", r2); // CHECK-EXEC: record f2=3.0
  std::printf("record f3=%.1f\n", r3); // CHECK-EXEC: record f3=3.0
}
} // namespace record

namespace member_default {
struct A {
  double a = global_default;
};
double read(A a) { return a.a; }
double f1(double x) {
  global_default = x;
  A a{};
  return a.a;
}
double f2(double x) {
  global_default = x;
  return read({});
}

// CHECK-LABEL: void f1_grad(double x, double *_d_x) {
// CHECK: _d_global_default += _d_a.a;
// CHECK: *_d_x += _d_global_default;

// CHECK-LABEL: void f2_grad(double x, double *_d_x) {
// CHECK: member_default::read_pullback
// CHECK: _d_global_default += _r0.a;
// CHECK: *_d_x += _d_global_default;

void check() {
  auto d1 = clad::gradient(f1);
  auto d2 = clad::gradient(f2);
  double r1 = 0, r2 = 0;
  d1.execute(2, &r1);
  d2.execute(2, &r2);
  std::printf("member f1=%.1f\n", r1); // CHECK-EXEC: member f1=1.0
  std::printf("member f2=%.1f\n", r2); // CHECK-EXEC: member f2=1.0
}
} // namespace member_default

namespace effects {
double f1(double a, OptionalFactor factor = (global_default *= 2, defaultFactor)) {
  return a;
}
double f2(double x) {
  global_default = x;
  double a = f1(x);
  return a + global_default;
}

// CHECK-LABEL: void f2_grad(double x, double *_d_x) {
// CHECK: _d_global_default += 1.;
// CHECK: effects::f1_pullback
// CHECK: _d_global_default += _r_d0 * 2;
// CHECK: *_d_x += _d_global_default;

struct A {
  double a;
  A(double x) : a(x) { global_default *= 2; }
};
double f3(A a = global_default) { return a.a; }
double f4(double x) {
  global_default = x;
  double a = f3();
  return a + global_default;
}

// CHECK-LABEL: void f4_grad(double x, double *_d_x) {
// CHECK: constructor_pullback(
// CHECK: *_d_x += _d_global_default;

// An explicit argument also contains an implicit converting constructor.
// It must not inherit the local variable's constructor context.
double f5(double x) {
  global_default = x;
  double a = f1(x, (global_default *= 2, defaultFactor)); // expected-warning {{clad evaluates this argument more than once, and repeats what it writes each time}}
  return a + global_default;
}

// CHECK-LABEL: void f5_grad(double x, double *_d_x) {
// CHECK: effects::f1_pullback
// CHECK: _d_global_default += _r_d0 * 2;
// CHECK: *_d_x += _d_global_default;

void check() {
  auto d2 = clad::gradient(f2);
  auto d4 = clad::gradient(f4);
  auto d5 = clad::gradient(f5);
  double r2 = 0, r4 = 0, r5 = 0;
  d2.execute(2, &r2);
  d4.execute(2, &r4);
  d5.execute(2, &r5);
  std::printf("effects f2=%.1f\n", r2); // CHECK-EXEC: effects f2=3.0
  std::printf("effects f4=%.1f\n", r4); // CHECK-EXEC: effects f4=3.0
  std::printf("effects f5=%.1f\n", r5); // CHECK-EXEC: effects f5=3.0
}
} // namespace effects

int main() {
  check_defaults();
  scalar::check();
  record::check();
  member_default::check();
  effects::check();
}
