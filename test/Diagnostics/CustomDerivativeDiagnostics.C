// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify 2>&1 | %filecheck %s
#include "clad/Differentiator/Differentiator.h"

namespace helpers {
    // test using shadow decls
    int g_pullback(int) { // expected-note {{candidate 'g_pullback' has different number of parameters (expected 5 but has 1)}}
    return true;
    }
}

namespace clad {
namespace custom_derivatives {
  // parameter `x` must be of type `double`
  void g_pullback(float x, double y, double _d_y0, float *_d_x, double *_d_y) { // expected-note {{candidate 'g_pullback' has type mismatch at 1st parameter (expected 'double' but has 'float')}}
    *_d_x += _d_y0;
  }
  // no pulback parameter `_d_y` is provided
  template <typename T, typename U>
  void g_pullback(T x, U y, T* _d_x, U* _d_y) { // expected-note-re {{candidate template ignored: could not match '{{.*}} *' against 'double'}}
    *_d_x += 1;
  }
  // test using shadow decls
  using ::helpers::g_pullback;
}
}

double g(double x, double y) {
  return x + y;
}

double f1(double x, double y) {
  return g(x, y); // expected-error {{user-defined derivative for 'g' was provided but not used}}
}

namespace clad {
namespace custom_derivatives {
  // the return type should be `clad::ValueAndPushforward`
  double h_pushforward(const double x, double y, const double _d_x, double _d_y) { //expected-note{{candidate 'h_pushforward' has different return type}}
    return _d_x - _d_y;
  }

  // the template does not account for const-ness
  template <typename T>
  T h_pushforward(T x, T y, T _d_x, T _d_y) { // expected-note {{candidate template ignored: deduced conflicting types for parameter 'T' ('clad::ValueAndPushforward<double, double>' vs. 'double')}}
    return _d_x - _d_y;
  }
}
}

double h(const double x, double y) {
  return x - y;
}

double f2(double x, double y) {
  return h(x, y); // expected-error {{user-defined derivative for 'h' was provided but not used;}}
}

void alias_op(double* x) {}

namespace clad::custom_derivatives {
  void alias_op_pullback(double x, double* _d_x) { // expected-note {{candidate 'alias_op_pullback' has type mismatch at 1st parameter (expected 'double *' but has 'double')}}
    *_d_x += x;
  }
}

double aliasing_mismatch(double x) {
  alias_op(&x); // expected-error {{user-defined derivative for 'alias_op' was provided but not used;}}
  return x;
}

void const_op(const double* x) {}

namespace clad::custom_derivatives {
  void const_op_pullback(double* x, double* _d_x) { // expected-note {{candidate 'const_op_pullback' has type mismatch at 1st parameter (expected 'const double *' but has 'double *')}}
    *_d_x += *x;
  }
}

double qualification_removal(double x) {
  const_op(&x); // expected-error {{user-defined derivative for 'const_op' was provided but not used;}}
  return x;
}

void deep_op(double** x) {}

namespace clad::custom_derivatives {
  void deep_op_pullback(const double** x, double** _d_x) { // expected-note {{candidate 'deep_op_pullback' has type mismatch at 1st parameter (expected 'double **' but has 'const double **')}}
    **_d_x += **x;
  }
}

double unsafe_deep_qualification(double x) {
  double* p = &x;
  deep_op(&p); // expected-error {{user-defined derivative for 'deep_op' was provided but not used;}}
  return x;
}

void ambiguous_op(double* x) {}

namespace clad::custom_derivatives {
  void ambiguous_op_pullback(const double* x, double* _d_x) {} // expected-note {{candidate function}}
  void ambiguous_op_pullback(volatile double* x, double* _d_x) {} // expected-note {{candidate function}}
}

double ambiguous_qualification(double x) {
  ambiguous_op(&x);
  return x;
}

double sq(double x);

namespace clad::custom_derivatives {
  clad::ValueAndPushforward<double, double> sq_pushforward(double x, double d_x) {
    return {::std::sqrt(x), 1. / (2. * ::std::sqrt(x)) * d_x};
  }

  void sq_pullback(double x, double d_x, clad::no_adjoint) { // expected-note {{unused}}
    assert(false && "Must not be called!");
  }
  void sq_pullback(double x) { // expected-note {{unused}}
    assert(false && "Must not be called!");
  }
} // end namespace clad::custom_derivatives

double f3(double x) {
  return sq(x); // expected-warning {{unused function 'sq_pullback'; 'sq' is a real-domain, single-argument function and only pushforward is required}}
}

double mypow(double x);
double mypow(double x, double y);
namespace clad::custom_derivatives {
  clad::ValueAndPushforward<double, double> mypow_pushforward(double x, double d_x) {
    return pow_pushforward(x, x, d_x, d_x);
  }
  clad::ValueAndPushforward<double, double> mypow_pushforward(double x, double y, double d_x, double d_y) {
    return pow_pushforward(x, y, d_x, d_y);
  }
  void mypow_pullback(double x, double d_x, clad::no_adjoint) { // expected-note {{unused}}
    assert(false && "Must not be called!");
  }
} // end namespace clad::custom_derivatives

double f4(double x) {
  return mypow(x); // expected-warning {{unused function 'mypow_pullback';}}
}

// The pullback as a user writes it, with the adjoint of the argument, is as
// unused, and is reported as such rather than as one with a wrong signature.
double cube(double x);
namespace clad::custom_derivatives {
  clad::ValueAndPushforward<double, double> cube_pushforward(double x, double d_x) {
    return {x * x * x, 3 * x * x * d_x};
  }
  void cube_pullback(double x, double d_y, double* d_x) { // expected-note {{unused}}
    assert(false && "Must not be called!");
  }
} // end namespace clad::custom_derivatives

double f5(double x) {
  return cube(x); // expected-warning {{unused function 'cube_pullback'; 'cube' is a real-domain, single-argument function and only pushforward is required}}
}

int main() {
    clad::gradient(f1);
    clad::differentiate(f2, "x");
    clad::gradient(aliasing_mismatch);
    clad::gradient(qualification_removal);
    clad::gradient(unsafe_deep_qualification);
    clad::gradient(ambiguous_qualification); // expected-error@* {{call to 'ambiguous_op_pullback' is ambiguous}}
    clad::gradient(f3);
    clad::gradient(f4);
    clad::gradient(f5);
}
