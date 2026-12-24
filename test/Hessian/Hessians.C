// RUN: %cladclang %s -I%S/../../include -oHessians.out 2>&1 | %filecheck %s
// RUN: ./Hessians.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s -I%S/../../include -oHessians.out
// RUN: ./Hessians.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <utility>

__attribute__((always_inline)) double f_cubed_add1(double a, double b) {
  return a * a * a + b * b * b;
}
//CHECK:{{[__attribute__((always_inline)) ]*}}inline clad::ValueAndPushforward<double, double> f_cubed_add1_pushforward(double a, double b, double _d_a, double _d_b){{[ __attribute__((always_inline))]*}} {
//CHECK-NEXT:    double _t0 = a * a;
//CHECK-NEXT:    double _t1 = b * b;
//CHECK-NEXT:    return {_t0 * a + _t1 * b, (_d_a * a + a * _d_a) * a + _t0 * _d_a + (_d_b * b + b * _d_b) * b + _t1 * _d_b};
//CHECK-NEXT:}

void f_cubed_add1_hessian(double a, double b, double *hessianMatrix);
//CHECK:{{[__attribute__((always_inline)) ]*}}inline void f_cubed_add1_pushforward_pullback(double a, double b, double _d_a, double _d_b, clad::ValueAndPushforward<double, double> _d_y, double *_d_a0, double *_d_b0, clad::no_adjoint, clad::no_adjoint){{[ __attribute__((always_inline))]*}} {
//CHECK-NEXT:    double _d_t0 = 0.;
//CHECK-NEXT:    double _t00 = a * a;
//CHECK-NEXT:    double _d_t1 = 0.;
//CHECK-NEXT:    double _t10 = b * b;
//CHECK-NEXT:    {
//CHECK-NEXT:        _d_t0 += _d_y.value * a;
//CHECK-NEXT:        *_d_a0 += _t00 * _d_y.value;
//CHECK-NEXT:        _d_t1 += _d_y.value * b;
//CHECK-NEXT:        *_d_b0 += _t10 * _d_y.value;
//CHECK-NEXT:        *_d_a0 += _d_a * _d_y.pushforward * a;
//CHECK-NEXT:        *_d_a0 += _d_y.pushforward * a * _d_a;
//CHECK-NEXT:        *_d_a0 += (_d_a * a + a * _d_a) * _d_y.pushforward;
//CHECK-NEXT:        _d_t0 += _d_y.pushforward * _d_a;
//CHECK-NEXT:        *_d_b0 += _d_b * _d_y.pushforward * b;
//CHECK-NEXT:        *_d_b0 += _d_y.pushforward * b * _d_b;
//CHECK-NEXT:        *_d_b0 += (_d_b * b + b * _d_b) * _d_y.pushforward;
//CHECK-NEXT:        _d_t1 += _d_y.pushforward * _d_b;
//CHECK-NEXT:    }
//CHECK-NEXT:    {
//CHECK-NEXT:        *_d_b0 += _d_t1 * b;
//CHECK-NEXT:        *_d_b0 += b * _d_t1;
//CHECK-NEXT:    }
//CHECK-NEXT:    {
//CHECK-NEXT:        *_d_a0 += _d_t0 * a;
//CHECK-NEXT:        *_d_a0 += a * _d_t0;
//CHECK-NEXT:    }
//CHECK-NEXT:}

//CHECK:{{[__attribute__((always_inline)) ]*}}void f_cubed_add1_hessian(double a, double b, double *hessianMatrix){{[ __attribute__((always_inline))]*}} {
//CHECK-NEXT:    clad::ValueAndPushforward<double, double> _d_y{0., 0.};
//CHECK-NEXT:    _d_y.pushforward = 1.;
//CHECK-NEXT:    double _d_a(0.);
//CHECK-NEXT:    double _d_b(0.);
//CHECK-NEXT:    _d_a = 1.;
//CHECK-NEXT:    f_cubed_add1_pushforward_pullback(a, b, _d_a, _d_b, _d_y, hessianMatrix + {{0U|0UL|0ULL}}, hessianMatrix + {{1U|1UL|1ULL}}, clad::no_adjoint(), clad::no_adjoint());
//CHECK-NEXT:    _d_a = 0.;
//CHECK-NEXT:    _d_b = 1.;
//CHECK-NEXT:    f_cubed_add1_pushforward_pullback(a, b, _d_a, _d_b, _d_y, hessianMatrix + {{2U|2UL|2ULL}}, hessianMatrix + {{3U|3UL|3ULL}}, clad::no_adjoint(), clad::no_adjoint());
//CHECK-NEXT:    _d_b = 0.;
//CHECK-NEXT:}

double f_suvat1(double u, double t) {
  return ((u * t) + ((0.5) * (9.81) * (t * t)));
}

void f_suvat1_hessian(double u, double t, double *hessianMatrix);
//CHECK:void f_suvat1_hessian(double u, double t, double *hessianMatrix) {
//CHECK-NEXT:    clad::ValueAndPushforward<double, double> _d_y{0., 0.};
//CHECK-NEXT:    _d_y.pushforward = 1.;
//CHECK-NEXT:    double _d_u(0.);
//CHECK-NEXT:    double _d_t(0.);
//CHECK-NEXT:    _d_u = 1.;
//CHECK-NEXT:    f_suvat1_pushforward_pullback(u, t, _d_u, _d_t, _d_y, hessianMatrix + {{0U|0UL|0ULL}}, hessianMatrix + {{1U|1UL|1ULL}}, clad::no_adjoint(), clad::no_adjoint());
//CHECK-NEXT:    _d_u = 0.;
//CHECK-NEXT:    _d_t = 1.;
//CHECK-NEXT:    f_suvat1_pushforward_pullback(u, t, _d_u, _d_t, _d_y, hessianMatrix + {{2U|2UL|2ULL}}, hessianMatrix + {{3U|3UL|3ULL}}, clad::no_adjoint(), clad::no_adjoint());
//CHECK-NEXT:    _d_t = 0.;
//CHECK-NEXT:}

double f_cond3(double x, double c) {
  if (c > 0) {
    return (x*x*x) + (c*c*c);
  }
  else {
    return (x*x*x) - (c*c*c);
  }
}

void f_cond3_hessian(double x, double c, double *hessianMatrix);
//CHECK:void f_cond3_hessian(double x, double c, double *hessianMatrix) {
//CHECK-NEXT:    clad::ValueAndPushforward<double, double> _d_y{0., 0.};
//CHECK-NEXT:    _d_y.pushforward = 1.;
//CHECK-NEXT:    double _d_x(0.);
//CHECK-NEXT:    double _d_c(0.);
//CHECK-NEXT:    _d_x = 1.;
//CHECK-NEXT:    f_cond3_pushforward_pullback(x, c, _d_x, _d_c, _d_y, hessianMatrix + {{0U|0UL|0ULL}}, hessianMatrix + {{1U|1UL|1ULL}}, clad::no_adjoint(), clad::no_adjoint());
//CHECK-NEXT:    _d_x = 0.;
//CHECK-NEXT:    _d_c = 1.;
//CHECK-NEXT:    f_cond3_pushforward_pullback(x, c, _d_x, _d_c, _d_y, hessianMatrix + {{2U|2UL|2ULL}}, hessianMatrix + {{3U|3UL|3ULL}}, clad::no_adjoint(), clad::no_adjoint());
//CHECK-NEXT:    _d_c = 0.;
//CHECK-NEXT:}

double f_power10(double x) {
  return x * x * x * x * x * x * x * x * x * x;
}

void f_power10_hessian(double x, double *hessianMatrix);
//CHECK:void f_power10_hessian(double x, double *hessianMatrix) {
//CHECK-NEXT:    clad::ValueAndPushforward<double, double> _d_y{0., 0.};
//CHECK-NEXT:    _d_y.pushforward = 1.;
//CHECK-NEXT:    double _d_x(0.);
//CHECK-NEXT:    _d_x = 1.;
//CHECK-NEXT:    f_power10_pushforward_pullback(x, _d_x, _d_y, hessianMatrix + {{0U|0UL|0ULL}}, clad::no_adjoint());
//CHECK-NEXT:    _d_x = 0.;
//CHECK-NEXT:}

struct Experiment {
  double x, y;
  Experiment (double p_x = 0, double p_y = 0) : x(p_x), y(p_y) {}
  double someMethod (double i, double j) {
    return i*i*j + j*j*i;
  }

  void someMethod_darg0_grad(double i,
                             double j,
                             double *_d_i,
                             double *_d_j);
  void someMethod_darg1_grad(double i,
                             double j,
                             double *_d_i,
                             double *_d_j);

  void someMethod_hessian(double x, double *hessianMatrix);
  //CHECK:void someMethod_hessian(double i, double j, double *hessianMatrix) {
  //CHECK-NEXT:    Experiment _d_this;
  //CHECK-NEXT:    this->someMethod_darg0_grad(i, j, &_d_this, hessianMatrix + {{0U|0UL|0ULL}}, hessianMatrix + {{1U|1UL|1ULL}});
  //CHECK-NEXT:    Experiment _d_this0;
  //CHECK-NEXT:    this->someMethod_darg1_grad(i, j, &_d_this0, hessianMatrix + {{2U|2UL|2ULL}}, hessianMatrix + {{3U|3UL|3ULL}});
  //CHECK-NEXT:}
};

struct Widget {
  double x, y;
  Widget(double p_x=0, double p_y=0) : x(p_x), y(p_y) {}
  double memFn_1(double i, double j) {
    return x*y*i*j;
  }

  void memFn_1_darg0_grad(double i,
                          double j,
                          double *_d_i,
                          double *_d_j);
  void memFn_1_darg1_grad(double i,
                          double j,
                          double *_d_i,
                          double *_d_j);

  void memFn_1_hessian(double i,
                       double j,
                       double *hessianMatrix);
  //CHECK:void memFn_1_hessian(double i, double j, double *hessianMatrix) {
  //CHECK-NEXT:    Widget _d_this;
  //CHECK-NEXT:    this->memFn_1_darg0_grad(i, j, &_d_this, hessianMatrix + {{0U|0UL|0ULL}}, hessianMatrix + {{1U|1UL|1ULL}});
  //CHECK-NEXT:    Widget _d_this0;
  //CHECK-NEXT:    this->memFn_1_darg1_grad(i, j, &_d_this0, hessianMatrix + {{2U|2UL|2ULL}}, hessianMatrix + {{3U|3UL|3ULL}});
  //CHECK-NEXT:}

  double memFn_2(double i, double j) {
    double a = x*i*j;
    double b = 4*a;
    return b*y*y*i;
  }

  void memFn_2_darg0_grad(double i,
                          double j,
                          double *_d_i,
                          double *_d_j);
  void memFn_2_darg1_grad(double i,
                          double j,
                          double *_d_i,
                          double *_d_j);

  void memFn_2_hessian(double i,
                       double j,
                       double *hessianMatrix);
  //CHECK:void memFn_2_hessian(double i, double j, double *hessianMatrix) {
  //CHECK-NEXT:    Widget _d_this;
  //CHECK-NEXT:    this->memFn_2_darg0_grad(i, j, &_d_this, hessianMatrix + {{0U|0UL|0ULL}}, hessianMatrix + {{1U|1UL|1ULL}});
  //CHECK-NEXT:    Widget _d_this0;
  //CHECK-NEXT:    this->memFn_2_darg1_grad(i, j, &_d_this0, hessianMatrix + {{2U|2UL|2ULL}}, hessianMatrix + {{3U|3UL|3ULL}});
  //CHECK-NEXT:}
};

double fn_def_arg(double i=0, double j=0) {
  return 2*i*j;
}

void fn_def_arg_hessian(double, double, double*);

// A class taken by value that the hessian is not taken with respect to gets
// no adjoint from the caller of the pullback, but the body makes it depend on
// the parameters: it has an adjoint of its own.
struct M2 { double a[2]; void scale(double k) { a[1] *= k; } };
void scaleAt(M2& m, double k) { m.a[1] *= k; }
double byValue(M2 m, double k1, double k2) {
  m.a[0] *= k1;
  scaleAt(m, k2);
  return m.a[0] * m.a[1];
}
// Written only through its members and methods, it is written all the same.
double byValueMembers(M2 m, double k1, double k2) {
  m.a[0] *= k1;
  m.scale(k2);
  return m.a[0] * m.a[1];
}

#define TEST1(F, x) { \
  result[0] = 0;\
  auto h = clad::hessian(F);\
  h.execute(x, result);\
  printf("Result is = {%.2f}\n", result[0]); \
  F##_hessian(x, result);\
}

#define TEST2(F, x, y)                                                         \
  {                                                                            \
    result[0] = 0;                                                             \
    result[1] = 0;                                                             \
    result[2] = 0;                                                             \
    result[3] = 0;                                                             \
    auto h = clad::hessian(F);                                                 \
    h.execute(x, y, result);                                                   \
    printf("Result is = {%.2f, %.2f, %.2f, %.2f}\n",                           \
           result[0],                                                          \
           result[1],                                                          \
           result[2],                                                          \
           result[3]);                                                         \
    F##_hessian(x, y, result);                                                 \
}

#define TEST3(F, Obj, ...) { \
  result[0]=result[1]=result[2]=result[3]=0;\
  auto h = clad::hessian(F);\
  h.execute(Obj, __VA_ARGS__, result);\
  printf("Result is = {%.2f, %.2f, %.2f, %.2f}\n", \
         result[0],          \
         result[1],          \
         result[2],          \
         result[3]);\
}


// The reverse pass of a hessian differentiates the pushforward, which builds
// objects. Their constructors' derivatives are derived then.
struct Pt {
  double a, b;
  Pt(double x, double y) : a(x), b(y) {}
};
double viaCtor(double x) {
  Pt p{x, 2 * x};
  return p.a * p.b;
}
double viaPair(double x) {
  std::pair<double, double> p{x, 2 * x};
  return p.first * p.second;
}
// So are those of a call whose result carries a reference, such as the
// pushforward of an element access.
struct Vec2 {
  double v[2];
  double& operator()(int i) { return v[i]; }
  const double& at(int i) const { return v[i]; }
};
double viaRef(double x) {
  Vec2 m{{x, 2 * x}};
  m(0) *= x;
  return m(0) * m(1);
}
// Through a reference to const too.
double viaConstRef(double x) {
  const Vec2 m{{x, 2 * x}};
  return m.at(0) * m.at(1) * x;
}

// A class without a default constructor starts its adjoint from the value.
struct Scaled {
  double a;
  explicit Scaled(double x) : a(x) {}
};
Scaled makeScaled(double x) { return Scaled(2 * x); }
double viaNoDefault(double x) {
  Scaled s = makeScaled(x);
  return s.a * s.a * x;
}

int main() {
  double result[10];

  TEST2(f_cubed_add1, 1, 2); // CHECK-EXEC: Result is = {6.00, 0.00, 0.00, 12.00}
  TEST2(f_suvat1, 1, 2); // CHECK-EXEC: Result is = {0.00, 1.00, 1.00, 9.81}
  TEST2(f_cond3, 5, -2); // CHECK-EXEC: Result is = {30.00, 0.00, 0.00, 12.00}
  TEST1(f_power10, 5); // CHECK-EXEC: Result is = {35156250.00}
  Experiment E(11, 17);
  Widget W(3, 5);
  TEST3(&Experiment::someMethod, E, 3, 5);  // CHECK-EXEC: Result is = {10.00, 16.00, 16.00, 6.00}
  TEST3(&Widget::memFn_1, W, 7, 9); // CHECK-EXEC: Result is = {0.00, 15.00, 15.00, 0.00}
  TEST3(&Widget::memFn_2, W, 7, 9); // CHECK-EXEC: Result is = {5400.00, 4200.00, 4200.00, 0.00}
  TEST2(fn_def_arg, 3, 5);  // CHECK-EXEC: Result is = {0.00, 2.00, 2.00, 0.00}
  M2 m2{{1, 2}};
  result[0] = result[1] = result[2] = result[3] = 0;
  clad::hessian(byValue, "k1, k2").execute(m2, 3, 5, result);
  printf("Result is = {%.2f, %.2f, %.2f, %.2f}\n", result[0], result[1], result[2], result[3]); // CHECK-EXEC: Result is = {0.00, 2.00, 2.00, 0.00}
  result[0] = result[1] = result[2] = result[3] = 0;
  clad::hessian(byValueMembers, "k1, k2").execute(m2, 3, 5, result);
  printf("Result is = {%.2f, %.2f, %.2f, %.2f}\n", result[0], result[1], result[2], result[3]); // CHECK-EXEC: Result is = {0.00, 2.00, 2.00, 0.00}
  result[0] = result[1] = 0;
  clad::hessian(viaCtor).execute(3, result);
  clad::hessian(viaPair).execute(3, result + 1);
  printf("Result is = {%.2f, %.2f}\n", result[0], result[1]); // CHECK-EXEC: Result is = {4.00, 4.00}
  // 2x^3: 12x
  result[0] = 0;
  clad::hessian(viaRef).execute(3, result);
  printf("Result is = {%.2f}\n", result[0]); // CHECK-EXEC: Result is = {36.00}
  // 2x^3: 12x
  result[0] = 0;
  clad::hessian(viaConstRef).execute(3, result);
  printf("Result is = {%.2f}\n", result[0]); // CHECK-EXEC: Result is = {36.00}
  // 4x^3: 24x
  result[0] = 0;
  clad::hessian(viaNoDefault).execute(3, result);
  printf("Result is = {%.2f}\n", result[0]); // CHECK-EXEC: Result is = {72.00}

}
