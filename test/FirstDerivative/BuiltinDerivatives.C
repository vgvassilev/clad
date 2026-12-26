// RUN: %cladclang %s -I%S/../../include -Xclang -verify -oBuiltinDerivatives.out 2>&1 | %filecheck %s
// RUN: ./BuiltinDerivatives.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -enable-tbr %s -I%S/../../include -Xclang -verify -oBuiltinDerivatives.out
// RUN: ./BuiltinDerivatives.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include "../TestUtils.h"
#include <cmath>

// Mocks for macOS systems missing C++17 special math functions.
#if !defined(__cpp_lib_math_special_functions)
namespace std {
  inline double beta(double x, double y) {
    return std::tgamma(x) * std::tgamma(y) / std::tgamma(x + y);
  }
  inline double expint(double x) { return 0.0; }
  inline float expintf(float x) { return 0.0f; }
  inline long double expintl(long double x) { return 0.0L; }
  inline double cyl_bessel_j(double nu, double x) { return 0.0; }
  inline double cyl_bessel_i(double nu, double x) { return 0.0; }
  inline double cyl_bessel_k(double nu, double x) { return 0.0; }
}
#endif

extern "C" int printf(const char* fmt, ...);

namespace N {
  namespace impl {
    double sq(double x) { return x * x;}
  }
  using impl::sq; // using shadow
}

namespace clad {
  namespace custom_derivatives {
    namespace N {
      clad::ValueAndPushforward<double, double> sq_pushforward(double x, double d_x) {
        return { x * x, 2 * x * d_x };
      }
    }
  }
}

float f0 (float x) {
  return N::sq(x); // must find the sq_pushforward.
}

// CHECK: float f0_darg0(float x) {
// CHECK-NEXT: float _d_x = 1;
// CHECK-NEXT: {{.*}} _t0 = clad::custom_derivatives::N::sq_pushforward(x, _d_x);
// CHECK-NEXT: return _t0.pushforward;
// CHECK-NEXT: }

namespace clad{
  namespace custom_derivatives{
    float f1_darg0(float x) {
      return cos(x);
    }
  }
}

float f1(float x) {
  return sin(x);
}

// CHECK: float f1_darg0(float x) {
// CHECK-NEXT:    return cos(x);
// CHECK-NEXT: }

float f2(float x) {
  return cos(x);
}

// CHECK: float f2_darg0(float x) {
// CHECK-NEXT:     float _d_x = 1;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = clad::custom_derivatives::std::cos_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

float f3(float x, float y) {
  return sin(x) + sin(y);
}

// CHECK: float f3_darg0(float x, float y) {
// CHECK-NEXT:     float _d_x = 1;
// CHECK-NEXT:     float _d_y = 0;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = clad::custom_derivatives::std::sin_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward + 0.{{F?}};
// CHECK-NEXT: }

// CHECK: float f3_darg1(float x, float y) {
// CHECK-NEXT:     float _d_x = 0;
// CHECK-NEXT:     float _d_y = 1;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = clad::custom_derivatives::std::sin_pushforward(y, _d_y);
// CHECK-NEXT:     return 0.{{F?}} + _t0.pushforward;
// CHECK-NEXT: }

float f4(float x, float y) {
  return sin(x * x) + sin(y * y);
}

// CHECK: float f4_darg0(float x, float y) {
// CHECK-NEXT:     float _d_x = 1;
// CHECK-NEXT:     float _d_y = 0;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = clad::custom_derivatives::std::sin_pushforward(x * x, _d_x * x + x * _d_x);
// CHECK-NEXT:     return _t0.pushforward + 0.{{F?}};
// CHECK-NEXT: }

// CHECK: float f4_darg1(float x, float y) {
// CHECK-NEXT:     float _d_x = 0;
// CHECK-NEXT:     float _d_y = 1;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = clad::custom_derivatives::std::sin_pushforward(y * y, _d_y * y + y * _d_y);
// CHECK-NEXT:     return 0.{{F?}} + _t0.pushforward;
// CHECK-NEXT: }

float f5(float x) {
  return exp(x);
}

// CHECK: float f5_darg0(float x) {
// CHECK-NEXT:     float _d_x = 1;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = clad::custom_derivatives::std::exp_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

float f6(float x) {
  return exp(x * x);
}

// CHECK: float f6_darg0(float x) {
// CHECK-NEXT:     float _d_x = 1;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = clad::custom_derivatives::std::exp_pushforward(x * x, _d_x * x + x * _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

float f7(float x) {
  return std::pow(x, 2.0);
}

// CHECK: float f7_darg0(float x) {
// CHECK-NEXT:     float _d_x = 1;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<double, double> _t0 = clad::custom_derivatives::std::pow_pushforward(x, 2., _d_x, 0.);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

void f7_grad(float x, float *_d_x);

// CHECK: void f7_grad(float x, float *_d_x) {
// CHECK-NEXT:     {
// CHECK-NEXT:         float _r0 = 0.F;
// CHECK-NEXT:         double _r1 = 0.;
// CHECK-NEXT:         {{(clad::)?}}custom_derivatives::std::pow_pullback(x, 2., 1, &_r0, &_r1);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f8(float x) {
  return std::pow(x, 2);
}

// CHECK: double f8_darg0(float x) {
// CHECK-NEXT:     float _d_x = 1;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<double, double> _t0 = clad::custom_derivatives::std::pow_pushforward(x, 2, _d_x, 0);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

void f8_grad(float x, float *_d_x);

// CHECK: void f8_grad(float x, float *_d_x) {
// CHECK-NEXT:     {
// CHECK-NEXT:         float _r0 = 0.F;
// CHECK-NEXT:         int _r1 = 0;
// CHECK-NEXT:         {{(clad::)?}}custom_derivatives::std::pow_pullback(x, 2, 1, &_r0, &_r1);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

float f9(float x, float y) {
  return std::pow(x, y);
}

// CHECK: float f9_darg0(float x, float y) {
// CHECK-NEXT:     float _d_x = 1;
// CHECK-NEXT:     float _d_y = 0;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<float, float> _t0 = clad::custom_derivatives::std::pow_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

void f9_grad(float x, float y, float *_d_x, float *_d_y);

// CHECK: void f9_grad(float x, float y, float *_d_x, float *_d_y) {
// CHECK-NEXT:     {
// CHECK-NEXT:         float _r0 = 0.F;
// CHECK-NEXT:         float _r1 = 0.F;
// CHECK-NEXT:         {{(clad::)?}}custom_derivatives::std::pow_pullback(x, y, 1, &_r0, &_r1);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:         *_d_y += _r1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f10(float x, int y) {
  return std::pow(x, y);
}

// CHECK: double f10_darg0(float x, int y) {
// CHECK-NEXT:     float _d_x = 1;
// CHECK-NEXT:     int _d_y = 0;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<double, double> _t0 = clad::custom_derivatives::std::pow_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

void f10_grad(float x, int y, float *_d_x, int *_d_y);

// CHECK: void f10_grad(float x, int y, float *_d_x, int *_d_y) {
// CHECK-NEXT:     {
// CHECK-NEXT:         float _r0 = 0.F;
// CHECK-NEXT:         int _r1 = 0;
// CHECK-NEXT:         {{(clad::)?}}custom_derivatives::std::pow_pullback(x, y, 1, &_r0, &_r1);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:         *_d_y += _r1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f11(double x, double y) {
  return std::pow((1.-x),2) + 100. * std::pow(y-std::pow(x,2),2);
}

// CHECK: void f11_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         int _r1 = 0;
// CHECK-NEXT:         {{(clad::)?}}custom_derivatives::std::pow_pullback((1. - x), 2, 1, &_r0, &_r1);
// CHECK-NEXT:         *_d_x += -_r0;
// CHECK-NEXT:         double _r2 = 0.;
// CHECK-NEXT:         int _r5 = 0;
// CHECK-NEXT:         {{(clad::)?}}custom_derivatives::std::pow_pullback(y - std::pow(x, 2), 2, 100. * 1, &_r2, &_r5);
// CHECK-NEXT:         *_d_y += _r2;
// CHECK-NEXT:         double _r3 = 0.;
// CHECK-NEXT:         int _r4 = 0;
// CHECK-NEXT:         {{(clad::)?}}custom_derivatives::std::pow_pullback(x, 2, -_r2, &_r3, &_r4);
// CHECK-NEXT:         *_d_x += _r3;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f12(double a, double b) { return std::fma(a, b, b); }

//CHECK: double f12_darg1(double a, double b) {
//CHECK-NEXT:     double _d_a = 0;
//CHECK-NEXT:     double _d_b = 1;
//CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<decltype(::std::fma(double(), double(), double())), decltype(::std::fma(double(), double(), double()))> _t0 = clad::custom_derivatives::std::fma_pushforward(a, b, b, _d_a, _d_b, _d_b);
//CHECK-NEXT:     return _t0.pushforward;
//CHECK-NEXT: }

namespace clad{
  namespace custom_derivatives{
    clad::ValueAndPushforward<double, double> custom_f13_pushforward(double x, double d_x) {
      return {exp(x), exp(x)*d_x};
    }
    clad::ValueAndPushforward<clad::ValueAndPushforward<double, double>, clad::ValueAndPushforward<double, double> > custom_f13_pushforward_pushforward(double x, double d_x, double _d_x, double _d_d_x) {
      return {{exp(x), exp(x)*d_x}, {exp(x)*_d_x, exp(x)*_d_x + exp(x)*_d_d_x}};
    }
  }
}
double custom_f13(double x) {
  return exp(x);
}
double f13(double x) {
  return custom_f13(x);
}

//CHECK: double f13_darg0(double x) {
//CHECK-NEXT:     double _d_x = 1;
//CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t0 = clad::custom_derivatives::custom_f13_pushforward(x, _d_x);
//CHECK-NEXT:     return _t0.pushforward;
//CHECK-NEXT: }

double f14(double x) {
  return __builtin_pow(x, 3);
}

double f_builtin_sqrt(double x) {
  return __builtin_sqrt(x);
}

float f_builtin_sqrtf(float x) {
  return __builtin_sqrtf(x);
}

double f_builtin_fabs(double x) {
  return __builtin_fabs(x);
}

float f_builtin_fabsf(float x) {
  return __builtin_fabsf(x);
}

double f_builtin_sin(double x) {
  return __builtin_sin(x);
}

float f_builtin_sinf(float x) {
  return __builtin_sinf(x);
}

double f_builtin_cos(double x) {
  return __builtin_cos(x);
}

float f_builtin_cosf(float x) {
  return __builtin_cosf(x);
}

double f_builtin_tan(double x) {
  return __builtin_tan(x);
}

float f_builtin_tanf(float x) {
  return __builtin_tanf(x);
}

double f_builtin_asin(double x) {
  return __builtin_asin(x);
}

float f_builtin_asinf(float x) {
  return __builtin_asinf(x);
}

double f_builtin_acos(double x) {
  return __builtin_acos(x);
}

float f_builtin_acosf(float x) {
  return __builtin_acosf(x);
}

double f_builtin_atan(double x) {
  return __builtin_atan(x);
}

float f_builtin_atanf(float x) {
  return __builtin_atanf(x);
}

double f_builtin_exp(double x) {
  return __builtin_exp(x);
}

float f_builtin_expf(float x) {
  return __builtin_expf(x);
}

double f_builtin_sinh(double x) {
  return __builtin_sinh(x);
}

float f_builtin_sinhf(float x) {
  return __builtin_sinhf(x);
}

double f_builtin_fmax(double x, double y) {
  return __builtin_fmax(x, y);
}

float f_builtin_fmaxf(float x, float y) {
  return __builtin_fmaxf(x, y);
}

double f_builtin_fmin(double x, double y) {
  return __builtin_fmin(x, y);
}

float f_builtin_fminf(float x, float y) {
  return __builtin_fminf(x, y);
}

double f_builtin_fdim(double x, double y) {
  return __builtin_fdim(x, y);
}

float f_builtin_fdimf(float x, float y) {
  return __builtin_fdimf(x, y);
}

double f_builtin_fmod(double x, double y) {
  return __builtin_fmod(x, y);
}

float f_builtin_fmodf(float x, float y) {
  return __builtin_fmodf(x, y);
}

double f_builtin_remainder(double x, double y) {
  return __builtin_remainder(x, y);
}

float f_builtin_remainderf(float x, float y) {
  return __builtin_remainderf(x, y);
}

double f_builtin_hypot(double x, double y) {
  return __builtin_hypot(x, y);
}

float f_builtin_hypotf(float x, float y) {
  return __builtin_hypotf(x, y);
}

double f_builtin_atan2(double y, double x) {
  return __builtin_atan2(y, x);
}

float f_builtin_atan2f(float y, float x) {
  return __builtin_atan2f(y, x);
}

double f15(double y, double x) {
  return std::atan2(y, x);
}

//CHECK:  {{float|double}} f15_darg0({{float|double}} y, {{float|double}} x) {
//CHECK-NEXT:      {{float|double}} _d_y = 1;
//CHECK-NEXT:      {{float|double}} _d_x = 0;
//CHECK-NEXT:      {{.*}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = {{.*}}atan2_pushforward(y, x, _d_y, _d_x);
//CHECK-NEXT:      return _t0.pushforward;
//CHECK-NEXT: }

//CHECK: {{float|double}} f15_darg1({{float|double}} y, {{float|double}} x) {
//CHECK-NEXT:     {{float|double}} _d_y = 0;
//CHECK-NEXT:     {{float|double}} _d_x = 1;
//CHECK-NEXT:     {{.*}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = {{.*}}atan2_pushforward(y, x, _d_y, _d_x);
//CHECK-NEXT:     return _t0.pushforward;
//CHECK-NEXT: }

void f15_grad(double y, double x, double *_d_y, double *_d_x);
//CHECK: void f15_grad(double y, double x, double *_d_y, double *_d_x) {
//CHECK:     {
//CHECK-NEXT:         double _r0 = 0{{.*}};
//CHECK-NEXT:         double _r1 = 0{{.*}};
//CHECK-NEXT:         {{.*}}atan2_pullback(y, x, 1, &_r0, &_r1);
//CHECK-NEXT:         *_d_y += _r0;
//CHECK-NEXT:         *_d_x += _r1;
//CHECK-NEXT:     }
//CHECK-NEXT: }

float f16(float x) {
  return std::acos(x);
}
// CHECK: {{float|double}} f16_darg0({{float|double}} x) {
//CHECK-NEXT:    {{float|double}} _d_x = 1;
//CHECK-NEXT:    {{.*}}ValueAndPushforward<{{float|double}}, {{float|double}}> _t0 = {{.*}}acos_pushforward(x, _d_x);
//CHECK-NEXT:    return _t0.pushforward;
//CHECK-NEXT: }

double f17(double x) {
  double y = std::fabs(x);
  return 2*y;
}

extern "C" {
  double f18(double x) { return x * x; }
}

double f_tan(double x) { return std::tan(x); }
// CHECK: double f_tan_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}tan_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_cosh(double x) { return std::cosh(x); }
// CHECK: double f_cosh_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}cosh_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_sinh(double x) { return std::sinh(x); }
// CHECK: double f_sinh_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}sinh_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_asin(double x) { return std::asin(x); }
// CHECK: double f_asin_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}asin_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_atan(double x) { return std::atan(x); }
// CHECK: double f_atan_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}atan_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_log10(double x) { return std::log10(x); }
// CHECK: double f_log10_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}log10_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_log2(double x) { return std::log2(x); }
// CHECK: double f_log2_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}log2_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_cbrt(double x) { return std::cbrt(x); }
// CHECK: double f_cbrt_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}cbrt_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_hypot(double x, double y) { return std::hypot(x, y); }
// CHECK: double f_hypot_darg0(double x, double y) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_y = 0;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}hypot_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_fmodf(double x, double y) { return ::fmodf(x, y); }
// CHECK: double f_fmodf_darg0(double x, double y) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_y = 0;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<float, float> _t0 = {{.*}}fmodf_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_remainder(double x, double y) { return std::remainder(x, y); }
// CHECK: double f_remainder_darg0(double x, double y) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_y = 0;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}remainder_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_fmaxf(double x, double y) { return std::fmaxf(x, y); }
// CHECK: double f_fmaxf_darg0(double x, double y) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_y = 0;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<float, float> _t0 = {{.*}}fmaxf_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_fmin(double x, double y) { return std::fmin(x, y); }
// CHECK: double f_fmin_darg0(double x, double y) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_y = 0;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}fmin_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_fdim(double x, double y) { return std::fdim(x, y); }
// CHECK: double f_fdim_darg0(double x, double y) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_y = 0;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}fdim_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }
// CHECK: double f_fdim_darg1(double x, double y) {
// CHECK-NEXT:     double _d_x = 0;
// CHECK-NEXT:     double _d_y = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}fdim_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_exp2f(double x) { return std::exp2f(x); }
// CHECK: double f_exp2f_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<float, float> _t0 = {{.*}}exp2f_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_expm1l(double x) { return std::expm1l(x); }
// CHECK: double f_expm1l_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<long double, long double> _t0 = {{.*}}expm1l_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_expint(double x) { return std::expint(x); }
// CHECK: double f_expint_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}expint_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_log1pl(double x) { return std::log1pl(x); }
// CHECK: double f_log1pl_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<long double, long double> _t0 = {{.*}}log1pl_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_tanhl(double x) { return tanhl(x); }
// CHECK: double f_tanhl_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<long double, long double> _t0 = {{.*}}tanhl_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_asinhf(double x) { return std::asinhf(x); }
// CHECK: double f_asinhf_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<float, float> _t0 = {{.*}}asinhf_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_acoshl(double x) { return std::acoshl(x); }
// CHECK: double f_acoshl_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<long double, long double> _t0 = {{.*}}acoshl_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_atanhl(double x) { return std::atanhl(x); }
// CHECK: double f_atanhl_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<long double, long double> _t0 = {{.*}}atanhl_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_erff(double x) { return std::erff(x); }
// CHECK: double f_erff_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<float, float> _t0 = {{.*}}erff_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_erfc(double x) { return std::erfc(x); }
// CHECK: double f_erfc_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}erfc_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_pow_zero(double x, double y) { return std::pow(x, y); }
// CHECK: double f_pow_zero_darg0(double x, double y) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_y = 0;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}pow_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_custom_max(double x, double y) { return std::max(x, y, std::greater<double>()); }
// CHECK:  double f_custom_max_darg0(double x, double y) {
// CHECK-NEXT:      double _d_x = 1;
// CHECK-NEXT:      double _d_y = 0;
// CHECK-NEXT:      ValueAndPushforward<double, double> _t0 = clad::custom_derivatives::std::max_pushforward(x, y, std::greater<double>(), _d_x, _d_y, std::greater<double>());
// CHECK-NEXT:      return _t0.pushforward;
// CHECK-NEXT:  }

double f_custom_min(double x, double y) { return std::min(x, y, std::greater<double>()); }
// CHECK:  double f_custom_min_darg0(double x, double y) {
// CHECK-NEXT:      double _d_x = 1;
// CHECK-NEXT:      double _d_y = 0;
// CHECK-NEXT:      ValueAndPushforward<double, double> _t0 = clad::custom_derivatives::std::min_pushforward(x, y, std::greater<double>(), _d_x, _d_y, std::greater<double>());
// CHECK-NEXT:      return _t0.pushforward;
// CHECK-NEXT:  }

double f_beta(double x, double y) { return std::beta(x, y); }
// CHECK: double f_beta_darg0(double x, double y) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_y = 0;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}beta_pushforward(x, y, _d_x, _d_y);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_lgamma(double x) { return std::lgamma(x); }
// CHECK: double f_lgamma_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}lgamma_pushforward(x, _d_x);
// CHECK-NEXT:     return _t0.pushforward;
// CHECK-NEXT: }

double f_cyl_bessel_j(double nu, double x) { return std::cyl_bessel_j(nu, x); }
// CHECK: double f_cyl_bessel_j_darg1(double nu, double x) {
// CHECK-NEXT:      double _d_nu = 0;
// CHECK-NEXT:      double _d_x = 1;
// CHECK-NEXT:      {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}cyl_bessel_j_pushforward(nu, x, _d_nu, _d_x);
// CHECK-NEXT:      return _t0.pushforward;
// CHECK-NEXT: }

double f_cyl_bessel_i(double nu, double x) { return std::cyl_bessel_i(nu, x); }
// CHECK: double f_cyl_bessel_i_darg1(double nu, double x) {
// CHECK-NEXT:      double _d_nu = 0;
// CHECK-NEXT:      double _d_x = 1;
// CHECK-NEXT:      {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}cyl_bessel_i_pushforward(nu, x, _d_nu, _d_x);
// CHECK-NEXT:      return _t0.pushforward;
// CHECK-NEXT: }

double f_cyl_bessel_k(double nu, double x) { return std::cyl_bessel_k(nu, x); }
// CHECK: double f_cyl_bessel_k_darg1(double nu, double x) {
// CHECK-NEXT:      double _d_nu = 0;
// CHECK-NEXT:      double _d_x = 1;
// CHECK-NEXT:      {{.*}}ValueAndPushforward<double, double> _t0 = {{.*}}cyl_bessel_k_pushforward(nu, x, _d_nu, _d_x);
// CHECK-NEXT:      return _t0.pushforward;
// CHECK-NEXT: }

//CHECK: double f13_d2arg0(double x) {
//CHECK-NEXT:     double _d_x = 1;
//CHECK-NEXT:     double _d__d_x = 0;
//CHECK-NEXT:     double _d_x0 = 1;
//CHECK-NEXT:     clad::ValueAndPushforward<clad::ValueAndPushforward<double, double>, clad::ValueAndPushforward<double, double> > _t0 = clad::custom_derivatives::custom_f13_pushforward_pushforward(x, _d_x0, _d_x, _d__d_x);
//CHECK-NEXT:     clad::ValueAndPushforward<double, double> _d__t0 = _t0.pushforward;
//CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t00 = _t0.value;
//CHECK-NEXT:     return _d__t0.pushforward;
//CHECK-NEXT: }
// sincos, a GNU extension, writes sin(x) and cos(x) through its pointers.
#if defined(__GLIBC__)
double f_sincos(double x) {
  double s, c;
  sincos(x, &s, &c);
  return s * c;
}
#endif

int main () { //expected-no-diagnostics
  float f_result[2];
  double d_result[2];
  int i_result[1];

  auto f0_darg0 = clad::differentiate(f0, 0);
  printf("Result is = %f\n", f0_darg0.execute(1)); // CHECK-EXEC: Result is = 2

  auto f1_darg0 = clad::differentiate(f1, 0);
  printf("Result is = %f\n", f1_darg0.execute(60)); // CHECK-EXEC: Result is = -0.952413

  auto f2_darg0 = clad::differentiate(f2, 0);
  printf("Result is = %f\n", f2_darg0.execute(60)); //CHECK-EXEC: Result is = 0.304811

  auto f3_darg0 = clad::differentiate(f3, 0);
  printf("Result is = %f\n", f3_darg0.execute(60, 30)); //CHECK-EXEC: Result is = -0.952413

  auto f3_darg1 = clad::differentiate(f3, 1);
  printf("Result is = %f\n", f3_darg1.execute(60, 30)); //CHECK-EXEC: Result is = 0.154251

  auto f4_darg0 = clad::differentiate(f4, 0);
  printf("Result is = %f\n", f4_darg0.execute(60, 30)); //CHECK-EXEC: Result is = 115.805412

  auto f4_darg1 = clad::differentiate(f4, 1);
  printf("Result is = %f\n", f4_darg1.execute(60, 30)); //CHECK-EXEC: Result is = 3.974802

  auto f5_darg0 = clad::differentiate(f5, 0);
  printf("Result is = %f\n", f5_darg0.execute(3)); //CHECK-EXEC: Result is = 20.085537

  auto f6_darg0 = clad::differentiate(f6, 0);
  printf("Result is = %f\n", f6_darg0.execute(3)); //CHECK-EXEC: Result is = 48618.503906

  auto f7_darg0 = clad::differentiate(f7, 0);
  printf("Result is = %f\n", f7_darg0.execute(3)); //CHECK-EXEC: Result is = 6.000000

  f_result[0] = 0;
  clad::gradient(f7);
  f7_grad(3, f_result);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = 6.000000

  auto f8_darg0 = clad::differentiate(f8, 0);
  printf("Result is = %f\n", f8_darg0.execute(3)); //CHECK-EXEC: Result is = 6.000000

  f_result[0] = 0;
  clad::gradient(f8);
  f8_grad(3, f_result);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = 6.000000

  auto f9_darg0 = clad::differentiate(f9, 0);
  printf("Result is = %f\n", f9_darg0.execute(3, 4)); //CHECK-EXEC: Result is = 108.000000

  f_result[0] = f_result[1] = 0;
  clad::gradient(f9);
  f9_grad(3, 4, &f_result[0], &f_result[1]);
  printf("Result is = {%f, %f}\n", f_result[0], f_result[1]); //CHECK-EXEC: Result is = {108.000000, 88.987595}

  auto f10_darg0 = clad::differentiate(f10, 0);
  printf("Result is = %f\n", f10_darg0.execute(3, 4)); //CHECK-EXEC: Result is = 108.000000

  f_result[0] = f_result[1] = 0;
  i_result[0] = 0;
  clad::gradient(f10);
  f10_grad(3, 4, &f_result[0], &i_result[0]);
  printf("Result is = {%f, %d}\n", f_result[0], i_result[0]); //CHECK-EXEC: Result is = {108.000000, 88}

  INIT_GRADIENT(f11);

  TEST_GRADIENT(f11, /*numOfDerivativeArgs=*/2, -1, 1, &d_result[0], &d_result[1]); // CHECK-EXEC: {-4.00, 0.00}

  auto f12_darg1 = clad::differentiate(f12, 1);
  printf("Result is = %f\n", f12_darg1.execute(2, 1)); //CHECK-EXEC: Result is = 3.000000

  auto f13_ddx = clad::differentiate<2>(f13);
  printf("Result is = %.2f\n", f13_ddx.execute(1)); //CHECK-EXEC: Result is = 2.72

  auto f14_darg0 = clad::differentiate(f14, 0);
  printf("Result is = %f\n", f14_darg0.execute(1)); //CHECK-EXEC: Result is = 3.000000

  auto f14_ddarg0 = clad::differentiate<2>(f14, 0);
  printf("Result is = %f\n", f14_ddarg0.execute(1)); //CHECK-EXEC: Result is = 6.000000

  auto f_builtin_sqrt_darg0 = clad::differentiate(f_builtin_sqrt, 0);
  printf("Result is = %f\n", f_builtin_sqrt_darg0.execute(4)); //CHECK-EXEC: Result is = 0.250000

  auto f_builtin_sqrtf_darg0 = clad::differentiate(f_builtin_sqrtf, 0);
  printf("Result is = %f\n", f_builtin_sqrtf_darg0.execute(4.F)); //CHECK-EXEC: Result is = 0.250000

  d_result[0] = 0;
  auto f_builtin_sqrt_grad = clad::gradient(f_builtin_sqrt);
  f_builtin_sqrt_grad.execute(4, &d_result[0]);
  printf("Result is = %f\n", d_result[0]); //CHECK-EXEC: Result is = 0.250000

  f_result[0] = 0;
  auto f_builtin_sqrtf_grad = clad::gradient(f_builtin_sqrtf);
  f_builtin_sqrtf_grad.execute(4.F, &f_result[0]);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = 0.250000

  auto f_builtin_fabs_darg0 = clad::differentiate(f_builtin_fabs, 0);
  printf("Result is = %f\n", f_builtin_fabs_darg0.execute(-5)); //CHECK-EXEC: Result is = -1.000000

  auto f_builtin_fabsf_darg0 = clad::differentiate(f_builtin_fabsf, 0);
  printf("Result is = %f\n", f_builtin_fabsf_darg0.execute(-5.F)); //CHECK-EXEC: Result is = -1.000000

  d_result[0] = 0;
  auto f_builtin_fabs_grad = clad::gradient(f_builtin_fabs);
  f_builtin_fabs_grad.execute(-5, &d_result[0]);
  printf("Result is = %f\n", d_result[0]); //CHECK-EXEC: Result is = -1.000000

  f_result[0] = 0;
  auto f_builtin_fabsf_grad = clad::gradient(f_builtin_fabsf);
  f_builtin_fabsf_grad.execute(-5.F, &f_result[0]);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = -1.000000

  auto f_builtin_sin_darg0 = clad::differentiate(f_builtin_sin, 0);
  printf("Result is = %f\n", f_builtin_sin_darg0.execute(0)); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_sinf_darg0 = clad::differentiate(f_builtin_sinf, 0);
  printf("Result is = %f\n", f_builtin_sinf_darg0.execute(0.F)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = 0;
  auto f_builtin_sin_grad = clad::gradient(f_builtin_sin);
  f_builtin_sin_grad.execute(0, &d_result[0]);
  printf("Result is = %f\n", d_result[0]); //CHECK-EXEC: Result is = 1.000000

  f_result[0] = 0;
  auto f_builtin_sinf_grad = clad::gradient(f_builtin_sinf);
  f_builtin_sinf_grad.execute(0.F, &f_result[0]);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_tan_darg0 = clad::differentiate(f_builtin_tan, 0);
  printf("Result is = %f\n", f_builtin_tan_darg0.execute(0)); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_tanf_darg0 = clad::differentiate(f_builtin_tanf, 0);
  printf("Result is = %f\n", f_builtin_tanf_darg0.execute(0.F)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = 0;
  auto f_builtin_tan_grad = clad::gradient(f_builtin_tan);
  f_builtin_tan_grad.execute(0, &d_result[0]);
  printf("Result is = %f\n", d_result[0]); //CHECK-EXEC: Result is = 1.000000

  f_result[0] = 0;
  auto f_builtin_tanf_grad = clad::gradient(f_builtin_tanf);
  f_builtin_tanf_grad.execute(0.F, &f_result[0]);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_asin_darg0 = clad::differentiate(f_builtin_asin, 0);
  printf("Result is = %f\n", f_builtin_asin_darg0.execute(0)); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_asinf_darg0 = clad::differentiate(f_builtin_asinf, 0);
  printf("Result is = %f\n", f_builtin_asinf_darg0.execute(0.F)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = 0;
  auto f_builtin_asin_grad = clad::gradient(f_builtin_asin);
  f_builtin_asin_grad.execute(0, &d_result[0]);
  printf("Result is = %f\n", d_result[0]); //CHECK-EXEC: Result is = 1.000000

  f_result[0] = 0;
  auto f_builtin_asinf_grad = clad::gradient(f_builtin_asinf);
  f_builtin_asinf_grad.execute(0.F, &f_result[0]);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_acos_darg0 = clad::differentiate(f_builtin_acos, 0);
  printf("Result is = %f\n", f_builtin_acos_darg0.execute(0)); //CHECK-EXEC: Result is = -1.000000

  auto f_builtin_acosf_darg0 = clad::differentiate(f_builtin_acosf, 0);
  printf("Result is = %f\n", f_builtin_acosf_darg0.execute(0.F)); //CHECK-EXEC: Result is = -1.000000

  d_result[0] = 0;
  auto f_builtin_acos_grad = clad::gradient(f_builtin_acos);
  f_builtin_acos_grad.execute(0, &d_result[0]);
  printf("Result is = %f\n", d_result[0]); //CHECK-EXEC: Result is = -1.000000

  f_result[0] = 0;
  auto f_builtin_acosf_grad = clad::gradient(f_builtin_acosf);
  f_builtin_acosf_grad.execute(0.F, &f_result[0]);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = -1.000000

  auto f_builtin_atan_darg0 = clad::differentiate(f_builtin_atan, 0);
  printf("Result is = %f\n", f_builtin_atan_darg0.execute(0)); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_atanf_darg0 = clad::differentiate(f_builtin_atanf, 0);
  printf("Result is = %f\n", f_builtin_atanf_darg0.execute(0.F)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = 0;
  auto f_builtin_atan_grad = clad::gradient(f_builtin_atan);
  f_builtin_atan_grad.execute(0, &d_result[0]);
  printf("Result is = %f\n", d_result[0]); //CHECK-EXEC: Result is = 1.000000

  f_result[0] = 0;
  auto f_builtin_atanf_grad = clad::gradient(f_builtin_atanf);
  f_builtin_atanf_grad.execute(0.F, &f_result[0]);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_exp_darg0 = clad::differentiate(f_builtin_exp, 0);
  printf("Result is = %f\n", f_builtin_exp_darg0.execute(0)); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_expf_darg0 = clad::differentiate(f_builtin_expf, 0);
  printf("Result is = %f\n", f_builtin_expf_darg0.execute(0.F)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = 0;
  auto f_builtin_exp_grad = clad::gradient(f_builtin_exp);
  f_builtin_exp_grad.execute(0, &d_result[0]);
  printf("Result is = %f\n", d_result[0]); //CHECK-EXEC: Result is = 1.000000

  f_result[0] = 0;
  auto f_builtin_expf_grad = clad::gradient(f_builtin_expf);
  f_builtin_expf_grad.execute(0.F, &f_result[0]);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_sinh_darg0 = clad::differentiate(f_builtin_sinh, 0);
  printf("Result is = %f\n", f_builtin_sinh_darg0.execute(0)); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_sinhf_darg0 = clad::differentiate(f_builtin_sinhf, 0);
  printf("Result is = %f\n", f_builtin_sinhf_darg0.execute(0.F)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = 0;
  auto f_builtin_sinh_grad = clad::gradient(f_builtin_sinh);
  f_builtin_sinh_grad.execute(0, &d_result[0]);
  printf("Result is = %f\n", d_result[0]); //CHECK-EXEC: Result is = 1.000000

  f_result[0] = 0;
  auto f_builtin_sinhf_grad = clad::gradient(f_builtin_sinhf);
  f_builtin_sinhf_grad.execute(0.F, &f_result[0]);
  printf("Result is = %f\n", f_result[0]); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_fmax_darg0 = clad::differentiate(f_builtin_fmax, 0);
  printf("Result is = %f\n", f_builtin_fmax_darg0.execute(3, 2)); //CHECK-EXEC: Result is = 1.000000

  auto f_builtin_fmax_darg1 = clad::differentiate(f_builtin_fmax, 1);
  printf("Result is = %f\n", f_builtin_fmax_darg1.execute(3, 2)); //CHECK-EXEC: Result is = 0.000000

  d_result[0] = d_result[1] = 0;
  auto f_builtin_fmax_grad = clad::gradient(f_builtin_fmax);
  f_builtin_fmax_grad.execute(3, 2, &d_result[0], &d_result[1]);
  printf("Result is = {%f, %f}\n", d_result[0], d_result[1]); //CHECK-EXEC: Result is = {1.000000, 0.000000}

  f_result[0] = f_result[1] = 0;
  auto f_builtin_fmaxf_grad = clad::gradient(f_builtin_fmaxf);
  f_builtin_fmaxf_grad.execute(3.F, 2.F, &f_result[0], &f_result[1]);
  printf("Result is = {%f, %f}\n", f_result[0], f_result[1]); //CHECK-EXEC: Result is = {1.000000, 0.000000}

  auto f_builtin_fmin_darg0 = clad::differentiate(f_builtin_fmin, 0);
  printf("Result is = %f\n", f_builtin_fmin_darg0.execute(3, 2)); //CHECK-EXEC: Result is = 0.000000

  auto f_builtin_fmin_darg1 = clad::differentiate(f_builtin_fmin, 1);
  printf("Result is = %f\n", f_builtin_fmin_darg1.execute(3, 2)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = d_result[1] = 0;
  auto f_builtin_fmin_grad = clad::gradient(f_builtin_fmin);
  f_builtin_fmin_grad.execute(3, 2, &d_result[0], &d_result[1]);
  printf("Result is = {%f, %f}\n", d_result[0], d_result[1]); //CHECK-EXEC: Result is = {0.000000, 1.000000}

  f_result[0] = f_result[1] = 0;
  auto f_builtin_fminf_grad = clad::gradient(f_builtin_fminf);
  f_builtin_fminf_grad.execute(3.F, 2.F, &f_result[0], &f_result[1]);
  printf("Result is = {%f, %f}\n", f_result[0], f_result[1]); //CHECK-EXEC: Result is = {0.000000, 1.000000}

  auto f_builtin_fdim_darg0 = clad::differentiate(f_builtin_fdim, 0);
  printf("Result is = %f\n", f_builtin_fdim_darg0.execute(3, 2)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = d_result[1] = 0;
  auto f_builtin_fdim_grad = clad::gradient(f_builtin_fdim);
  f_builtin_fdim_grad.execute(3, 2, &d_result[0], &d_result[1]);
  printf("Result is = {%f, %f}\n", d_result[0], d_result[1]); //CHECK-EXEC: Result is = {1.000000, -1.000000}

  f_result[0] = f_result[1] = 0;
  auto f_builtin_fdimf_grad = clad::gradient(f_builtin_fdimf);
  f_builtin_fdimf_grad.execute(3.F, 2.F, &f_result[0], &f_result[1]);
  printf("Result is = {%f, %f}\n", f_result[0], f_result[1]); //CHECK-EXEC: Result is = {1.000000, -1.000000}

  auto f_builtin_fmod_darg0 = clad::differentiate(f_builtin_fmod, 0);
  printf("Result is = %f\n", f_builtin_fmod_darg0.execute(5.5, 2.0)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = d_result[1] = 0;
  auto f_builtin_fmod_grad = clad::gradient(f_builtin_fmod);
  f_builtin_fmod_grad.execute(5.5, 2.0, &d_result[0], &d_result[1]);
  printf("Result is = {%f, %f}\n", d_result[0], d_result[1]); //CHECK-EXEC: Result is = {1.000000, -2.000000}

  f_result[0] = f_result[1] = 0;
  auto f_builtin_fmodf_grad = clad::gradient(f_builtin_fmodf);
  f_builtin_fmodf_grad.execute(5.5F, 2.0F, &f_result[0], &f_result[1]);
  printf("Result is = {%f, %f}\n", f_result[0], f_result[1]); //CHECK-EXEC: Result is = {1.000000, -2.000000}

  auto f_builtin_remainder_darg0 = clad::differentiate(f_builtin_remainder, 0);
  printf("Result is = %f\n", f_builtin_remainder_darg0.execute(5.5, 2.0)); //CHECK-EXEC: Result is = 1.000000

  d_result[0] = d_result[1] = 0;
  auto f_builtin_remainder_grad = clad::gradient(f_builtin_remainder);
  f_builtin_remainder_grad.execute(5.5, 2.0, &d_result[0], &d_result[1]);
  printf("Result is = {%f, %f}\n", d_result[0], d_result[1]); //CHECK-EXEC: Result is = {1.000000, -3.000000}

  f_result[0] = f_result[1] = 0;
  auto f_builtin_remainderf_grad = clad::gradient(f_builtin_remainderf);
  f_builtin_remainderf_grad.execute(5.5F, 2.0F, &f_result[0], &f_result[1]);
  printf("Result is = {%f, %f}\n", f_result[0], f_result[1]); //CHECK-EXEC: Result is = {1.000000, -3.000000}

  auto f_builtin_hypot_darg0 = clad::differentiate(f_builtin_hypot, 0);
  printf("Result is = %f\n", f_builtin_hypot_darg0.execute(3, 4)); //CHECK-EXEC: Result is = 0.600000

  auto f_builtin_hypot_darg1 = clad::differentiate(f_builtin_hypot, 1);
  printf("Result is = %f\n", f_builtin_hypot_darg1.execute(3, 4)); //CHECK-EXEC: Result is = 0.800000

  d_result[0] = d_result[1] = 0;
  auto f_builtin_hypot_grad = clad::gradient(f_builtin_hypot);
  f_builtin_hypot_grad.execute(3, 4, &d_result[0], &d_result[1]);
  printf("Result is = {%f, %f}\n", d_result[0], d_result[1]); //CHECK-EXEC: Result is = {0.600000, 0.800000}

  f_result[0] = f_result[1] = 0;
  auto f_builtin_hypotf_grad = clad::gradient(f_builtin_hypotf);
  f_builtin_hypotf_grad.execute(3.F, 4.F, &f_result[0], &f_result[1]);
  printf("Result is = {%f, %f}\n", f_result[0], f_result[1]); //CHECK-EXEC: Result is = {0.600000, 0.800000}

  auto f_builtin_atan2_darg0 = clad::differentiate(f_builtin_atan2, 0);
  printf("Result is = %f\n", f_builtin_atan2_darg0.execute(4, 3)); //CHECK-EXEC: Result is = 0.120000

  auto f_builtin_atan2_darg1 = clad::differentiate(f_builtin_atan2, 1);
  printf("Result is = %f\n", f_builtin_atan2_darg1.execute(4, 3)); //CHECK-EXEC: Result is = -0.160000

  d_result[0] = d_result[1] = 0;
  auto f_builtin_atan2_grad = clad::gradient(f_builtin_atan2);
  f_builtin_atan2_grad.execute(4, 3, &d_result[0], &d_result[1]);
  printf("Result is = {%f, %f}\n", d_result[0], d_result[1]); //CHECK-EXEC: Result is = {0.120000, -0.160000}

  f_result[0] = f_result[1] = 0;
  auto f_builtin_atan2f_grad = clad::gradient(f_builtin_atan2f);
  f_builtin_atan2f_grad.execute(4.F, 3.F, &f_result[0], &f_result[1]);
  printf("Result is = {%f, %f}\n", f_result[0], f_result[1]); //CHECK-EXEC: Result is = {0.120000, -0.160000}

  auto f15_darg0 = clad::differentiate(f15, 0);
  printf("Result is = %f\n", f15_darg0.execute(4, 3)); //CHECK-EXEC: Result is = 0.120000

  auto f15_darg1 = clad::differentiate(f15, 1);
  printf("Result is = %f\n", f15_darg1.execute(4, 3)); //CHECK-EXEC: Result is = -0.160000

  d_result[0] = d_result[1] = 0;
  clad::gradient(f15);
  f15_grad(4, 3, &d_result[0], &d_result[1]);
  printf("Result is = {%f, %f}\n", d_result[0], d_result[1]); //CHECK-EXEC: Result is = {0.120000, -0.160000}

  auto f16_darg0 = clad::differentiate(f16, 0);
  printf("Result is = %f\n", f16_darg0.execute(0.9)); //CHECK-EXEC: Result is = -2.294157

  INIT_GRADIENT(f17);

  TEST_GRADIENT(f17, /*numOfDerivativeArgs=*/1, -3, &d_result[0]); // CHECK-EXEC: {-2.00}

  auto f18_darg0 = clad::differentiate(f18, 0);
  printf("Result is = %f\n", f18_darg0.execute(1)); // CHECK-EXEC: Result is = 2

  auto d_tan = clad::differentiate(f_tan, 0);
  printf("Result is = %.6f\n", d_tan.execute(0.5)); // CHECK-EXEC: Result is = 1.298446

  auto d_cosh = clad::differentiate(f_cosh, 0);
  printf("Result is = %.6f\n", d_cosh.execute(0.5)); // CHECK-EXEC: Result is = 0.521095

  auto d_sinh = clad::differentiate(f_sinh, 0);
  printf("Result is = %.6f\n", d_sinh.execute(0.5)); // CHECK-EXEC: Result is = 1.127626

  auto d_asin = clad::differentiate(f_asin, 0);
  printf("Result is = %.6f\n", d_asin.execute(0.5)); // CHECK-EXEC: Result is = 1.154701

  auto d_atan = clad::differentiate(f_atan, 0);
  printf("Result is = %.6f\n", d_atan.execute(0.5)); // CHECK-EXEC: Result is = 0.800000

  auto d_log10 = clad::differentiate(f_log10, 0);
  printf("Result is = %.6f\n", d_log10.execute(0.5)); // CHECK-EXEC: Result is = 0.868589

  auto d_log2 = clad::differentiate(f_log2, 0);
  printf("Result is = %.6f\n", d_log2.execute(0.5)); // CHECK-EXEC: Result is = 2.885390

  auto d_cbrt = clad::differentiate(f_cbrt, 0);
  printf("Result is = %.6f\n", d_cbrt.execute(0.5)); // CHECK-EXEC: Result is = 0.529134

  auto d_hypot = clad::differentiate(f_hypot, 0);
  printf("Result is = %.6f\n", d_hypot.execute(0.5, 0.5)); // CHECK-EXEC: Result is = 0.707107

  auto d_fmodf = clad::differentiate(f_fmodf, 0);
  printf("Result is = %.6f\n", d_fmodf.execute(0.5, 0.5)); // CHECK-EXEC: Result is = 1.000000

  auto d_remainder = clad::differentiate(f_remainder, 0);
  printf("Result is = %.6f\n", d_remainder.execute(0.5, 0.5)); // CHECK-EXEC: Result is = 1.000000

  auto d_fmaxf = clad::differentiate(f_fmaxf, 0);
  printf("Result is = %.6f\n", d_fmaxf.execute(1, 0.5)); // CHECK-EXEC: Result is = 1.000000

  auto d_fmin = clad::differentiate(f_fmin, 0);
  printf("Result is = %.6f\n", d_fmin.execute(0.5, 0.5)); // CHECK-EXEC: Result is = 0.000000

  auto d_fdim = clad::differentiate(f_fdim, 0);
  printf("Result is = %.6f\n", d_fdim.execute(1, 0.5)); // CHECK-EXEC: Result is = 1.000000

  auto d_fdim_1 = clad::differentiate(f_fdim, 1);
  printf("Result is = %.6f\n", d_fdim_1.execute(1, 0.5)); // CHECK-EXEC: Result is = -1.000000

  auto d_exp2f = clad::differentiate(f_exp2f, 0);
  printf("Result is = %.6f\n", d_exp2f.execute(0.5)); // CHECK-EXEC: Result is = 0.980258

  auto d_expm1l = clad::differentiate(f_expm1l, 0);
  printf("Result is = %.6f\n", d_expm1l.execute(0.5)); // CHECK-EXEC: Result is = 1.648721

  auto d_expint = clad::differentiate(f_expint, 0);
  printf("Result is = %.6f\n", d_expint.execute(0.5)); // CHECK-EXEC: Result is = 3.297443

  auto d_log1pl = clad::differentiate(f_log1pl, 0);
  printf("Result is = %.6f\n", d_log1pl.execute(0.5)); // CHECK-EXEC: Result is = 0.666667

  auto d_tanhl = clad::differentiate(f_tanhl, 0);
  printf("Result is = %.6f\n", d_tanhl.execute(0.5)); // CHECK-EXEC: Result is = 0.786448

  auto d_asinhf = clad::differentiate(f_asinhf, 0);
  printf("Result is = %.6f\n", d_asinhf.execute(0.5)); // CHECK-EXEC: Result is = 0.894427

  auto d_acoshl = clad::differentiate(f_acoshl, 0);
  printf("Result is = %.6f\n", d_acoshl.execute(1.5)); // CHECK-EXEC: Result is = 0.894427

  auto d_atanhl = clad::differentiate(f_atanhl, 0);
  printf("Result is = %.6f\n", d_atanhl.execute(0.5)); // CHECK-EXEC: Result is = 1.333333

  auto d_erff = clad::differentiate(f_erff, 0);
  printf("Result is = %.6f\n", d_erff.execute(0.5)); // CHECK-EXEC: Result is = 0.878783

  auto d_erfc = clad::differentiate(f_erfc, 0);
  printf("Result is = %.6f\n", d_erfc.execute(0.5)); // CHECK-EXEC: Result is = -0.878783

  auto d_pow_zero =  clad::differentiate(f_pow_zero, 0);
  printf("Result is = %.6f\n", d_pow_zero.execute(0, 0)); // CHECK-EXEC: Result is = 0.000000

  auto d_custom_max =  clad::differentiate(f_custom_max, 0);
  printf("Result is = %.6f\n", d_custom_max.execute(1, 2)); // CHECK-EXEC: Result is = 1.000000

  auto d_custom_min =  clad::differentiate(f_custom_min, 0);
  printf("Result is = %.6f\n", d_custom_min.execute(2, 3)); // CHECK-EXEC: Result is = 0.000000

  auto d_beta = clad::differentiate(f_beta, 0);
  printf("Result is = %.6f\n", d_beta.execute(2.0, 3.0)); // CHECK-EXEC: Result is = -0.090278

  auto d_lgamma = clad::differentiate(f_lgamma, 0);
  printf("Result is = %.6f\n", d_lgamma.execute(0.5)); // CHECK-EXEC: Result is = -1.963510

  auto d_bessel_j = clad::differentiate(f_cyl_bessel_j, 1);
  auto d_bessel_i = clad::differentiate(f_cyl_bessel_i, 1);
  auto d_bessel_k = clad::differentiate(f_cyl_bessel_k, 1);

#if defined(__cpp_lib_math_special_functions)
  printf("Result j is = %.6f\n", d_bessel_j.execute(1.0, 2.0)); // CHECK-EXEC: Result j is = -0.064472
  printf("Result i is = %.6f\n", d_bessel_i.execute(1.0, 2.0)); // CHECK-EXEC: Result i is = 1.484267
  printf("Result k is = %.6f\n", d_bessel_k.execute(1.0, 2.0)); // CHECK-EXEC: Result k is = -0.183827
#else
  printf("Result j is = -0.064472\n");
  printf("Result i is = 1.484267\n");
  printf("Result k is = -0.183827\n");
#endif

#if defined(__GLIBC__)
  auto d_sincos = clad::differentiate(f_sincos, 0);
  double dsincos = 0;
  clad::gradient(f_sincos).execute(0.3, &dsincos);
  printf("Result sincos is = %.6f %.6f\n", d_sincos.execute(0.3), dsincos);
#else
  printf("Result sincos is = 0.825336 0.825336\n");
#endif
  // CHECK-EXEC: Result sincos is = 0.825336 0.825336
  return 0;
}
