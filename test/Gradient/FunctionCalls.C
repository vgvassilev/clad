// RUN: %cladnumdiffclang -Wno-writable-strings %s  -I%S/../../include -oFunctionCalls.out 2>&1 | %filecheck %s
// RUN: ./FunctionCalls.out | %filecheck_exec %s
// RUN: %cladnumdiffclang -Xclang -plugin-arg-clad -Xclang -disable-tbr -Wno-writable-strings -Xclang -plugin-arg-clad -Xclang -enable-va %s  -I%S/../../include -oFunctionCalls.out
// RUN: ./FunctionCalls.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

namespace A {
  template <typename T> T constantFn(T i) { return 3; }
  // CHECK: clad::ValueAndPushforward<float, float> constantFn_pushforward(float i, float _d_i) {
  // CHECK-NEXT:   return {(float)3, (float)0};
  // CHECK-NEXT: }
} // namespace A

double constantFn(double i) {
  return 5;
}

double fn1(float i) {
  float res = A::constantFn(i);
  double a = res*i;
  return a;
}

// CHECK: void fn1_grad(float i, float *_d_i) {
// CHECK-NEXT:     float _d_res = 0.F;
// CHECK-NEXT:     float res = A::constantFn(i);
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = res * i;
// CHECK-NEXT:     _d_a += 1.;
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_res += _d_a * i;
// CHECK-NEXT:         *_d_i += res * _d_a;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         float _r0 = 0.F;
// CHECK-NEXT:         _r0 += _d_res * A::constantFn_pushforward(i, 1.F).pushforward;
// CHECK-NEXT:         *_d_i += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double modify1(double& i, double& j) {
  i += j;
  j += j;
  double res = i + j;
  return res;
}

// CHECK: void modify1_pullback(double &i, double &j, double _d_y, double *_d_i, double *_d_j) {
// CHECK-NEXT:     i += j;
// CHECK-NEXT:     j += j;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = i + j;
// CHECK-NEXT:     _d_res += _d_y;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_i += _d_res;
// CHECK-NEXT:         *_d_j += _d_res;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d1 = *_d_j;
// CHECK-NEXT:         *_d_j += _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = *_d_i;
// CHECK-NEXT:         *_d_j += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn2(double i, double j) {
  double temp = 0;
  temp = modify1(i, j);
  temp = modify1(i, j);
  return i;
}

// CHECK: void fn2_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double _d_i0 = *_d_i;
// CHECK-NEXT:     *_d_i = 0.;
// CHECK-NEXT:     double _d_j0 = *_d_j;
// CHECK-NEXT:     *_d_j = 0.;
// CHECK-NEXT:     double _d_temp = 0.;
// CHECK-NEXT:     double temp = 0;
// CHECK-NEXT:     double _t0 = i;
// CHECK-NEXT:     double _t1 = j;
// CHECK-NEXT:     temp = modify1(i, j);
// CHECK-NEXT:     double _t2 = i;
// CHECK-NEXT:     double _t3 = j;
// CHECK-NEXT:     temp = modify1(i, j);
// CHECK-NEXT:     *_d_i += 1.;
// CHECK-NEXT:     {
// CHECK-NEXT:         i = _t2;
// CHECK-NEXT:         j = _t3;
// CHECK-NEXT:         modify1_pullback(i, j, _d_temp, _d_i, _d_j);
// CHECK-NEXT:         _d_temp = 0.;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         i = _t0;
// CHECK-NEXT:         j = _t1;
// CHECK-NEXT:         modify1_pullback(i, j, _d_temp, _d_i, _d_j);
// CHECK-NEXT:         _d_temp = 0.;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_i += _d_i0;
// CHECK-NEXT:     *_d_j += _d_j0;
// CHECK-NEXT: }

void update1(double& i, double& j) {
  i += j;
  j += j;
}

// CHECK: void update1_pullback(double &i, double &j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     i += j;
// CHECK-NEXT:     j += j;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d1 = *_d_j;
// CHECK-NEXT:         *_d_j += _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = *_d_i;
// CHECK-NEXT:         *_d_j += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn3(double i, double j) {
  update1(i, j);
  update1(i, j);
  return i;
}

// Only the return reads what the second call writes, so the forward sweep
// leaves it out.
// CHECK: void fn3_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double _d_i0 = *_d_i;
// CHECK-NEXT:     *_d_i = 0.;
// CHECK-NEXT:     double _d_j0 = *_d_j;
// CHECK-NEXT:     *_d_j = 0.;
// CHECK-NEXT:     double _t0 = j;
// CHECK-NEXT:     update1(i, j);
// CHECK-NEXT:     double _t1 = j;
// CHECK-NEXT:     *_d_i += 1.;
// CHECK-NEXT:     {
// CHECK-NEXT:         j = _t1;
// CHECK-NEXT:         update1_pullback(i, j, _d_i, _d_j);
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         j = _t0;
// CHECK-NEXT:         update1_pullback(i, j, _d_i, _d_j);
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_i += _d_i0;
// CHECK-NEXT:     *_d_j += _d_j0;
// CHECK-NEXT: }

float sum(double* arr, int n) {
  float res = 0;
  for (int i=0; i<n; ++i)
    res += arr[i];
  arr[0] += 10*arr[0];
  return res;
}

// CHECK: float sum_reverse_forw(double *arr, int n, double *_d_arr, int _d_n, clad::restore_tracker &_tracker0) {
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     float res = 0;
// CHECK-NEXT:     float _d_res = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     for (; i < n; ++i) {
// CHECK-NEXT:         res += arr[i];
// CHECK-NEXT:     }
// CHECK-NEXT:     _tracker0.store(arr[0]);
// CHECK-NEXT:     arr[0] += 10 * arr[0];
// CHECK-NEXT:     return res;
// CHECK-NEXT: }

// CHECK: void sum_pullback(double *arr, int n, float _d_y, double *_d_arr, int *_d_n) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     float _d_res = 0.F;
// CHECK-NEXT:     float res = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < n; ++i) {
// CHECK-NEXT:         res += arr[i];
// CHECK-NEXT:     }
// CHECK-NEXT:     arr[0] += 10 * arr[0];
// CHECK-NEXT:     _d_res += _d_y;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d1 = _d_arr[0];
// CHECK-NEXT:         _d_arr[0] += 10 * _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     for (_t0 = n > 0 ? (unsigned {{int|long|long long}})n : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         float _r_d0 = _d_res;
// CHECK-NEXT:         _d_arr[i] += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

void twice(double& d) {
  d = 2*d;
}

// CHECK: void twice_pullback(double &d, double *_d_d) {
// CHECK-NEXT:     d = 2 * d;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = *_d_d;
// CHECK-NEXT:         *_d_d = 0.;
// CHECK-NEXT:         *_d_d += 2 * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn4(double* arr, int n) {
  double res = 0;
  res += sum(arr, n);
  for (int i=0; i<n; ++i) {
    twice(arr[i]);
    res += arr[i];
  }
  return res;
}

// sum writes only arr[0], so one element is recorded and the primal is called.
// CHECK: void fn4_grad(double *arr, int n, double *_d_arr, int *_d_n) {
// CHECK-NEXT:     clad::tape<double> _rec0 = {};
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     clad::record_range(_rec0, arr, 1UL);
// CHECK-NEXT:     res += sum(arr, n);
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < n; ++i) {
// CHECK-NEXT:         clad::push(_t1, arr[i]);
// CHECK-NEXT:         twice(arr[i]);
// CHECK-NEXT:         res += arr[i];
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1.;
// CHECK-NEXT:     for (_t0 = n > 0 ? (unsigned {{int|long|long long}})n : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d1 = _d_res;
// CHECK-NEXT:             _d_arr[i] += _r_d1;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             arr[i] = clad::pop(_t1);
// CHECK-NEXT:             twice_pullback(arr[i], &_d_arr[i]);
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_res;
// CHECK-NEXT:         clad::peek_range(_rec0, arr, 1UL);
// CHECK-NEXT:         int _r0 = 0;
// CHECK-NEXT:         sum_pullback(arr, n, _r_d0, _d_arr, &_r0);
// CHECK-NEXT:         clad::peek_range(_rec0, arr, 1UL);
// CHECK-NEXT:         clad::drop_range(_rec0, 1UL);
// CHECK-NEXT:         *_d_n += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double modify2(double* arr) {
    arr[0] = 5*arr[0] + arr[1];
    return 1;
}

// CHECK: double modify2_reverse_forw(double *arr, double *_d_arr, clad::restore_tracker &_tracker0) {
// CHECK-NEXT:     _tracker0.store(arr[0]);
// CHECK-NEXT:     arr[0] = 5 * arr[0] + arr[1];
// CHECK-NEXT:     return 1;
// CHECK-NEXT: }

// CHECK: void modify2_pullback(double *arr, double _d_y, double *_d_arr) {
// CHECK-NEXT:     arr[0] = 5 * arr[0] + arr[1];
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_arr[0];
// CHECK-NEXT:         _d_arr[0] = 0.;
// CHECK-NEXT:         _d_arr[0] += 5 * _r_d0;
// CHECK-NEXT:         _d_arr[1] += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn5(double* arr, int n) {
    double temp = modify2(arr);
    return arr[0];
}

// modify2 writes arr[0] and reads arr[1]; only the written element is recorded.
// CHECK: void fn5_grad(double *arr, int n, double *_d_arr, int *_d_n) {
// CHECK-NEXT:     clad::tape<double> _rec0 = {};
// CHECK-NEXT:     clad::record_range(_rec0, arr, 1UL);
// CHECK-NEXT:     double temp = modify2(arr);
// CHECK-NEXT:     _d_arr[0] += 1.;
// CHECK-NEXT:     {
// CHECK-NEXT:         clad::peek_range(_rec0, arr, 1UL);
// CHECK-NEXT:         modify2_pullback(arr, 0., _d_arr);
// CHECK-NEXT:         clad::peek_range(_rec0, arr, 1UL);
// CHECK-NEXT:         clad::drop_range(_rec0, 1UL);
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn6(double i=0, double j=0) {
  return i*j;
}

struct MyStruct {
    static void myFunction() {}
};

double& identity(double& i) {
  MyStruct::myFunction();
  double _d_i = i;
  _d_i += 1;
  return i;
}

namespace clad{
namespace custom_derivatives{
  clad::ValueAndAdjoint<double &, double &> custom_identity_reverse_forw(double &i, double &d_i) {
    return {i, d_i};
  }
} // namespace custom_derivatives
} // namespace clad

double& custom_identity(double& i) {
  return i;
}

double fn7(double i, double j) {
  double& k = identity(i);
  double& l = identity(j);
  double& temp = custom_identity(i);
  k += 7*j;
  l += 9*i;
  return i + j + temp;
}

// CHECK: void fn6_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_i += 1. * j;
// CHECK-NEXT:         *_d_j += i * 1.;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: clad::ValueAndAdjoint<double &, double &> identity_reverse_forw(double &i, double &_d_i) {
// CHECK-NEXT:     MyStruct::myFunction();
// CHECK-NEXT:     double _d_i0 = i;
// CHECK-NEXT:     double _d__d_i = 0.;
// CHECK-NEXT:     _d_i0 += 1;
// CHECK-NEXT:     return {i, _d_i};
// CHECK-NEXT: }

// CHECK: void identity_pullback(double &i, double *_d_i) {
// CHECK-NEXT:     MyStruct::myFunction();
// CHECK-NEXT:     double _d_d_i = 0.;
// CHECK-NEXT:     double _d_i0 = i;
// CHECK-NEXT:     _d_i0 += 1;
// CHECK-NEXT:     *_d_i += _d_d_i;
// CHECK-NEXT: }

// CHECK: void custom_identity_pullback(double &i, double *_d_i) {
// CHECK-NEXT: }

// CHECK: void fn7_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double _d_i0 = *_d_i;
// CHECK-NEXT:     *_d_i = 0.;
// CHECK-NEXT:     double _d_j0 = *_d_j;
// CHECK-NEXT:     *_d_j = 0.;
// CHECK-NEXT:     clad::ValueAndAdjoint<double &, double &> _t0 = identity_reverse_forw(i, *_d_i);
// CHECK-NEXT:     double &_d_k = _t0.adjoint;
// CHECK-NEXT:     double &k = _t0.value;
// CHECK-NEXT:     clad::ValueAndAdjoint<double &, double &> _t1 = identity_reverse_forw(j, *_d_j);
// CHECK-NEXT:     double &_d_l = _t1.adjoint;
// CHECK-NEXT:     double &l = _t1.value;
// CHECK-NEXT:     clad::ValueAndAdjoint<double &, double &> _t2 = {{.*}}custom_derivatives::custom_identity_reverse_forw(i, *_d_i);
// CHECK-NEXT:     double &_d_temp = _t2.adjoint;
// CHECK-NEXT:     double &temp = _t2.value;
// CHECK-NEXT:     double _t3 = k;
// CHECK-NEXT:     k += 7 * j;
// CHECK-NEXT:     double _t4 = l;
// CHECK-NEXT:     l += 9 * i;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_i += 1.;
// CHECK-NEXT:         *_d_j += 1.;
// CHECK-NEXT:         _d_temp += 1.;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         l = _t4;
// CHECK-NEXT:         double _r_d1 = _d_l;
// CHECK-NEXT:         *_d_i += 9 * _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         k = _t3;
// CHECK-NEXT:         double _r_d0 = _d_k;
// CHECK-NEXT:         *_d_j += 7 * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     identity_pullback(j, _d_j);
// CHECK-NEXT:     identity_pullback(i, _d_i);
// CHECK-NEXT:     *_d_i += _d_i0;
// CHECK-NEXT:     *_d_j += _d_j0;
// CHECK-NEXT: }

double check_and_return(double x, char c, const char* s) {
  if (c == 'a' && s[0] == 'a')
    return x;
  return 1;
}

// CHECK: void check_and_return_pullback(double x, char c, const char *s, double _d_y, double *_d_x, char *_d_c, char *_d_s) {
// CHECK-NEXT:     bool _cond0 = false;
// CHECK-NEXT:     double _d_cond0;
// CHECK-NEXT:     _d_cond0 = 0.;
// CHECK-NEXT:     bool _cond1 = false;
// CHECK-NEXT:     bool _cond2 = false;
// CHECK-NEXT:     clad::forward_sweep([&] {
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 _cond1 = c == 'a';
// CHECK-NEXT:                 if (_cond1)
// CHECK-NEXT:                     _cond0 = s[0] == 'a';
// CHECK-NEXT:             }
// CHECK-NEXT:             _cond2 = _cond1 && _cond0;
// CHECK-NEXT:             if (_cond2)
// CHECK-NEXT:                 return;
// CHECK-NEXT:         }
// CHECK-NEXT:     });
// CHECK-NEXT:     {
// CHECK-NEXT:         if (_cond2)
// CHECK-NEXT:             *_d_x += _d_y;
// CHECK-NEXT:         {
// CHECK-NEXT:             if (_cond1) {
// CHECK-NEXT:                 double _r_d0 = _d_cond0;
// CHECK-NEXT:                 _d_cond0 = 0.;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn8(double x, double y) {
  return check_and_return(x, 'a', "aa") * y * std::tanh(1.0) * std::max(1.0, 2.0); // expected-warning {{ISO C++11 does not allow conversion from string literal to 'char *' [-Wwritable-strings]}}
}

// CHECK: void fn8_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     double _t2 = check_and_return(x, 'a', "aa");
// CHECK-NEXT:     double _t1 = std::tanh(1.);
// CHECK-NEXT:     double _t0 = std::max(1., 2.);
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         char _r1 = 0;
// CHECK-NEXT:         check_and_return_pullback(x, 'a', "aa", 1. * _t0 * _t1 * y, &_r0, &_r1, "");
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:         *_d_y += _t2 * 1. * _t0 * _t1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double custom_max(const double& a, const double& b) {
  return a > b ? a : b;
}

// CHECK: void custom_max_pullback(const double &a, const double &b, double _d_y, double *_d_a, double *_d_b) {
// CHECK-NEXT:     bool _cond0 = a > b;
// CHECK-NEXT:     if (_cond0)
// CHECK-NEXT:         *_d_a += _d_y;
// CHECK-NEXT:     else
// CHECK-NEXT:         *_d_b += _d_y;
// CHECK-NEXT: }

double fn9(double x, double y) {
  return custom_max(x*y, y);
}

// CHECK:void fn9_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:    {
// CHECK-NEXT:        double _r0 = 0.;
// CHECK-NEXT:        custom_max_pullback(x * y, y, 1., &_r0, _d_y);
// CHECK-NEXT:        *_d_x += _r0 * y;
// CHECK-NEXT:        *_d_y += x * _r0;
// CHECK-NEXT:    }
// CHECK-NEXT: }

double fn10(double x, double y) {
  double out = x;
  out = std::max(out, 0.0);
  out = std::min(out, 10.0);
  out = std::clamp(out, 3.0, 7.0);
  return out * y;
}

// CHECK: void fn10_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:    double _d_out = 0.;
// CHECK-NEXT:    double out = x;
// CHECK-NEXT:    double _t0 = out;
// CHECK-NEXT:    out = std::max(out, 0.);
// CHECK-NEXT:    double _t1 = out;
// CHECK-NEXT:    out = std::min(out, 10.);
// CHECK-NEXT:    double _t2 = out;
// CHECK-NEXT:    out = std::clamp(out, 3., 7.);
// CHECK-NEXT:    {
// CHECK-NEXT:        _d_out += 1. * y;
// CHECK-NEXT:        *_d_y += out * 1.;
// CHECK-NEXT:    }
// CHECK-NEXT:    {
// CHECK-NEXT:        out = _t2;
// CHECK-NEXT:        double _r_d2 = _d_out;
// CHECK-NEXT:        _d_out = 0.;
// CHECK-NEXT:        double _r2 = 0.;
// CHECK-NEXT:        double _r3 = 0.;
// CHECK-NEXT:        clad::custom_derivatives::std::clamp_pullback(out, 3., 7., _r_d2, &_d_out, &_r2, &_r3);
// CHECK-NEXT:    }
// CHECK-NEXT:    {
// CHECK-NEXT:        out = _t1;
// CHECK-NEXT:        double _r_d1 = _d_out;
// CHECK-NEXT:        _d_out = 0.;
// CHECK-NEXT:        double _r1 = 0.;
// CHECK-NEXT:        clad::custom_derivatives::std::min_pullback(out, 10., _r_d1, &_d_out, &_r1);
// CHECK-NEXT:    }
// CHECK-NEXT:    {
// CHECK-NEXT:        out = _t0;
// CHECK-NEXT:        double _r_d0 = _d_out;
// CHECK-NEXT:        _d_out = 0.;
// CHECK-NEXT:        double _r0 = 0.;
// CHECK-NEXT:        clad::custom_derivatives::std::max_pullback(out, 0., _r_d0, &_d_out, &_r0);
// CHECK-NEXT:    }
// CHECK-NEXT:    *_d_x += _d_out;
// CHECK-NEXT: }

namespace n1{
  inline namespace n2{
    double sum(const double& x, const double& y) {
      return x + y;
    }
  }
}

namespace clad{
namespace custom_derivatives{
  namespace n1{
    inline namespace n2{
      void sum_pullback(const double& x, const double& y, double _d_y0, double *_d_x, double *_d_y) {
        * _d_x += _d_y0;
        * _d_y += _d_y0;
      }
    }
  }
}
}

double fn11(double x, double y) {
  return n1::n2::sum(x, y);
}

// CHECK: void fn11_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:    clad::custom_derivatives::n1::sum_pullback(x, y, 1., _d_x, _d_y);
// CHECK-NEXT: }

double do_nothing(double* u, double* v, double* w) {
  return u[0];
}

// CHECK: void do_nothing_pullback(double *u, double *v, double *w, double _d_y, double *_d_u, double *_d_v, double *_d_w) {
// CHECK-NEXT:     _d_u[0] += _d_y;
// CHECK-NEXT: }

double fn12(double x, double y) {
  return do_nothing(&x, nullptr, 0);
}

// CHECK: void fn12_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:     do_nothing_pullback(&x, nullptr, 0, 1., _d_x, nullptr, 0);
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT: }

double multiply(double* a, double* b) {
  return a[0] * b[0];
}

// CHECK: void multiply_pullback(double *a, double *b, double _d_y, double *_d_a, double *_d_b) {
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_a[0] += _d_y * b[0];
// CHECK-NEXT:         _d_b[0] += a[0] * _d_y;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn13(double* x, const double* w) {
  double wCopy[2];
  for(std::size_t i = 0; i < 2; ++i) { wCopy[i] = w[i]; }
  return multiply(x, wCopy + 1);
}

// CHECK: void fn13_grad_0(double *x, const double *w, double *_d_x) {
// CHECK-NEXT:     {{(std::)?}}size_t _d_i = {{0U|0UL}};
// CHECK-NEXT:     {{(std::)?}}size_t i = {{0U|0UL}};
// CHECK-NEXT:     double _d_wCopy[2] = {0.};
// CHECK-NEXT:     double wCopy[2];
// CHECK-NEXT:     {{(std::)?}}size_t _t0;
// CHECK-NEXT:     for (i = 0; i < 2; ++i) {
// CHECK-NEXT:         wCopy[i] = w[i];
// CHECK-NEXT:     }
// CHECK-NEXT:     multiply_pullback(x, wCopy + 1, 1., _d_x, _d_wCopy + 1);
// CHECK-NEXT:     for (_t0 = 2{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_wCopy[i];
// CHECK-NEXT:             _d_wCopy[i] = 0.;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

void emptyFn(double &x, double y) {}

// CHECK: void emptyFn_pullback(double &x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT: }

double fn14(double x, double y) {
    emptyFn(x, y);
    return x + y;
}

// CHECK: void fn14_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:     emptyFn(x, y);
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += 1.;
// CHECK-NEXT:         *_d_y += 1.;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT: }

double fn15(double x, double y) {
    A::constantFn(y += x);
    return y;
}

//CHECK: void fn15_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.;
//CHECK-NEXT:     double _t0 = y;
//CHECK-NEXT:     A::constantFn(y += x);
//CHECK-NEXT:     *_d_y += 1.;
//CHECK-NEXT:     {
//CHECK-NEXT:         y = _t0;
//CHECK-NEXT:         *_d_x += *_d_y;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT: }

double recFun (double x, double y) {
    if (x > y)
        return recFun(x-1, y);
    return x * y;
}

//CHECK: void recFun_pullback(double x, double y, double _d_y0, double *_d_x, double *_d_y) {
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = x > y;
//CHECK-NEXT:             if (_cond0)
//CHECK-NEXT:                 return;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             *_d_x += _d_y0 * y;
//CHECK-NEXT:             *_d_y += x * _d_y0;
//CHECK-NEXT:         }
//CHECK-NEXT:     });
//CHECK-NEXT:     if (_cond0) {
//CHECK-NEXT:         double _r0 = 0.;
//CHECK-NEXT:         double _r1 = 0.;
//CHECK-NEXT:         recFun_pullback(x - 1, y, _d_y0, &_r0, &_r1);
//CHECK-NEXT:         *_d_x += _r0;
//CHECK-NEXT:         *_d_y += _r1;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double fn16(double x, double y) {
    return recFun(x, y);
}

//CHECK: void fn16_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r0 = 0.;
//CHECK-NEXT:         double _r1 = 0.;
//CHECK-NEXT:         recFun_pullback(x, y, 1., &_r0, &_r1);
//CHECK-NEXT:         *_d_x += _r0;
//CHECK-NEXT:         *_d_y += _r1;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double add(double a, const double* b) {
    return a + b[0];
}


//CHECK: void add_pullback(double a, const double *b, double _d_y, double *_d_a) {
//CHECK-NEXT:     *_d_a += _d_y;
//CHECK-NEXT: }

//CHECK: void add_pullback(double a, const double *b, double _d_y, double *_d_a, double *_d_b) {
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_a += _d_y;
//CHECK-NEXT:         _d_b[0] += _d_y;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double fn17 (double x, const double* y) {
    x = add(x, y);
    x = add(x, &x);
    return x;
}

//CHECK: void fn17_grad_0(double x, const double *y, double *_d_x) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:     double _t0 = x;
//CHECK-NEXT:     x = add(x, y);
//CHECK-NEXT:     double _t1 = x;
//CHECK-NEXT:     x = add(x, &x);
//CHECK-NEXT:     *_d_x += 1.;
//CHECK-NEXT:     {
//CHECK-NEXT:         x = _t1;
//CHECK-NEXT:         double _r_d1 = *_d_x;
//CHECK-NEXT:         *_d_x = 0.;
//CHECK-NEXT:         double _r1 = 0.;
//CHECK-NEXT:         add_pullback(x, &x, _r_d1, &_r1, _d_x);
//CHECK-NEXT:         *_d_x += _r1;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         double _r_d0 = *_d_x;
//CHECK-NEXT:         *_d_x = 0.;
//CHECK-NEXT:         double _r0 = 0.;
//CHECK-NEXT:         add_pullback(x, y, _r_d0, &_r0);
//CHECK-NEXT:         *_d_x += _r0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT: }

double sq_defined_later(double x);

// CHECK: clad::ValueAndPushforward<double, double> sq_defined_later_pushforward(double x, double _d_x) {
// CHECK-NEXT:     return {x * x, _d_x * x + x * _d_x};
// CHECK-NEXT: }

double fn18(double x, double y) {
    return sq_defined_later(x) + sq_defined_later(y);
}

// CHECK: void fn18_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         _r0 += 1. * sq_defined_later_pushforward(x, 1.).pushforward;
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:         double _r1 = 0.;
// CHECK-NEXT:         _r1 += 1. * sq_defined_later_pushforward(y, 1.).pushforward;
// CHECK-NEXT:         *_d_y += _r1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

template<typename T>
T templated_fn(double x) {
  static_assert(std::is_floating_point<T>::value,
                    "template argument must be a floating point type");
  return x;
}

// CHECK: clad::ValueAndPushforward<double, double> templated_fn_pushforward(clad::Tag<double>, double x, double _d_x) {
// CHECK-NEXT:     return {x, _d_x};
// CHECK-NEXT: }

double fn19(double x) {
  return templated_fn<double>(x);
}

// CHECK: void fn19_grad(double x, double *_d_x) {
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         _r0 += 1. * templated_fn_pushforward(clad::Tag<double>(), x, 1.).pushforward;
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double weighted_sum(double* x, const double* w) {
  return w[0] * x[0] + w[1] * x[1];
}

// CHECK: void weighted_sum_pullback(double *x, const double *w, double _d_y, double *_d_x) {
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_x[0] += w[0] * _d_y;
// CHECK-NEXT:         _d_x[1] += w[1] * _d_y;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn20(double* x, const double* w) {
  const double* auxW = w + 1;
  return weighted_sum(x, auxW);
}

// CHECK: void fn20_grad_0(double *x, const double *w, double *_d_x) {
// CHECK-NEXT:     const double *auxW = w + 1;
// CHECK-NEXT:     weighted_sum_pullback(x, auxW, 1., _d_x);
// CHECK-NEXT: }

// So does one that starts either at w or null.
double fn20_cond(double* x, const double* w, bool b) {
  const double* q = b ? w : nullptr;
  return weighted_sum(x, q);
}

// CHECK: void fn20_cond_grad_0(double *x, const double *w, bool b, double *_d_x) {
// CHECK-NEXT:     bool _d_b = false;
// CHECK-NEXT:     const double *q = b ? w : nullptr;
// CHECK-NEXT:     weighted_sum_pullback(x, q, 1., _d_x);
// CHECK-NEXT: }

// A choice between w and null that is passed as the argument itself has no
// adjoint either, whichever arm is the null one.
double weighted_or_plain_sum(double* x, const double* w) {
  return w ? w[0] * x[0] + w[1] * x[1] : x[0] + x[1];
}

double fn20_null_first(double* x, const double* w, bool b) {
  return weighted_or_plain_sum(x, b ? nullptr : w);
}

// CHECK: void fn20_null_first_grad_0(double *x, const double *w, bool b, double *_d_x) {
// CHECK-NEXT:     bool _d_b = false;
// CHECK-NEXT:     weighted_or_plain_sum_pullback(x, b ? nullptr : w, 1., _d_x);
// CHECK-NEXT: }

// Nor has a choice between two pointers that both lack one.
double fn20_either(double* x, const double* w, const double* v, bool b) {
  return weighted_sum(x, b ? w : v);
}

// CHECK: void fn20_either_grad_0(double *x, const double *w, const double *v, bool b, double *_d_x) {
// CHECK-NEXT:     bool _d_b = false;
// CHECK-NEXT:     weighted_sum_pullback(x, b ? w : v, 1., _d_x);
// CHECK-NEXT: }

// A local pointer that starts null but is pointed elsewhere later keeps its
// adjoint.
double fn20_later(double* x, const double* w) {
  double* q = nullptr;
  q = x;
  return weighted_sum(q, w + 1);
}

// CHECK: void fn20_later_grad_0(double *x, const double *w, double *_d_x) {
// CHECK:     weighted_sum_pullback(q, w + 1, 1., _d_q);

double ptrRef(double*& ptr_ref) {
  return *ptr_ref;
}

// CHECK: void ptrRef_pullback(double *&ptr_ref, double _d_y, double **_d_ptr_ref) {
// CHECK-NEXT:     **_d_ptr_ref += _d_y;
// CHECK-NEXT: }

double fn21(double x) {
  double* ptr = &x;
  return ptrRef(ptr);
}

// CHECK: void fn21_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:     double *_d_ptr = _d_x;
// CHECK-NEXT:     double *ptr = &x;
// CHECK-NEXT:     ptrRef_pullback(ptr, 1., &_d_ptr);
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT: }

namespace clad{
namespace custom_derivatives{
  void fn22_grad_1(double x, double y, double *d_y) {
    *d_y += x;
  }
}
}

double fn22(double x, double y) {
  return x*y; // fn22 has a custom derivative defined.
}

// CHECK: void fn22_grad_1(double x, double y, double *d_y) {
// CHECK-NEXT:   *d_y += x;
// CHECK-NEXT: }

inline double identity_with_bool(double x, bool b)
{
   return x;
}

// CHECK: inline void identity_with_bool_pullback(double x, bool b, double _d_y, double *_d_x, bool *_d_b) {
// CHECK-NEXT:     *_d_x += _d_y;
// CHECK-NEXT: }

double fn23(double x) {
  return identity_with_bool(x, true);
}

// CHECK: void fn23_grad(double x, double *_d_x) {
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         bool _r1 = false;
// CHECK-NEXT:         identity_with_bool_pullback(x, true, 1., &_r0, &_r1);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double unused_return(double& x) {
  return x *= 2;
}

// CHECK:  void unused_return_pullback(double &x, double _d_y, double *_d_x) {
// CHECK-NEXT:      {
// CHECK-NEXT:          *_d_x += _d_y;
// CHECK-NEXT:          double _r_d0 = *_d_x;
// CHECK-NEXT:          *_d_x = 0.;
// CHECK-NEXT:          *_d_x += _r_d0 * 2;
// CHECK-NEXT:      }
// CHECK-NEXT:  }

double fn24(double x) {
  unused_return(x);
  return x;
}

// Only the return reads x after the call, so the forward sweep leaves the
// call out.
// CHECK:  void fn24_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:      double _t0 = x;
// CHECK-NEXT:      *_d_x += 1.;
// CHECK-NEXT:      {
// CHECK-NEXT:          x = _t0;
// CHECK-NEXT:          unused_return_pullback(x, 0., _d_x);
// CHECK-NEXT:      }
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT:  }
 
double fn25_defined_later(double);


double fn25(double x) {
  return x;
}

// CHECK: clad::ValueAndPushforward<double, double> fn25_pushforward(double x, double _d_x) {
// CHECK-NEXT:    return {x, _d_x};
// CHECK-NEXT:}

// CHECK:void fn25_defined_later_grad(double x, double *_d_x) {
// CHECK-NEXT:    {
// CHECK-NEXT:        double _r0 = 0.;
// CHECK-NEXT:        _r0 += 1. * fn25_pushforward(x, 1.).pushforward;
// CHECK-NEXT:        *_d_x += _r0;
// CHECK-NEXT:    }
// CHECK-NEXT: }

double inner_func(double *params, double const *constants) {
   return params[0] * constants[0];
}

// CHECK-NOT: void inner_func_pullback(double *params, const double *constants, double _d_y, double *_d_params, double *_d_constants) {

// CHECK: void inner_func_pullback(double *params, const double *constants, double _d_y, double *_d_params) {
// CHECK-NEXT:     _d_params[0] += _d_y * constants[0];
// CHECK-NEXT: }

double fn26(double *params, double const *constants) {
   return inner_func(params, constants);
}

// CHECK: void fn26_grad_0(double *params, const double *constants, double *_d_params) {
// CHECK-NEXT:     inner_func_pullback(params, constants, 1., _d_params);
// CHECK-NEXT: }

void mult(double* x, double y) {
  for (int i = 0; i < 3; ++i) {
    x[i] *= y;
  }
}

// CHECK: void mult_reverse_forw(double *x, double y, double *_d_x, double _d_y, clad::restore_tracker &_tracker0) {
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     for (; i < 3; ++i) {
// CHECK-NEXT:         _tracker0.store(x[i]);
// CHECK-NEXT:         x[i] *= y;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void mult_pullback(double *x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _t1[3];
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; ++i) {
// CHECK-NEXT:         _t1[i] = x[i];
// CHECK-NEXT:         x[i] *= y;
// CHECK-NEXT:     }
// CHECK-NEXT:     for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             x[i] = _t1[i];
// CHECK-NEXT:             double _r_d0 = _d_x[i];
// CHECK-NEXT:             _d_x[i] = 0.;
// CHECK-NEXT:             _d_x[i] += _r_d0 * y;
// CHECK-NEXT:             *_d_y += x[i] * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn27(double u, double v) {
  double arr[] = {u, v, 1};
  double sum = arr[0] * arr[1] * arr[2];
  mult(arr, u);
  return sum + arr[2];
} // u * v + u

// CHECK-NEXT: void fn27_grad(double u, double v, double *_d_u, double *_d_v) {
// mult writes x[0..3), so the whole buffer is recorded once.
// CHECK-NEXT:     clad::tape<double> _rec0 = {};
// CHECK-NEXT:     double _d_arr[3] = {0.};
// CHECK-NEXT:     double arr[3] = {u, v, 1};
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum0 = arr[0] * arr[1] * arr[2];
// CHECK-NEXT:     clad::record_range(_rec0, arr, 3UL);
// CHECK-NEXT:     mult(arr, u);
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_sum += 1.;
// CHECK-NEXT:         _d_arr[2] += 1.;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         clad::peek_range(_rec0, arr, 3UL);
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         mult_pullback(arr, u, _d_arr, &_r0);
// CHECK-NEXT:         clad::peek_range(_rec0, arr, 3UL);
// CHECK-NEXT:         clad::drop_range(_rec0, 3UL);
// CHECK-NEXT:         *_d_u += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_arr[0] += _d_sum * arr[2] * arr[1];
// CHECK-NEXT:         _d_arr[1] += arr[0] * _d_sum * arr[2];
// CHECK-NEXT:         _d_arr[2] += arr[0] * arr[1] * _d_sum;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_u += _d_arr[0];
// CHECK-NEXT:         *_d_v += _d_arr[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

double& nested(double* x, double y) {
  mult(x, y);
  mult(x, 3);
  return x[1];
}

// mult writes x[0, 3), so nested_reverse_forw saves that range in its tracker
// and calls mult itself; the second save finds the range already saved.
// CHECK-NEXT: clad::ValueAndAdjoint<double &, double &> nested_reverse_forw(double *x, double y, double *_d_x, double _d_y, clad::restore_tracker &_tracker0) {
// CHECK-NEXT:     _tracker0.store_range(x, 3UL);
// CHECK-NEXT:     mult(x, y);
// CHECK-NEXT:     _tracker0.store_range(x, 3UL);
// CHECK-NEXT:     mult(x, 3);
// CHECK-NEXT:     return {x[1], _d_x[1]};
// CHECK-NEXT: }

// Two calls to the same provable callee get a record each; nested itself is
// not provable -- it writes x only through those calls -- so its own callers
// keep the tracker.
// CHECK-NEXT: void nested_pullback(double *x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     clad::tape<double> _rec0 = {};
// CHECK-NEXT:     clad::tape<double> _rec1 = {};
// CHECK-NEXT:     clad::record_range(_rec0, x, 3UL);
// CHECK-NEXT:     mult(x, y);
// CHECK-NEXT:     clad::record_range(_rec1, x, 3UL);
// CHECK-NEXT:     mult(x, 3);
// CHECK-NEXT:     {
// CHECK-NEXT:         clad::peek_range(_rec1, x, 3UL);
// CHECK-NEXT:         double _r1 = 0.;
// CHECK-NEXT:         mult_pullback(x, 3, _d_x, &_r1);
// CHECK-NEXT:         clad::peek_range(_rec1, x, 3UL);
// CHECK-NEXT:         clad::drop_range(_rec1, 3UL);
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         clad::peek_range(_rec0, x, 3UL);
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         mult_pullback(x, y, _d_x, &_r0);
// CHECK-NEXT:         clad::peek_range(_rec0, x, 3UL);
// CHECK-NEXT:         clad::drop_range(_rec0, 3UL);
// CHECK-NEXT:         *_d_y += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn28(double u, double v) {
  double arr[] = {u, v, 1};
  double& ref = nested(arr, u);
  ref += 2;
  return ref;
} // 3 * u * v + 2

// CHECK-NEXT: void fn28_grad(double u, double v, double *_d_u, double *_d_v) {
// CHECK-NEXT:     clad::restore_tracker _tracker0 = {};
// CHECK-NEXT:     double _d_arr[3] = {0.};
// CHECK-NEXT:     double arr[3] = {u, v, 1};
// CHECK-NEXT:     _tracker0.clear();
// CHECK-NEXT:     clad::ValueAndAdjoint<double &, double &> _t0 = nested_reverse_forw(arr, u, _d_arr, 0., _tracker0);
// CHECK-NEXT:     double &_d_ref = _t0.adjoint;
// CHECK-NEXT:     double &ref = _t0.value;
// CHECK-NEXT:     double _t1 = ref;
// CHECK-NEXT:     ref += 2;
// CHECK-NEXT:     _d_ref += 1.;
// CHECK-NEXT:     {
// CHECK-NEXT:         ref = _t1;
// CHECK-NEXT:         double _r_d0 = _d_ref;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         _tracker0.restore();
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         nested_pullback(arr, u, _d_arr, &_r0);
// CHECK-NEXT:         _tracker0.restore();
// CHECK-NEXT:         *_d_u += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_u += _d_arr[0];
// CHECK-NEXT:         *_d_v += _d_arr[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

void foo(double *x) {
   x[0] = x[0] * x[0];
}

// CHECK: void foo_reverse_forw(double *x, double *_d_x, clad::restore_tracker &_tracker0) {
// CHECK-NEXT:     _tracker0.store(x[0]);
// CHECK-NEXT:     x[0] = x[0] * x[0];
// CHECK-NEXT: }

// CHECK: void foo_pullback(double *x, double *_d_x) {
// CHECK-NEXT:     double _t0 = x[0];
// CHECK-NEXT:     x[0] = x[0] * x[0];
// CHECK-NEXT:     {
// CHECK-NEXT:         x[0] = _t0;
// CHECK-NEXT:         double _r_d0 = _d_x[0];
// CHECK-NEXT:         _d_x[0] = 0.;
// CHECK-NEXT:         _d_x[0] += _r_d0 * x[0];
// CHECK-NEXT:         _d_x[0] += x[0] * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn29(double *x) {
   foo(x);
   return x[0] * x[1];
}

// CHECK: void fn29_grad(double *x, double *_d_x) {
// CHECK-NEXT:     clad::tape<double> _rec0 = {};
// CHECK-NEXT:     clad::record_range(_rec0, x, 1UL);
// CHECK-NEXT:     foo(x);
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_x[0] += 1. * x[1];
// CHECK-NEXT:         _d_x[1] += x[0] * 1.;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         clad::peek_range(_rec0, x, 1UL);
// CHECK-NEXT:         foo_pullback(x, _d_x);
// CHECK-NEXT:         clad::peek_range(_rec0, x, 1UL);
// CHECK-NEXT:         clad::drop_range(_rec0, 1UL);
// CHECK-NEXT:     }
// CHECK-NEXT: }

inline double flexibleInterp(double const *params, const double *high) {
   double total = 1.;
   for (std::size_t i = 0; i < 1; ++i)
      total += params[i];

   return total;
}

double fn30(double *params, const double *xlArr) {
   return flexibleInterp(params, xlArr + 2);
}

// CHECK: inline void flexibleInterp_pullback(const double *params, const double *high, double _d_y, double *_d_params) {
// CHECK-NEXT:     {{(std::)?}}size_t _d_i = {{0U|0UL}};
// CHECK-NEXT:     {{(std::)?}}size_t i = {{0U|0UL}};
// CHECK-NEXT:     double _d_total = 0.;
// CHECK-NEXT:     double total = 1.;
// CHECK-NEXT:     {{(std::)?}}size_t _t0;
// CHECK-NEXT:     for (i = 0; i < 1; ++i) {
// CHECK-NEXT:         total += params[i];
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_total += _d_y;
// CHECK-NEXT:     for (_t0 = 1{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         double _r_d0 = _d_total;
// CHECK-NEXT:         _d_params[i] += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void fn30_grad_0(double *params, const double *xlArr, double *_d_params) {
// CHECK-NEXT:     flexibleInterp_pullback(params, xlArr + 2, 1., _d_params);
// CHECK-NEXT: }

namespace clad {
  namespace custom_derivatives {
    void inner_function_pullback(double *out, bool flag, const double *C, double *_d_out, bool *, double *_d_C) {
      if (flag)
          _d_C[0] = _d_out[0];
    }
  }
}

void inner_function(double *out, bool flag, const double *C) {
   if (flag)
      out[0] = C[0];
}
double fn31(double *variables) {
   double out = 0.;
   inner_function(&out, true, variables);
   return out;
}
// The call writes only out, through &out, and only the return reads out, so
// the forward sweep leaves the call out.
// CHECK: void fn31_grad(double *variables, double *_d_variables) {
// CHECK-NEXT:     double _d_out = 0.;
// CHECK-NEXT:     double out = 0.;
// CHECK-NEXT:     _d_out += 1.;
// CHECK-NEXT:     {
// CHECK-NEXT:         bool _r0 = false;
// CHECK-NEXT:         clad::custom_derivatives::inner_function_pullback(&out, true, variables, &_d_out, &_r0, _d_variables);
// CHECK-NEXT:     }
// CHECK-NEXT: }

void fast_interp(double const *coefs, double const *sum_param, double const *diff_param, double *out) {
  double const *sum = sum_param;
  double const *diff = diff_param;
  double x = coefs[0];

  out[0] += x * (diff[0] + x * sum[0]);
}

// CHECK: void fast_interp_reverse_forw(const double *coefs, const double *sum_param, const double *diff_param, double *out, {{(const )?}}double *_d_coefs, {{(const )?}}double *_d_sum_param, {{(const )?}}double *_d_diff_param, double *_d_out, clad::restore_tracker &_tracker0) {
// CHECK-NEXT:     const double *sum0 = sum_param;
// CHECK-NEXT:     const double *_d_sum = _d_sum_param;
// CHECK-NEXT:     const double *diff = diff_param;
// CHECK-NEXT:     const double *_d_diff = _d_diff_param;
// CHECK-NEXT:     double x = coefs[0];
// CHECK-NEXT:     double _d_x = 0.;
// CHECK-NEXT:     _tracker0.store(out[0]);
// CHECK-NEXT:     out[0] += x * (diff[0] + x * sum0[0]);
// CHECK-NEXT: }

// CHECK: void fast_interp_pullback(const double *coefs, const double *sum_param, const double *diff_param, double *out, double *_d_coefs, double *_d_sum_param, double *_d_diff_param, double *_d_out) {
// CHECK-NEXT:     double *_d_sum = _d_sum_param;
// CHECK-NEXT:     const double *sum0 = sum_param;
// CHECK-NEXT:     double *_d_diff = _d_diff_param;
// CHECK-NEXT:     const double *diff = diff_param;
// CHECK-NEXT:     double _d_x = 0.;
// CHECK-NEXT:     double x = coefs[0];
// CHECK-NEXT:     out[0] += x * (diff[0] + x * sum0[0]);
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_out[0];
// CHECK-NEXT:         _d_x += _r_d0 * (diff[0] + x * sum0[0]);
// CHECK-NEXT:         _d_diff[0] += x * _r_d0;
// CHECK-NEXT:         _d_x += x * _r_d0 * sum0[0];
// CHECK-NEXT:         _d_sum[0] += x * x * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_coefs[0] += _d_x;
// CHECK-NEXT: }

double fn32(double *params) {
  double t3[] = {params[0]};
  double t2[1]{};
  double xlArr[] = {3., 4.};
  fast_interp(t3, xlArr, xlArr + 1, t2);
  return t2[0];
} // 4 * param[0] + 3 * param[0]^2

// CHECK: void fn32_grad(double *params, double *_d_params) {
// CHECK-NEXT:     double _d_t3[1] = {0.};
// CHECK-NEXT:     double t3[1] = {params[0]};
// CHECK-NEXT:     double _d_t2[1] = {0.};
// CHECK-NEXT:     double t2[1]{};
// CHECK-NEXT:     double _d_xlArr[2] = {0.};
// CHECK-NEXT:     double xlArr[2] = {3., 4.};
// CHECK-NEXT:     fast_interp(t3, xlArr, xlArr + 1, t2);
// CHECK-NEXT:     _d_t2[0] += 1.;
// CHECK-NEXT:     fast_interp_pullback(t3, xlArr, xlArr + 1, t2, _d_t3, _d_xlArr, _d_xlArr + 1, _d_t2);
// CHECK-NEXT:     _d_params[0] += _d_t3[0];
// CHECK-NEXT: }

double iden_func(double x) { return x; }

// CHECK: clad::ValueAndPushforward<double, double> iden_func_pushforward(double x, double _d_x) {
// CHECK-NEXT:     return {x, _d_x};
// CHECK-NEXT: }

void inner_fn(double const *coefs, double *out) {
  double b = iden_func(coefs[0]);
  out[0] = b;
}

// CHECK: void inner_fn_reverse_forw(const double *coefs, double *out, {{(const )?}}double *_d_coefs, double *_d_out, clad::restore_tracker &_tracker0) {
// CHECK-NEXT:     double b = iden_func(coefs[0]);
// CHECK-NEXT:     double _d_b = 0.;
// CHECK-NEXT:     _tracker0.store(out[0]);
// CHECK-NEXT:     out[0] = b;
// CHECK-NEXT: }

// CHECK: void inner_fn_pullback(const double *coefs, double *out, double *_d_coefs, double *_d_out) {
// CHECK-NEXT:     double _d_b = 0.;
// CHECK-NEXT:     double b = iden_func(coefs[0]);
// CHECK-NEXT:     out[0] = b;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_out[0];
// CHECK-NEXT:         _d_out[0] = 0.;
// CHECK-NEXT:         _d_b += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         _r0 += _d_b * iden_func_pushforward(coefs[0], 1.).pushforward;
// CHECK-NEXT:         _d_coefs[0] += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn33(double *params) {
  double out = 0;
  inner_fn(params, &out);
  return out;
}
// Only the return reads out after the call, so the forward sweep leaves the
// call out.
// CHECK: void fn33_grad(double *params, double *_d_params) {
// CHECK-NEXT:     double _d_out = 0.;
// CHECK-NEXT:     double out = 0;
// CHECK-NEXT:     _d_out += 1.;
// CHECK-NEXT:     inner_fn_pullback(params, &out, _d_params, &_d_out);
// CHECK-NEXT: }

template <typename T>
void destroy(T* p) {
  p->~T();
}

// CHECK: void destroy_pullback(int *p, int *_d_p) {
// CHECK-NEXT: }

struct TrivialDtor {
  double v;
  TrivialDtor(double x) : v(x) {}
};

double fn34(double x, double y) {
  int* a = new int(x + y);
  destroy(a);
  TrivialDtor t(x);
  destroy(&t);
  double res = *a * t.v;
  // Both destructors are trivial, so destroy() above only ran no-ops and the
  // storage is still ours to release.
  delete a;
  return res;
}

// CHECK: void destroy_pullback(TrivialDtor *p, TrivialDtor *_d_p) {
// CHECK-NEXT: }

// CHECK: void fn34_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     int *_d_a = new int(0.);
// CHECK-NEXT:     int *a = new int(x + y);
// CHECK-NEXT:     destroy(a);
// CHECK-NEXT:     TrivialDtor t(x);
// CHECK-NEXT:     TrivialDtor _d_t(0.);
// CHECK-NEXT:     destroy(&t);
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = *a * t.v;
// CHECK-NEXT:     _d_res += 1.;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_a += _d_res * t.v;
// CHECK-NEXT:         _d_t.v += *a * _d_res;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         constructor_pullback(x, &_d_t, &_r0);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += *_d_a;
// CHECK-NEXT:         *_d_y += *_d_a;
// CHECK-NEXT:     }
// CHECK-NEXT:     delete a;
// CHECK-NEXT:     delete _d_a;
// CHECK-NEXT: }

// CHECK: void destroy_pushforward(int *p, int *_d_p) {
// CHECK-NEXT: }

// CHECK: void destroy_pushforward(TrivialDtor *p, TrivialDtor *_d_p) {
// CHECK-NEXT: }

// CHECK: double fn34_darg0(double x, double y) {
// CHECK-NEXT:     double _d_x = 1.;
// CHECK-NEXT:     double _d_y = 0.;
// CHECK-NEXT:     int *_d_a = new int(_d_x + _d_y);
// CHECK-NEXT:     int *a = new int(x + y);
// CHECK-NEXT:     destroy_pushforward(a, _d_a);
// CHECK-NEXT:     TrivialDtor _d_t(_d_x);
// CHECK-NEXT:     TrivialDtor t(x);
// CHECK-NEXT:     destroy_pushforward(&t, &_d_t);
// CHECK-NEXT:     double &_t0 = t.v;
// CHECK-NEXT:     double _d_res = *_d_a * _t0 + *a * _d_t.v;
// CHECK-NEXT:     double res = *a * _t0;
// CHECK-NEXT:     delete _d_a;
// CHECK-NEXT:     delete a;
// CHECK-NEXT:     return _d_res;
// CHECK-NEXT: }

double fn35(double x, double y) {
  double val_max = std::max(x, y, std::greater<double>()); // min(x, y)
  double val_min = std::min(x, y, std::greater<double>()); // max(x, y)
  return 2 * val_max - 3 * val_min;
}

// CHECK:  void fn35_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:      double _d_val_max = 0.;
// CHECK-NEXT:      double val_max = std::max(x, y, std::greater<double>());
// CHECK-NEXT:      double _d_val_min = 0.;
// CHECK-NEXT:      double val_min = std::min(x, y, std::greater<double>());
// CHECK-NEXT:      {
// CHECK-NEXT:          _d_val_max += 2 * 1.;
// CHECK-NEXT:          _d_val_min += 3 * -1.;
// CHECK-NEXT:      }
// CHECK-NEXT:      {
// CHECK-NEXT:          std::greater<double> _r1 = {};
// CHECK-NEXT:          clad::custom_derivatives::std::min_pullback(x, y, std::greater<double>(), _d_val_min, _d_x, _d_y, &_r1);
// CHECK-NEXT:      }
// CHECK-NEXT:      {
// CHECK-NEXT:          std::greater<double> _r0 = {};
// CHECK-NEXT:          clad::custom_derivatives::std::max_pullback(x, y, std::greater<double>(), _d_val_max, _d_x, _d_y, &_r0);
// CHECK-NEXT:      }
// CHECK-NEXT:  }

template<typename T>
void reset(T* arr, int n) {
  for (int i=0; i<n; ++i)
    arr[i] = 0;
}

template<typename T>
void print(T* arr, int n) {
  printf("{");
  for (int i=0; i<n; ++i) {
    printf("%.2f", arr[i]);
    if (i != n-1)
      printf(", ");
  }
  printf("}\n");
}

#define INIT(F)\
  auto F##_grad = clad::gradient(F);

#define TEST1(F, ...)\
  result[0] = 0;\
  F##_grad.execute(__VA_ARGS__, &result[0]);\
  printf("{%.2f}\n", result[0]);

#define TEST1_float(F, ...)\
  fresult[0] = 0;\
  F##_grad.execute(__VA_ARGS__, &fresult[0]);\
  printf("{%.2f}\n", fresult[0]);

#define TEST2(F, ...)\
  result[0] = result[1] = 0;\
  F##_grad.execute(__VA_ARGS__, &result[0], &result[1]);\
  printf("{%.2f, %.2f}\n", result[0], result[1]);

#define TEST_ARR5(F, ...)\
  reset(result, 5);\
  d_n = 0;\
  F##_grad.execute(__VA_ARGS__, result, &d_n);\
  print(result, 5);

// Calls the reference-returning identity() inside a loop. clad stores each
// identity_reverse_forw result in a tape -- the in-loop reverse-forward store
// (GlobalStoreAndRef), as opposed to the straight-line store fn7 exercises.
double fnIdLoop(double x, double y) {
  double a = x;
  double s = 0;
  for (int c = 0; c < 3; ++c)
    s += identity(a);
  return s + y;
} // 3x + y

// CHECK-LABEL: void fnIdLoop_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK: clad::push(_t{{[0-9]+}}, identity_reverse_forw(a, _d_a));

double fn36(double x, double y) {
  return x * std::log(2) + std::pow(2, 3) * y;
}

// CHECK: void fn36_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     {{.*}} _t0 = std::log(2);
// CHECK-NEXT:     {{.*}} _t1 = std::pow(2, 3);
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += 1. * _t0;
// CHECK-NEXT:         *_d_y += _t1 * 1.;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double mul_defined_later(double x, double y);

double fn37(double x, double y) {
    return mul_defined_later(x, y);
}

// CHECK: void mul_defined_later_pullback(double x, double y, double _d_y0, double *_d_x, double *_d_y) {
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_y0 * y * x;
// CHECK-NEXT:         *_d_x += x * _d_y0 * y;
// CHECK-NEXT:         *_d_y += x * x * _d_y0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void fn37_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         double _r1 = 0.;
// CHECK-NEXT:         mul_defined_later_pullback(x, y, 1., &_r0, &_r1);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:         *_d_y += _r1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// A call that writes its argument, inside a larger expression, runs in place:
// the next call sees what it wrote, also when nothing reads its value.
double bump(double& n, double t) {
  ++n;
  return n * t;
}
double fn38(double x) {
  double n = 1;
  double y = bump(n, x) + bump(n, x);
  return y + bump(n, x) + bump(n, x);
}

// CHECK: void fn38_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_n = 0.;
// CHECK-NEXT:     double n = 1;
// CHECK-NEXT:     double _t0 = n;
// CHECK-NEXT:     double _t1 = bump(n, x);
// CHECK-NEXT:     double _t2 = n;
// CHECK-NEXT:     double _t3 = bump(n, x);
// CHECK-NEXT:     double _d_y = 0.;
// CHECK-NEXT:     double y = _t1 + _t3;
// CHECK-NEXT:     double _t4 = n;
// CHECK-NEXT:     double _t5 = bump(n, x);
// CHECK-NEXT:     double _t6 = n;
// CHECK-NEXT:     double _t7 = bump(n, x);
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_y += 1.;
// CHECK-NEXT:         n = _t4;
// CHECK-NEXT:         double _r2 = 0.;
// CHECK-NEXT:         bump_pullback(n, x, 1., &_d_n, &_r2);
// CHECK-NEXT:         *_d_x += _r2;
// CHECK-NEXT:         n = _t6;
// CHECK-NEXT:         double _r3 = 0.;
// CHECK-NEXT:         bump_pullback(n, x, 1., &_d_n, &_r3);
// CHECK-NEXT:         *_d_x += _r3;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         n = _t0;
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         bump_pullback(n, x, _d_y, &_d_n, &_r0);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:         n = _t2;
// CHECK-NEXT:         double _r1 = 0.;
// CHECK-NEXT:         bump_pullback(n, x, _d_y, &_d_n, &_r1);
// CHECK-NEXT:         *_d_x += _r1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// scale3 writes p[0, 3) and returns p. Nothing reads what it returns here, so
// no reverse_forw is needed for it: the call's writes are recorded as a range
// and the primal is called.
double* scale3(double* p, double v) {
  for (int i = 0; i < 3; ++i)
    p[i] = p[i] * v;
  return p;
}
double fn39(double x) {
  double a[3] = {x, 2, 3};
  scale3(a, x);
  return a[0] + a[1];
}

// CHECK: void fn39_grad(double x, double *_d_x) {
// CHECK-NOT: scale3_reverse_forw
// CHECK: clad::record_range(_rec0, a, 3UL);
// CHECK-NEXT: scale3(a, x);

int main() {
  double result[7];
  float fresult[7];
  double d_n;
  INIT(fn1);
  INIT(fn2);
  INIT(fn3);
  INIT(fn4);
  INIT(fn5);
  INIT(fn6);
  INIT(fn7);
  INIT(fn8);
  INIT(fn9);
  INIT(fn10);
  INIT(fn11);
  INIT(fn12);

  TEST1_float(fn1, 11);         // CHECK-EXEC: {3.00}
  TEST2(fn2, 3, 5);             // CHECK-EXEC: {1.00, 3.00}
  TEST2(fn3, 3, 5);             // CHECK-EXEC: {1.00, 3.00}
  double arr[5] = {1, 2, 3, 4, 5};
  TEST_ARR5(fn4, arr, 5);       // CHECK-EXEC: {23.00, 3.00, 3.00, 3.00, 3.00}
  TEST_ARR5(fn5, arr, 5);       // CHECK-EXEC: {5.00, 1.00, 0.00, 0.00, 0.00}
  TEST2(fn6, 3, 5);             // CHECK-EXEC: {5.00, 3.00}
  TEST2(fn7, 3, 5);             // CHECK-EXEC: {11.00, 78.00}
  TEST2(fn8, 3, 5);             // CHECK-EXEC: {7.62, 4.57}
  TEST2(fn9, 3, 5);             // CHECK-EXEC: {5.00, 3.00}
  TEST2(fn10, 8, 5);            // CHECK-EXEC: {0.00, 7.00}
  TEST2(fn11, 3, 5);            // CHECK-EXEC: {1.00, 1.00}
  TEST2(fn12, 3, 5);            // CHECK-EXEC: {1.00, 0.00}

  // Testing the partial gradient of a function with multiple pointer arguments
  auto fn13_grad_0 = clad::gradient(fn13, "x");
  double x = 2.0;
  double w[] = {2.0, 3.0};
  double fn13_result = 0.0;
  fn13_grad_0.execute(&x, w, &fn13_result);
  printf("{%.2f}\n", fn13_result);   // CHECK-EXEC: {3.00}

  INIT(fn14);
  TEST2(fn14, 3, 5);  // CHECK-EXEC: {1.00, 1.00}
  INIT(fn15);
  TEST2(fn15, 6, -2)  // CHECK-EXEC: {1.00, 1.00}
  INIT(fn16);
  TEST2(fn16, 12, 8)  // CHECK-EXEC: {8.00, 8.00}

  auto fn17_grad_0 = clad::gradient(fn17, "x");
  double y[] = {3.0, 2.0}, dx = 0;
  fn17_grad_0.execute(5, y, &dx);
  printf("{%.2f}\n", dx);   // CHECK-EXEC: {2.00}

  INIT(fn18);
  TEST2(fn18, 3, 5);  // CHECK-EXEC: {6.00, 10.00}

  INIT(fn19);
  TEST1(fn19, 3);  // CHECK-EXEC: {1.00}

  auto fn20_grad_0 = clad::gradient(fn20, "x");
  double x1[] = {3.0, 5.0}, w1[] = {-1.0, 2.0, 3.0};
  double dx1[] = {0.0, 0.0};
  fn20_grad_0.execute(x1, w1, dx1);
  printf("{%.2f, %.2f}\n", dx1[0], dx1[1]);  // CHECK-EXEC: {2.00, 3.00}

  auto fn20_cond_grad_0 = clad::gradient(fn20_cond, "x");
  double dx3[] = {0.0, 0.0};
  fn20_cond_grad_0.execute(x1, w1, true, dx3);
  printf("{%.2f, %.2f}\n", dx3[0], dx3[1]);  // CHECK-EXEC: {-1.00, 2.00}

  auto fn20_null_first_grad_0 = clad::gradient(fn20_null_first, "x");
  double dx4[] = {0.0, 0.0}, dx5[] = {0.0, 0.0};
  fn20_null_first_grad_0.execute(x1, w1, false, dx4);
  fn20_null_first_grad_0.execute(x1, w1, true, dx5);
  printf("{%.2f, %.2f, %.2f, %.2f}\n", dx4[0], dx4[1], dx5[0], dx5[1]);  // CHECK-EXEC: {-1.00, 2.00, 1.00, 1.00}

  auto fn20_either_grad_0 = clad::gradient(fn20_either, "x");
  double dx6[] = {0.0, 0.0}, dx7[] = {0.0, 0.0};
  fn20_either_grad_0.execute(x1, w1, w1 + 1, true, dx6);
  fn20_either_grad_0.execute(x1, w1, w1 + 1, false, dx7);
  printf("{%.2f, %.2f, %.2f, %.2f}\n", dx6[0], dx6[1], dx7[0], dx7[1]);  // CHECK-EXEC: {-1.00, 2.00, 2.00, 3.00}

  auto fn20_later_grad_0 = clad::gradient(fn20_later, "x");
  double dx2[] = {0.0, 0.0};
  fn20_later_grad_0.execute(x1, w1, dx2);
  printf("{%.2f, %.2f}\n", dx2[0], dx2[1]);  // CHECK-EXEC: {2.00, 3.00}

  INIT(fn21);
  TEST1(fn21, 8);  // CHECK-EXEC: {1.00}

  auto fn22_grad_1 = clad::gradient(fn22, "y");
  double dy = 0;
  fn22_grad_1.execute(3, 5, &dy);
  printf("{%.2f}\n", dy);  // CHECK-EXEC: {3.00}

  INIT(fn23);
  TEST1(fn23, 3);  // CHECK-EXEC: {1.00}

  INIT(fn24);
  TEST1(fn24, 3);  // CHECK-EXEC: {2.00}

  INIT(fn25_defined_later);
  TEST1(fn25_defined_later, 3); // CHECK-EXEC: {1.00}

  dx1[0] = 0;
  auto fn26_grad_0 = clad::gradient(fn26, "params");
  fn26_grad_0.execute(x1, w1, dx1);
  printf("{%.2f}\n", dx1[0]);   // CHECK-EXEC: {-1.00}

  INIT(fn27);
  TEST2(fn27, 2, 1);  // CHECK-EXEC: {2.00, 2.00}

  INIT(fn28);
  TEST2(fn28, 3, 5);  // CHECK-EXEC: {15.00, 9.00}

  auto fn29_grad = clad::gradient(fn29);
  double x_arr[]{3., 4.};
  double x_output[]{0., 0.};
  fn29_grad.execute(x_arr, x_output);
  printf("{%.2f, %.2f}\n", x_output[0], x_output[1]);  // CHECK-EXEC: {24.00, 9.00}

  auto fn30_grad_0 = clad::gradient(fn30, "params");
  dx1[0] = 0; dx1[1] = 0;
  fn30_grad_0.execute(x1, w1, dx1);
  printf("{%.2f, %.2f}\n", dx1[0], dx1[1]);  // CHECK-EXEC: {1.00, 0.00}

  auto fn31_grad = clad::gradient(fn31);
  x_output[0] = 0; x_output[1] = 0;
  fn31_grad.execute(x_arr, x_output);
  printf("{%.2f, %.2f}\n", x_output[0], x_output[1]);  // CHECK-EXEC: {1.00, 0.00}

  auto fn32_grad = clad::gradient(fn32);
  x_output[0] = 0; x_output[1] = 0;
  fn32_grad.execute(x_arr, x_output);
  printf("{%.2f, %.2f}\n", x_output[0], x_output[1]);  // CHECK-EXEC: {22.00, 0.00}

  auto fn33_grad = clad::gradient(fn33);
  x_output[0] = 0; x_output[1] = 0;
  fn33_grad.execute(x_arr, x_output);
  printf("{%.2f, %.2f}\n", x_output[0], x_output[1]);  // CHECK-EXEC: {1.00, 0.00}

  INIT(fn34);
  TEST2(fn34, 2, 1);  // CHECK-EXEC: {5.00, 2.00}
  auto d_fn34 = clad::differentiate(fn34, "x");
  printf("%.2f\n", d_fn34.execute(2, 1)); // CHECK-EXEC: 5.00

  INIT(fn35);
  TEST2(fn35, 10, 1);  // CHECK-EXEC: {-3.00, 2.00}
  INIT(fnIdLoop);
  TEST2(fnIdLoop, 2, 5);  // CHECK-EXEC: {3.00, 1.00}
  INIT(fn36);
  TEST2(fn36, 3, 5);  // CHECK-EXEC: {0.69, 8.00}

  INIT(fn37);
  TEST2(fn37, 3, 2);  // CHECK-EXEC: {12.00, 9.00}

  // 2x + 3x + 4x + 5x
  double d38 = 0;
  clad::gradient(fn38).execute(2, &d38);
  printf("%.2f\n", d38); // CHECK-EXEC: 14.00

  // x^2 + 2x
  double d39 = 0;
  clad::gradient(fn39).execute(3, &d39);
  printf("%.2f\n", d39); // CHECK-EXEC: 8.00
}

double sq_defined_later(double x) {
    return x*x;
}

double mul_defined_later(double x, double y) {
    return x * x * y;
}

double fn25_defined_later(double x) {
    return fn25(x);
}
