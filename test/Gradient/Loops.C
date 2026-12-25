// RUN: %cladclang %s -I%S/../../include -oReverseLoops.out 2>&1 | %filecheck %s
// RUN: ./ReverseLoops.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr -Xclang -plugin-arg-clad -Xclang -enable-va %s -I%S/../../include -oReverseLoops.out
// RUN: ./ReverseLoops.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"
#include <cmath>
#include <vector>

#include "../TestUtils.h"

double f1(double x) {
  double t = 1;
  for (int i = 0; i < 3; i++)
    t *= x;
  return t;
} // == x^3

// CHECK: void f1_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _t1[3];
// CHECK-NEXT:     double _d_t = 0.;
// CHECK-NEXT:     double t = 1;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; i++) {
// CHECK-NEXT:         _t1[i] = t;
// CHECK-NEXT:         t *= x;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_t += 1;
// CHECK-NEXT:     for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         t = _t1[i];
// CHECK-NEXT:         double _r_d0 = _d_t;
// CHECK-NEXT:         _d_t = 0.;
// CHECK-NEXT:         _d_t += _r_d0 * x;
// CHECK-NEXT:         *_d_x += t * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double forEarly(double x) {
  double a[] = {x, x * x, 2 * x, 0};
  double s = 0, t = 0;
  int i = 0;
  for (; (t = a[i]);) {
    s += t * x;
    ++i;
    if (i == 2)
      return s;
  }
  return s;
}

// CHECK: void forEarly_grad(double x, double *_d_x) {
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     bool _loopCompleted0 = false;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     double _d_a[4] = {0};
// CHECK-NEXT:     double a[4] = {x, x * x, 2 * x, 0};
// CHECK-NEXT:     double _d_s = 0., _d_t = 0.;
// CHECK-NEXT:     double s = 0, t = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     clad::forward_sweep([&] {
// CHECK-NEXT:         {
// CHECK-NEXT:             _loopCompleted0 = false;
// CHECK-NEXT:             for (;;) {
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::push(_t1, t);
// CHECK-NEXT:                     if (!(t = a[i]))
// CHECK-NEXT:                         break;
// CHECK-NEXT:                 }
// CHECK-NEXT:                 _t0++;
// CHECK-NEXT:                 s += t * x;
// CHECK-NEXT:                 ++i;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::push(_cond0, i == 2);
// CHECK-NEXT:                     if (clad::back(_cond0))
// CHECK-NEXT:                         return;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             _loopCompleted0 = true;
// CHECK-NEXT:         }
// CHECK-NEXT:         _d_s += 1;
// CHECK-NEXT:     });
// CHECK-NEXT:     for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; ; _t0-- , _loopCompleted0 = true) {
// CHECK-NEXT:         {
// CHECK-NEXT:             if (!_t0 || _loopCompleted0) {
// CHECK-NEXT:                 t = clad::pop(_t1);
// CHECK-NEXT:                 double _r_d0 = _d_t;
// CHECK-NEXT:                 _d_t = 0.;
// CHECK-NEXT:                 _d_a[i] += _r_d0;
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!_t0)
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             if (clad::back(_cond0))
// CHECK-NEXT:                 _d_s += 1;
// CHECK-NEXT:             clad::pop(_cond0);
// CHECK-NEXT:         }
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_t += _d_s * x;
// CHECK-NEXT:             *_d_x += t * _d_s;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_x += _d_a[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_a[1];
// CHECK-NEXT:         *_d_x += 2 * _d_a[2];
// CHECK-NEXT:     }
// CHECK-NEXT: }

double forEarlyWithCounterCondition(double x) {
  double s = 0;
  int i = 0;
  for (; i++ < 3;) {
    s += x * i;
    if (i == 1)
      return s;
  }
  return s;
}

double forEarlyWithIncrement(double x) {
  double a[] = {x, x * x, 2 * x, 0};
  double s = 0, t = 0;
  for (int i = 0; (t = a[i]); ++i) {
    s += t * x;
    if (i == 1)
      return s;
  }
  return s;
}

double forFirstConditionFalse(double x) {
  double t = 0;
  for (; (t = x);)
    return t;
  return t;
}

double forEarlyCounted(double x) {
  double s = 0;
  for (int i = 0; i < 3; ++i) {
    s += x * (i + 1);
    if (i == 1)
      return s;
  }
  return s;
}

// CHECK: void forEarlyCounted_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     bool _loopCompleted0 = false;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     clad::forward_sweep([&] {
// CHECK-NEXT:         {
// CHECK-NEXT:             _loopCompleted0 = false;
// CHECK-NEXT:             for (i = 0; i < 3; ++i) {
// CHECK-NEXT:                 _t0++;
// CHECK-NEXT:                 s += x * (i + 1);
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::push(_cond0, i == 1);
// CHECK-NEXT:                     if (clad::back(_cond0))
// CHECK-NEXT:                         return;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             _loopCompleted0 = true;
// CHECK-NEXT:         }
// CHECK-NEXT:         _d_s += 1;
// CHECK-NEXT:     });
// CHECK-NEXT:     for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; _t0; _t0-- , _loopCompleted0 = true) {
// CHECK-NEXT:         if (_t0 != _numRevIterations0 || _loopCompleted0)
// CHECK-NEXT:             --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             if (clad::back(_cond0))
// CHECK-NEXT:                 _d_s += 1;
// CHECK-NEXT:             clad::pop(_cond0);
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_x += _d_s * (i + 1);
// CHECK-NEXT:             _d_i += x * _d_s;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double forEarlyTapedIncrement(double x, int mode) {
  double s = 0, t = x;
  for (int i = 0; i < 3; ++i, t *= x) {
    if (mode == 1 && i == 0)
      continue;
    s += t;
    if (mode == 2 && i == 1)
      break;
    if (mode == 3 && i == 1)
      return s;
  }
  return s;
}

double forEarlyNested(double x) {
  double s = 0, t = 0;
  for (int j = 0; j < 3; ++j) {
    double a[] = {x, x * x, 2 * x, 0};
    int i = 0;
    for (; (t = a[i]);) {
      s += t * x;
      ++i;
      if (j == 2 && i == 2)
        return s;
    }
  }
  return s;
}
// s = 7x^2 + 3x^3

double forEarlyBreak(double x, int mode) {
  double a[] = {x, x * x, 2 * x, 0};
  double s = 0, t = 0;
  int i = 0;
  for (; (t = a[i]);) {
    s += t * x;
    ++i;
    if (mode == 1 && i == 1)
      break;
    if (mode == 2 && i == 2)
      return s;
  }
  return s;
}

double f2(double x) {
  double t = 1;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      t *= x;
  return t;
} // == x^9

// CHECK: void f2_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     unsigned int _t1;
// CHECK-NEXT:     int _d_j = 0;
// CHECK-NEXT:     int j = 0;
// CHECK-NEXT:     double _t2[3][3];
// CHECK-NEXT:     double _d_t = 0.;
// CHECK-NEXT:     double t = 1;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; i++) {
// CHECK-NEXT:         for (j = 0; j < 3; j++) {
// CHECK-NEXT:             _t2[i][j] = t;
// CHECK-NEXT:             t *= x;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_t += 1;
// CHECK-NEXT:     for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         for (j = 3 , _t1 = 3{{U|UL|ULL}}; _t1; _t1--) {
// CHECK-NEXT:             j--;
// CHECK-NEXT:             t = _t2[i][j];
// CHECK-NEXT:             double _r_d0 = _d_t;
// CHECK-NEXT:             _d_t = 0.;
// CHECK-NEXT:             _d_t += _r_d0 * x;
// CHECK-NEXT:             *_d_x += t * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:         _d_j = 0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f3(double x) {
  double t = 1;
  for (int i = 0; i < 3; i++) {
    t *= x;
    if (i == 1)
      return t;
  }
  return t;
} // == x^2

// CHECK: void f3_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     double _d_t = 0.;
// CHECK-NEXT:     double t = 1;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     clad::forward_sweep([&] {
// CHECK-NEXT:         for (i = 0; i < 3; i++) {
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             clad::push(_t1, t);
// CHECK-NEXT:             t *= x;
// CHECK-NEXT:             {
// CHECK-NEXT:                 clad::push(_cond0, i == 1);
// CHECK-NEXT:                 if (clad::back(_cond0))
// CHECK-NEXT:                     return;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         _d_t += 1;
// CHECK-NEXT:     });
// CHECK-NEXT:     for (; _t0; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             if (clad::back(_cond0))
// CHECK-NEXT:                 _d_t += 1;
// CHECK-NEXT:             clad::pop(_cond0);
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             t = clad::pop(_t1);
// CHECK-NEXT:             double _r_d0 = _d_t;
// CHECK-NEXT:             _d_t = 0.;
// CHECK-NEXT:             _d_t += _r_d0 * x;
// CHECK-NEXT:             *_d_x += t * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f4(double x) {
  double t = 1;
  for (int i = 0; i < 3; t *= x)
    i++;
  return t;
} // == x^3

// CHECK: void f4_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     double _d_t = 0.;
// CHECK-NEXT:     double t = 1;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (i = 0; i < 3; clad::push(_t1, t) , (t *= x)) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         i++;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_t += 1;
// CHECK-NEXT:     for (; _t0; _t0--) {
// CHECK-NEXT:         t = clad::pop(_t1);
// CHECK-NEXT:         double _r_d0 = _d_t;
// CHECK-NEXT:         _d_t = 0.;
// CHECK-NEXT:         _d_t += _r_d0 * x;
// CHECK-NEXT:         *_d_x += t * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f5(double x){
  for (int i = 0; i < 10; i++)
    x++;
  return x;
} // == x + 10

// CHECK: void f5_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 10; i++) {
// CHECK-NEXT:         x++;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += 1;
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT: }

double f_const_local(double x) {
  double res = 0;
  for (int i = 0; i < 3; ++i) {
    const double n = x + i;
    res += x * n;
  }
  return res;
} // == 3x^2 + 3x

// CHECK: void f_const_local_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _d_n = 0.;
// CHECK-NEXT:     double n = 0.;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; ++i) {
// CHECK-NEXT:         n = x + i;
// CHECK-NEXT:         res += x * n;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         n = x + i;
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_x += _d_res * n;
// CHECK-NEXT:             _d_n += x * _d_res;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_x += _d_n;
// CHECK-NEXT:             _d_i += _d_n;
// CHECK-NEXT:             _d_n = 0.;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f_sum(double *p, int n) {
  double s = 0;
  for (int i = 0; i < n; i++)
    s += p[i];
  return s;
}

// CHECK: void f_sum_grad_0(double *p, int n, double *_d_p) {
// CHECK-NEXT:     int _d_n = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < n; i++) {
// CHECK-NEXT:         s += p[i];
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = n > 0 ? (unsigned {{int|long|long long}})n : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         double _r_d0 = _d_s;
// CHECK-NEXT:         _d_p[i] += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double sq(double x) { return x * x; }
//CHECK:   clad::ValueAndPushforward<double, double> sq_pushforward(double x, double _d_x) {
//CHECK-NEXT:       return {x * x, _d_x * x + x * _d_x};
//CHECK-NEXT:   }

double f_sum_squares(double *p, int n) {
  double s = 0;
  for (int i = 0; i < n; i++)
    s += sq(p[i]);
  return s;
}

// CHECK: void f_sum_squares_grad_0(double *p, int n, double *_d_p) {
// CHECK-NEXT:     int _d_n = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < n; i++) {
// CHECK-NEXT:         s += sq(p[i]);
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = n > 0 ? (unsigned {{int|long|long long}})n : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         double _r_d0 = _d_s;
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         _r0 += _r_d0 * sq_pushforward(p[i], 1.).pushforward;
// CHECK-NEXT:         _d_p[i] += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// log-likelihood of n-dimensional gaussian distribution with covariance sigma^2*I
double f_log_gaus(const double* x, double* p /*means*/, double n, double sigma) {
  double power = 0;
  for (int i = 0; i < n; i++)
    power += sq(x[i] - p[i]);
  power = -power/(2*sq(sigma));
  double gaus = 1./std::sqrt(std::pow(2*M_PI, n) * sigma) * std::exp(power);
  return std::log(gaus);
}
// CHECK: void f_log_gaus_grad_1(const double *x, double *p, double n, double sigma, double *_d_p) {
// CHECK-NEXT:     double _d_n = 0.;
// CHECK-NEXT:     double _d_sigma = 0.;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _d_power = 0.;
// CHECK-NEXT:     double power = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (i = 0; i < n; i++) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         power += sq(x[i] - p[i]);
// CHECK-NEXT:     }
// CHECK-NEXT:     double _t1 = power;
// CHECK-NEXT:     double _t2 = (2 * sq(sigma));
// CHECK-NEXT:     power = -power / _t2;
// CHECK-NEXT:     double _t4 = std::sqrt(std::pow(2 * 3.1415926535897931, n) * sigma);
// CHECK-NEXT:     double _t3 = std::exp(power);
// CHECK-NEXT:     double _d_gaus = 0.;
// CHECK-NEXT:     double gaus = 1. / _t4 * _t3;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r8 = 0.;
// CHECK-NEXT:         _r8 += 1 * clad::custom_derivatives::std::log_pushforward(gaus, 1.).pushforward;
// CHECK-NEXT:         _d_gaus += _r8;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r3 = _d_gaus * _t3 * -(1. / (_t4 * _t4));
// CHECK-NEXT:         double _r4 = 0.;
// CHECK-NEXT:         _r4 += _r3 * clad::custom_derivatives::std::sqrt_pushforward(std::pow(2 * 3.1415926535897931, n) * sigma, 1.).pushforward;
// CHECK-NEXT:         double _r5 = 0.;
// CHECK-NEXT:         double _r6 = 0.;
// CHECK-NEXT:         clad::custom_derivatives::std::pow_pullback(2 * 3.1415926535897931, n, _r4 * sigma, &_r5, &_r6);
// CHECK-NEXT:         _d_n += _r6;
// CHECK-NEXT:         double _r7 = 0.;
// CHECK-NEXT:         _r7 += 1. / _t4 * _d_gaus * clad::custom_derivatives::std::exp_pushforward(power, 1.).pushforward;
// CHECK-NEXT:         _d_power += _r7;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         power = _t1;
// CHECK-NEXT:         double _r_d1 = _d_power;
// CHECK-NEXT:         _d_power = 0.;
// CHECK-NEXT:         _d_power += -_r_d1 / _t2;
// CHECK-NEXT:         double _r1 = _r_d1 * -(-power / (_t2 * _t2));
// CHECK-NEXT:         double _r2 = 0.;
// CHECK-NEXT:         _r2 += 2 * _r1 * sq_pushforward(sigma, 1.).pushforward;
// CHECK-NEXT:         _d_sigma += _r2;
// CHECK-NEXT:     }
// CHECK-NEXT:     for (; _t0; _t0--) {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         double _r_d0 = _d_power;
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         _r0 += _r_d0 * sq_pushforward(x[i] - p[i], 1.).pushforward;
// CHECK-NEXT:         _d_p[i] += -_r0;
// CHECK-NEXT:     }

double f_const(const double a, const double b) {
  int r = 0;
  for (int i = 0; i < a; i++) {
    int sq = b * b;
    r += sq;
  }
  return r;
}

void f_const_grad(const double, const double, double*, double*);
// CHECK: void f_const_grad(const double a, const double b, double *_d_a, double *_d_b) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     int _d_sq = 0;
// CHECK-NEXT:     int sq0 = 0;
// CHECK-NEXT:     int _d_r = 0;
// CHECK-NEXT:     int r = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (i = 0; i < a; i++) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         sq0 = b * b;
// CHECK-NEXT:         r += sq0;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_r += 1;
// CHECK-NEXT:     for (; _t0; _t0--) {
// CHECK-NEXT:         _d_sq += _d_r;
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_b += _d_sq * b;
// CHECK-NEXT:             *_d_b += b * _d_sq;
// CHECK-NEXT:             _d_sq = 0;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f6 (double i, double j) {
  double a = 0;
  for (int counter=0; counter<3; ++counter) {
    double b = i*i;
    double c = j*j;
    b += j;
    a += b + c + i;
  }
  return a;
}

// CHECK: void f6_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 0;
// CHECK-NEXT:     double _d_b = 0.;
// CHECK-NEXT:     double b = 0.;
// CHECK-NEXT:     double _d_c = 0.;
// CHECK-NEXT:     double c = 0.;
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (counter = 0; counter < 3; ++counter) {
// CHECK-NEXT:         b = i * i;
// CHECK-NEXT:         c = j * j;
// CHECK-NEXT:         b += j;
// CHECK-NEXT:         a += b + c + i;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_a += 1;
// CHECK-NEXT:     for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_b += _d_a;
// CHECK-NEXT:             _d_c += _d_a;
// CHECK-NEXT:             *_d_i += _d_a;
// CHECK-NEXT:         }
// CHECK-NEXT:         *_d_j += _d_b;
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_j += _d_c * j;
// CHECK-NEXT:             *_d_j += j * _d_c;
// CHECK-NEXT:             _d_c = 0.;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_i += _d_b * i;
// CHECK-NEXT:             *_d_i += i * _d_b;
// CHECK-NEXT:             _d_b = 0.;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn7(double i, double j) {
  double a = 0;
  int counter = 3;
  while (counter--)
    a += i*i + j;
  return a;
}

// CHECK: void fn7_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = 0;
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 3;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     while (counter--)
// CHECK-NEXT:         {
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             a += i * i + j;
// CHECK-NEXT:         }
// CHECK-NEXT:     _d_a += 1;
// CHECK-NEXT:     while (_t0)
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 *_d_i += _d_a * i;
// CHECK-NEXT:                 *_d_i += i * _d_a;
// CHECK-NEXT:                 *_d_j += _d_a;
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0--;
// CHECK-NEXT:         }
// CHECK-NEXT: }

double fn8(double i, double j) {
  double a = 0;
  int counter = 3;
  while (counter > 0)
    do {
      a += i*i + j;
    } while (--counter);
  return a;
}

// CHECK: void fn8_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = 0;
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 3;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     while (counter > 0)
// CHECK-NEXT:         {
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             clad::push(_t1, 0);
// CHECK-NEXT:             do {
// CHECK-NEXT:                 clad::back(_t1)++;
// CHECK-NEXT:                 a += i * i + j;
// CHECK-NEXT:             } while (--counter);
// CHECK-NEXT:         }
// CHECK-NEXT:     _d_a += 1;
// CHECK-NEXT:     while (_t0)
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 do {
// CHECK-NEXT:                     {
// CHECK-NEXT:                         {
// CHECK-NEXT:                             *_d_i += _d_a * i;
// CHECK-NEXT:                             *_d_i += i * _d_a;
// CHECK-NEXT:                             *_d_j += _d_a;
// CHECK-NEXT:                         }
// CHECK-NEXT:                     }
// CHECK-NEXT:                     clad::back(_t1)--;
// CHECK-NEXT:                 } while (clad::back(_t1));
// CHECK-NEXT:                 clad::pop(_t1);
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0--;
// CHECK-NEXT:         }
// CHECK-NEXT: }

double fn9(double i, double j) {
  int counter, counter_again;
  counter = counter_again = 3;
  double a = 0;
  while (counter--) {
    counter_again = 3;
    while (counter_again--) {
      a += i*i + j;
    }
  }
  return a;
}

// CHECK: void fn9_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
// CHECK-NEXT:     int _d_counter = 0, _d_counter_again = 0;
// CHECK-NEXT:     int counter, counter_again;
// CHECK-NEXT:     counter = counter_again = 3;
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     while (counter--)
// CHECK-NEXT:         {
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             counter_again = 3;
// CHECK-NEXT:             clad::push(_t1, 0);
// CHECK-NEXT:             while (counter_again--)
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::back(_t1)++;
// CHECK-NEXT:                     a += i * i + j;
// CHECK-NEXT:                 }
// CHECK-NEXT:         }
// CHECK-NEXT:     _d_a += 1;
// CHECK-NEXT:     while (_t0)
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 {
// CHECK-NEXT:                     while (clad::back(_t1))
// CHECK-NEXT:                         {
// CHECK-NEXT:                             {
// CHECK-NEXT:                                 {
// CHECK-NEXT:                                     *_d_i += _d_a * i;
// CHECK-NEXT:                                     *_d_i += i * _d_a;
// CHECK-NEXT:                                     *_d_j += _d_a;
// CHECK-NEXT:                                 }
// CHECK-NEXT:                             }
// CHECK-NEXT:                             clad::back(_t1)--;
// CHECK-NEXT:                         }
// CHECK-NEXT:                     clad::pop(_t1);
// CHECK-NEXT:                 }
// CHECK-NEXT:                 _d_counter_again = 0;
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0--;
// CHECK-NEXT:         }
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_counter_again += _d_counter;
// CHECK-NEXT:         _d_counter_again = 0;
// CHECK-NEXT:         _d_counter = 0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn10(double i, double j) {
  double a = 0;
  int counter = 3;
  while (int b = counter) {
    b += i*i + j;
    a += b;
    counter -= 1;
  }
  return a;
}

// CHECK: void fn10_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_b = 0;
// CHECK-NEXT:     int b = 0;
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = 0;
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 3;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     while ((b = counter))
// CHECK-NEXT:         {
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             b += i * i + j;
// CHECK-NEXT:             a += b;
// CHECK-NEXT:             counter -= 1;
// CHECK-NEXT:         }
// CHECK-NEXT:     _d_a += 1;
// CHECK-NEXT:     while (_t0)
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 _d_b += _d_a;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     *_d_i += _d_b * i;
// CHECK-NEXT:                     *_d_i += i * _d_b;
// CHECK-NEXT:                     *_d_j += _d_b;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 _d_counter += _d_b;
// CHECK-NEXT:                 _d_b = 0;
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0--;
// CHECK-NEXT:         }
// CHECK-NEXT: }

double fn11(double i, double j) {
  int counter = 3;
  double a = 0;
  do {
    a += i*i + j;
    counter -= 1;
  } while (counter);
  return a;
}

// CHECK: void fn11_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 3;
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     do {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         a += i * i + j;
// CHECK-NEXT:         counter -= 1;
// CHECK-NEXT:     } while (counter);
// CHECK-NEXT:     _d_a += 1;
// CHECK-NEXT:     do {
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 *_d_i += _d_a * i;
// CHECK-NEXT:                 *_d_i += i * _d_a;
// CHECK-NEXT:                 *_d_j += _d_a;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         _t0--;
// CHECK-NEXT:     } while (_t0);
// CHECK-NEXT: }

double fn12(double i, double j) {
  int counter = 3;
  double a = 0;
  do {
    int counter_again = 3;
    do {
      a += i*i + j;
      counter_again -= 1;
      do
        a += j;
      while (0);
    } while (counter_again);
    counter -= 1;
  } while (counter);
  return a;
}

// CHECK: void fn12_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_counter_again = 0;
// CHECK-NEXT:     int counter_again = 0;
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t2 = {};
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 3;
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     do {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         counter_again = 3;
// CHECK-NEXT:         clad::push(_t1, 0);
// CHECK-NEXT:         do {
// CHECK-NEXT:             clad::back(_t1)++;
// CHECK-NEXT:             a += i * i + j;
// CHECK-NEXT:             counter_again -= 1;
// CHECK-NEXT:             clad::push(_t2, 0);
// CHECK-NEXT:             do {
// CHECK-NEXT:                 clad::back(_t2)++;
// CHECK-NEXT:                 a += j;
// CHECK-NEXT:             } while (0);
// CHECK-NEXT:         } while (counter_again);
// CHECK-NEXT:         counter -= 1;
// CHECK-NEXT:     } while (counter);
// CHECK-NEXT:     _d_a += 1;
// CHECK-NEXT:     do {
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 do {
// CHECK-NEXT:                     {
// CHECK-NEXT:                         {
// CHECK-NEXT:                             do {
// CHECK-NEXT:                                 {
// CHECK-NEXT:                                     *_d_j += _d_a;
// CHECK-NEXT:                                 }
// CHECK-NEXT:                                 clad::back(_t2)--;
// CHECK-NEXT:                             } while (clad::back(_t2));
// CHECK-NEXT:                             clad::pop(_t2);
// CHECK-NEXT:                         }
// CHECK-NEXT:                         {
// CHECK-NEXT:                             *_d_i += _d_a * i;
// CHECK-NEXT:                             *_d_i += i * _d_a;
// CHECK-NEXT:                             *_d_j += _d_a;
// CHECK-NEXT:                         }
// CHECK-NEXT:                     }
// CHECK-NEXT:                     clad::back(_t1)--;
// CHECK-NEXT:                 } while (clad::back(_t1));
// CHECK-NEXT:                 clad::pop(_t1);
// CHECK-NEXT:             }
// CHECK-NEXT:             _d_counter_again = 0;
// CHECK-NEXT:         }
// CHECK-NEXT:         _t0--;
// CHECK-NEXT:     } while (_t0);
// CHECK-NEXT: }

double fn13(double i, double j) {
  double res = 0;
  int counter = 3;
  for (; int k = counter; counter-=1) {
    k += i + 2*j;
    double temp = k;
    res += temp;
  }
  return res;
}

// CHECK: void fn13_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_k = 0;
// CHECK-NEXT:     int k = 0;
// CHECK-NEXT:     double _d_temp = 0.;
// CHECK-NEXT:     double temp = 0.;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 3;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (; k = counter; counter -= 1) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         k += i + 2 * j;
// CHECK-NEXT:         temp = k;
// CHECK-NEXT:         res += temp;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (; _t0; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_temp += _d_res;
// CHECK-NEXT:             {
// CHECK-NEXT:                 _d_k += _d_temp;
// CHECK-NEXT:                 _d_temp = 0.;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 *_d_i += _d_k;
// CHECK-NEXT:                 *_d_j += 2 * _d_k;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_counter += _d_k;
// CHECK-NEXT:             _d_k = 0;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn14(double i, double j) {
  int choice = 5;
  double res = 0;
  while (choice--) {
    if (choice > 3) {
      res += i;
      continue;
    }
    if (choice > 1) {
      res += j;
      continue;
    }

    if (choice > 0) {
      res += i * j;
      continue;
    }
  }
  return res;
}

// CHECK: void fn14_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
// CHECK-NEXT:     clad::tape<bool> _cond1 = {};
// CHECK-NEXT:     clad::tape<bool> _cond2 = {};
// CHECK-NEXT:     int _d_choice = 0;
// CHECK-NEXT:     int choice = 5;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     while (choice--)
// CHECK-NEXT:         {
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             {
// CHECK-NEXT:                 clad::push(_cond0, choice > 3);
// CHECK-NEXT:                 if (clad::back(_cond0)) {
// CHECK-NEXT:                     res += i;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         clad::push(_t1, {{1U|1UL|1ULL}});
// CHECK-NEXT:                         continue;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 clad::push(_cond1, choice > 1);
// CHECK-NEXT:                 if (clad::back(_cond1)) {
// CHECK-NEXT:                     res += j;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         clad::push(_t1, {{2U|2UL|2ULL}});
// CHECK-NEXT:                         continue;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 clad::push(_cond2, choice > 0);
// CHECK-NEXT:                 if (clad::back(_cond2)) {
// CHECK-NEXT:                     res += i * j;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         clad::push(_t1, {{3U|3UL|3ULL}});
// CHECK-NEXT:                         continue;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             clad::push(_t1, {{4U|4UL|4ULL}});
// CHECK-NEXT:         }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     while (_t0)
// CHECK-NEXT:         {
// CHECK-NEXT:             switch (clad::pop(_t1)) {
// CHECK-NEXT:               case {{4U|4UL|4ULL}}:
// CHECK-NEXT:                 ;
// CHECK-NEXT:                 if (!(clad::back(_cond0) || clad::back(_cond1))) {
// CHECK-NEXT:                     if (clad::back(_cond2)) {
// CHECK-NEXT:                       case {{3U|3UL|3ULL}}:
// CHECK-NEXT:                         ;
// CHECK-NEXT:                         {
// CHECK-NEXT:                             *_d_i += _d_res * j;
// CHECK-NEXT:                             *_d_j += i * _d_res;
// CHECK-NEXT:                         }
// CHECK-NEXT:                     }
// CHECK-NEXT:                     clad::pop(_cond2);
// CHECK-NEXT:                 }
// CHECK-NEXT:                 if (!clad::back(_cond0)) {
// CHECK-NEXT:                     if (clad::back(_cond1)) {
// CHECK-NEXT:                       case {{2U|2UL|2ULL}}:
// CHECK-NEXT:                         ;
// CHECK-NEXT:                         *_d_j += _d_res;
// CHECK-NEXT:                     }
// CHECK-NEXT:                     clad::pop(_cond1);
// CHECK-NEXT:                 }
// CHECK-NEXT:                 {
// CHECK-NEXT:                     if (clad::back(_cond0)) {
// CHECK-NEXT:                       case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                         ;
// CHECK-NEXT:                         *_d_i += _d_res;
// CHECK-NEXT:                     }
// CHECK-NEXT:                     clad::pop(_cond0);
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0--;
// CHECK-NEXT:         }
// CHECK-NEXT: }

double fn15(double i, double j) {
  int choice = 5;
  double res = 0;
  while (choice--) {
    if (choice > 2)
      continue;
    int another_choice = 3;
    while (another_choice--) {
      if (another_choice > 1) {
        res += i;
        continue;
      }
      if (another_choice > 0) {
        res += j;
      }
    }
  }
  return res;
}

// CHECK: void fn15_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
// CHECK-NEXT:     int _d_another_choice = 0;
// CHECK-NEXT:     int another_choice = 0;
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t2 = {};
// CHECK-NEXT:     clad::tape<bool> _cond1 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t3 = {};
// CHECK-NEXT:     clad::tape<bool> _cond2 = {};
// CHECK-NEXT:     int _d_choice = 0;
// CHECK-NEXT:     int choice = 5;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     while (choice--)
// CHECK-NEXT:         {
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             {
// CHECK-NEXT:                 clad::push(_cond0, choice > 2);
// CHECK-NEXT:                 if (clad::back(_cond0)) {
// CHECK-NEXT:                     clad::push(_t1, {{1U|1UL|1ULL}});
// CHECK-NEXT:                     continue;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             another_choice = 3;
// CHECK-NEXT:             clad::push(_t2, 0);
// CHECK-NEXT:             while (another_choice--)
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::back(_t2)++;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         clad::push(_cond1, another_choice > 1);
// CHECK-NEXT:                         if (clad::back(_cond1)) {
// CHECK-NEXT:                             res += i;
// CHECK-NEXT:                             {
// CHECK-NEXT:                                 clad::push(_t3, {{1U|1UL|1ULL}});
// CHECK-NEXT:                                 continue;
// CHECK-NEXT:                             }
// CHECK-NEXT:                         }
// CHECK-NEXT:                     }
// CHECK-NEXT:                     {
// CHECK-NEXT:                         clad::push(_cond2, another_choice > 0);
// CHECK-NEXT:                         if (clad::back(_cond2)) {
// CHECK-NEXT:                             res += j;
// CHECK-NEXT:                         }
// CHECK-NEXT:                     }
// CHECK-NEXT:                     clad::push(_t3, {{2U|2UL|2ULL}});
// CHECK-NEXT:                 }
// CHECK-NEXT:             clad::push(_t1, {{2U|2UL|2ULL}});
// CHECK-NEXT:         }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     while (_t0)
// CHECK-NEXT:         {
// CHECK-NEXT:             switch (clad::pop(_t1)) {
// CHECK-NEXT:               case {{2U|2UL|2ULL}}:
// CHECK-NEXT:                 ;
// CHECK-NEXT:                 if (!clad::back(_cond0)) {
// CHECK-NEXT:                     while (clad::back(_t2))
// CHECK-NEXT:                         {
// CHECK-NEXT:                             switch (clad::pop(_t3)) {
// CHECK-NEXT:                               case {{2U|2UL|2ULL}}:
// CHECK-NEXT:                                 ;
// CHECK-NEXT:                                 if (!clad::back(_cond1)) {
// CHECK-NEXT:                                     if (clad::back(_cond2)) {
// CHECK-NEXT:                                         *_d_j += _d_res;
// CHECK-NEXT:                                     }
// CHECK-NEXT:                                     clad::pop(_cond2);
// CHECK-NEXT:                                 }
// CHECK-NEXT:                                 {
// CHECK-NEXT:                                     if (clad::back(_cond1)) {
// CHECK-NEXT:                                       case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                                         ;
// CHECK-NEXT:                                         *_d_i += _d_res;
// CHECK-NEXT:                                     }
// CHECK-NEXT:                                     clad::pop(_cond1);
// CHECK-NEXT:                                 }
// CHECK-NEXT:                             }
// CHECK-NEXT:                             clad::back(_t2)--;
// CHECK-NEXT:                         }
// CHECK-NEXT:                     clad::pop(_t2);
// CHECK-NEXT:                 }
// CHECK-NEXT:                 if (!clad::back(_cond0))
// CHECK-NEXT:                     _d_another_choice = 0;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     if (clad::back(_cond0))
// CHECK-NEXT:                       case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                         ;
// CHECK-NEXT:                     clad::pop(_cond0);
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0--;
// CHECK-NEXT:         }
// CHECK-NEXT: }

double fn16(double i, double j) {
  int counter = 5;
  double res=0;
  for (int ii=0; ii<counter; ++ii) {
    if (ii == 4) {
      res += i*j;
      break;
    }
    if (ii > 2) {
      res += 2*i;
      continue;
    }
    res += i + j;
  }
  return res;
}

// CHECK: void fn16_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_ii = 0;
// CHECK-NEXT:     int ii = 0;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
// CHECK-NEXT:     clad::tape<bool> _cond1 = {};
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 5;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (ii = 0; ii < counter; ++ii) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         {
// CHECK-NEXT:             clad::push(_cond0, ii == 4);
// CHECK-NEXT:             if (clad::back(_cond0)) {
// CHECK-NEXT:                 res += i * j;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::push(_t1, {{1U|1UL|1ULL}});
// CHECK-NEXT:                     break;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             clad::push(_cond1, ii > 2);
// CHECK-NEXT:             if (clad::back(_cond1)) {
// CHECK-NEXT:                 res += 2 * i;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::push(_t1, {{2U|2UL|2ULL}});
// CHECK-NEXT:                     continue;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         res += i + j;
// CHECK-NEXT:         clad::push(_t1, {{3U|3UL|3ULL}});
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; _t0; _t0--)
// CHECK-NEXT:         switch (clad::pop(_t1)) {
// CHECK-NEXT:           case {{3U|3UL|3ULL}}:
// CHECK-NEXT:             ;
// CHECK-NEXT:             if (!(clad::back(_cond0) || clad::back(_cond1))) {
// CHECK-NEXT:                 *_d_i += _d_res;
// CHECK-NEXT:                 *_d_j += _d_res;
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!clad::back(_cond0)) {
// CHECK-NEXT:                 if (clad::back(_cond1)) {
// CHECK-NEXT:                   case {{2U|2UL|2ULL}}:
// CHECK-NEXT:                     ;
// CHECK-NEXT:                     *_d_i += 2 * _d_res;
// CHECK-NEXT:                 }
// CHECK-NEXT:                 clad::pop(_cond1);
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 if (clad::back(_cond0)) {
// CHECK-NEXT:                   case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                     ;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         *_d_i += _d_res * j;
// CHECK-NEXT:                         *_d_j += i * _d_res;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:                 clad::pop(_cond0);
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT: }

double fn17(double i, double j) {
  int counter = 5;
  double res = 0;
  for (int ii=0; ii<counter; ++ii) {
    int jj = ii;
    if (ii < 2)
      continue;
    while (jj--) {
      if (jj < 3) {
        res += i*j;
        break;
      } else {
        continue;
      }
      res += i*i*j*j;
    }
  }
  return res;
}

// CHECK: void fn17_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_ii = 0;
// CHECK-NEXT:     int ii = 0;
// CHECK-NEXT:     int _d_jj = 0;
// CHECK-NEXT:     int jj = 0;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t2 = {};
// CHECK-NEXT:     clad::tape<bool> _cond1 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t3 = {};
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 5;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (ii = 0; ii < counter; ++ii) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         jj = ii;
// CHECK-NEXT:         {
// CHECK-NEXT:             clad::push(_cond0, ii < 2);
// CHECK-NEXT:             if (clad::back(_cond0)) {
// CHECK-NEXT:                 clad::push(_t1, {{1U|1UL|1ULL}});
// CHECK-NEXT:                 continue;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         clad::push(_t2, 0);
// CHECK-NEXT:         while (jj--)
// CHECK-NEXT:             {
// CHECK-NEXT:                 clad::back(_t2)++;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::push(_cond1, jj < 3);
// CHECK-NEXT:                     if (clad::back(_cond1)) {
// CHECK-NEXT:                         res += i * j;
// CHECK-NEXT:                         {
// CHECK-NEXT:                             clad::push(_t3, {{1U|1UL|1ULL}});
// CHECK-NEXT:                             break;
// CHECK-NEXT:                         }
// CHECK-NEXT:                     } else {
// CHECK-NEXT:                         {
// CHECK-NEXT:                             clad::push(_t3, {{2U|2UL|2ULL}});
// CHECK-NEXT:                             continue;
// CHECK-NEXT:                         }
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:                 res += i * i * j * j;
// CHECK-NEXT:                 clad::push(_t3, {{3U|3UL|3ULL}});
// CHECK-NEXT:             }
// CHECK-NEXT:         clad::push(_t1, {{2U|2UL|2ULL}});
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (; _t0; _t0--)
// CHECK-NEXT:         switch (clad::pop(_t1)) {
// CHECK-NEXT:           case {{2U|2UL|2ULL}}:
// CHECK-NEXT:             ;
// CHECK-NEXT:             if (!clad::back(_cond0)) {
// CHECK-NEXT:                 while (clad::back(_t2))
// CHECK-NEXT:                     {
// CHECK-NEXT:                         switch (clad::pop(_t3)) {
// CHECK-NEXT:                           case {{3U|3UL|3ULL}}:
// CHECK-NEXT:                             ;
// CHECK-NEXT:                             {
// CHECK-NEXT:                                 if (clad::back(_cond1)) {
// CHECK-NEXT:                                   case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                                     ;
// CHECK-NEXT:                                     {
// CHECK-NEXT:                                         *_d_i += _d_res * j;
// CHECK-NEXT:                                         *_d_j += i * _d_res;
// CHECK-NEXT:                                     }
// CHECK-NEXT:                                 } else {
// CHECK-NEXT:                                   case {{2U|2UL|2ULL}}:
// CHECK-NEXT:                                     ;
// CHECK-NEXT:                                 }
// CHECK-NEXT:                                 clad::pop(_cond1);
// CHECK-NEXT:                             }
// CHECK-NEXT:                         }
// CHECK-NEXT:                         clad::back(_t2)--;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 clad::pop(_t2);
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 if (clad::back(_cond0))
// CHECK-NEXT:                   case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                     ;
// CHECK-NEXT:                 clad::pop(_cond0);
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 _d_ii += _d_jj;
// CHECK-NEXT:                 _d_jj = 0;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT: }

double fn18(double i, double j) {
  int choice = 5;
  double res = 0;
  for (int counter=0; counter<choice; ++counter)
    if (counter < 2)
      res += i+j;
    else if (counter < 4)
      continue;
    else {
      res += 2*i + 2*j;
      break;
    }
  return res;
}

// CHECK: void fn18_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_counter = 0;
// CHECK-NEXT:     int counter = 0;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<bool> _cond1 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
// CHECK-NEXT:     int _d_choice = 0;
// CHECK-NEXT:     int choice = 5;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (counter = 0; counter < choice; ++counter) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         {
// CHECK-NEXT:             clad::push(_cond0, counter < 2);
// CHECK-NEXT:             if (clad::back(_cond0))
// CHECK-NEXT:                 res += i + j;
// CHECK-NEXT:             else {
// CHECK-NEXT:                 clad::push(_cond1, counter < 4);
// CHECK-NEXT:                 if (clad::back(_cond1)) {
// CHECK-NEXT:                     clad::push(_t1, {{1U|1UL|1ULL}});
// CHECK-NEXT:                     continue;
// CHECK-NEXT:                 } else {
// CHECK-NEXT:                     res += 2 * i + 2 * j;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         clad::push(_t1, {{2U|2UL|2ULL}});
// CHECK-NEXT:                         break;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         clad::push(_t1, {{3U|3UL|3ULL}});
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; _t0; _t0--)
// CHECK-NEXT:         switch (clad::pop(_t1)) {
// CHECK-NEXT:           case {{3U|3UL|3ULL}}:
// CHECK-NEXT:             ;
// CHECK-NEXT:             if (clad::back(_cond0)) {
// CHECK-NEXT:                 *_d_i += _d_res;
// CHECK-NEXT:                 *_d_j += _d_res;
// CHECK-NEXT:             } else {
// CHECK-NEXT:                 if (clad::back(_cond1))
// CHECK-NEXT:                   case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                     ;
// CHECK-NEXT:                 else {
// CHECK-NEXT:                   case {{2U|2UL|2ULL}}:
// CHECK-NEXT:                     ;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         *_d_i += 2 * _d_res;
// CHECK-NEXT:                         *_d_j += 2 * _d_res;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:                 clad::pop(_cond1);
// CHECK-NEXT:             }
// CHECK-NEXT:             clad::pop(_cond0);
// CHECK-NEXT:         }
// CHECK-NEXT: }

double fn19(double* arr, int n) {
  double res = 0;
  for (int i=0; i<n; ++i) {
    double& ref = arr[i];
    res += ref;
  }
  return res;
}

// CHECK: void fn19_grad_0(double *arr, int n, double *_d_arr) {
// CHECK-NEXT:     int _d_n = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     clad::tape<double *> _t1 = {};
// CHECK-NEXT:     double *_d_ref = nullptr;
// CHECK-NEXT:     double *ref = {};
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < n; ++i) {
// CHECK-NEXT:         clad::push(_t1, _d_ref);
// CHECK-NEXT:         _d_ref = &_d_arr[i];
// CHECK-NEXT:         ref = &arr[i];
// CHECK-NEXT:         res += *ref;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (_t0 = n > 0 ? (unsigned {{int|long|long long}})n : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_res;
// CHECK-NEXT:             *_d_ref += _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:         _d_ref = clad::pop(_t1);
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f_loop_init_var(double lower, double upper) {
  double sum = 0;
  double num_points = 10000;
  double interval = (upper - lower) / num_points;
  for (double x = lower; x <= upper; x += interval) {
    sum += x * x * interval;
  }
  return sum;
}

// CHECK: void f_loop_init_var_grad(double lower, double upper, double *_d_lower, double *_d_upper) {
// CHECK-NEXT:     double _d_x = 0.;
// CHECK-NEXT:     double x = 0.;
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum = 0;
// CHECK-NEXT:     double _d_num_points = 0.;
// CHECK-NEXT:     double num_points = 10000;
// CHECK-NEXT:     double _d_interval = 0.;
// CHECK-NEXT:     double interval = (upper - lower) / num_points;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (x = lower; x <= upper; clad::push(_t1, x) , (x += interval)) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         sum += x * x * interval;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_sum += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         for (; _t0; _t0--) {
// CHECK-NEXT:             {
// CHECK-NEXT:                 x = clad::pop(_t1);
// CHECK-NEXT:                 _d_interval += _d_x;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 _d_x += _d_sum * interval * x;
// CHECK-NEXT:                 _d_x += x * _d_sum * interval;
// CHECK-NEXT:                 _d_interval += x * x * _d_sum;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         *_d_lower += _d_x;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_upper += _d_interval / num_points;
// CHECK-NEXT:         *_d_lower += -_d_interval / num_points;
// CHECK-NEXT:         double _r0 = _d_interval * -((upper - lower) / (num_points * num_points));
// CHECK-NEXT:         _d_num_points += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT: }
double fn20(double *arr, int n) {
  double res = 0;
  for (int i=0; i<n; ++i) {
    res += (arr[i] *= 5);
  }
  return res;
}

// CHECK: void fn20_grad_0(double *arr, int n, double *_d_arr) {
// CHECK-NEXT:     int _d_n = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < n; ++i) {
// CHECK-NEXT:         res += (arr[i] *= 5);
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (_t0 = n > 0 ? (unsigned {{int|long|long long}})n : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_res;
// CHECK-NEXT:             _d_arr[i] += _r_d0;
// CHECK-NEXT:             double _r_d1 = _d_arr[i];
// CHECK-NEXT:             _d_arr[i] = 0.;
// CHECK-NEXT:             _d_arr[i] += _r_d1 * 5;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn21(double x) {
  double res = 0;
  for (int i = 0; i < 5; ++i) {
    double arr[] = {1, x, 2};
    res += arr[0] + arr[1];
  }
  return res;
}


// CHECK: void fn21_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _d_arr[3] = {0};
// CHECK-NEXT:     double arr[3] = {0};
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 5; ++i) {
// CHECK-NEXT:         clad::move({1, x, 2}, arr);
// CHECK-NEXT:         res += arr[0] + arr[1];
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (_t0 = 5{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_res;
// CHECK-NEXT:             _d_arr[0] += _r_d0;
// CHECK-NEXT:             _d_arr[1] += _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_x += _d_arr[1];
// CHECK-NEXT:             clad::zero_init(_d_arr);
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn22(double param) {
   double out = 0.0;
   for (int i = 0; i < 1; i++) {
      double arr[] = {1.};
      out += arr[0] * param;
   }
   return out;
}


// CHECK: void fn22_grad(double param, double *_d_param) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _t1[1][1];
// CHECK-NEXT:     double _d_arr[1] = {0};
// CHECK-NEXT:     double arr[1] = {0};
// CHECK-NEXT:     double _d_out = 0.;
// CHECK-NEXT:     double out = 0.;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 1; i++) {
// CHECK-NEXT:         clad::move(arr, _t1[i]) , clad::move({1.}, arr);
// CHECK-NEXT:         out += arr[0] * param;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_out += 1;
// CHECK-NEXT:     for (_t0 = 1{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_out;
// CHECK-NEXT:             _d_arr[0] += _r_d0 * param;
// CHECK-NEXT:             *_d_param += arr[0] * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             clad::zero_init(_d_arr);
// CHECK-NEXT:             clad::move(_t1[i], arr);
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn23(double i, double j) {
    double res = 0;
    for (int c = 0; (res = i * j); ++c) {
        if (c == 1)
            break;
    }
    return res;
}

// CHECK: void fn23_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_c = 0;
// CHECK-NEXT:     int c = 0;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long}}> _t1 = {};
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (c = 0; (res = i * j); ++c) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         {
// CHECK-NEXT:             clad::push(_cond0, c == 1);
// CHECK-NEXT:             if (clad::back(_cond0)) {
// CHECK-NEXT:                 clad::push(_t1, {{1U|1UL|1ULL}});
// CHECK-NEXT:                 break;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         clad::push(_t1, {{2U|2UL|2ULL}});
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; ; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             if (!_t0 || (clad::back(_t1) != 1)) {
// CHECK-NEXT:                 *_d_i += _d_res * j;
// CHECK-NEXT:                 *_d_j += i * _d_res;
// CHECK-NEXT:                 _d_res = 0.;
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!_t0)
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:         switch (clad::pop(_t1)) {
// CHECK-NEXT:           case {{2U|2UL|2ULL}}:
// CHECK-NEXT:             ;
// CHECK-NEXT:             {
// CHECK-NEXT:                 if (clad::back(_cond0))
// CHECK-NEXT:                   case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                     ;
// CHECK-NEXT:                 clad::pop(_cond0);
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn24(double i, double j) {
  double res = 0;
  for (int c = 0; (res += i * j), c<3; ++c) {
    }
  return res;
}

// CHECK: void fn24_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_c = 0;
// CHECK-NEXT:     int c = 0;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (c = 0; (res += i * j) , c < 3; ++c) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (;; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 _d_res += 0;
// CHECK-NEXT:                 *_d_i += _d_res * j;
// CHECK-NEXT:                 *_d_j += i * _d_res;
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!_t0)
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn25(double i, double j) {
  double res = 0;
  for (int c = 0; (res += i * j), c<3; ++c) {
      if (c == 1) {
        res = 8 * i * j;
        break;
      }
    }
  return res;
}

// CHECK: void fn25_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_c = 0;
// CHECK-NEXT:     int c = 0;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long}}> _t1 = {};
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (c = 0; (res += i * j) , c < 3; ++c) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         {
// CHECK-NEXT:             clad::push(_cond0, c == 1);
// CHECK-NEXT:             if (clad::back(_cond0)) {
// CHECK-NEXT:                 res = 8 * i * j;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::push(_t1, {{1U|1UL|1ULL}});
// CHECK-NEXT:                     break;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         clad::push(_t1, {{2U|2UL|2ULL}});
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; ; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             if (!_t0 || (clad::back(_t1) != 1)) {
// CHECK-NEXT:                 _d_res += 0;
// CHECK-NEXT:                 *_d_i += _d_res * j;
// CHECK-NEXT:                 *_d_j += i * _d_res;
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!_t0)
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:         switch (clad::pop(_t1)) {
// CHECK-NEXT:           case {{2U|2UL|2ULL}}:
// CHECK-NEXT:             ;
// CHECK-NEXT:             {
// CHECK-NEXT:                 if (clad::back(_cond0)) {
// CHECK-NEXT:                   case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                     ;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         *_d_i += 8 * _d_res * j;
// CHECK-NEXT:                         *_d_j += 8 * i * _d_res;
// CHECK-NEXT:                         _d_res = 0.;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:                 clad::pop(_cond0);
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn26(double i, double j) {
  double res = 0;
  for (int c = 0; (res += i * j); ++c, res=7*i*j) {
        if(c == 0)
          break;
    }
  return res;
}

// CHECK: void fn26_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_c = 0;
// CHECK-NEXT:     int c = 0;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long}}> _t1 = {};
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (c = 0; (res += i * j); ++c , res = 7 * i * j) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         {
// CHECK-NEXT:             clad::push(_cond0, c == 0);
// CHECK-NEXT:             if (clad::back(_cond0)) {
// CHECK-NEXT:                 clad::push(_t1, {{1U|1UL|1ULL}});
// CHECK-NEXT:                 break;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         clad::push(_t1, {{2U|2UL|2ULL}});
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; ; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             if (!_t0 || (_t0 != _numRevIterations0 || (clad::back(_t1) != 1))) {
// CHECK-NEXT:                 *_d_i += _d_res * j;
// CHECK-NEXT:                 *_d_j += i * _d_res;
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!_t0)
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:         if (_t0 != _numRevIterations0 || (clad::back(_t1) != 1)) {
// CHECK-NEXT:             *_d_i += 7 * _d_res * j;
// CHECK-NEXT:             *_d_j += 7 * i * _d_res;
// CHECK-NEXT:             _d_res = 0.;
// CHECK-NEXT:             _d_c += 0;
// CHECK-NEXT:         }
// CHECK-NEXT:         switch (clad::pop(_t1)) {
// CHECK-NEXT:           case {{2U|2UL|2ULL}}:
// CHECK-NEXT:             ;
// CHECK-NEXT:             {
// CHECK-NEXT:                 if (clad::back(_cond0))
// CHECK-NEXT:                   case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                     ;
// CHECK-NEXT:                 clad::pop(_cond0);
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn27(double i, double j) {
  double res = 0;
  for (int c = 0; (res += i * j); ++c) {
        if(c == 2)
          break;

        res = c * i * j;
    }
  return res;
}

// CHECK: void fn27_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_c = 0;
// CHECK-NEXT:     int c = 0;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (c = 0; (res += i * j); ++c) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         {
// CHECK-NEXT:             clad::push(_cond0, c == 2);
// CHECK-NEXT:             if (clad::back(_cond0)) {
// CHECK-NEXT:                 clad::push(_t1, {{1U|1UL|1ULL}});
// CHECK-NEXT:                 break;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         res = c * i * j;
// CHECK-NEXT:         clad::push(_t1, {{2U|2UL|2ULL}});
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; ; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             if (!_t0 || (_t0 != _numRevIterations0 || (clad::back(_t1) != 1))) {
// CHECK-NEXT:                 *_d_i += _d_res * j;
// CHECK-NEXT:                 *_d_j += i * _d_res;
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!_t0)
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:         if (_t0 != _numRevIterations0 || (clad::back(_t1) != 1))
// CHECK-NEXT:          --c;
// CHECK-NEXT:         switch (clad::pop(_t1)) {
// CHECK-NEXT:           case {{2U|2UL|2ULL}}:
// CHECK-NEXT:             ;
// CHECK-NEXT:             if (!clad::back(_cond0)) {
// CHECK-NEXT:                 _d_c += _d_res * j * i;
// CHECK-NEXT:                 *_d_i += c * _d_res * j;
// CHECK-NEXT:                 *_d_j += c * i * _d_res;
// CHECK-NEXT:                 _d_res = 0.;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 if (clad::back(_cond0))
// CHECK-NEXT:                   case {{1U|1UL|1ULL}}:
// CHECK-NEXT:                     ;
// CHECK-NEXT:                 clad::pop(_cond0);
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn28(double i, double j) {
  double res = 0;
  for (int c = 0; (res = i * j), c < 2; ++c) {
        res = 3 * i * j;
    }
  return res;
}

// CHECK: void fn28_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_c = 0;
// CHECK-NEXT:     int c = 0;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (c = 0; (res = i * j) , c < 2; ++c) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         res = 3 * i * j;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (;; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 _d_res += 0;
// CHECK-NEXT:                 *_d_i += _d_res * j;
// CHECK-NEXT:                 *_d_j += i * _d_res;
// CHECK-NEXT:                 _d_res = 0.;
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!_t0)
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_i += 3 * _d_res * j;
// CHECK-NEXT:             *_d_j += 3 * i * _d_res;
// CHECK-NEXT:             _d_res = 0.;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn29(double i, double j) {
  double res = 0;
  for (int c = 0; res = i * j, c<1; ++c, res=3*i*j) {}
  return res;
}

// CHECK: void fn29_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_c = 0;
// CHECK-NEXT:     int c = 0;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (c = 0; res = i * j , c < 1; ++c , res = 3 * i * j) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (;; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 _d_res += 0;
// CHECK-NEXT:                 *_d_i += _d_res * j;
// CHECK-NEXT:                 *_d_j += i * _d_res;
// CHECK-NEXT:                 _d_res = 0.;
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!_t0)
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_i += 3 * _d_res * j;
// CHECK-NEXT:             *_d_j += 3 * i * _d_res;
// CHECK-NEXT:             _d_res = 0.;
// CHECK-NEXT:             _d_c += 0;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn30(double i, double j) {
    double res = 0;
    for (int c = 0; (c==0) && (res=i*j); ++c) {}
    return res;
}

// CHECK: void fn30_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     int _d_c = 0;
// CHECK-NEXT:     int c = 0;
// CHECK-NEXT:     bool _cond0;
// CHECK-NEXT:     double _d_cond0;
// CHECK-NEXT:     _d_cond0 = 0.;
// CHECK-NEXT:     clad::tape<bool> _cond1 = {};
// CHECK-NEXT:     clad::tape<bool> _cond2 = {};
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (c = 0; ; ++c) {
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::push(_cond1, (c == 0));
// CHECK-NEXT:                     if (clad::back(_cond1))
// CHECK-NEXT:                         _cond0 = (res = i * j);
// CHECK-NEXT:                 }
// CHECK-NEXT:                 clad::push(_cond2, clad::back(_cond1) && _cond0);
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!clad::back(_cond2))
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     for (;; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 {
// CHECK-NEXT:                     if (clad::back(_cond1)) {
// CHECK-NEXT:                         _d_res += _d_cond0;
// CHECK-NEXT:                         *_d_i += _d_res * j;
// CHECK-NEXT:                         *_d_j += i * _d_res;
// CHECK-NEXT:                         _d_res = 0.;
// CHECK-NEXT:                         _d_cond0 = 0.;
// CHECK-NEXT:                     }
// CHECK-NEXT:                     clad::pop(_cond1);
// CHECK-NEXT:                 }
// CHECK-NEXT:                 clad::pop(_cond2);
// CHECK-NEXT:             }
// CHECK-NEXT:             if (!_t0)
// CHECK-NEXT:                 break;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn31(double i, double j) {
  double res = 0;
  for (int c = 0; (res = i * j), (res=2*i*j), c < 3; ++c) {}
  return res;
}

//CHECK:void fn31_grad(double i, double j, double *_d_i, double *_d_j) {
//CHECK-NEXT:    int _d_c = 0;
//CHECK-NEXT:    int c = 0;
//CHECK-NEXT:    double _d_res = 0.;
//CHECK-NEXT:    double res = 0;
//CHECK-NEXT:    unsigned {{int|long|long long}} _t0 = 0;
//CHECK-NEXT:    for (c = 0; (res = i * j) , (res = 2 * i * j) , c < 3; ++c) {
//CHECK-NEXT:        _t0++;
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_res += 1;
//CHECK-NEXT:    for (;; _t0--) {
//CHECK-NEXT:        {
//CHECK-NEXT:            {
//CHECK-NEXT:                _d_res += 0;
//CHECK-NEXT:                *_d_i += 2 * _d_res * j;
//CHECK-NEXT:                *_d_j += 2 * i * _d_res;
//CHECK-NEXT:                _d_res = 0.;
//CHECK-NEXT:                _d_res += 0;
//CHECK-NEXT:                *_d_i += _d_res * j;
//CHECK-NEXT:                *_d_j += i * _d_res;
//CHECK-NEXT:                _d_res = 0.;
//CHECK-NEXT:            }
//CHECK-NEXT:            if (!_t0)
//CHECK-NEXT:                break;
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:}

double fn32(double i, double j) {
  double res = 0;
  for (int c = 0; (res += i * j); ++c) {
    for (int d = 0; (res += i* j); ++d) {
        if (d == 1) {
          res += i*j;
          break;
        }
    }
    if (c == 1) {
      res += i * j;
      break;
    }
  }
  return res;
}

//CHECK:void fn32_grad(double i, double j, double *_d_i, double *_d_j) {
//CHECK-NEXT:    int _d_c = 0;
//CHECK-NEXT:    int c = 0;
//CHECK-NEXT:    clad::tape<unsigned {{int|long|long long}}> _t1 = {};
//CHECK-NEXT:    int _d_d = 0;
//CHECK-NEXT:    int d = 0;
//CHECK-NEXT:    clad::tape<bool> _cond0 = {};
//CHECK-NEXT:    clad::tape<unsigned {{int|long|long long}}> _t2 = {};
//CHECK-NEXT:    clad::tape<bool> _cond1 = {};
//CHECK-NEXT:    clad::tape<unsigned {{int|long}}> _t3 = {};
//CHECK-NEXT:    double _d_res = 0.;
//CHECK-NEXT:    double res = 0;
//CHECK-NEXT:    unsigned {{int|long|long long}} _t0 = 0;
//CHECK-NEXT:    for (c = 0; (res += i * j); ++c) {
//CHECK-NEXT:        _t0++;
//CHECK-NEXT:        clad::push(_t1, 0);
//CHECK-NEXT:        for (d = 0; (res += i * j); ++d) {
//CHECK-NEXT:            clad::back(_t1)++;
//CHECK-NEXT:            {
//CHECK-NEXT:                clad::push(_cond0, d == 1);
//CHECK-NEXT:                if (clad::back(_cond0)) {
//CHECK-NEXT:                    res += i * j;
//CHECK-NEXT:                    {
//CHECK-NEXT:                        clad::push(_t2, {{1U|1UL|1ULL}});
//CHECK-NEXT:                        break;
//CHECK-NEXT:                    }
//CHECK-NEXT:                }
//CHECK-NEXT:            }
//CHECK-NEXT:            clad::push(_t2, {{2U|2UL|2ULL}});
//CHECK-NEXT:        }
//CHECK-NEXT:        {
//CHECK-NEXT:            clad::push(_cond1, c == 1);
//CHECK-NEXT:            if (clad::back(_cond1)) {
//CHECK-NEXT:                res += i * j;
//CHECK-NEXT:                {
//CHECK-NEXT:                    clad::push(_t3, {{1U|1UL|1ULL}});
//CHECK-NEXT:                    break;
//CHECK-NEXT:                }
//CHECK-NEXT:            }
//CHECK-NEXT:        }
//CHECK-NEXT:        clad::push(_t3, {{2U|2UL|2ULL}});
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_res += 1;
//CHECK-NEXT:    for (unsigned {{int|long|long long}} _numRevIterations1 = _t0; ; _t0--) {
//CHECK-NEXT:        {
//CHECK-NEXT:            if (!_t0 || (clad::back(_t3) != 1)) {
//CHECK-NEXT:                *_d_i += _d_res * j;
//CHECK-NEXT:                *_d_j += i * _d_res;
//CHECK-NEXT:            }
//CHECK-NEXT:            if (!_t0)
//CHECK-NEXT:                break;
//CHECK-NEXT:        }
//CHECK-NEXT:        switch (clad::pop(_t3)) {
//CHECK-NEXT:          case {{2U|2UL|2ULL}}:
//CHECK-NEXT:            ;
//CHECK-NEXT:            {
//CHECK-NEXT:                if (clad::back(_cond1)) {
//CHECK-NEXT:                  case {{1U|1UL|1ULL}}:
//CHECK-NEXT:                    ;
//CHECK-NEXT:                    {
//CHECK-NEXT:                        *_d_i += _d_res * j;
//CHECK-NEXT:                        *_d_j += i * _d_res;
//CHECK-NEXT:                    }
//CHECK-NEXT:                }
//CHECK-NEXT:                clad::pop(_cond1);
//CHECK-NEXT:            }
//CHECK-NEXT:            {
//CHECK-NEXT:                for (unsigned {{int|long|long long}} _numRevIterations0 = clad::back(_t1); ; clad::back(_t1)--) {
//CHECK-NEXT:                    {
//CHECK-NEXT:                        if (!clad::back(_t1) || (clad::back(_t2) != 1)) {
//CHECK-NEXT:                            *_d_i += _d_res * j;
//CHECK-NEXT:                            *_d_j += i * _d_res;
//CHECK-NEXT:                        }
//CHECK-NEXT:                        if (!clad::back(_t1))
//CHECK-NEXT:                            break;
//CHECK-NEXT:                    }
//CHECK-NEXT:                    switch (clad::pop(_t2)) {
//CHECK-NEXT:                      case {{2U|2UL|2ULL}}:
//CHECK-NEXT:                        ;
//CHECK-NEXT:                        {
//CHECK-NEXT:                            if (clad::back(_cond0)) {
//CHECK-NEXT:                              case {{1U|1UL|1ULL}}:
//CHECK-NEXT:                                ;
//CHECK-NEXT:                                {
//CHECK-NEXT:                                    *_d_i += _d_res * j;
//CHECK-NEXT:                                    *_d_j += i * _d_res;
//CHECK-NEXT:                                }
//CHECK-NEXT:                            }
//CHECK-NEXT:                            clad::pop(_cond0);
//CHECK-NEXT:                        }
//CHECK-NEXT:                    }
//CHECK-NEXT:                }
//CHECK-NEXT:                _d_d = 0;
//CHECK-NEXT:                clad::pop(_t1);
//CHECK-NEXT:            }
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:}

double fn33(double i, double j) {
  double res = 0;
  for (int c = 0; (res=i*j); ++c) {
    if ( (res +=i*j) && (c == 1)) {
      break;
    }
    if ((c == 0) && (res+=i*j)) {
      break;
    }
  }
  return res;
}

//CHECK: void fn33_grad(double i, double j, double *_d_i, double *_d_j) {
//CHECK-NEXT:    int _d_c = 0;
//CHECK-NEXT:    int c = 0;
//CHECK-NEXT:    bool _cond0;
//CHECK-NEXT:    double _d_cond0;
//CHECK-NEXT:    _d_cond0 = 0.;
//CHECK-NEXT:    clad::tape<bool> _cond1 = {};
//CHECK-NEXT:    clad::tape<bool> _cond2 = {};
//CHECK-NEXT:    clad::tape<unsigned {{int|long|long long}}> _t1 = {};
//CHECK-NEXT:    bool _cond3;
//CHECK-NEXT:    double _d_cond3;
//CHECK-NEXT:    _d_cond3 = 0.;
//CHECK-NEXT:    clad::tape<bool> _cond4 = {};
//CHECK-NEXT:    clad::tape<bool> _cond5 = {};
//CHECK-NEXT:    double _d_res = 0.;
//CHECK-NEXT:    double res = 0;
//CHECK-NEXT:    unsigned {{int|long|long long}} _t0 = 0;
//CHECK-NEXT:    for (c = 0; (res = i * j); ++c) {
//CHECK-NEXT:        _t0++;
//CHECK-NEXT:        {
//CHECK-NEXT:            {
//CHECK-NEXT:                clad::push(_cond1, (res += i * j));
//CHECK-NEXT:                if (clad::back(_cond1))
//CHECK-NEXT:                    _cond0 = (c == 1);
//CHECK-NEXT:            }
//CHECK-NEXT:            clad::push(_cond2, clad::back(_cond1) && _cond0);
//CHECK-NEXT:            if (clad::back(_cond2)) {
//CHECK-NEXT:                {
//CHECK-NEXT:                    clad::push(_t1, {{1U|1UL|1ULL}});
//CHECK-NEXT:                    break;
//CHECK-NEXT:                }
//CHECK-NEXT:            }
//CHECK-NEXT:        }
//CHECK-NEXT:        {
//CHECK-NEXT:            {
//CHECK-NEXT:                clad::push(_cond4, (c == 0));
//CHECK-NEXT:                if (clad::back(_cond4))
//CHECK-NEXT:                    _cond3 = (res += i * j);
//CHECK-NEXT:            }
//CHECK-NEXT:            clad::push(_cond5, clad::back(_cond4) && _cond3);
//CHECK-NEXT:            if (clad::back(_cond5)) {
//CHECK-NEXT:                {
//CHECK-NEXT:                    clad::push(_t1, {{2U|2UL|2ULL}});
//CHECK-NEXT:                    break;
//CHECK-NEXT:                }
//CHECK-NEXT:            }
//CHECK-NEXT:        }
//CHECK-NEXT:        clad::push(_t1, {{3U|3UL|3ULL}});
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_res += 1;
//CHECK-NEXT:    for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; ; _t0--) {
//CHECK-NEXT:        {
//CHECK-NEXT:            if (!_t0 || (clad::back(_t1) != 1 && clad::back(_t1) != 2)) {
//CHECK-NEXT:                *_d_i += _d_res * j;
//CHECK-NEXT:                *_d_j += i * _d_res;
//CHECK-NEXT:                _d_res = 0.;
//CHECK-NEXT:            }
//CHECK-NEXT:            if (!_t0)
//CHECK-NEXT:                break;
//CHECK-NEXT:        }
//CHECK-NEXT:        switch (clad::pop(_t1)) {
//CHECK-NEXT:          case {{3U|3UL|3ULL}}:
//CHECK-NEXT:            ;
//CHECK-NEXT:            if (!clad::back(_cond2)) {
//CHECK-NEXT:                if (clad::back(_cond5)) {
//CHECK-NEXT:                  case {{2U|2UL|2ULL}}:
//CHECK-NEXT:                    ;
//CHECK-NEXT:                }
//CHECK-NEXT:                {
//CHECK-NEXT:                    {
//CHECK-NEXT:                        if (clad::back(_cond4)) {
//CHECK-NEXT:                            _d_res += _d_cond3;
//CHECK-NEXT:                            *_d_i += _d_res * j;
//CHECK-NEXT:                            *_d_j += i * _d_res;
//CHECK-NEXT:                            _d_cond3 = 0.;
//CHECK-NEXT:                        }
//CHECK-NEXT:                        clad::pop(_cond4);
//CHECK-NEXT:                    }
//CHECK-NEXT:                    clad::pop(_cond5);
//CHECK-NEXT:                }
//CHECK-NEXT:            }
//CHECK-NEXT:            {
//CHECK-NEXT:                if (clad::back(_cond2)) {
//CHECK-NEXT:                  case {{1U|1UL|1ULL}}:
//CHECK-NEXT:                    ;
//CHECK-NEXT:                }
//CHECK-NEXT:                {
//CHECK-NEXT:                    {
//CHECK-NEXT:                        if (clad::back(_cond1))
//CHECK-NEXT:                            _d_cond0 = 0.;
//CHECK-NEXT:                        clad::pop(_cond1);
//CHECK-NEXT:                        {
//CHECK-NEXT:                            *_d_i += _d_res * j;
//CHECK-NEXT:                            *_d_j += i * _d_res;
//CHECK-NEXT:                        }
//CHECK-NEXT:                    }
//CHECK-NEXT:                    clad::pop(_cond2);
//CHECK-NEXT:                }
//CHECK-NEXT:            }
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:}

double fn34(double x, double y){
  double r = 0;
  double a[] = {y, x*y, x*x + y};
  for(auto& i: a){
    r+=i*i;
  }
  return r;
}

//CHECK: void fn34_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double *_d_begin1;
//CHECK-NEXT:     clad::tape<double *> _t1 = {};
//CHECK-NEXT:     clad::tape<double *> _t2 = {};
//CHECK-NEXT:     double *_d_i = nullptr;
//CHECK-NEXT:     double *i = nullptr;
//CHECK-NEXT:     double _d_r = 0.;
//CHECK-NEXT:     double r = 0;
//CHECK-NEXT:     double _d_a[3] = {0};
//CHECK-NEXT:     double a[3] = {y, x * y, x * x + y};
//CHECK-NEXT:     unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:     double (&__range1)[3] = a;
//CHECK-NEXT:     double (&_d_range1)[3] = _d_a;
//CHECK-NEXT:     double *__begin1 = __range1;
//CHECK-NEXT:     _d_begin1 = _d_range1;
//CHECK-NEXT:     double *__end1 = __range1 + {{3|3L}};
//CHECK-NEXT:     for (; __begin1 != __end1; ++__begin1 , ++_d_begin1) {
//CHECK-NEXT:         {
//CHECK-NEXT:             _d_i = _d_begin1;
//CHECK-NEXT:             i = __begin1;
//CHECK-NEXT:             clad::push(_t1, i);
//CHECK-NEXT:             clad::push(_t2, _d_i);
//CHECK-NEXT:         }
//CHECK-NEXT:         _t0++;
//CHECK-NEXT:         r += *i * *i;
//CHECK-NEXT:         }
//CHECK-NEXT:     _d_r += 1;
//CHECK-NEXT:     for (; _t0; _t0--) {
//CHECK-NEXT:         {
//CHECK-NEXT:         {
//CHECK-NEXT:                 _d_begin1--;
//CHECK-NEXT:                 i = clad::pop(_t1);
//CHECK-NEXT:                 _d_i = clad::pop(_t2);
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:                 double _r_d0 = _d_r;
//CHECK-NEXT:                 *_d_i += _r_d0 * *i;
//CHECK-NEXT:                 *_d_i += *i * _r_d0;
//CHECK-NEXT:         }
//CHECK-NEXT:         }
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:         *_d_y += _d_a[0];
//CHECK-NEXT:         *_d_x += _d_a[1] * y;
//CHECK-NEXT:         *_d_y += x * _d_a[1];
//CHECK-NEXT:         *_d_x += _d_a[2] * x;
//CHECK-NEXT:         *_d_x += x * _d_a[2];
//CHECK-NEXT:         *_d_y += _d_a[2];
//CHECK-NEXT:         }
//CHECK-NEXT:         }

double fn35(double x, double y){
  double r = 0;
  double a[] = {x, x*y, 0};
  for(auto& i: a){
    for(auto& j:a){
      if(r<=x*x){
        r+=i*j;
      }else if(r>x*x){
        break;
      }
    }
  }
  return r;
}

// CHECK: void fn35_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     double *_d_begin1;
// CHECK-NEXT:     clad::tape<unsigned {{int|long}}> _t1 = {};
// CHECK-NEXT:     double *_d_begin2 = nullptr;
// CHECK-NEXT:     clad::tape<double *> _t2 = {};
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<bool> _cond1 = {};
// CHECK-NEXT:     clad::tape<unsigned {{int|long}}> _t3 = {};
// CHECK-NEXT:     clad::tape<double *> _t4 = {};
// CHECK-NEXT:     clad::tape<double *> _t5 = {};
// CHECK-NEXT:         double *_d_j = nullptr;
// CHECK-NEXT:         double *j = nullptr;
// CHECK-NEXT:     clad::tape<double *> _t6 = {};
// CHECK-NEXT:     clad::tape<double *> _t7 = {};
// CHECK-NEXT:     double *_d_i = nullptr;
// CHECK-NEXT:     double *i = nullptr;
// CHECK-NEXT:     double _d_r = 0.;
// CHECK-NEXT:     double r = 0;
// CHECK-NEXT:     double _d_a[3] = {0};
// CHECK-NEXT:     double a[3] = {x, x * y, 0};
// CHECK-NEXT:     unsigned {{int|long}} _t0 = 0;
// CHECK-NEXT:     double (&__range1)[3] = a;
// CHECK-NEXT:     double (&_d_range1)[3] = _d_a;
// CHECK-NEXT:     double *__begin1 = __range1;
// CHECK-NEXT:     _d_begin1 = _d_range1;
// CHECK-NEXT:     double *__end1 = __range1 + {{3|3L}};
// CHECK-NEXT:     for (; __begin1 != __end1; ++__begin1 , ++_d_begin1) {
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_i = _d_begin1;
// CHECK-NEXT:             i = __begin1;
// CHECK-NEXT:             clad::push(_t6, i);
// CHECK-NEXT:             clad::push(_t7, _d_i);
// CHECK-NEXT:         }
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         clad::push(_t1, 0);
// CHECK-NEXT:         double (&__range2)[3] = a;
// CHECK-NEXT:         double (&_d_range2)[3] = _d_a;
// CHECK-NEXT:         double *__begin2 = __range2;
// CHECK-NEXT:         clad::push(_t2, _d_begin2);
// CHECK-NEXT:         _d_begin2 = _d_range2;
// CHECK-NEXT:         double *__end2 = __range2 + {{3|3L}};
// CHECK-NEXT:         for (; __begin2 != __end2; ++__begin2 , ++_d_begin2) {
// CHECK-NEXT:         {
// CHECK-NEXT:                 _d_j = _d_begin2;
// CHECK-NEXT:                 j = __begin2;
// CHECK-NEXT:                 clad::push(_t4, j);
// CHECK-NEXT:                 clad::push(_t5, _d_j);
// CHECK-NEXT:         }
// CHECK-NEXT:             clad::back(_t1)++;
// CHECK-NEXT:         {
// CHECK-NEXT:                 clad::push(_cond0, r <= x * x);
// CHECK-NEXT:                 if (clad::back(_cond0)) {
// CHECK-NEXT:                     r += *i * *j;
// CHECK-NEXT:                 } else {
// CHECK-NEXT:                     clad::push(_cond1, r > x * x);
// CHECK-NEXT:                     if (clad::back(_cond1)) {
// CHECK-NEXT:         {
// CHECK-NEXT:                             clad::push(_t3, {{1U|1UL}});
// CHECK-NEXT:                             ++_d_begin2;
// CHECK-NEXT:                             break;
// CHECK-NEXT:         }
// CHECK-NEXT:         }
// CHECK-NEXT:         }
// CHECK-NEXT:         }
// CHECK-NEXT:             clad::push(_t3, {{2U|2UL}});
// CHECK-NEXT:         }
// CHECK-NEXT:         }
// CHECK-NEXT:     _d_r += 1;
// CHECK-NEXT:     for (; _t0; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:         {
// CHECK-NEXT:                 _d_begin1--;
// CHECK-NEXT:                 i = clad::pop(_t6);
// CHECK-NEXT:                 _d_i = clad::pop(_t7);
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:                 for (; clad::back(_t1); clad::back(_t1)--) {
// CHECK-NEXT:         {
// CHECK-NEXT:         {
// CHECK-NEXT:                             _d_begin2--;
// CHECK-NEXT:                             j = clad::pop(_t4);
// CHECK-NEXT:                             _d_j = clad::pop(_t5);
// CHECK-NEXT:         }
// CHECK-NEXT:                         switch (clad::pop(_t3)) {
// CHECK-NEXT:                           case {{2U|2UL}}:
// CHECK-NEXT:                             ;
// CHECK-NEXT:         {
// CHECK-NEXT:                 if (clad::back(_cond0)) {
// CHECK-NEXT:         {
// CHECK-NEXT:                                         double _r_d0 = _d_r;
// CHECK-NEXT:                                         *_d_i += _r_d0 * *j;
// CHECK-NEXT:                                         *_d_j += *i * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:                 } else {
// CHECK-NEXT:                     if (clad::back(_cond1)) {
// CHECK-NEXT:                                       case {{1U|1UL}}:
// CHECK-NEXT:                             ;
// CHECK-NEXT:         }
// CHECK-NEXT:                                     clad::pop(_cond1);
// CHECK-NEXT:         }
// CHECK-NEXT:                                 clad::pop(_cond0);
// CHECK-NEXT:         }
// CHECK-NEXT:         }
// CHECK-NEXT:         }
// CHECK-NEXT:         }
// CHECK-NEXT:                 _d_begin2 = clad::pop(_t2);
// CHECK-NEXT:                 clad::pop(_t1);
// CHECK-NEXT:         }
// CHECK-NEXT:         }
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_x += _d_a[1] * y;
// CHECK-NEXT:         *_d_y += x * _d_a[1];
// CHECK-NEXT:         }
// CHECK-NEXT:         }

double fn36(double x, double y){
  double a[] = {1, 2, 3};
  double sum = 0;
  for(auto i: a){
    if(sum > x){
      continue;
    }else if(1){
      sum += sin(i)*x;
    }
  }
  return sum;
}

//CHECK: void fn36_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double *_d_begin1;
//CHECK-NEXT:     clad::tape<bool> _cond0 = {};
//CHECK-NEXT:     clad::tape<unsigned {{int|long|long long}}> _t1 = {};
//CHECK-NEXT:     clad::tape<double> _t2 = {};
//CHECK-NEXT:     clad::tape<double> _t3 = {};
//CHECK-NEXT:     clad::tape<double> _t4 = {};
//CHECK-NEXT:     double _d_i = 0.;
//CHECK-NEXT:     double i = 0.;
//CHECK-NEXT:     double _d_a[3] = {0};
//CHECK-NEXT:     double a[3] = {1, 2, 3};
//CHECK-NEXT:     double _d_sum = 0.;
//CHECK-NEXT:     double sum = 0;
//CHECK-NEXT:     unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:     double (&__range1)[3] = a;
//CHECK-NEXT:     double (&_d_range1)[3] = _d_a;
//CHECK-NEXT:     double *__begin1 = __range1;
//CHECK-NEXT:     _d_begin1 = _d_range1;
//CHECK-NEXT:     double *__end1 = __range1 + {{3|3L}};
//CHECK-NEXT:     for (; __begin1 != __end1; ++__begin1 , ++_d_begin1) {
//CHECK-NEXT:         {
//CHECK-NEXT:             _d_i = *_d_begin1;
//CHECK-NEXT:             i = *__begin1;
//CHECK-NEXT:             clad::push(_t3, i);
//CHECK-NEXT:             clad::push(_t4, _d_i);
//CHECK-NEXT:         }
//CHECK-NEXT:         _t0++;
//CHECK-NEXT:         {
//CHECK-NEXT:             clad::push(_cond0, sum > x);
//CHECK-NEXT:             if (clad::back(_cond0)) {
//CHECK-NEXT:         {
//CHECK-NEXT:                     clad::push(_t1, {{1U|1UL|1ULL}});
//CHECK-NEXT:                     continue;
//CHECK-NEXT:         }
//CHECK-NEXT:             } else if (1) {
//CHECK-NEXT:                 clad::push(_t2, sin(i));
//CHECK-NEXT:                 sum += clad::back(_t2) * x;
//CHECK-NEXT:         }
//CHECK-NEXT:         }
//CHECK-NEXT:         clad::push(_t1, {{2U|2UL|2ULL}});
//CHECK-NEXT:         }
//CHECK-NEXT:     _d_sum += 1;
//CHECK-NEXT:     for (; _t0; _t0--) {
//CHECK-NEXT:         {
//CHECK-NEXT:         {
//CHECK-NEXT:                 _d_begin1--;
//CHECK-NEXT:                 i = clad::pop(_t3);
//CHECK-NEXT:                 _d_i = clad::pop(_t4);
//CHECK-NEXT:         }
//CHECK-NEXT:             switch (clad::pop(_t1)) {
//CHECK-NEXT:               case {{2U|2UL|2ULL}}:
//CHECK-NEXT:                 ;
//CHECK-NEXT:         {
//CHECK-NEXT:             if (clad::back(_cond0)) {
//CHECK-NEXT:                       case {{1U|1UL|1ULL}}:
//CHECK-NEXT:                 ;
//CHECK-NEXT:             } else if (1) {
//CHECK-NEXT:         {
//CHECK-NEXT:                             double _r0 = 0.;
//CHECK-NEXT:                             _r0 += _d_sum * x * clad::custom_derivatives::std::sin_pushforward(i, 1.).pushforward;
//CHECK-NEXT:                             _d_i += _r0;
//CHECK-NEXT:                             *_d_x += clad::back(_t2) * _d_sum;
//CHECK-NEXT:                             clad::pop(_t2);
//CHECK-NEXT:         }
//CHECK-NEXT:         }
//CHECK-NEXT:                     clad::pop(_cond0);
//CHECK-NEXT:         }
//CHECK-NEXT:         }
//CHECK-NEXT:         }
//CHECK-NEXT:         *_d_begin1 += _d_i;
//CHECK-NEXT:         }
//CHECK-NEXT:         }

double fn37(double x, double y) {
  double range[] = {x, 4., y};
  double sum = 0;
  for (auto elem: range)
    sum += elem;
  return sum;
}

//CHECK: void fn37_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double *_d_begin1;
//CHECK-NEXT:     clad::tape<double> _t1 = {};
//CHECK-NEXT:     clad::tape<double> _t2 = {};
//CHECK-NEXT:     double _d_elem = 0.;
//CHECK-NEXT:     double elem = 0.;
//CHECK-NEXT:     double _d_range[3] = {0};
//CHECK-NEXT:     double range[3] = {x, 4., y};
//CHECK-NEXT:     double _d_sum = 0.;
//CHECK-NEXT:     double sum = 0;
//CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
//CHECK-NEXT:     double (&__range1)[3] = range;
//CHECK-NEXT:     double (&_d_range1)[3] = _d_range;
//CHECK-NEXT:     double *__begin1 = __range1;
//CHECK-NEXT:     _d_begin1 = _d_range1;
//CHECK-NEXT:     double *__end1 = __range1 + {{3|3L}};
//CHECK-NEXT:     for (; __begin1 != __end1; ++__begin1 , ++_d_begin1) {
//CHECK-NEXT:         {
//CHECK-NEXT:             _d_elem = *_d_begin1;
//CHECK-NEXT:             elem = *__begin1;
//CHECK-NEXT:             clad::push(_t1, elem);
//CHECK-NEXT:             clad::push(_t2, _d_elem);
//CHECK-NEXT:         }
//CHECK-NEXT:         _t0++;
//CHECK-NEXT:         sum += elem;
//CHECK-NEXT:         }
//CHECK-NEXT:     _d_sum += 1;
//CHECK-NEXT:     for (; _t0; _t0--) {
//CHECK-NEXT:         {
//CHECK-NEXT:         {
//CHECK-NEXT:                 _d_begin1--;
//CHECK-NEXT:                 elem = clad::pop(_t1);
//CHECK-NEXT:                 _d_elem = clad::pop(_t2);
//CHECK-NEXT:         }
//CHECK-NEXT:             _d_elem += _d_sum;
//CHECK-NEXT:         }
//CHECK-NEXT:         *_d_begin1 += _d_elem;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:         *_d_x += _d_range[0];
//CHECK-NEXT:         *_d_y += _d_range[2];
//CHECK-NEXT:         }
//CHECK-NEXT:         }

double fn38(double x, double y) {
  double sum = 0;
  if (x > 0) {
    auto&& range = {1., x, 2., y, 3.};
    for (auto elem : range)
      sum += elem;
  }
  return sum;
}

//CHECK: void fn38_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     bool _cond0;
//CHECK-NEXT:     clad::array<double> _d_range = {{5U|5UL}};
//CHECK-NEXT:     clad::array<double> range = {};
//CHECK-NEXT:     unsigned {{int|long}} _t0;
//CHECK-NEXT:     double *_d_begin2;
//CHECK-NEXT:     clad::tape<double> _t1 = {};
//CHECK-NEXT:     clad::tape<double> _t2 = {};
//CHECK-NEXT:             double _d_elem = 0.;
//CHECK-NEXT:             double elem = 0.;
//CHECK-NEXT:     double _d_sum = 0.;
//CHECK-NEXT:     double sum = 0;
//CHECK-NEXT:     {
//CHECK-NEXT:         _cond0 = x > 0;
//CHECK-NEXT:         if (_cond0) {
//CHECK-NEXT:             range = {1., x, 2., y, 3.};
//CHECK-NEXT:             _t0 = 0;
//CHECK-NEXT:             clad::array<double> &__range2 = range;
//CHECK-NEXT:             clad::array<double> &_d_range2 = _d_range;
//CHECK-NEXT:             {{const double *\*|const_iterator }}__begin2 = std::begin(__range2);
//CHECK-NEXT:             _d_begin2 = std::begin(_d_range2);
//CHECK-NEXT:             {{const double *\*|const_iterator }}__end2 = std::end(__range2);
//CHECK-NEXT:             for (; __begin2 != __end2; ++__begin2 , ++_d_begin2) {
//CHECK-NEXT:     {
//CHECK-NEXT:                     _d_elem = *_d_begin2;
//CHECK-NEXT:                     elem = *__begin2;
//CHECK-NEXT:                     clad::push(_t1, elem);
//CHECK-NEXT:                     clad::push(_t2, _d_elem);
//CHECK-NEXT:                 }
//CHECK-NEXT:                 _t0++;
//CHECK-NEXT:                 sum += elem;
//CHECK-NEXT:                 }
//CHECK-NEXT:                 }
//CHECK-NEXT:                 }
//CHECK-NEXT:     _d_sum += 1;
//CHECK-NEXT:         if (_cond0) {
//CHECK-NEXT:         for (; _t0; _t0--) {
//CHECK-NEXT:     {
//CHECK-NEXT:     {
//CHECK-NEXT:                     _d_begin2--;
//CHECK-NEXT:                     elem = clad::pop(_t1);
//CHECK-NEXT:                     _d_elem = clad::pop(_t2);
//CHECK-NEXT:                 }
//CHECK-NEXT:                 _d_elem += _d_sum;
//CHECK-NEXT:                 }
//CHECK-NEXT:             *_d_begin2 += _d_elem;
//CHECK-NEXT:                 }
//CHECK-NEXT:     {
//CHECK-NEXT:             *_d_x += _d_range[1];
//CHECK-NEXT:             *_d_y += _d_range[3];
//CHECK-NEXT:                 }
//CHECK-NEXT:                 }
//CHECK-NEXT:                 }

double fn39(double x) {
  double res = 0;
  auto &&range = {1, 2, 3};
  for (auto i = range.begin(); i != range.end(); i++) {
    res += x * (*i);
  }
  return res;
}

//CHECK: void fn39_grad(double x, double *_d_x) {
//CHECK-NEXT:     int *_d_i = nullptr;
//CHECK-NEXT:     {{const int *\*|const_iterator }}i = nullptr;
//CHECK-NEXT:     double _d_res = 0.;
//CHECK-NEXT:     double res = 0;
//CHECK-NEXT:     clad::array<int> _d_range = {{3U|3UL}};
//CHECK-NEXT:     clad::array<int> range = {1, 2, 3};
//CHECK-NEXT:     unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:     _d_i = std::begin(_d_range);
//CHECK-NEXT:     for (i = std::begin(range); i != std::end(range); _d_i++ , i++) {
//CHECK-NEXT:         _t0++;
//CHECK-NEXT:         res += x * *i;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_res += 1;
//CHECK-NEXT:     for (; _t0; _t0--) {
//CHECK-NEXT:         {
//CHECK-NEXT:             i--;
//CHECK-NEXT:             _d_i--;
//CHECK-NEXT:     }
//CHECK-NEXT:         {
//CHECK-NEXT:             double _r_d0 = _d_res;
//CHECK-NEXT:             *_d_x += _r_d0 * *i;
//CHECK-NEXT:             *_d_i += x * _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     }
//CHECK-NEXT:     }

double fn40(double u, double v) {
    double res = 11 * u;
    for (int i = 0; i < 3; i++) {
        res += u * i;
        continue;
    }
    return res;
}

// CHECK: void fn40_grad(double u, double v, double *_d_u, double *_d_v) {
//CHECK-NEXT:    int _d_i = 0;
//CHECK-NEXT:    int i = 0;
//CHECK-NEXT:    clad::tape<unsigned {{int|long}}> _t1 = {};
//CHECK-NEXT:    double _d_res = 0.;
//CHECK-NEXT:    double res = 11 * u;
//CHECK-NEXT:    unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:    for (i = 0; i < 3; i++) {
//CHECK-NEXT:        _t0++;
//CHECK-NEXT:        res += u * i;
//CHECK-NEXT:        {
//CHECK-NEXT:            clad::push(_t1, {{1U|1UL}});
//CHECK-NEXT:            continue;
//CHECK-NEXT:        }
//CHECK-NEXT:        clad::push(_t1, {{2U|2UL}});
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_res += 1;
//CHECK-NEXT:    for (; _t0; _t0--) {
//CHECK-NEXT:        i--;
//CHECK-NEXT:        switch (clad::pop(_t1)) {
//CHECK-NEXT:          case {{2U|2UL}}:
//CHECK-NEXT:            ;
//CHECK-NEXT:          case {{1U|1UL}}:
//CHECK-NEXT:            ;
//CHECK-NEXT:            {
//CHECK-NEXT:                *_d_u += _d_res * i;
//CHECK-NEXT:                _d_i += u * _d_res;
//CHECK-NEXT:            }
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:    *_d_u += 11 * _d_res;
//CHECK-NEXT:}

double fn41(double u, double v) {
    double res = 0;
    for (int i = 1; i < 3; i++) {
        res += i * u;
        if (i == 1)
            break;
    }
    return res;
}

//CHECK: void fn41_grad(double u, double v, double *_d_u, double *_d_v) {
//CHECK-NEXT:    int _d_i = 0;
//CHECK-NEXT:    int i = 0;
//CHECK-NEXT:    clad::tape<bool> _cond0 = {};
//CHECK-NEXT:    clad::tape<unsigned {{int|long}}> _t1 = {};
//CHECK-NEXT:    double _d_res = 0.;
//CHECK-NEXT:    double res = 0;
//CHECK-NEXT:    unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:    for (i = 1; i < 3; i++) {
//CHECK-NEXT:        _t0++;
//CHECK-NEXT:        res += i * u;
//CHECK-NEXT:        {
//CHECK-NEXT:            clad::push(_cond0, i == 1);
//CHECK-NEXT:            if (clad::back(_cond0)) {
//CHECK-NEXT:                clad::push(_t1, {{1U|1UL}});
//CHECK-NEXT:                break;
//CHECK-NEXT:           }
//CHECK-NEXT:        }
//CHECK-NEXT:        clad::push(_t1, {{2U|2UL}});
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_res += 1;
//CHECK-NEXT:    for (unsigned {{int|long}} _numRevIterations0 = _t0; _t0; _t0--) {
//CHECK-NEXT:        if (_t0 != _numRevIterations0 || (clad::back(_t1) != 1))
//CHECK-NEXT:            i--;
//CHECK-NEXT:        switch (clad::pop(_t1)) {
//CHECK-NEXT:          case {{2U|2UL}}:
//CHECK-NEXT:            ;
//CHECK-NEXT:            {
//CHECK-NEXT:                if (clad::back(_cond0))
//CHECK-NEXT:                  case {{1U|1UL}}:
//CHECK-NEXT:                    ;
//CHECK-NEXT:                clad::pop(_cond0);
//CHECK-NEXT:            }
//CHECK-NEXT:            {
//CHECK-NEXT:                _d_i += _d_res * u;
//CHECK-NEXT:                *_d_u += i * _d_res;
//CHECK-NEXT:            }
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:}

struct tmp {
  float z = 0;
  tmp(float val) : z(val) {}
  tmp() = default;
  void operator+=(const tmp &other) {
    z += other.z;
  }
  float forward(const float &x) const {
    return x + z;
  }
};
struct layer {
  std::vector<tmp> w;
  float forward(const float &inp) const {
    float x = inp;
    for (int i=0;i<w.size();i++) {
      x = w[i].forward(x);
    }
    return x;
  }
};
float fn42(const layer &l, float x) {
  return l.forward(x);
}
//CHECK: inline void forward_pullback(const layer *self, const float &inp, float _d_y, layer *_d_this, float *_d_inp) {
//CHECK-NEXT:    int _d_i = 0;
//CHECK-NEXT:    int i = 0;
//CHECK-NEXT:    clad::tape<float> _t1 = {};
//CHECK-NEXT:    float _d_x = 0.F;
//CHECK-NEXT:    float x = inp;
//CHECK-NEXT:    unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:    for (i = 0; i < self->w.size(); i++) {
//CHECK-NEXT:        _t0++;
//CHECK-NEXT:        clad::push(_t1, x);
//CHECK-NEXT:        x = self->w[i].forward(x);
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_x += _d_y;
//CHECK-NEXT:    for (; _t0; _t0--) {
//CHECK-NEXT:        i--;
//CHECK-NEXT:        {
//CHECK-NEXT:            x = clad::pop(_t1);
//CHECK-NEXT:            float _r_d0 = _d_x;
//CHECK-NEXT:            _d_x = 0.F;
//CHECK-NEXT:            forward_pullback(&self->w[i], x, _r_d0, &_d_this->w[i], &_d_x);
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:    *_d_inp += _d_x;
//CHECK-NEXT:}

double fn43(double* x, double y) {
   double out = 0.0;
   for (int i = 0; i < 3; i++) {
      const double t4 = x[i];
      out += 1. / t4;
   }

   return out;
} // - 1 / x[0] - 1 / x[1] - 1 / x[2]

//CHECK:   void fn43_grad_0(double *x, double y, double *_d_x) {
//CHECK-NEXT:    double _d_y = 0.;
//CHECK-NEXT:    int _d_i = 0;
//CHECK-NEXT:    int i = 0;
//CHECK-NEXT:    double _d_t4 = 0.;
//CHECK-NEXT:    double t4 = 0.;
//CHECK-NEXT:    double _d_out = 0.;
//CHECK-NEXT:    double out = 0.;
//CHECK-NEXT:    unsigned int _t0;
//CHECK-NEXT:    for (i = 0; i < 3; i++) {
//CHECK-NEXT:         t4 = x[i];
//CHECK-NEXT:        out += 1. / t4;
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_out += 1;
//CHECK-NEXT:    for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
//CHECK-NEXT:        i--;
//CHECK-NEXT:        t4 = x[i];
//CHECK-NEXT:        {
//CHECK-NEXT:            double _r0 = _d_out * -(1. / (t4 * t4));
//CHECK-NEXT:            _d_t4 += _r0;
//CHECK-NEXT:        }
//CHECK-NEXT:        {
//CHECK-NEXT:            _d_x[i] += _d_t4;
//CHECK-NEXT:            _d_t4 = 0.;
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:}

double fn44(double u, double v) {
  double sum = 0;
  for (int i = 0; i != 1 ;) {
    sum += u + v;
    break;
  }
  return sum;
}

//CHECK: void fn44_grad(double u, double v, double *_d_u, double *_d_v) {
//CHECK-NEXT:    int _d_i = 0;
//CHECK-NEXT:    int i = 0;
//CHECK-NEXT:    clad::tape<unsigned {{int|long}}> _t1 = {};
//CHECK-NEXT:    double _d_sum = 0.;
//CHECK-NEXT:    double sum = 0;
//CHECK-NEXT:    unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:    for (i = 0; i != 1;) {
//CHECK-NEXT:        _t0++;
//CHECK-NEXT:        sum += u + v;
//CHECK-NEXT:        {
//CHECK-NEXT:            clad::push(_t1, {{1U|1UL}});
//CHECK-NEXT:            break;
//CHECK-NEXT:        }
//CHECK-NEXT:        clad::push(_t1, {{2U|2UL}});
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_sum += 1;
//CHECK-NEXT:    for (unsigned {{int|long}} _numRevIterations0 = _t0; _t0; _t0--)
//CHECK-NEXT:        switch (clad::pop(_t1)) {
//CHECK-NEXT:          case {{2U|2UL}}:
//CHECK-NEXT:            ;
//CHECK-NEXT:          case {{1U|1UL}}:
//CHECK-NEXT:            ;
//CHECK-NEXT:            {
//CHECK-NEXT:                *_d_u += _d_sum;
//CHECK-NEXT:                *_d_v += _d_sum;
//CHECK-NEXT:            }
//CHECK-NEXT:        }
//CHECK-NEXT:}

double fn45(double x, double y) {
  double sum = 0;
  #pragma clad checkpoint loop
  for (int i = 0; i < 100; ++i) {
    double t1 = x;
    double t2 = y / t1;
    sum += std::pow(t2, 2);
  }
  return sum; // 100 * (y / x) ^ 2  -->  200 * (y / x ^ 3) * (- y, x)
}

// CHECK: void fn45_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _d_t1 = 0.;
// CHECK-NEXT:     double t1 = 0.;
// CHECK-NEXT:     double _d_t2 = 0.;
// CHECK-NEXT:     double t2 = 0.;
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 100; ++i) {
// CHECK-NEXT:         t1 = x;
// CHECK-NEXT:         t2 = y / t1;
// CHECK-NEXT:         sum += std::pow(t2, 2);
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_sum += 1;
// CHECK-NEXT:     for (_t0 = 100{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         t1 = x;
// CHECK-NEXT:         t2 = y / t1;
// CHECK-NEXT:         sum += std::pow(t2, 2);
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r1 = 0.;
// CHECK-NEXT:             int _r2 = 0;
// CHECK-NEXT:             clad::custom_derivatives::std::pow_pullback(t2, 2, _d_sum, &_r1, &_r2);
// CHECK-NEXT:             _d_t2 += _r1;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_y += _d_t2 / t1;
// CHECK-NEXT:             double _r0 = _d_t2 * -(y / (t1 * t1));
// CHECK-NEXT:             _d_t1 += _r0;
// CHECK-NEXT:             _d_t2 = 0.;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             *_d_x += _d_t1;
// CHECK-NEXT:             _d_t1 = 0.;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn46(double x, double y) {
  double sum = 0;
  int i = 0;
  #pragma clad checkpoint loop
  while (i < 50) {
    double t1 = x;
    double t2 = y / t1;
    sum += std::pow(t2, 2);
    ++i;
  }

  #pragma clad checkpoint loop
  do {
    double t1 = x;
    double t2 = y / t1;
    sum += std::pow(t2, 2);
    ++i;
  } while (i < 100);
  return sum; // 100 * (y / x) ^ 2  -->  200 * (y / x ^ 3) * (- y, x)
}

// CHECK: void fn46_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     double _d_t1 = 0.;
// CHECK-NEXT:     double t1 = 0.;
// CHECK-NEXT:     double _d_t2 = 0.;
// CHECK-NEXT:     double t2 = 0.;
// CHECK-NEXT:     double _d_t10 = 0.;
// CHECK-NEXT:     double t10 = 0.;
// CHECK-NEXT:     double _d_t20 = 0.;
// CHECK-NEXT:     double t20 = 0.;
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     unsigned {{int|long}} _t0 = 0;
// CHECK-NEXT:     while (i < 50)
// CHECK-NEXT:         {
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             t1 = x;
// CHECK-NEXT:             t2 = y / t1;
// CHECK-NEXT:             sum += std::pow(t2, 2);
// CHECK-NEXT:             ++i;
// CHECK-NEXT:         }
// CHECK-NEXT:     unsigned {{int|long}} _t1 = 0;
// CHECK-NEXT:     do {
// CHECK-NEXT:         _t1++;
// CHECK-NEXT:         t10 = x;
// CHECK-NEXT:         t20 = y / t10;
// CHECK-NEXT:         sum += std::pow(t20, 2);
// CHECK-NEXT:         ++i;
// CHECK-NEXT:     } while (i < 100);
// CHECK-NEXT:     _d_sum += 1;
// CHECK-NEXT:     do {
// CHECK-NEXT:         {
// CHECK-NEXT:             t10 = x;
// CHECK-NEXT:             t20 = y / t10;
// CHECK-NEXT:             sum += std::pow(t20, 2);
// CHECK-NEXT:             ++i;
// CHECK-NEXT:             {
// CHECK-NEXT:                 double _r4 = 0.;
// CHECK-NEXT:                 int _r5 = 0;
// CHECK-NEXT:                 clad::custom_derivatives::std::pow_pullback(t20, 2, _d_sum, &_r4, &_r5);
// CHECK-NEXT:                 _d_t20 += _r4;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 *_d_y += _d_t20 / t10;
// CHECK-NEXT:                 double _r3 = _d_t20 * -(y / (t10 * t10));
// CHECK-NEXT:                 _d_t10 += _r3;
// CHECK-NEXT:                 _d_t20 = 0.;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 *_d_x += _d_t10;
// CHECK-NEXT:                 _d_t10 = 0.;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:         _t1--;
// CHECK-NEXT:     } while (_t1);
// CHECK-NEXT:     while (_t0)
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 t1 = x;
// CHECK-NEXT:                 t2 = y / t1;
// CHECK-NEXT:                 sum += std::pow(t2, 2);
// CHECK-NEXT:                 ++i;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     double _r1 = 0.;
// CHECK-NEXT:                     int _r2 = 0;
// CHECK-NEXT:                     clad::custom_derivatives::std::pow_pullback(t2, 2, _d_sum, &_r1, &_r2);
// CHECK-NEXT:                     _d_t2 += _r1;
// CHECK-NEXT:                 }
// CHECK-NEXT:                 {
// CHECK-NEXT:                     *_d_y += _d_t2 / t1;
// CHECK-NEXT:                     double _r0 = _d_t2 * -(y / (t1 * t1));
// CHECK-NEXT:                     _d_t1 += _r0;
// CHECK-NEXT:                     _d_t2 = 0.;
// CHECK-NEXT:                 }
// CHECK-NEXT:                 {
// CHECK-NEXT:                     *_d_x += _d_t1;
// CHECK-NEXT:                     _d_t1 = 0.;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0--;
// CHECK-NEXT:         }
// CHECK-NEXT: }

double fn47(double x, double y, int n) {
  double sum = 0;
  for (int k = 0; k < n; ++k)
    sum += (x + y) * std::sin(y + k);
  return sum;
}

// CHECK: void fn47_grad_0_1(double x, double y, int n, double *_d_x, double *_d_y) {
// CHECK-NEXT:     int _d_n = 0;
// CHECK-NEXT:     int _d_k = 0;
// CHECK-NEXT:     int k = 0;
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0;
// CHECK-NEXT:     for (k = 0; k < n; ++k) {
// CHECK-NEXT:         sum += (x + y) * clad::push(_t1, std::sin(y + k));
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_sum += 1;
// CHECK-NEXT:     for (_t0 = n > 0 ? (unsigned {{int|long|long long}})n : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --k;
// CHECK-NEXT:         double _r0 = _d_sum * clad::pop(_t1);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:         *_d_y += _r0;
// CHECK-NEXT:         double _r1 = 0.;
// CHECK-NEXT:         _r1 += (x + y) * _d_sum * {{.*}}sin_pushforward(y + k, 1.).pushforward;
// CHECK-NEXT:         *_d_y += _r1;
// CHECK-NEXT:         _d_k += _r1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn48(double x, double y, int n) {
  double sum = 0;
  for (int k = 0; k < n; ++k)
    sum += (k % 2 ? x + y : 2.) * std::sin(y + k);
  return sum;
}

// CHECK: void fn48_grad_0_1(double x, double y, int n, double *_d_x, double *_d_y) {
// CHECK-NEXT:     int _d_n = 0;
// CHECK-NEXT:     int _d_k = 0;
// CHECK-NEXT:     int k = 0;
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     clad::tape<double> _t2 = {};
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0;
// CHECK-NEXT:     for (k = 0; k < n; ++k) {
// CHECK-NEXT:         clad::push(_cond0, k % 2);
// CHECK-NEXT:         clad::push(_t2, (clad::back(_cond0) ? x + y : 2.));
// CHECK-NEXT:         sum += clad::back(_t2) * clad::push(_t1, std::sin(y + k));
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_sum += 1;
// CHECK-NEXT:     for (_t0 = n > 0 ? (unsigned {{int|long|long long}})n : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         --k;
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r0 = _d_sum * clad::pop(_t1);
// CHECK-NEXT:             if (clad::back(_cond0)) {
// CHECK-NEXT:                 *_d_x += _r0;
// CHECK-NEXT:                 *_d_y += _r0;
// CHECK-NEXT:             }
// CHECK-NEXT:             clad::pop(_cond0);
// CHECK-NEXT:         }
// CHECK-NEXT:         double _r1 = 0.;
// CHECK-NEXT:         _r1 += clad::back(_t2) * _d_sum * {{.*}}sin_pushforward(y + k, 1.).pushforward;
// CHECK-NEXT:         *_d_y += _r1;
// CHECK-NEXT:         _d_k += _r1;
// CHECK-NEXT:         clad::pop(_t2);
// CHECK-NEXT:     }
// CHECK-NEXT: }

#define TEST(F, x) { \
  result[0] = 0; \
  auto F##grad = clad::gradient(F);\
  F##grad.execute(x, result);\
  printf("{%.2f}\n", result[0]); \
}

#define TEST_2(F, x, y)                                                        \
  {                                                                            \
    result[0] = result[1] = 0;                                                 \
    auto d_##F = clad::gradient(F);                                            \
    d_##F.execute(x, y, result, result + 1);                                   \
    printf("{%.2f, %.2f}\n", result[0], result[1]);                            \
  }

// A member calls begin() and end() on this.
struct Buf {
  double d[2];
  double* begin() { return d; }
  double* end() { return d + 2; }
  double sum() {
    double s = 0;
    for (double* p = begin(); p != end(); ++p)
      s += *p;
    return s;
  }
};

double fn49(double x, double y) {
  Buf b{{x, x * y}};
  return b.sum();
}

//CHECK: inline void sum_pullback(Buf *self, double _d_y, Buf *_d_this) {
//CHECK-NEXT:     double *_d_p = nullptr;
//CHECK-NEXT:     double *p = nullptr;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = 0;
//CHECK-NEXT:     unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:     _d_p = std::begin(*_d_this);
//CHECK-NEXT:     for (p = std::begin(*self); p != std::end(*self); ++_d_p , ++p) {
//CHECK-NEXT:         _t0++;
//CHECK-NEXT:         s += *p;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_s += _d_y;
//CHECK-NEXT:     for (; _t0; _t0--) {
//CHECK-NEXT:         {
//CHECK-NEXT:             --p;
//CHECK-NEXT:             --_d_p;
//CHECK-NEXT:         }
//CHECK-NEXT:         double _r_d0 = _d_s;
//CHECK-NEXT:         *_d_p += _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double whileCondition(double x) {
  double a[4] = {x, x * x, 2 * x, 0.};
  double s = 0, t = 0;
  int i = 0;
  while ((t = a[i])) {
    s += t * x;
    ++i;
  }
  return s;
}

// CHECK: void whileCondition_grad(double x, double *_d_x) {
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     double _d_a[4] = {0};
// CHECK-NEXT:     double a[4] = {x, x * x, 2 * x, 0.};
// CHECK-NEXT:     double _d_s = 0., _d_t = 0.;
// CHECK-NEXT:     double s = 0, t = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     while (true)
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 clad::push(_t1, t);
// CHECK-NEXT:                 if (!(t = a[i]))
// CHECK-NEXT:                     break;
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             s += t * x;
// CHECK-NEXT:             ++i;
// CHECK-NEXT:         }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     while (true)
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 {
// CHECK-NEXT:                     t = clad::pop(_t1);
// CHECK-NEXT:                     double _r_d0 = _d_t;
// CHECK-NEXT:                     _d_t = 0.;
// CHECK-NEXT:                     _d_a[i] += _r_d0;
// CHECK-NEXT:                 }
// CHECK-NEXT:                 if (!_t0)
// CHECK-NEXT:                     break;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 --i;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     _d_t += _d_s * x;
// CHECK-NEXT:                     *_d_x += t * _d_s;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0--;
// CHECK-NEXT:         }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_x += _d_a[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_a[1];
// CHECK-NEXT:         *_d_x += 2 * _d_a[2];
// CHECK-NEXT:     }
// CHECK-NEXT: }

double whileNestedCondition(double x) {
  double a[4] = {x, x * x, 2 * x, 0.};
  double s = 0, t = 0;
  for (int j = 0; j < 2; ++j) {
    int i = 0;
    while ((t = a[i])) {
      s += t * x;
      ++i;
    }
  }
  return s;
}

double whileContinueBreak(double x) {
  double a[4] = {x, x * x, 2 * x, 0.};
  double s = 0, t = 0;
  int i = 0;
  while ((t = a[i])) {
    ++i;
    if (i == 2)
      continue;
    s += t * x;
    if (i == 3)
      break;
  }
  return s;
}

double whileReturn(double x) {
  double a[4] = {x, x * x, 2 * x, 0.};
  double s = 0, t = 0;
  int i = 0;
  while ((t = a[i])) {
    s += t * x;
    ++i;
    if (i == 2)
      return s;
  }
  return s;
}

// CHECK: void whileReturn_grad(double x, double *_d_x) {
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     bool _loopCompleted0 = false;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     double _d_a[4] = {0};
// CHECK-NEXT:     double a[4] = {x, x * x, 2 * x, 0.};
// CHECK-NEXT:     double _d_s = 0., _d_t = 0.;
// CHECK-NEXT:     double s = 0, t = 0;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     clad::forward_sweep([&] {
// CHECK-NEXT:         {
// CHECK-NEXT:             _loopCompleted0 = false;
// CHECK-NEXT:             while (true)
// CHECK-NEXT:                 {
// CHECK-NEXT:                     {
// CHECK-NEXT:                         clad::push(_t1, t);
// CHECK-NEXT:                         if (!(t = a[i]))
// CHECK-NEXT:                             break;
// CHECK-NEXT:                     }
// CHECK-NEXT:                     _t0++;
// CHECK-NEXT:                     s += t * x;
// CHECK-NEXT:                     ++i;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         clad::push(_cond0, i == 2);
// CHECK-NEXT:                         if (clad::back(_cond0))
// CHECK-NEXT:                             return;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:             _loopCompleted0 = true;
// CHECK-NEXT:         }
// CHECK-NEXT:         _d_s += 1;
// CHECK-NEXT:     });
// CHECK-NEXT:     while (true)
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 if (!_t0 || _loopCompleted0) {
// CHECK-NEXT:                     t = clad::pop(_t1);
// CHECK-NEXT:                     double _r_d0 = _d_t;
// CHECK-NEXT:                     _d_t = 0.;
// CHECK-NEXT:                     _d_a[i] += _r_d0;
// CHECK-NEXT:                 }
// CHECK-NEXT:                 if (!_t0)
// CHECK-NEXT:                     break;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 {
// CHECK-NEXT:                     {
// CHECK-NEXT:                         if (clad::back(_cond0))
// CHECK-NEXT:                             _d_s += 1;
// CHECK-NEXT:                         clad::pop(_cond0);
// CHECK-NEXT:                     }
// CHECK-NEXT:                     --i;
// CHECK-NEXT:                     {
// CHECK-NEXT:                         _d_t += _d_s * x;
// CHECK-NEXT:                         *_d_x += t * _d_s;
// CHECK-NEXT:                     }
// CHECK-NEXT:                 }
// CHECK-NEXT:                 _t0--;
// CHECK-NEXT:             }
// CHECK-NEXT:             _loopCompleted0 = true;
// CHECK-NEXT:         }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_x += _d_a[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_a[1];
// CHECK-NEXT:         *_d_x += 2 * _d_a[2];
// CHECK-NEXT:     }
// CHECK-NEXT: }

double whileDecrement(double x) {
  double s = 0, k = 3;
  while (k--)
    s += k * x;
  return s;
}

double whileLogicalAnd(double x) {
  double a[4] = {x, x * x, 2 * x, 0.};
  double s = 0, t = 0;
  int i = 0;
  while (i < 3 && (t = a[i])) {
    s += t * x;
    ++i;
  }
  return s;
}

double whileTernary(double x) {
  double a[4] = {x, x * x, 2 * x, 0.};
  double s = 0, t = 0;
  int i = 0;
  while (i < 2 ? (t = a[i]) : (t = 0.)) {
    s += t * x;
    ++i;
  }
  return s;
}

bool halve(double& t, double x) {
  t = t * 0.5 * x;
  return true;
}

double whileCall(double x) {
  double s = 0, t = 8;
  int i = 0;
  while (halve(t, x) && i++ < 2)
    s += t;
  return s;
}

double whileCheckpointed(double x) {
  double s = 0, k = 3;
  #pragma clad checkpoint loop
  while (k--) {
    double v = k * x;
    s += v * v;
  }
  return s;
}

// CHECK: void whileCheckpointed_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_v = 0.;
// CHECK-NEXT:     double v = 0.;
// CHECK-NEXT:     double _d_s = 0., _d_k = 0.;
// CHECK-NEXT:     double s = 0, k = 3;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     while (k--)
// CHECK-NEXT:         {
// CHECK-NEXT:             _t0++;
// CHECK-NEXT:             v = k * x;
// CHECK-NEXT:             s += v * v;
// CHECK-NEXT:         }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     while (true)
// CHECK-NEXT:         {
// CHECK-NEXT:             {
// CHECK-NEXT:                 k++;
// CHECK-NEXT:                 if (!_t0)
// CHECK-NEXT:                     break;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 v = k * x;
// CHECK-NEXT:                 s += v * v;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     _d_v += _d_s * v;
// CHECK-NEXT:                     _d_v += v * _d_s;
// CHECK-NEXT:                 }
// CHECK-NEXT:                 {
// CHECK-NEXT:                     _d_k += _d_v * x;
// CHECK-NEXT:                     *_d_x += k * _d_v;
// CHECK-NEXT:                     _d_v = 0.;
// CHECK-NEXT:                 }
// CHECK-NEXT:             }
// CHECK-NEXT:             _t0--;
// CHECK-NEXT:         }
// CHECK-NEXT: }

// A constant denominator is not stored, nor is the numerator: only the
// derivative with respect to the denominator would read it.
double fn50(double x, double y) {
  double r = 0;
  for (int i = 0; i < 2; i++)
    r += std::sin(x * y) / double(2);
  return r;
}

//CHECK: void fn50_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _d_r = 0.;
//CHECK-NEXT:     double r = 0;
//CHECK-NEXT:     unsigned {{int|long}} _t0;
//CHECK-NEXT:     for (i = 0; i < 2; i++) {
//CHECK-NEXT:         r += std::sin(x * y) / double(2);
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_r += 1;
//CHECK-NEXT:     for (_t0 = 2U; _t0; _t0--) {
//CHECK-NEXT:         double _r0 = 0.;
//CHECK-NEXT:         _r0 += _d_r / double(2) * clad::custom_derivatives::std::sin_pushforward(x * y, 1.).pushforward;
//CHECK-NEXT:         *_d_x += _r0 * y;
//CHECK-NEXT:         *_d_y += x * _r0;
//CHECK-NEXT:     }
//CHECK-NEXT: }

// h does not vary, so neither h * v nor h * std::sin(x) needs its other
// factor in the reverse sweep: v is not kept from being overwritten, and
// std::sin(x) is not stored.
double fn51(double x) {
  double h = 0.5, r = 0, v = x;
  for (int i = 0; i < 2; i++) {
    r += h * v + h * std::sin(x);
    v = x + i;
  }
  return r;
}

double fn51_sq(double a) { return a * a; }

// Here h * v is an argument, whose value the pullback of fn51_sq reads again:
// v is put back after it is overwritten.
double fn51_call(double x) {
  double h = 5, v = x;
  double r = fn51_sq(h * v);
  v = 3 * x;
  return r + v;
}

// The same with a constant factor, which carries no derivative with or
// without the activity analysis.
double fn51_const_call(double x) {
  double v = x;
  double r = fn51_sq(5 * v);
  v = 3 * x;
  return r + v;
}

//CHECK: void fn51_grad(double x, double *_d_x) {
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _d_r = 0., _d_v = 0.;
//CHECK-NEXT:     double h = 0.5, r = 0, v = x;
//CHECK-NEXT:     unsigned {{int|long}} _t0;
//CHECK-NEXT:     for (i = 0; i < 2; i++) {
//CHECK-NEXT:         r += h * v + h * std::sin(x);
//CHECK-NEXT:         v = x + i;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_r += 1;
//CHECK-NEXT:     for (_t0 = 2U; _t0; _t0--) {
//CHECK-NEXT:         {
//CHECK-NEXT:             *_d_x += _d_v;
//CHECK-NEXT:             _d_v = 0.;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             _d_v += h * _d_r;
//CHECK-NEXT:             double _r0 = 0.;
//CHECK-NEXT:             _r0 += h * _d_r * clad::custom_derivatives::std::sin_pushforward(x, 1.).pushforward;
//CHECK-NEXT:             *_d_x += _r0;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_v;
//CHECK-NEXT: }

// w is never written, so `w ? ...` has the same value in every iteration.
// The reverse pass evaluates it again instead of pushing it on a tape.
double fn52(double x, const double* w) {
  double r = 0;
  for (int i = 0; i < 2; i++)
    r += (w ? w[i] : 1.) * x * x;
  return r;
}

//CHECK: void fn52_grad_0(double x, const double *w, double *_d_x) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _d_r = 0.;
//CHECK-NEXT:     double r = 0;
//CHECK-NEXT:     unsigned {{int|long}} _t0;
//CHECK-NEXT:     for (i = 0; i < 2; i++) {
//CHECK-NEXT:         r += (w ? w[i] : 1.) * x * x;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_r += 1;
//CHECK-NEXT:     for (_t0 = 2{{U|UL|ULL}}; _t0; _t0--) {
//CHECK-NEXT:         i--;
//CHECK-NEXT:         double _r_d0 = _d_r;
//CHECK-NEXT:         *_d_x += (w ? w[i] : 1.) * _r_d0 * x;
//CHECK-NEXT:         *_d_x += (w ? w[i] : 1.) * x * _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double fn53(const double* x, int n) {
  double out = 0;
  for (int i = 0; i < n; i++)
    for (int j = 0; j < 2; j++) {
      double t = x[i * 2 + j] - x[j];
      out += t * t * x[i];
    }
  return out;
}

// The reverse pass recomputes t from both indices instead of taping it.
//CHECK: void fn53_grad_0(const double *x, int n, double *_d_x) {
//CHECK:             j--;
//CHECK-NEXT:             t = x[i * 2 + j] - x[j];

// t is written after its declaration, and fn55 writes the memory its local
// loads from, so both tape the local.
double fn54(const double* x) {
  double out = 0;
  for (int i = 0; i < 3; i++) {
    double t = x[i];
    t *= t;
    out += t * x[i];
  }
  return out;
}

double fn55(double* x) {
  double out = 0;
  for (int i = 0; i < 3; i++) {
    double t = x[i] * x[i];
    x[i] = 1;
    out += t * x[i] * t;
  }
  return out;
}

// a is recomputed. b reads s, which the loop writes; c is not arithmetic;
// d needs more operations than a tape push. b, c and d are taped.
double fn56(const double* x) {
  double s = 0;
  for (int i = 0; i < 3; i++) {
    double a = -x[i];
    double b = s * x[i];
    double c = x[i] > 1 ? x[i] : 1.;
    double d = x[i] * x[i] * x[i] * x[i] * x[i] * x[i] * x[i] * x[i] * x[i] * x[i];
    s += a * b + c * d;
  }
  return s;
}

//CHECK: void fn56_grad(const double *x, double *_d_x) {
//CHECK:         i--;
//CHECK-NEXT:         a = -x[i];

double fn59(double x) {
  double a[2] = {x, x * x};
  double s = 0;
  int j = 0;
  for (int i = 0; i < 2; ++i, s += a[j++] * x)
    ;
  return s * s;
}

double fn60(double x) {
  double s = 1;
  for (int i = 0; i < 3; ++i, s *= x * i + s)
    ;
  return s;
}

// CHECK: void fn59_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     double _d_a[2] = {0};
// CHECK-NEXT:     double a[2] = {x, x * x};
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     int _d_j = 0;
// CHECK-NEXT:     int j = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 2; clad::push(_t1, a[j++]) , (++i , s += clad::back(_t1) * x)) {
// CHECK-NEXT:         ;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_s += 1 * s;
// CHECK-NEXT:         _d_s += s * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     for (_t0 = 2U; _t0; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_s;
// CHECK-NEXT:             j--;
// CHECK-NEXT:             _d_a[j] += _r_d0 * x;
// CHECK-NEXT:             *_d_x += clad::back(_t1) * _r_d0;
// CHECK-NEXT:             clad::pop(_t1);
// CHECK-NEXT:             _d_i += 0;
// CHECK-NEXT:         }
// CHECK-NEXT:         ;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_x += _d_a[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_a[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void fn60_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 1;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; clad::push(_t1, s) , (++i , s *= x * i + s)) {
// CHECK-NEXT:         ;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = 3U; _t0; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             s = clad::pop(_t1);
// CHECK-NEXT:             double _r_d0 = _d_s;
// CHECK-NEXT:             _d_s = 0.;
// CHECK-NEXT:             _d_s += _r_d0 * (x * i + s);
// CHECK-NEXT:             *_d_x += s * _r_d0 * i;
// CHECK-NEXT:             _d_i += x * s * _r_d0;
// CHECK-NEXT:             _d_s += s * _r_d0;
// CHECK-NEXT:             _d_i += 0;
// CHECK-NEXT:             --i;
// CHECK-NEXT:         }
// CHECK-NEXT:         ;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn67(double x) {
  double a[2] = {x, x * x};
  double s = 1;
  for (int i = 0; i < 2; ++i) {
    double t = a[i] * x;
    int j = 0;
    for (int k = 0; k < 2; ++k, s += a[j++] * t)
      t *= x;
    s *= t;
  }
  return s;
}

// CHECK: void fn67_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _t1[2];
// CHECK-NEXT:     double _d_t = 0.;
// CHECK-NEXT:     double t = 0.;
// CHECK-NEXT:     int _t2[2];
// CHECK-NEXT:     int _d_j = 0;
// CHECK-NEXT:     int j = 0;
// CHECK-NEXT:     unsigned int _t3;
// CHECK-NEXT:     int _d_k = 0;
// CHECK-NEXT:     int k = 0;
// CHECK-NEXT:     clad::tape<double> _t4 = {};
// CHECK-NEXT:     double _t5[2][2];
// CHECK-NEXT:     double _t6[2];
// CHECK-NEXT:     double _d_a[2] = {0};
// CHECK-NEXT:     double a[2] = {x, x * x};
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 1;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 2; ++i) {
// CHECK-NEXT:         _t1[i] = t , t = a[i] * x;
// CHECK-NEXT:         _t2[i] = j , j = 0;
// CHECK-NEXT:         for (k = 0; k < 2; clad::push(_t4, a[j++]) , (++k , s += clad::back(_t4) * t)) {
// CHECK-NEXT:             _t5[i][k] = t;
// CHECK-NEXT:             t *= x;
// CHECK-NEXT:         }
// CHECK-NEXT:         _t6[i] = s;
// CHECK-NEXT:         s *= t;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = 2U; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             s = _t6[i];
// CHECK-NEXT:             double _r_d2 = _d_s;
// CHECK-NEXT:             _d_s = 0.;
// CHECK-NEXT:             _d_s += _r_d2 * t;
// CHECK-NEXT:             _d_t += s * _r_d2;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             for (k = 2 , _t3 = 2U; _t3; _t3--) {
// CHECK-NEXT:                 --k;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     double _r_d0 = _d_s;
// CHECK-NEXT:                     j--;
// CHECK-NEXT:                     _d_a[j] += _r_d0 * t;
// CHECK-NEXT:                     _d_t += clad::back(_t4) * _r_d0;
// CHECK-NEXT:                     clad::pop(_t4);
// CHECK-NEXT:                     _d_k += 0;
// CHECK-NEXT:                 }
// CHECK-NEXT:                 t = _t5[i][k];
// CHECK-NEXT:                 double _r_d1 = _d_t;
// CHECK-NEXT:                 _d_t = 0.;
// CHECK-NEXT:                 _d_t += _r_d1 * x;
// CHECK-NEXT:                 *_d_x += t * _r_d1;
// CHECK-NEXT:             }
// CHECK-NEXT:             _d_k = 0;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_j = 0;
// CHECK-NEXT:             j = _t2[i];
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_a[i] += _d_t * x;
// CHECK-NEXT:             *_d_x += a[i] * _d_t;
// CHECK-NEXT:             _d_t = 0.;
// CHECK-NEXT:             t = _t1[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_x += _d_a[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_a[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn57(double x) {
  double a[4] = {x, x * x, 2 * x, 3 * x};
  double s = 0;
  for (int i = 0; i < 3; ++i) {
    double* q = a + i;
    q++;
    s += *q * x;
  }
  return s;
}

double fn58(double x) {
  double a[5] = {x, x * x, 2 * x, 3 * x, x * x * x};
  double s = 0;
  for (int i = 0; i < 4; ++i) {
    double* q = a + i;
    s += *q;
    if (i == 1)
      continue;
    q++;
    s += *q * x;
  }
  return s;
}

double fn61(double x) {
  double a[4] = {x, x * x, 2 * x, 3 * x};
  double s = 0;
  for (int i = 0; i < 3; ++i) {
    double* q = a + i;
    double*& r = q;
    ++r;
    s += *r * x;
  }
  return s;
}

double fn62(double x) {
  double a[4] = {x, x * x, 2 * x, 3 * x};
  double s = 0;
  for (int i = 0; i < 3; ++i)
    if (i != 1) {
      double* q = a + i;
      q++;
      s += *q * x;
    }
  return s;
}

// CHECK: void fn57_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double *_t1[3];
// CHECK-NEXT:     double *_t2[3];
// CHECK-NEXT:     double *_d_q = nullptr;
// CHECK-NEXT:     double *q = nullptr;
// CHECK-NEXT:     double _d_a[4] = {0};
// CHECK-NEXT:     double a[4] = {x, x * x, 2 * x, 3 * x};
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; ++i) {
// CHECK-NEXT:         _t1[i] = _d_q;
// CHECK-NEXT:         _d_q = _d_a + i;
// CHECK-NEXT:         _t2[i] = q , q = a + i;
// CHECK-NEXT:         _d_q++;
// CHECK-NEXT:         q++;
// CHECK-NEXT:         s += *q * x;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = 3U; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_s;
// CHECK-NEXT:             *_d_q += _r_d0 * x;
// CHECK-NEXT:             *_d_x += *q * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             q--;
// CHECK-NEXT:             _d_q--;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_q = _t1[i];
// CHECK-NEXT:             q = _t2[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_x += _d_a[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_a[1];
// CHECK-NEXT:         *_d_x += 2 * _d_a[2];
// CHECK-NEXT:         *_d_x += 3 * _d_a[3];
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void fn62_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     bool _cond0[3];
// CHECK-NEXT:     double *_t1[3];
// CHECK-NEXT:     double *_t2[3];
// CHECK-NEXT:     double *_d_q = nullptr;
// CHECK-NEXT:     double *q = nullptr;
// CHECK-NEXT:     double _d_a[4] = {0};
// CHECK-NEXT:     double a[4] = {x, x * x, 2 * x, 3 * x};
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; ++i) {
// CHECK-NEXT:         {
// CHECK-NEXT:             _cond0[i] = i != 1;
// CHECK-NEXT:             if (_cond0[i]) {
// CHECK-NEXT:                 _t1[i] = _d_q;
// CHECK-NEXT:                 _d_q = _d_a + i;
// CHECK-NEXT:                 _t2[i] = q , q = a + i;
// CHECK-NEXT:                 _d_q++;
// CHECK-NEXT:                 q++;
// CHECK-NEXT:                 s += *q * x;
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = 3U; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         if (_cond0[i]) {
// CHECK-NEXT:             {
// CHECK-NEXT:                 double _r_d0 = _d_s;
// CHECK-NEXT:                 *_d_q += _r_d0 * x;
// CHECK-NEXT:                 *_d_x += *q * _r_d0;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 q--;
// CHECK-NEXT:                 _d_q--;
// CHECK-NEXT:             }
// CHECK-NEXT:             {
// CHECK-NEXT:                 _d_q = _t1[i];
// CHECK-NEXT:                 q = _t2[i];
// CHECK-NEXT:             }
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_x += _d_a[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_a[1];
// CHECK-NEXT:         *_d_x += 2 * _d_a[2];
// CHECK-NEXT:         *_d_x += 3 * _d_a[3];
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn63(double x) {
  double a[6] = {x, x * x, 2 * x, 3 * x, x * x * x, 4 * x};
  double s = 0;
  for (int i = 0; i < 2; ++i) {
    double* q = a + i;
    for (int j = 0; j < 2; ++j) {
      q++;
      s += *q * x;
    }
  }
  return s;
}

double fn64(double x) {
  double a[6] = {x, x * x, 2 * x, 3 * x, x * x * x, 4 * x};
  double s = 0;
  int i = 0;
  while (i < 2) {
    double* q = a + i;
    int j = 0;
    while (j < 2) {
      q += 1;
      s += *q * x;
      ++j;
    }
    ++i;
  }
  return s;
}

double fn65(double x) {
  double a[4] = {x, x * x, 2 * x, 3 * x};
  double s = 0;
  for (int i = 0; i < 3; ++i) {
    double* q = a + i;
    s += *q;
    if (s > 10)
      return s * x;
    q++;
    s += *q * x;
  }
  return s;
}

// CHECK: void fn65_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     bool _loopCompleted0 = false;
// CHECK-NEXT:     clad::tape<double *> _t1 = {};
// CHECK-NEXT:     double _dummy0 = 0.;
// CHECK-NEXT:     clad::tape<double *> _t2 = {};
// CHECK-NEXT:     double _dummy1 = 0.;
// CHECK-NEXT:     double *_d_q = &_dummy0;
// CHECK-NEXT:     double *q = &_dummy1;
// CHECK-NEXT:     clad::tape<bool> _cond0 = {};
// CHECK-NEXT:     double _d_a[4] = {0};
// CHECK-NEXT:     double a[4] = {x, x * x, 2 * x, 3 * x};
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     clad::forward_sweep([&] {
// CHECK-NEXT:         {
// CHECK-NEXT:             _loopCompleted0 = false;
// CHECK-NEXT:             for (i = 0; i < 3; ++i) {
// CHECK-NEXT:                 _t0++;
// CHECK-NEXT:                 clad::push(_t1, _d_q);
// CHECK-NEXT:                 _d_q = _d_a + i;
// CHECK-NEXT:                 clad::push(_t2, q) , q = a + i;
// CHECK-NEXT:                 s += *q;
// CHECK-NEXT:                 {
// CHECK-NEXT:                     clad::push(_cond0, s > 10);
// CHECK-NEXT:                     if (clad::back(_cond0))
// CHECK-NEXT:                         return;
// CHECK-NEXT:                 }
// CHECK-NEXT:                 _d_q++;
// CHECK-NEXT:                 q++;
// CHECK-NEXT:                 s += *q * x;
// CHECK-NEXT:             }
// CHECK-NEXT:             _loopCompleted0 = true;
// CHECK-NEXT:         }
// CHECK-NEXT:         _d_s += 1;
// CHECK-NEXT:     });
// CHECK-NEXT:     for (unsigned {{int|long|long long}} _numRevIterations0 = _t0; _t0; _t0-- , _loopCompleted0 = true) {
// CHECK-NEXT:         if (_t0 != _numRevIterations0 || _loopCompleted0)
// CHECK-NEXT:             --i;
// CHECK-NEXT:         if (!clad::back(_cond0)) {
// CHECK-NEXT:             double _r_d1 = _d_s;
// CHECK-NEXT:             *_d_q += _r_d1 * x;
// CHECK-NEXT:             *_d_x += *q * _r_d1;
// CHECK-NEXT:         }
// CHECK-NEXT:         if (!clad::back(_cond0)) {
// CHECK-NEXT:             q--;
// CHECK-NEXT:             _d_q--;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             if (clad::back(_cond0)) {
// CHECK-NEXT:                 _d_s += 1 * x;
// CHECK-NEXT:                 *_d_x += s * 1;
// CHECK-NEXT:             }
// CHECK-NEXT:             clad::pop(_cond0);
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_s;
// CHECK-NEXT:             *_d_q += _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_q = clad::pop(_t1);
// CHECK-NEXT:             q = clad::pop(_t2);
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_a[0];
// CHECK-NEXT:         *_d_x += _d_a[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_a[1];
// CHECK-NEXT:         *_d_x += 2 * _d_a[2];
// CHECK-NEXT:         *_d_x += 3 * _d_a[3];
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn66(double x) {
  double a[4] = {x, x * x, 2 * x, 3 * x};
  double s = 0;
  int i = 0;
  do {
    double* q = a + i;
    q++;
    s += *q * x;
    ++i;
  } while (i < 3);
  return s;
}

double fn68(double x) {
  double s = 0;
  for (int i = 0; i < 4; ++i)
    s += (i > 0 && i != 2) * x;
  return s;
}

// CHECK: void fn68_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     bool _cond0;
// CHECK-NEXT:     double _d_cond0;
// CHECK-NEXT:     _d_cond0 = 0.;
// CHECK-NEXT:     bool _cond1[4];
// CHECK-NEXT:     bool _cond2[4];
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0;
// CHECK-NEXT:     for (i = 0; i < 4; ++i) {
// CHECK-NEXT:         {
// CHECK-NEXT:             _cond1[i] = i > 0;
// CHECK-NEXT:             if (_cond1[i])
// CHECK-NEXT:                 _cond0 = i != 2;
// CHECK-NEXT:         }
// CHECK-NEXT:         _cond2[i] = _cond1[i] && _cond0;
// CHECK-NEXT:         s += _cond2[i] * x;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = 4U; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         if (_cond1[i])
// CHECK-NEXT:             _d_cond0 = 0.;
// CHECK-NEXT:         *_d_x += _cond2[i] * _d_s;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn69(double x) {
  double s = 0;
  for (int i = 0; i < 4; ++i)
    s += ((i > 0 && i != 2) || i == 0) * x;
  return s;
}

// CHECK: void fn69_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     bool _cond0;
// CHECK-NEXT:     double _d_cond0;
// CHECK-NEXT:     _d_cond0 = 0.;
// CHECK-NEXT:     bool _cond1[4];
// CHECK-NEXT:     bool _cond2[4];
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0;
// CHECK-NEXT:     for (i = 0; i < 4; ++i) {
// CHECK-NEXT:         {
// CHECK-NEXT:             _cond1[i] = i > 0;
// CHECK-NEXT:             if (_cond1[i])
// CHECK-NEXT:                 _cond0 = i != 2;
// CHECK-NEXT:         }
// CHECK-NEXT:         _cond2[i] = _cond1[i] && _cond0;
// CHECK-NEXT:         s += (_cond2[i] || i == 0) * x;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = 4U; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         if (_cond1[i])
// CHECK-NEXT:             _d_cond0 = 0.;
// CHECK-NEXT:         *_d_x += (_cond2[i] || i == 0) * _d_s;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn70(double x) {
  double s = 0;
  for (int i = 0; i < 4; ++i)
    s += (!(i > 0 && i != 2) + ((i > 0 && i != 2) == (i == 3))) * x;
  return s;
}

// CHECK: void fn70_grad(double x, double *_d_x) {
// CHECK-NEXT:    int _d_i = 0;
// CHECK-NEXT:    int i = 0;
// CHECK-NEXT:    bool _cond0;
// CHECK-NEXT:    double _d_cond0;
// CHECK-NEXT:    _d_cond0 = 0.;
// CHECK-NEXT:    bool _cond1[4];
// CHECK-NEXT:    bool _cond2[4];
// CHECK-NEXT:    bool _cond3;
// CHECK-NEXT:    double _d_cond3;
// CHECK-NEXT:    _d_cond3 = 0.;
// CHECK-NEXT:    bool _cond4[4];
// CHECK-NEXT:    bool _cond5[4];
// CHECK-NEXT:    double _d_s = 0.;
// CHECK-NEXT:    double s = 0;
// CHECK-NEXT:    unsigned {{int|long|long long}} _t0;
// CHECK-NEXT:    for (i = 0; i < 4; ++i) {
// CHECK-NEXT:        {
// CHECK-NEXT:            _cond1[i] = i > 0;
// CHECK-NEXT:            if (_cond1[i])
// CHECK-NEXT:                _cond0 = i != 2;
// CHECK-NEXT:        }
// CHECK-NEXT:        _cond2[i] = _cond1[i] && _cond0;
// CHECK-NEXT:        {
// CHECK-NEXT:            _cond4[i] = i > 0;
// CHECK-NEXT:            if (_cond4[i])
// CHECK-NEXT:                _cond3 = i != 2;
// CHECK-NEXT:        }
// CHECK-NEXT:        _cond5[i] = _cond4[i] && _cond3;
// CHECK-NEXT:        s += (!_cond2[i] + (_cond5[i] == (i == 3))) * x;
// CHECK-NEXT:    }
// CHECK-NEXT:    _d_s += 1;
// CHECK-NEXT:    for (_t0 = 4U; _t0; _t0--) {
// CHECK-NEXT:        --i;
// CHECK-NEXT:        if (_cond1[i])
// CHECK-NEXT:            _d_cond0 = 0.;
// CHECK-NEXT:        if (_cond4[i])
// CHECK-NEXT:            _d_cond3 = 0.;
// CHECK-NEXT:        *_d_x += (!_cond2[i] + (_cond5[i] == (i == 3))) * _d_s;
// CHECK-NEXT:    }
// CHECK-NEXT:}

double fn71(double x) {
  double s = 0;
  int i = 0;
  while (i < 4) {
    s += (i > 0 && i != 2) ? x : 2 * x;
    ++i;
  }
  return s;
}

// CHECK: void fn71_grad(double x, double *_d_x) {
// CHECK-NEXT:    bool _cond0;
// CHECK-NEXT:    double _d_cond0;
// CHECK-NEXT:    _d_cond0 = 0.;
// CHECK-NEXT:    clad::tape<bool> _cond1 = {};
// CHECK-NEXT:    clad::tape<bool> _cond2 = {};
// CHECK-NEXT:    double _d_s = 0.;
// CHECK-NEXT:    double s = 0;
// CHECK-NEXT:    int _d_i = 0;
// CHECK-NEXT:    int i = 0;
// CHECK-NEXT:    unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:    while (i < 4)
// CHECK-NEXT:        {
// CHECK-NEXT:            _t0++;
// CHECK-NEXT:            {
// CHECK-NEXT:                clad::push(_cond1, i > 0);
// CHECK-NEXT:                if (clad::back(_cond1))
// CHECK-NEXT:                    _cond0 = i != 2;
// CHECK-NEXT:            }
// CHECK-NEXT:            clad::push(_cond2, clad::back(_cond1) && _cond0);
// CHECK-NEXT:            s += clad::back(_cond2) ? x : 2 * x;
// CHECK-NEXT:            ++i;
// CHECK-NEXT:        }
// CHECK-NEXT:    _d_s += 1;
// CHECK-NEXT:    while (_t0)
// CHECK-NEXT:        {
// CHECK-NEXT:            {
// CHECK-NEXT:                {
// CHECK-NEXT:                    if (clad::back(_cond2))
// CHECK-NEXT:                        *_d_x += _d_s;
// CHECK-NEXT:                    else
// CHECK-NEXT:                        *_d_x += 2 * _d_s;
// CHECK-NEXT:                    {
// CHECK-NEXT:                        {
// CHECK-NEXT:                            if (clad::back(_cond1))
// CHECK-NEXT:                                _d_cond0 = 0.;
// CHECK-NEXT:                            clad::pop(_cond1);
// CHECK-NEXT:                        }
// CHECK-NEXT:                        clad::pop(_cond2);
// CHECK-NEXT:                    }
// CHECK-NEXT:                }
// CHECK-NEXT:            }
// CHECK-NEXT:            _t0--;
// CHECK-NEXT:        }
// CHECK-NEXT:}

int main() {
  double result[5] = {};
  TEST(f1, 3); // CHECK-EXEC: {27.00}
  TEST(forEarly, 0); // CHECK-EXEC: {0.00}
  TEST(forEarly, 1.5); // CHECK-EXEC: {9.75}
  TEST(forEarlyWithCounterCondition, 1.5); // CHECK-EXEC: {1.00}
  TEST(forEarlyWithIncrement, 1.5); // CHECK-EXEC: {9.75}
  TEST(forFirstConditionFalse, 0); // CHECK-EXEC: {1.00}
  TEST(forEarlyCounted, 1.5); // CHECK-EXEC: {3.00}
  TEST(forEarlyNested, 1.5); // CHECK-EXEC: {41.25}
  {
    auto g = clad::gradient(forEarlyBreak, "x");
    double dx = 0;
    g.execute(1.5, 0, &dx);
    printf("{%.2f}\n", dx); // CHECK-EXEC: {15.75}
    dx = 0;
    g.execute(1.5, 1, &dx);
    printf("{%.2f}\n", dx); // CHECK-EXEC: {3.00}
    dx = 0;
    g.execute(1.5, 2, &dx);
    printf("{%.2f}\n", dx); // CHECK-EXEC: {9.75}
  }
  {
    auto g = clad::gradient(forEarlyTapedIncrement, "x");
    double dx = 0;
    g.execute(2.0, 0, &dx);
    printf("{%.2f}\n", dx); // CHECK-EXEC: {17.00}
    dx = 0;
    g.execute(2.0, 1, &dx);
    printf("{%.2f}\n", dx); // CHECK-EXEC: {16.00}
    dx = 0;
    g.execute(2.0, 2, &dx);
    printf("{%.2f}\n", dx); // CHECK-EXEC: {5.00}
    dx = 0;
    g.execute(2.0, 3, &dx);
    printf("{%.2f}\n", dx); // CHECK-EXEC: {5.00}
  }
  TEST(f2, 3); // CHECK-EXEC: {59049.00}
  TEST(f3, 3); // CHECK-EXEC: {6.00}
  TEST(f4, 3); // CHECK-EXEC: {27.00}
  TEST(f5, 3); // CHECK-EXEC: {1.00}
  TEST(f_const_local, 3); // CHECK-EXEC: {21.00}

  double p[] = { 1, 2, 3, 4, 5 };

  for (int i = 0; i < 5; i++) result[i] = 0;
  auto f_sum_grad = clad::gradient(f_sum, "p");
  f_sum_grad.execute(p, 5, result);
  printf("{%.2f, %.2f, %.2f, %.2f, %.2f}\n", result[0], result[1], result[2], result[3], result[4]); // CHECK-EXEC: {1.00, 1.00, 1.00, 1.00, 1.00}

  for (int i = 0; i < 5; i++) result[i] = 0;
  auto f_sum_squares_grad = clad::gradient(f_sum_squares, "p");
  f_sum_squares_grad.execute(p, 5, result);
  printf("{%.2f, %.2f, %.2f, %.2f, %.2f}\n", result[0], result[1], result[2], result[3], result[4]); // CHECK-EXEC: {2.00, 4.00, 6.00, 8.00, 10.00}

  for (int i = 0; i < 5; i++) result[i] = 0;
  auto f_log_gaus_d_means = clad::gradient(f_log_gaus, "p"); // == { (x[i] - p[i])/sigma^2 }
  double x[] = { 1, 1, 1, 1, 1 };
  f_log_gaus_d_means.execute(x, p, 5, 2.0, result);
  printf("{%.2f, %.2f, %.2f, %.2f, %.2f}\n", result[0], result[1], result[2], result[3], result[4]); // CHECK-EXEC: {0.00, -0.25, -0.50, -0.75, -1.00}

  TEST_2(f_const, 2, 3);  // CHECK-EXEC: {0.00, 12.00}
  TEST_2(f6, 3, 5);       // CHECK-EXEC: {21.00, 33.00}
  TEST_2(fn7, 3, 5);      // CHECK-EXEC: {18.00, 3.00}
  TEST_2(fn8, 3, 5);      // CHECK-EXEC: {18.00, 3.00}
  TEST_2(fn9, 3, 5);      // CHECK-EXEC: {54.00, 9.00}
  TEST_2(fn10, 3, 5);     // CHECK-EXEC: {18.00, 3.00}
  TEST_2(fn11, 3, 5);     // CHECK-EXEC: {18.00, 3.00}
  TEST_2(fn12, 3, 5);     // CHECK-EXEC: {54.00, 18.00}
  TEST_2(fn13, 3, 5);     // CHECK-EXEC: {3.00, 6.00}
  TEST_2(fn14, 3, 5);     // CHECK-EXEC: {6.00, 5.00}
  TEST_2(fn15, 3, 5);     // CHECK-EXEC: {3.00, 3.00}
  TEST_2(fn16, 3, 5);     // CHECK-EXEC: {10.00, 6.00}
  TEST_2(fn17, 3, 5);     // CHECK-EXEC: {15.00, 9.00}
  TEST_2(fn18, 3, 5);     // CHECK-EXEC: {4.00, 4.00}
  
  INIT_GRADIENT(fn19, "arr");

  double arr[5] = {};
  double d_arr[5] = {};

  TEST_GRADIENT(fn19, 1, arr, 5, d_arr);
  TEST_2(f_loop_init_var, 1, 2); // CHECK-EXEC: {-1.00, 4.00}

  for (int i = 0; i < 5; i++) result[i] = 0;
  auto d_fn20 = clad::gradient(fn20, "arr");
  d_fn20.execute(x, 5, result);
  printf("{%.2f, %.2f, %.2f, %.2f, %.2f}\n", result[0], result[1], result[2], result[3], result[4]); // CHECK-EXEC: {5.00, 5.00, 5.00, 5.00, 5.00}

  TEST(fn21, 5); // CHECK-EXEC: {5.00}
  TEST(fn22, 5); // CHECK-EXEC: {1.00}
  TEST_2(fn23, 3, 5);     // CHECK-EXEC: {5.00, 3.00}
  TEST_2(fn24, 3, 5);     // CHECK-EXEC: {20.00, 12.00}
  TEST_2(fn25, 3, 5);     // CHECK-EXEC: {40.00, 24.00}
  TEST_2(fn26, 3, 5);     // CHECK-EXEC: {5.00, 3.00}
  TEST_2(fn27, 3, 5);     // CHECK-EXEC: {10.00, 6.00}
  TEST_2(fn28, 3, 5);     // CHECK-EXEC: {5.00, 3.00}
  TEST_2(fn29, 3, 5);     // CHECK-EXEC: {5.00, 3.00}
  TEST_2(fn30, 3, 5);     // CHECK-EXEC: {5.00, 3.00}
  TEST_2(fn31, 3, 5);     // CHECK-EXEC: {10.00, 6.00}
  TEST_2(fn32, 3, 5);     // CHECK-EXEC: {45.00, 27.00}
  TEST_2(fn33, 3, 5);     // CHECK-EXEC: {15.00, 9.00}

  TEST_2(fn34, 2, 2); // CHECK-EXEC: {64.00, 32.00}
  TEST_2(fn35, 2, 2); // CHECK-EXEC: {12.00, 4.00}
  TEST_2(fn36, 1, 1); // CHECK-EXEC: {1.75, 0.00}
  TEST_2(fn37, 1, 1); // CHECK-EXEC: {1.00, 1.00}
  TEST_2(fn38, 6, 3); // CHECK-EXEC: {1.00, 1.00}
  TEST(fn39, 9); // CHECK-EXEC: {6.00}
  TEST_2(fn40, 2, 3); // CHECK-EXEC: {14.00, 0.00}
  TEST_2(fn41, 2, 3); // CHECK-EXEC: {1.00, 0.00}
  
  auto d_fn42 = clad::gradient<clad::opts::disable_va>(fn42, "0");
  float x_ = 2.0f;
  layer l{ .w = {{3}, {4}, {5}, {6}}};
  layer d_l{ .w = {{0}, {0}, {0}, {0}}};
  d_fn42.execute(l, x_, &d_l);
  printf("{%.2f, %.2f, %.2f, %.2f}", d_l.w[0].z, d_l.w[1].z, d_l.w[2].z, d_l.w[3].z); // CHECK-EXEC: {1.00, 1.00, 1.00, 1.00}

  for (int i = 0; i < 3; i++) p[i] = i+1; // p = {1, 2, 3}
  for (int i = 0; i < 3; i++) result[i] = 0;
  auto fn43_grad = clad::gradient(fn43, "x");
  fn43_grad.execute(p, 5, result);
  printf("{%.2f, %.2f, %.2f}\n", result[0], result[1], result[2]); // CHECK-EXEC: {-1.00, -0.25, -0.11}

  TEST_2(fn44, 2, 3); // CHECK-EXEC: {1.00, 1.00}
  TEST_2(fn45, 1, 0.5); // CHECK-EXEC: {-50.00, 100.00}
  TEST_2(fn46, 1, 0.5); // CHECK-EXEC: {-50.00, 100.00}

  auto d_fn47 = clad::gradient(fn47, "x, y");
  result[0] = result[1] = 0;
  d_fn47.execute(1, 0.5, 3, result, result + 1);
  printf("{%.2f, %.2f}\n", result[0], result[1]); // CHECK-EXEC: {2.08, 2.30}

  auto d_fn48 = clad::gradient(fn48, "x, y");
  result[0] = result[1] = 0;
  d_fn48.execute(1, 0.5, 3, result, result + 1);
  printf("{%.2f, %.2f}\n", result[0], result[1]); // CHECK-EXEC: {1.00, 1.26}

  TEST_2(fn49, 2, 3); // CHECK-EXEC: {4.00, 2.00}
  TEST(whileCondition, 1.5); // CHECK-EXEC: {15.75}
  TEST(whileCondition, -1.0); // CHECK-EXEC: {-3.00}
  TEST(whileNestedCondition, 1.5); // CHECK-EXEC: {31.50}
  TEST(whileContinueBreak, 1.5); // CHECK-EXEC: {9.00}
  TEST(whileReturn, 1.5); // CHECK-EXEC: {9.75}
  TEST(whileDecrement, 1.5); // CHECK-EXEC: {3.00}
  TEST(whileLogicalAnd, 1.5); // CHECK-EXEC: {15.75}
  TEST(whileTernary, 1.5); // CHECK-EXEC: {9.75}
  TEST(whileCall, 1.5); // CHECK-EXEC: {10.00}
  TEST(whileCheckpointed, 2.0); // CHECK-EXEC: {20.00}
  TEST_2(fn50, 1, 2); // CHECK-EXEC: {-0.83, -0.42}

  auto d_fn51 = clad::gradient<clad::opts::enable_va>(fn51);
  result[0] = 0;
  d_fn51.execute(0, result);
  printf("{%.2f}\n", result[0]); // CHECK-EXEC: {2.00}

  // fn51_call = 25 x^2 + 3 x
  auto d_fn51_call = clad::gradient<clad::opts::enable_va>(fn51_call);
  result[0] = 0;
  d_fn51_call.execute(2, result);
  printf("{%.2f}\n", result[0]); // CHECK-EXEC: {103.00}

  auto d_fn51_const_call = clad::gradient(fn51_const_call);
  result[0] = 0;
  d_fn51_const_call.execute(2, result);
  printf("{%.2f}\n", result[0]); // CHECK-EXEC: {103.00}

  double w52[2] = {1, 2};
  auto d_fn52 = clad::gradient(fn52, "x");
  result[0] = 0;
  d_fn52.execute(3, w52, result);
  printf("{%.2f}\n", result[0]); // CHECK-EXEC: {18.00}

  double x53[4] = {1, 2, 3, 4}, d53[4] = {0};
  clad::gradient(fn53, "x").execute(x53, 2, d53);
  printf("{%.2f, %.2f, %.2f, %.2f}\n", d53[0], d53[1], d53[2], d53[3]); // CHECK-EXEC: {-8.00, {{-?}}0.00, 8.00, 8.00}

  double x54[3] = {1, 2, 3}, d54[3] = {0};
  clad::gradient(fn54).execute(x54, d54);
  printf("{%.2f, %.2f, %.2f}\n", d54[0], d54[1], d54[2]); // CHECK-EXEC: {3.00, 12.00, 27.00}

  double x55[3] = {1, 2, 3}, d55[3] = {0};
  clad::gradient(fn55).execute(x55, d55);
  printf("{%.2f, %.2f, %.2f}\n", d55[0], d55[1], d55[2]); // CHECK-EXEC: {4.00, 32.00, 108.00}

  double x56[3] = {0.5, 1.5, 1.2}, d56[3] = {0};
  clad::gradient(fn56).execute(x56, d56);
  printf("{%.2f, %.2f, %.2f}\n", d56[0], d56[1], d56[2]); // CHECK-EXEC: {0.01, -279.10, -139.48}
  TEST(fn59, 1); // CHECK-EXEC: {20.00}
  TEST(fn60, 0.5); // CHECK-EXEC: {74.25}
  TEST(fn67, 2); // CHECK-EXEC: {331008.00}

  TEST(fn57, 3); // CHECK-EXEC: {57.00}
  TEST(fn58, 3); // CHECK-EXEC: {165.00}
  TEST(fn61, 3); // CHECK-EXEC: {57.00}
  TEST(fn62, 3); // CHECK-EXEC: {45.00}
  TEST(fn63, 3); // CHECK-EXEC: {69.00}
  TEST(fn64, 3); // CHECK-EXEC: {69.00}
  TEST(fn65, 3); // CHECK-EXEC: {141.00}
  TEST(fn66, 3); // CHECK-EXEC: {57.00}
  TEST(fn68, 3); // CHECK-EXEC: {2.00}
  TEST(fn69, 3); // CHECK-EXEC: {3.00}
  TEST(fn70, 3); // CHECK-EXEC: {5.00}
  TEST(fn71, 3); // CHECK-EXEC: {6.00}
}
