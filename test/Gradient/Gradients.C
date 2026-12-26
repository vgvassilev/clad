// RUN: %cladnumdiffclang %s -I%S/../../include -oGradients.out -Xclang -verify 2>&1 | %filecheck %s
// RUN: ./Gradients.out | %filecheck_exec %s
// RUN: %cladnumdiffclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s  -I%S/../../include -oGradients.out
// RUN: ./Gradients.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cmath>

#include "../TestUtils.h"

__attribute__((always_inline)) double f_add1(double x, double y);

__attribute__((always_inline)) double f_add1(double x, double y) {
  return x + y;
}

//CHECK: {{[__attribute__((always_inline))]*}}void f_add1_grad(double x, double y, double *_d_x, double *_d_y){{[ __attribute__((always_inline))]*}} {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 1.;
//CHECK-NEXT:           *_d_y += 1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_add1_grad(double x, double y, double *_d_x, double *_d_y);

double f_add2(double x, double y) {
  return 3*x + 4*y;
}

//CHECK:   void f_add2_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 3 * 1.;
//CHECK-NEXT:           *_d_y += 4 * 1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_add2_grad(double x, double y, double *_d_x, double *_d_y);

double f_add3(double x, double y) {
  return 3*x + 4*y*4;
}

//CHECK:   void f_add3_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 3 * 1.;
//CHECK-NEXT:           *_d_y += 4 * 1. * 4;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_add3_grad(double x, double y, double *_d_x, double *_d_y);

double f_sub1(double x, double y) {
  return x - y;
}

//CHECK:   void f_sub1_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 1.;
//CHECK-NEXT:           *_d_y += -1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }
void f_sub1_grad(double x, double y, double *_d_x, double *_d_y);

double f_sub2(double x, double y) {
  return 3*x - 4*y;
}

//CHECK:   void f_sub2_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 3 * 1.;
//CHECK-NEXT:           *_d_y += 4 * -1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_sub2_grad(double x, double y, double *_d_x, double *_d_y);

double f_mult1(double x, double y) {
  return x*y;
}

//CHECK:   void f_mult1_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 1. * y;
//CHECK-NEXT:           *_d_y += x * 1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_mult1_grad(double x, double y, double *_d_x, double *_d_y);

double f_mult2(double x, double y) {
   return 3*x*4*y;
}

//CHECK:   void f_mult2_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 3 * 1. * y * 4;
//CHECK-NEXT:           *_d_y += 3 * x * 4 * 1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_mult2_grad(double x, double y, double *_d_x, double *_d_y);

double f_div1(double x, double y) {
  return x/y;
}

//CHECK:   void f_div1_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 1. / y;
//CHECK-NEXT:           double _r0 = 1. * -(x / (y * y));
//CHECK-NEXT:           *_d_y += _r0;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_div1_grad(double x, double y, double *_d_x, double *_d_y);

double f_div2(double x, double y) {
  return 3*x/(4*y);
}

//CHECK:   void f_div2_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       double _t0 = (4 * y);
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 3 * 1. / _t0;
//CHECK-NEXT:           double _r0 = 1. * -(3 * x / (_t0 * _t0));
//CHECK-NEXT:           *_d_y += 4 * _r0;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_div2_grad(double x, double y, double *_d_x, double *_d_y);

double f_div3(double x, double y) {
    return (x = y) / (y * y);
}

//CHECK: void f_div3_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:     double _t1 = (x = y);
//CHECK-NEXT:     double _t0 = (y * y);
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += 1. / _t0;
//CHECK-NEXT:         *_d_y += *_d_x;
//CHECK-NEXT:         *_d_x = 0.;
//CHECK-NEXT:         double _r0 = 1. * -(_t1 / (_t0 * _t0));
//CHECK-NEXT:         *_d_y += _r0 * y;
//CHECK-NEXT:         *_d_y += y * _r0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT: }

void f_div3_grad(double x, double y, double *_d_x, double *_d_y);

double f_c(double x, double y) {
  return -x*y + (x + y)*(x/y) - x*x;
}

//CHECK:   void f_c_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += -1. * y;
//CHECK-NEXT:           *_d_y += -x * 1.;
//CHECK-NEXT:           *_d_x += 1. * (x / y);
//CHECK-NEXT:           *_d_y += 1. * (x / y);
//CHECK-NEXT:           *_d_x += (x + y) * 1. / y;
//CHECK-NEXT:           double _r0 = (x + y) * 1. * -(x / (y * y));
//CHECK-NEXT:           *_d_y += _r0;
//CHECK-NEXT:           *_d_x += -1. * x;
//CHECK-NEXT:           *_d_x += x * -1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_c_grad(double x, double y, double *_d_x, double *_d_y);

double f_rosenbrock(double x, double y) {
  return (x - 1) * (x - 1) + 100 * (y - x * x) * (y - x * x);
}

//CHECK:   void f_rosenbrock_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 1. * (x - 1);
//CHECK-NEXT:           *_d_x += (x - 1) * 1.;
//CHECK-NEXT:           *_d_y += 100 * 1. * (y - x * x);
//CHECK-NEXT:           *_d_x += -100 * 1. * (y - x * x) * x;
//CHECK-NEXT:           *_d_x += x * -100 * 1. * (y - x * x);
//CHECK-NEXT:           *_d_y += 100 * (y - x * x) * 1.;
//CHECK-NEXT:           *_d_x += -100 * (y - x * x) * 1. * x;
//CHECK-NEXT:           *_d_x += x * -100 * (y - x * x) * 1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_rosenbrock_grad(double x, double y, double *_d_x, double *_d_y);

double f_cond1(double x, double y) {
  return (x > y ? x : y);
}

//CHECK:   void f_cond1_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     if (x > y)
//CHECK-NEXT:           *_d_x += 1.;
//CHECK-NEXT:       else
//CHECK-NEXT:           *_d_y += 1.;
//CHECK-NEXT:   }

void f_cond1_grad(double x, double y, double *_d_x, double *_d_y);

double f_cond2(double x, double y) {
  return (x > y ? x : (y > 0 ? y : -y));
}

//CHECK:   void f_cond2_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     if (x > y)
//CHECK-NEXT:           *_d_x += 1.;
//CHECK-NEXT:     else if (y > 0)
//CHECK-NEXT:           *_d_y += 1.;
//CHECK-NEXT:       else
//CHECK-NEXT:           *_d_y += -1.;
//CHECK-NEXT:   }

void f_cond2_grad(double x, double y, double *_d_x, double *_d_y);

double f_cond3(double x, double c) {
  return (c > 0 ? x + c : x - c);
}

//CHECK:   void f_cond3_grad(double x, double c, double *_d_x, double *_d_c) {
//CHECK-NEXT:     if (c > 0) {
//CHECK-NEXT:           *_d_x += 1.;
//CHECK-NEXT:           *_d_c += 1.;
//CHECK-NEXT:       } else {
//CHECK-NEXT:           *_d_x += 1.;
//CHECK-NEXT:           *_d_c += -1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

void f_cond3_grad(double x, double c, double *_d_x, double *_d_y);

double f_cond4(double x, double y) {
    int i = 0;
    double arr[] = {x, y};
    if (x > 0) {
        y = arr[i] * x;
    }
    return y;
}

//CHECK:   void f_cond4_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.;
//CHECK-NEXT:       bool _cond0;
//CHECK-NEXT:       int _d_i = 0;
//CHECK-NEXT:       int i = 0;
//CHECK-NEXT:       double _d_arr[2] = {0.};
//CHECK-NEXT:       double arr[2] = {x, y};
//CHECK-NEXT:       {
//CHECK-NEXT:       _cond0 = x > 0;
//CHECK-NEXT:       if (_cond0) {
//CHECK-NEXT:           y = arr[i] * x;
//CHECK-NEXT:       }
//CHECK-NEXT:       }
//CHECK-NEXT:       *_d_y += 1.;
//CHECK-NEXT:       if (_cond0) {
//CHECK-NEXT:           {
//CHECK-NEXT:               double _r_d0 = *_d_y;
//CHECK-NEXT:               *_d_y = 0.;
//CHECK-NEXT:               _d_arr[i] += _r_d0 * x;
//CHECK-NEXT:               *_d_x += arr[i] * _r_d0;
//CHECK-NEXT:           }
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += _d_arr[0];
//CHECK-NEXT:           *_d_y += _d_arr[1];
//CHECK-NEXT:       }
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT:   }

void f_cond4_grad(double x, double c, double *_d_x, double *_d_y);

double f_if1(double x, double y) {
  if (x > y)
    return x;
  else
    return y;
}

//CHECK:   void f_if1_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = x > y;
//CHECK-NEXT:             if (_cond0)
//CHECK-NEXT:                 return;
//CHECK-NEXT:             else
//CHECK-NEXT:                 return;
//CHECK-NEXT:         }
//CHECK-NEXT:     });
//CHECK-NEXT:     if (_cond0)
//CHECK-NEXT:         *_d_x += 1.;
//CHECK-NEXT:     else
//CHECK-NEXT:         *_d_y += 1.;
//CHECK-NEXT: }

void f_if1_grad(double x, double y, double *_d_x, double *_d_y);

double f_if2(double x, double y) {
  if (x > y)
    return x;
  else if (y > 0)
    return y;
  else
    return -y;
}

//CHECK:   void f_if2_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     bool _cond1 = false;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = x > y;
//CHECK-NEXT:             if (_cond0)
//CHECK-NEXT:                 return;
//CHECK-NEXT:             else {
//CHECK-NEXT:                 _cond1 = y > 0;
//CHECK-NEXT:                 if (_cond1)
//CHECK-NEXT:                     return;
//CHECK-NEXT:                 else
//CHECK-NEXT:                     return;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:     });
//CHECK-NEXT:     if (_cond0)
//CHECK-NEXT:         *_d_x += 1.;
//CHECK-NEXT:     else if (_cond1)
//CHECK-NEXT:         *_d_y += 1.;
//CHECK-NEXT:     else
//CHECK-NEXT:         *_d_y += -1.;
//CHECK-NEXT: }

void f_if2_grad(double x, double y, double *_d_x, double *_d_y);

struct S {
  double c1;
  double c2;
  double f(double x, double y) {
    return c1 * x + c2 * y;
  }

  //CHECK:   void S::f_grad(double x, double y, S *_d_this, double *_d_x, double *_d_y) {
  //CHECK-NEXT:       {
  //CHECK-NEXT:           _d_this->c1 += 1. * x;
  //CHECK-NEXT:           *_d_x += this->c1 * 1.;
  //CHECK-NEXT:           _d_this->c2 += 1. * y;
  //CHECK-NEXT:           *_d_y += this->c2 * 1.;
  //CHECK-NEXT:       }
  //CHECK-NEXT:   }

  void f_grad(double x, double y, double *_d_x, double *_d_y);
};

double sum_of_powers(double x, double y, double z, double p) {
  return std::pow(x, p) + std::pow(y, p) + std::pow(z, p);
}

namespace clad {
namespace custom_derivatives {
  void sum_of_powers_pullback(double x,
                          double y,
                          double z,
                          double p,
                          double pullback,
                          double* _d_x,
                          double* _d_y,
                          double* _d_z,
                          double* _d_p) {
    *_d_x += clad::custom_derivatives::std::pow_pushforward(x, p, 1.0, 0.0).pushforward * pullback;
    *_d_p += clad::custom_derivatives::std::pow_pushforward(x, p, 0.0, 1.0).pushforward * pullback;
    *_d_y += clad::custom_derivatives::std::pow_pushforward(y, p, 1.0, 0.0).pushforward * pullback;
    *_d_p += clad::custom_derivatives::std::pow_pushforward(y, p, 0.0, 1.0).pushforward * pullback;
    *_d_z += clad::custom_derivatives::std::pow_pushforward(z, p, 1.0, 0.0).pushforward * pullback;
    *_d_p += clad::custom_derivatives::std::pow_pushforward(z, p, 0.0, 1.0).pushforward * pullback;
  }
}
}

double f_norm(double x, double y, double z, double d) {
  return std::pow(sum_of_powers(x, y, z, d), 1/d);
}

void f_norm_grad(double x,
                 double y,
                 double z,
                 double d,
                 double* _d_x,
                 double* _d_y,
                 double* _d_z,
                 double* _d_d);
//CHECK:   void f_norm_grad(double x, double y, double z, double d, double *_d_x, double *_d_y, double *_d_z, double *_d_d) {
//CHECK-NEXT:       {
//CHECK-NEXT:           double _r0 = 0.;
//CHECK-NEXT:           double _r5 = 0.;
//CHECK-NEXT:           clad::custom_derivatives::std::pow_pullback(sum_of_powers(x, y, z, d), 1 / d, 1., &_r0, &_r5);
//CHECK-NEXT:           double _r1 = 0.;
//CHECK-NEXT:           double _r2 = 0.;
//CHECK-NEXT:           double _r3 = 0.;
//CHECK-NEXT:           double _r4 = 0.;
//CHECK-NEXT:           clad::custom_derivatives::sum_of_powers_pullback(x, y, z, d, _r0, &_r1, &_r2, &_r3, &_r4);
//CHECK-NEXT:           *_d_x += _r1;
//CHECK-NEXT:           *_d_y += _r2;
//CHECK-NEXT:           *_d_z += _r3;
//CHECK-NEXT:           *_d_d += _r4;
//CHECK-NEXT:           double _r6 = _r5 * -(1 / (d * d));
//CHECK-NEXT:           *_d_d += _r6;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

double f_pow_zero(double x, double y) {
  return std::pow(x, y);
}
void f_pow_zero_grad(double x, double y, double *_d_x, double *_d_y);
// CHECK:   void f_pow_zero_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:       {
// CHECK-NEXT:           double _r0 = 0.;
// CHECK-NEXT:           double _r1 = 0.;
// CHECK-NEXT:           clad::custom_derivatives::std::pow_pullback(x, y, 1., &_r0, &_r1);
// CHECK-NEXT:           *_d_x += _r0;
// CHECK-NEXT:           *_d_y += _r1;
// CHECK-NEXT:       }
// CHECK-NEXT:   }

double f_sin(double x, double y) {
  return (std::sin(x) + std::sin(y))*(x + y);
}

void f_sin_grad(double x, double y, double *_d_x, double *_d_y);
//CHECK:   void f_sin_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       double _t0 = (std::sin(x) + std::sin(y));
//CHECK-NEXT:       {
//CHECK-NEXT:           double _r0 = 0.;
//CHECK-NEXT:           _r0 += 1. * (x + y) * clad::custom_derivatives::std::sin_pushforward(x, 1.).pushforward;
//CHECK-NEXT:           *_d_x += _r0;
//CHECK-NEXT:           double _r1 = 0.;
//CHECK-NEXT:           _r1 += 1. * (x + y) * clad::custom_derivatives::std::sin_pushforward(y, 1.).pushforward;
//CHECK-NEXT:           *_d_y += _r1;
//CHECK-NEXT:           *_d_x += _t0 * 1.;
//CHECK-NEXT:           *_d_y += _t0 * 1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

unsigned f_types(int x, float y, double z) {
  return x + y + z;
}

void f_types_grad(int x,
                  float y,
                  double z,
                  int *_d_x,
                  float *_d_y,
                  double *_d_z);
//CHECK:   void f_types_grad(int x, float y, double z, int *_d_x, float *_d_y, double *_d_z) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 1U;
//CHECK-NEXT:           *_d_y += 1U;
//CHECK-NEXT:           *_d_z += 1U;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

double f_decls1(double x, double y) {
  double a = 3 * x;
  double b = 5 * y;
  double c = a + b;
  return 2 * c;
}

void f_decls1_grad(double x, double y, double *_d_x, double *_d_y);
//CHECK:   void f_decls1_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       double _d_a = 0.;
//CHECK-NEXT:       double a = 3 * x;
//CHECK-NEXT:       double _d_b = 0.;
//CHECK-NEXT:       double b = 5 * y;
//CHECK-NEXT:       double _d_c = 0.;
//CHECK-NEXT:       double c = a + b;
//CHECK-NEXT:       _d_c += 2 * 1.;
//CHECK-NEXT:       {
//CHECK-NEXT:           _d_a += _d_c;
//CHECK-NEXT:           _d_b += _d_c;
//CHECK-NEXT:       }
//CHECK-NEXT:       *_d_y += 5 * _d_b;
//CHECK-NEXT:       *_d_x += 3 * _d_a;
//CHECK-NEXT:   }

double f_decls2(double x, double y) {
  double a = x * x;
  double b = x * y;
  double c = y * y;
  return a + 2 * b + c;
}

void f_decls2_grad(double x, double y, double *_d_x, double *_d_y);
//CHECK:   void f_decls2_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       double _d_a = 0.;
//CHECK-NEXT:       double a = x * x;
//CHECK-NEXT:       double _d_b = 0.;
//CHECK-NEXT:       double b = x * y;
//CHECK-NEXT:       double _d_c = 0.;
//CHECK-NEXT:       double c = y * y;
//CHECK-NEXT:       {
//CHECK-NEXT:           _d_a += 1.;
//CHECK-NEXT:           _d_b += 2 * 1.;
//CHECK-NEXT:           _d_c += 1.;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_y += _d_c * y;
//CHECK-NEXT:           *_d_y += y * _d_c;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += _d_b * y;
//CHECK-NEXT:           *_d_y += x * _d_b;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += _d_a * x;
//CHECK-NEXT:           *_d_x += x * _d_a;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

double f_decls3(double x, double y) {
  double a = 3 * x;
  double c = 333 * y;
  if (x > 1)
    return 2 * a;
  else if (x < -1)
    return -2 * a;
  double b = a * a;
  return b;
}

void f_decls3_grad(double x, double y, double *_d_x, double *_d_y);
//CHECK:   void f_decls3_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     int _returnedAt0 = 2;
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     bool _cond1 = false;
//CHECK-NEXT:     double _d_a = 0.;
//CHECK-NEXT:     double a = 3 * x;
//CHECK-NEXT:     double c = 333 * y;
//CHECK-NEXT:     double _d_b = 0.;
//CHECK-NEXT:     double b = 0.;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = x > 1;
//CHECK-NEXT:             if (_cond0)
//CHECK-NEXT:                 return;
//CHECK-NEXT:             else {
//CHECK-NEXT:                 _cond1 = x < -1;
//CHECK-NEXT:                 if (_cond1) {
//CHECK-NEXT:                     _returnedAt0 = 1;
//CHECK-NEXT:                     return;
//CHECK-NEXT:                 }
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:         b = a * a;
//CHECK-NEXT:         _d_b += 1.;
//CHECK-NEXT:     });
//CHECK-NEXT:     if (1 < _returnedAt0)
//CHECK-NEXT:         if (!_cond0) {
//CHECK-NEXT:             _d_a += _d_b * a;
//CHECK-NEXT:             _d_a += a * _d_b;
//CHECK-NEXT:         }
//CHECK-NEXT:     if (_cond0)
//CHECK-NEXT:         _d_a += 2 * 1.;
//CHECK-NEXT:     else if (_cond1) {
//CHECK-NEXT:         _d_a += -2 * 1.;
//CHECK-NEXT:         _returnedAt0 = 2;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += 3 * _d_a;
//CHECK-NEXT: }

double f_issue138(double x, double y) {
    double _t1 = 1; // expect it not to collide with _t*
    return x*x*x*x + y*y*y*y;
}

void f_issue138_grad(double x, double y, double *_d_x, double *_d_y);
//CHECK:   void f_issue138_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _t1 = 1;
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += 1. * x * x * x;
//CHECK-NEXT:           *_d_x += x * 1. * x * x;
//CHECK-NEXT:           *_d_x += x * x * 1. * x;
//CHECK-NEXT:           *_d_x += x * x * x * 1.;
//CHECK-NEXT:           *_d_y += 1. * y * y * y;
//CHECK-NEXT:           *_d_y += y * 1. * y * y;
//CHECK-NEXT:           *_d_y += y * y * 1. * y;
//CHECK-NEXT:           *_d_y += y * y * y * 1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

double f_const(const double a, const double b) {
  return a * b;
}

void f_const_grad(const double a, const double b, double *_d_a, double *_d_b);
//CHECK:   void f_const_grad(const double a, const double b, double *_d_a, double *_d_b) {
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_a += 1. * b;
//CHECK-NEXT:           *_d_b += a * 1.;
//CHECK-NEXT:       }
//CHECK-NEXT:   }

double f_const_reference(double i, double j) {
  double a = i;
  const double& ar = a;
  double res = 2*ar;
  return res;
}
void f_const_reference_grad(double i, double j, double *_d_i, double *_d_j);
//CHECK: void f_const_reference_grad(double i, double j, double *_d_i, double *_d_j) {
//CHECK-NEXT:    double _d_a = 0.;
//CHECK-NEXT:    double a = i;
//CHECK-NEXT:    double &_d_ar = _d_a;
//CHECK-NEXT:    const double &ar = a;
//CHECK-NEXT:    double _d_res = 0.;
//CHECK-NEXT:    double res = 2 * ar;
//CHECK-NEXT:    _d_res += 1.;
//CHECK-NEXT:    _d_ar += 2 * _d_res;
//CHECK-NEXT:    *_d_i += _d_a;
//CHECK-NEXT:}
double f_const02(double i, double j) {
  const double a = i;
  double res = a;
  return res;
}
void f_const02_grad(double i, double j, double *_d_i, double *_d_j);
//CHECK:  void f_const02_grad(double i, double j, double *_d_i, double *_d_j) {
//CHECK-NEXT:       double _d_a = 0.;
//CHECK-NEXT:       const double a = i;
//CHECK-NEXT:       double _d_res = 0.;
//CHECK-NEXT:       double res = a;
//CHECK-NEXT:       _d_res += 1.;
//CHECK-NEXT:       _d_a += _d_res;
//CHECK-NEXT:       *_d_i += _d_a;
//CHECK-NEXT: }

float running_sum(float* p, int n) {
  for (int i = 1; i < n; i++) {
    p[i] += p[i - 1];
  }
  return p[n - 1];
}

// CHECK: void running_sum_grad(float *p, int n, float *_d_p, int *_d_n) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 1; i < n; i++) {
// CHECK-NEXT:         p[i] += p[i - 1];
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_p[n - 1] += 1.F;
// CHECK-NEXT:     for (_t0 = n > 1 ? ((unsigned {{int|long|long long}})n - 1{{U|UL|ULL}}) : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         {
// CHECK-NEXT:             float _r_d0 = _d_p[i];
// CHECK-NEXT:             _d_p[i - 1] += _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double global = 7; // expected-warning {{gradient uses a global variable 'global'; rerunning the gradient requires 'global' to be reset}}
// CHECK: double _d_global = 0.;

double fn_global_var_use(double i, double j) {
  double& ref = global;
  return ref * i;
}

// CHECK: void fn_global_var_use_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     _d_global = 0.;
// CHECK-NEXT:     double &_d_ref = _d_global;
// CHECK-NEXT:     double &ref = global;
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_ref += 1. * i;
// CHECK-NEXT:         *_d_i += ref * 1.;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double fn_increment_in_return(double i, double j) {
  double temp = i;
  return (++i) * temp; // (i+1)*i
}
void fn_increment_in_return_grad(double i, double j, double *_d_i, double *_d_j);

// CHECK: void fn_increment_in_return_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double _d_i0 = *_d_i;
// CHECK-NEXT:     *_d_i = 0.;
// CHECK-NEXT:     double _d_temp = 0.;
// CHECK-NEXT:     double temp = i;
// CHECK-NEXT:     double _t0 = ++i;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_i += 1. * temp;
// CHECK-NEXT:         _d_temp += _t0 * 1.;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_i += _d_temp;
// CHECK-NEXT:     *_d_i += _d_i0;
// CHECK-NEXT: }

template<size_t N>
double fn_template_non_type(double x) {
  const size_t maxN = 53;
  const size_t m = maxN < N ? maxN : N;
  return x*m;
}

// CHECK: void fn_template_non_type_grad(double x, double *_d_x) {
// CHECK-NEXT:     size_t _d_maxN = {{0U|0UL}};
// CHECK-NEXT:     const size_t maxN = 53;
// CHECK-NEXT:     bool _cond0 = maxN < {{15U|15UL|15ULL}};
// CHECK-NEXT:     size_t _d_m = {{0U|0UL}};
// CHECK-NEXT:     const size_t m = _cond0 ? maxN : {{15U|15UL|15ULL}};
// CHECK-NEXT:     *_d_x += 1. * m;
// CHECK-NEXT:     if (_cond0)
// CHECK-NEXT:         _d_maxN += _d_m;
// CHECK-NEXT: }

double fn_div(double x) {
  return -0.5 / x;
}

// CHECK: void fn_div_grad(double x, double *_d_x) {
// CHECK-NEXT:   {
// CHECK-NEXT:       double _r0 = 1. * -(-0.5 / (x * x));
// CHECK-NEXT:       *_d_x += _r0;
// CHECK-NEXT:   }
// CHECK-NEXT: }

double fn_cond_decl(double x, double y) {
    int flag = 1;
    if (int cond = flag)
        return y*y;
    return x*x + y*y;
} // = y^2

//CHECK:        void fn_cond_decl_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     int _d_cond = 0;
//CHECK-NEXT:     int cond = 0;
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     int _d_flag = 0;
//CHECK-NEXT:     int flag = 1;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = cond = flag;
//CHECK-NEXT:             if (_cond0)
//CHECK-NEXT:                 return;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             *_d_x += 1. * x;
//CHECK-NEXT:             *_d_x += x * 1.;
//CHECK-NEXT:             *_d_y += 1. * y;
//CHECK-NEXT:             *_d_y += y * 1.;
//CHECK-NEXT:         }
//CHECK-NEXT:     });
//CHECK-NEXT:     {
//CHECK-NEXT:         if (_cond0) {
//CHECK-NEXT:             *_d_y += 1. * y;
//CHECK-NEXT:             *_d_y += y * 1.;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             _d_flag += _d_cond;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT: }

// scale_if writes through a pointer, so it gets a reverse_forw, which keeps
// the condition's variable where it is declared: the condition is that
// variable.
void scale_if(double* p, int n) {
  if (int k = n)
    p[0] = p[0] * k;
}

double fn_cond_decl_forw(double x) {
  double p[1] = {x};
  scale_if(p, 2);
  return p[0] * x;
} // = 2 x^2

//CHECK:        void scale_if_reverse_forw(double *p, int n, double *_d_p, int _d_n, clad::restore_tracker &_tracker0) {
//CHECK-NEXT:     bool _cond0;
//CHECK-NEXT:     {
//CHECK-NEXT:         int k = n;
//CHECK-NEXT:         int _d_k = 0;
//CHECK-NEXT:         _cond0 = k;
//CHECK-NEXT:         if (_cond0) {

double fn_cond_side_eff(double x) {
    if (x += x) {
        return x;
    }
    return x;
} // = 2x

//CHECK:         void fn_cond_side_eff_grad(double x, double *_d_x) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = x += x;
//CHECK-NEXT:             if (_cond0) {
//CHECK-NEXT:                 return;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:         *_d_x += 1.;
//CHECK-NEXT:     });
//CHECK-NEXT:     {
//CHECK-NEXT:         if (_cond0) {
//CHECK-NEXT:             *_d_x += 1.;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             double _r_d0 = *_d_x;
//CHECK-NEXT:             *_d_x += _r_d0;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT: }

double fn_cond_init(double x) {
    if (int a = 12; a <= 0) {
        return x+x*x;
    }
    return x;
} // = x

//CHECK:          void fn_cond_init_grad(double x, double *_d_x) {
//CHECK-NEXT:     int _d_a = 0;
//CHECK-NEXT:     int a = 0;
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             a = 12;
//CHECK-NEXT:             _cond0 = a <= 0;
//CHECK-NEXT:             if (_cond0) {
//CHECK-NEXT:                 return;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:         *_d_x += 1.;
//CHECK-NEXT:     });
//CHECK-NEXT:     if (_cond0) {
//CHECK-NEXT:         {
//CHECK-NEXT:             *_d_x += 1.;
//CHECK-NEXT:             *_d_x += 1. * x;
//CHECK-NEXT:             *_d_x += x * 1.;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT: }

double fn_null_stmts(double x) {
  return x;
  ;
  ;
} // = x

//CHECK: void fn_null_stmts_grad(double x, double *_d_x) {
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         return;
//CHECK-NEXT:         ;
//CHECK-NEXT:         ;
//CHECK-NEXT:     });
//CHECK-NEXT:     ;
//CHECK-NEXT:     ;
//CHECK-NEXT:     *_d_x += 1.;
//CHECK-NEXT: }

double fn_const_cond_op(double x) {
  return x + (x > 0 ? 1.0 : 0.0);
}

//CHECK:               void fn_const_cond_op_grad(double x, double *_d_x) {
//CHECK-NEXT:              *_d_x += 1.;
//CHECK-NEXT:          }


double fn_empty_if_block(double x) {
  double res = 0;
  if (x > 0)
    ;
  return res;
}

//CHECK:void fn_empty_if_block_grad(double x, double *_d_x) {
//CHECK-NEXT:    bool _cond0;
//CHECK-NEXT:    double _d_res = 0.;
//CHECK-NEXT:    double res = 0;
//CHECK-NEXT:    {
//CHECK-NEXT:        _cond0 = x > 0;
//CHECK-NEXT:        if (_cond0)
//CHECK-NEXT:            ;
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_res += 1.;
//CHECK-NEXT:    if (_cond0)
//CHECK-NEXT:        ;
//CHECK-NEXT:}

double fn_deleted_if_block(double x) {
  double* d = nullptr;
  double res = 0;
  if (x > 0)
    delete[] d;
  return res;
}

//CHECK:void fn_deleted_if_block_grad(double x, double *_d_x) {
//CHECK-NEXT:    bool _cond0;
//CHECK-NEXT:    double *_d_d = nullptr;
//CHECK-NEXT:    double *d = nullptr;
//CHECK-NEXT:    double _d_res = 0.;
//CHECK-NEXT:    double res = 0;
//CHECK-NEXT:    {
//CHECK-NEXT:        _cond0 = x > 0;
//CHECK-NEXT:        if (_cond0) {
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_res += 1.;
//CHECK-NEXT:    delete [] d;
//CHECK-NEXT:    delete [] _d_d;
//CHECK-NEXT:}

double fn_empty_if_else(double x) {
  double res = 0;
  if ((res = 0))
    ; else {
    res = 5 * x;
    }
  return res;
}

//CHECK: void fn_empty_if_else_grad(double x, double *_d_x) {
//CHECK-NEXT:    bool _cond0;
//CHECK-NEXT:    double _d_res = 0.;
//CHECK-NEXT:    double res = 0;
//CHECK-NEXT:    {
//CHECK-NEXT:        _cond0 = (res = 0);
//CHECK-NEXT:        if (_cond0)
//CHECK-NEXT:            ;
//CHECK-NEXT:        else {
//CHECK-NEXT:            res = 5 * x;
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:    _d_res += 1.;
//CHECK-NEXT:    {
//CHECK-NEXT:        if (_cond0)
//CHECK-NEXT:            ;
//CHECK-NEXT:        else {
//CHECK-NEXT:            {
//CHECK-NEXT:                *_d_x += 5 * _d_res;
//CHECK-NEXT:                _d_res = 0.;
//CHECK-NEXT:            }
//CHECK-NEXT:        }
//CHECK-NEXT:        {
//CHECK-NEXT:            _d_res = 0.;
//CHECK-NEXT:        }
//CHECK-NEXT:    }
//CHECK-NEXT:}

double fn_cond_false(double i, double j) {
  double res = 0;
  if (i*j && res > 0) {
    res = 6 * i * j;
  }
  return res;
}

// CHECK: void fn_cond_false_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:    bool _cond0;
// CHECK-NEXT:    double _d_cond0;
// CHECK-NEXT:    _d_cond0 = 0.;
// CHECK-NEXT:    bool _cond1;
// CHECK-NEXT:    bool _cond2;
// CHECK-NEXT:    double _d_res = 0.;
// CHECK-NEXT:    double res = 0;
// CHECK-NEXT:    {
// CHECK-NEXT:        {
// CHECK-NEXT:            _cond1 = i * j;
// CHECK-NEXT:            if (_cond1)
// CHECK-NEXT:                _cond0 = res > 0;
// CHECK-NEXT:        }
// CHECK-NEXT:        _cond2 = _cond1 && _cond0;
// CHECK-NEXT:        if (_cond2) {
// CHECK-NEXT:            res = 6 * i * j;
// CHECK-NEXT:        }
// CHECK-NEXT:    }
// CHECK-NEXT:    _d_res += 1.;
// CHECK-NEXT:    {
// CHECK-NEXT:        if (_cond2) {
// CHECK-NEXT:            {
// CHECK-NEXT:                *_d_i += 6 * _d_res * j;
// CHECK-NEXT:                *_d_j += 6 * i * _d_res;
// CHECK-NEXT:                _d_res = 0.;
// CHECK-NEXT:            }
// CHECK-NEXT:        }
// CHECK-NEXT:        {
// CHECK-NEXT:            if (_cond1)
// CHECK-NEXT:                _d_cond0 = 0.;
// CHECK-NEXT:        }
// CHECK-NEXT:    }
// CHECK-NEXT:}

double fn_cond_add_assign(double i, double j) {
  double res = 0;
  if ((res = 2 * i * j) && (res += 3 * i * j) && (res += 5 * i * j)) {
    res += 6 * i * j;
  }
  return res;
}

// CHECK: void fn_cond_add_assign_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:    bool _cond0;
// CHECK-NEXT:    double _d_cond0;
// CHECK-NEXT:    _d_cond0 = 0.;
// CHECK-NEXT:    bool _cond1;
// CHECK-NEXT:    double _d_cond1;
// CHECK-NEXT:    _d_cond1 = 0.;
// CHECK-NEXT:    bool _cond2;
// CHECK-NEXT:    bool _cond3;
// CHECK-NEXT:    bool _cond4;
// CHECK-NEXT:    double _d_res = 0.;
// CHECK-NEXT:    double res = 0;
// CHECK-NEXT:    {
// CHECK-NEXT:        {
// CHECK-NEXT:            {
// CHECK-NEXT:                _cond2 = (res = 2 * i * j);
// CHECK-NEXT:                if (_cond2)
// CHECK-NEXT:                    _cond1 = (res += 3 * i * j);
// CHECK-NEXT:            }
// CHECK-NEXT:            _cond3 = _cond2 && _cond1;
// CHECK-NEXT:            if (_cond3)
// CHECK-NEXT:                _cond0 = (res += 5 * i * j);
// CHECK-NEXT:        }
// CHECK-NEXT:        _cond4 = _cond3 && _cond0;
// CHECK-NEXT:        if (_cond4) {
// CHECK-NEXT:            res += 6 * i * j;
// CHECK-NEXT:        }
// CHECK-NEXT:    }
// CHECK-NEXT:    _d_res += 1.;
// CHECK-NEXT:    {
// CHECK-NEXT:        if (_cond4) {
// CHECK-NEXT:            {
// CHECK-NEXT:                *_d_i += 6 * _d_res * j;
// CHECK-NEXT:                *_d_j += 6 * i * _d_res;
// CHECK-NEXT:            }
// CHECK-NEXT:        }
// CHECK-NEXT:        {
// CHECK-NEXT:            {
// CHECK-NEXT:                if (_cond3) {
// CHECK-NEXT:                    _d_res += _d_cond0;
// CHECK-NEXT:                    *_d_i += 5 * _d_res * j;
// CHECK-NEXT:                    *_d_j += 5 * i * _d_res;
// CHECK-NEXT:                    _d_cond0 = 0.;
// CHECK-NEXT:                }
// CHECK-NEXT:                {
// CHECK-NEXT:                    {
// CHECK-NEXT:                        if (_cond2) {
// CHECK-NEXT:                            _d_res += _d_cond1;
// CHECK-NEXT:                            *_d_i += 3 * _d_res * j;
// CHECK-NEXT:                            *_d_j += 3 * i * _d_res;
// CHECK-NEXT:                            _d_cond1 = 0.;
// CHECK-NEXT:                        }
// CHECK-NEXT:                        {
// CHECK-NEXT:                            *_d_i += 2 * _d_res * j;
// CHECK-NEXT:                            *_d_j += 2 * i * _d_res;
// CHECK-NEXT:                            _d_res = 0.;
// CHECK-NEXT:                        }
// CHECK-NEXT:                    }
// CHECK-NEXT:                }
// CHECK-NEXT:            }
// CHECK-NEXT:        }
// CHECK-NEXT:    }
// CHECK-NEXT:}

double fn_cond_factor(double x) { return (x > 0 && x < 1) * x * x; }

// CHECK: void fn_cond_factor_grad(double x, double *_d_x) {
// CHECK-NEXT:    bool _cond0;
// CHECK-NEXT:    double _d_cond0;
// CHECK-NEXT:    _d_cond0 = 0.;
// CHECK-NEXT:    bool _cond1;
// CHECK-NEXT:    {
// CHECK-NEXT:        _cond1 = x > 0;
// CHECK-NEXT:        if (_cond1)
// CHECK-NEXT:            _cond0 = x < 1;
// CHECK-NEXT:    }
// CHECK-NEXT:    bool _cond2 = _cond1 && _cond0;
// CHECK-NEXT:    {
// CHECK-NEXT:        if (_cond1)
// CHECK-NEXT:            _d_cond0 = 0.;
// CHECK-NEXT:        *_d_x += _cond2 * 1. * x;
// CHECK-NEXT:        *_d_x += _cond2 * x * 1.;
// CHECK-NEXT:    }
// CHECK-NEXT:}

double f_mult3(double i, double j) {
  i = (i + j) * (i < 10 ? i : j);
  return i;
}

//CHECK: void f_mult3_grad(double i, double j, double *_d_i, double *_d_j) {
//CHECK-NEXT:     double _d_i0 = *_d_i;
//CHECK-NEXT:     *_d_i = 0.;
//CHECK-NEXT:     double _t0 = i;
//CHECK-NEXT:     bool _cond0 = i < 10;
//CHECK-NEXT:     i = (i + j) * (_cond0 ? i : j);
//CHECK-NEXT:     *_d_i += 1.;
//CHECK-NEXT:     {
//CHECK-NEXT:         i = _t0;
//CHECK-NEXT:         double _r_d0 = *_d_i;
//CHECK-NEXT:         *_d_i = 0.;
//CHECK-NEXT:         *_d_i += _r_d0 * (_cond0 ? i : j);
//CHECK-NEXT:         *_d_j += _r_d0 * (_cond0 ? i : j);
//CHECK-NEXT:         if (_cond0)
//CHECK-NEXT:             *_d_i += (i + j) * _r_d0;
//CHECK-NEXT:         else
//CHECK-NEXT:             *_d_j += (i + j) * _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_i += _d_i0;
//CHECK-NEXT: }

double f_const_denom(double x, double y) {
  const double m = 0.5;
  return x * y / m;
}

//CHECK: void f_const_denom_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_m = 0.;
//CHECK-NEXT:     const double m = 0.5;
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += 1. / m * y;
//CHECK-NEXT:         *_d_y += x * 1. / m;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double f_ref_in_rhs(double x, double y) {
  if (x != 55) {
    double& ref_x = x;
    double& ref_y = y;
    return ref_y * (ref_x + y);
  }
  return 1;
}

// On the `x == 55` path the lambda dereferences the reference clones before
// the branch binding them ran, so their placeholders point at a dummy each
// instead of at null. One dummy per clone: sharing would let a dead
// statement's write reach a later dead read, and from there a real adjoint.
//CHECK: void f_ref_in_rhs_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:     double _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.;
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     double _dummy0 = 0.;
//CHECK-NEXT:     double _dummy1 = 0.;
//CHECK-NEXT:     double *_d_ref_x = &_dummy0;
//CHECK-NEXT:     double *ref_x = &_dummy1;
//CHECK-NEXT:     double _dummy2 = 0.;
//CHECK-NEXT:     double _dummy3 = 0.;
//CHECK-NEXT:     double *_d_ref_y = &_dummy2;
//CHECK-NEXT:     double *ref_y = &_dummy3;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = x != 55;
//CHECK-NEXT:             if (_cond0) {
//CHECK-NEXT:                 _d_ref_x = _d_x;
//CHECK-NEXT:                 ref_x = &x;
//CHECK-NEXT:                 _d_ref_y = _d_y;
//CHECK-NEXT:                 ref_y = &y;
//CHECK-NEXT:                 return;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:     });
//CHECK-NEXT:     if (_cond0) {
//CHECK-NEXT:         {
//CHECK-NEXT:             *_d_ref_y += 1. * (*ref_x + y);
//CHECK-NEXT:             *_d_ref_x += *ref_y * 1.;
//CHECK-NEXT:             *_d_y += *ref_y * 1.;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT: }

double glob1 = 5; // expected-warning {{gradient uses a global variable 'glob1'; rerunning the gradient requires 'glob1' to be reset}}
//CHECK: double _d_glob1 = 0.;

double g(double a, double b) {
    glob1 = b;
    return a;
}

//CHECK: void g_pullback(double a, double b, double _d_y, double *_d_a, double *_d_b) {
//CHECK-NEXT:     glob1 = b;
//CHECK-NEXT:     *_d_a += _d_y;
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_b += _d_glob1;
//CHECK-NEXT:         _d_glob1 = 0.;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double f_reuse_global(double x, double t) {
    t = g(t, x);
    glob1 *= t;
    return -glob1;
} // -x * t

//CHECK: void f_reuse_global_grad(double x, double t, double *_d_x, double *_d_t) {
//CHECK-NEXT:     double _d_t0 = *_d_t;
//CHECK-NEXT:     *_d_t = 0.;
//CHECK-NEXT:     _d_glob1 = 0.;
//CHECK-NEXT:     double _t0 = t;
//CHECK-NEXT:     double _t1 = glob1;
//CHECK-NEXT:     t = g(t, x);
//CHECK-NEXT:     double _t2 = glob1;
//CHECK-NEXT:     glob1 *= t;
//CHECK-NEXT:     double _final0 = glob1;
//CHECK-NEXT:     _d_glob1 += -1.;
//CHECK-NEXT:     {
//CHECK-NEXT:         glob1 = _t2;
//CHECK-NEXT:         double _r_d1 = _d_glob1;
//CHECK-NEXT:         _d_glob1 = 0.;
//CHECK-NEXT:         _d_glob1 += _r_d1 * t;
//CHECK-NEXT:         *_d_t += glob1 * _r_d1;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         t = _t0;
//CHECK-NEXT:         double _r_d0 = *_d_t;
//CHECK-NEXT:         *_d_t = 0.;
//CHECK-NEXT:         double _r0 = 0.;
//CHECK-NEXT:         double _r1 = 0.;
//CHECK-NEXT:         glob1 = _t1;
//CHECK-NEXT:         g_pullback(t, x, _r_d0, &_r0, &_r1);
//CHECK-NEXT:         glob1 = _t1;
//CHECK-NEXT:         *_d_t += _r0;
//CHECK-NEXT:         *_d_x += _r1;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_t += _d_t0;
//CHECK-NEXT:     glob1 = _final0;
//CHECK-NEXT: }

double f_static_assert(double x, double y) {
  static_assert(sizeof(double) == 8, "unexpected double size");
  return x + y;
}

//CHECK: void f_static_assert_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += 1.;
//CHECK-NEXT:         *_d_y += 1.;
//CHECK-NEXT:     }
//CHECK-NEXT: }

// A type trait is a constant.
double f_type_trait(double x, double y) {
  bool trivial = __is_trivially_copyable(double);
  return trivial ? x * y : x;
}

//CHECK: void f_type_trait_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     bool _d_trivial = false;
//CHECK-NEXT:     bool trivial = __is_trivially_copyable(double);
//CHECK-NEXT:     bool _cond0 = trivial;
//CHECK-NEXT:     if (_cond0) {
//CHECK-NEXT:         *_d_x += 1. * y;
//CHECK-NEXT:         *_d_y += x * 1.;
//CHECK-NEXT:     } else
//CHECK-NEXT:         *_d_x += 1.;
//CHECK-NEXT: }

double f_infinity(double x, double y) {
  constexpr double inf = std::numeric_limits<double>::infinity();
  if (x < inf)
    return y;
  return x + y;
}

//CHECK: void f_infinity_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     double _d_inf = 0.;
//CHECK-NEXT:     const double inf = std::numeric_limits<double>::infinity();
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = x < inf;
//CHECK-NEXT:             if (_cond0)
//CHECK-NEXT:                 return;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             *_d_x += 1.;
//CHECK-NEXT:             *_d_y += 1.;
//CHECK-NEXT:         }
//CHECK-NEXT:     });
//CHECK-NEXT:     if (_cond0)
//CHECK-NEXT:         *_d_y += 1.;
//CHECK-NEXT: }

#define TEST(F, x, y)                                                          \
  {                                                                            \
    result[0] = 0;                                                             \
    result[1] = 0;                                                             \
    clad::gradient(F);                                                         \
    F##_grad(x, y, &result[0], &result[1]);                                    \
    printf("Result is = {%.2f, %.2f}\n", result[0], result[1]);                \
  }

int main() {
  double result[2];

  TEST(f_add1, 1, 1); // CHECK-EXEC: Result is = {1.00, 1.00}
  TEST(f_add2, 1, 1); // CHECK-EXEC: Result is = {3.00, 4.00}
  TEST(f_add3, 1, 1); // CHECK-EXEC: Result is = {3.00, 16.00}
  TEST(f_sub1, 1, 1); // CHECK-EXEC: Result is = {1.00, -1.00}
  TEST(f_sub2, 1, 1); // CHECK-EXEC: Result is = {3.00, -4.00}
  TEST(f_mult1, 1, 1); // CHECK-EXEC: Result is = {1.00, 1.00}
  TEST(f_mult2, 1, 1); // CHECK-EXEC: Result is = {12.00, 12.00}
  TEST(f_div1, 1, 1); // CHECK-EXEC: Result is = {1.00, -1.00}
  TEST(f_div2, 1, 1); // CHECK-EXEC: Result is = {0.75, -0.75}
  TEST(f_div3, 1, 1); // CHECK-EXEC: Result is = {0.00, -1.00}
  TEST(f_c, 1, 1); // CHECK-EXEC: Result is = {0.00, -2.00}
  TEST(f_rosenbrock, 1, 1); // CHECK-EXEC: Result is = {0.00, 0.00}
  TEST(f_cond1, 3, 2); // CHECK-EXEC: Result is = {1.00, 0.00}
  TEST(f_cond2, 3, -1); // CHECK-EXEC: Result is = {1.00, 0.00}
  TEST(f_cond3, 3, -1); // CHECK-EXEC: Result is = {1.00, -1.00}
  TEST(f_cond4, 3, -1); // CHECK-EXEC: Result is = {6.00, 0.00}
  TEST(f_if1, 3, 2); // CHECK-EXEC: Result is = {1.00, 0.00}
  TEST(f_if2, -5, -4); // CHECK-EXEC: Result is = {0.00, -1.00}
  clad::gradient(&S::f);
  clad::gradient(f_norm);
  clad::gradient(f_pow_zero);
  clad::gradient(f_sin);
  clad::gradient(f_types);
  TEST(f_decls1, 3, 3); // CHECK-EXEC: Result is = {6.00, 10.00}
  TEST(f_decls2, 2, 2); // CHECK-EXEC: Result is = {8.00, 8.00}
  TEST(f_decls3, 3, 0); // CHECK-EXEC: Result is = {6.00, 0.00}
  TEST(f_decls3, -3, 0); // CHECK-EXEC: Result is = {-6.00, 0.00}
  TEST(f_decls3, 0.5, 0); // CHECK-EXEC: Result is = {9.00, 0.00}
  TEST(f_decls3, 0, 100); // CHECK-EXEC: Result is = {0.00, 0.00}
  TEST(f_issue138, 1, 2); // CHECK-EXEC: Result is = {4.00, 32.00}
  TEST(f_const, 2, 3); // CHECK-EXEC: Result is = {3.00, 2.00}
  TEST(f_const_reference, 5, 2); // CHECK-EXEC: Result is = {2.00, 0.00}
  TEST(f_const02, 8, 5); // CHECK-EXEC: Result is = {1.00, 0.00}
  clad::gradient(running_sum);

  INIT_GRADIENT(fn_global_var_use);
  double d_i, d_j;
  TEST_GRADIENT(fn_global_var_use, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {7.00, 0.00}

  TEST(fn_increment_in_return, 3, 2); // CHECK-EXEC: Result is = {7.00, 0.00}

  auto fn_template_non_type_dx = clad::gradient(fn_template_non_type<15>);
  double x = 5, dx = 0;
  fn_template_non_type_dx.execute(x, &dx);
  printf("Result is = %.2f\n", dx); // CHECK-EXEC: Result is = 15.00

  INIT_GRADIENT(fn_div);
  dx = 0;
  TEST_GRADIENT(fn_div, /*numOfDerivativeArgs=*/1, 2, &dx); // CHECK-EXEC: 0.12

  INIT_GRADIENT(fn_cond_decl);

  INIT_GRADIENT(fn_cond_decl_forw);
  dx = 0;
  TEST_GRADIENT(fn_cond_decl_forw, /*numOfDerivativeArgs=*/1, 3, &dx); // CHECK-EXEC: 12.00

  INIT_GRADIENT(fn_cond_side_eff);
  TEST_GRADIENT(fn_cond_side_eff, /*numOfDerivativeArgs=*/1, 0, &dx); // CHECK-EXEC: 2.00
  TEST_GRADIENT(fn_cond_side_eff, /*numOfDerivativeArgs=*/1, 1, &dx); // CHECK-EXEC: 2.00

  INIT_GRADIENT(fn_cond_init);
  TEST_GRADIENT(fn_cond_init, /*numOfDerivativeArgs=*/1, 0, &dx); // CHECK-EXEC: 1.00
  TEST_GRADIENT(fn_cond_init, /*numOfDerivativeArgs=*/1, -1, &dx); // CHECK-EXEC: 1.00

  INIT_GRADIENT(fn_null_stmts);

  INIT_GRADIENT(fn_const_cond_op);
  TEST_GRADIENT(fn_const_cond_op, /*numOfDerivativeArgs=*/1, 0, &dx); // CHECK-EXEC: 1.00

  INIT_GRADIENT(fn_empty_if_block);
  TEST_GRADIENT(fn_empty_if_block, /*numOfDerivativeArgs=*/1, 0, &dx); // CHECK-EXEC: 0.00

  INIT_GRADIENT(fn_deleted_if_block);
  TEST_GRADIENT(fn_deleted_if_block, /*numOfDerivativeArgs=*/1, 0, &dx); // CHECK-EXEC: 0.00

  INIT_GRADIENT(fn_empty_if_else);
  TEST_GRADIENT(fn_empty_if_else, /*numOfDerivativeArgs=*/1, 1, &dx); // CHECK-EXEC: 5.00

  INIT_GRADIENT(fn_cond_false);
  TEST_GRADIENT(fn_cond_false, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {0.00, 0.00}

  INIT_GRADIENT(fn_cond_add_assign);
  TEST_GRADIENT(fn_cond_add_assign, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {80.00, 48.00}

  INIT_GRADIENT(fn_cond_factor);
  TEST_GRADIENT(fn_cond_factor, /*numOfDerivativeArgs=*/1, 0.5, &dx); // CHECK-EXEC: 1.00
  TEST_GRADIENT(fn_cond_factor, /*numOfDerivativeArgs=*/1, -0.5, &dx); // CHECK-EXEC: 0.00

  INIT_GRADIENT(f_mult3);
  TEST_GRADIENT(f_mult3, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {11.00, 3.00}

  INIT_GRADIENT(f_const_denom);
  TEST_GRADIENT(f_const_denom, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {10.00, 6.00}

  INIT_GRADIENT(f_ref_in_rhs);
  TEST_GRADIENT(f_ref_in_rhs, /*numOfDerivativeArgs=*/2, 3, 5, &d_i, &d_j);  // CHECK-EXEC: {5.00, 13.00}
  // The tail return, where the sweep runs over clones this path never bound.
  TEST_GRADIENT(f_ref_in_rhs, /*numOfDerivativeArgs=*/2, 55, 5, &d_i, &d_j);  // CHECK-EXEC: {0.00, 0.00}

  INIT_GRADIENT(f_reuse_global);
  TEST_GRADIENT(f_reuse_global, /*numOfDerivativeArgs=*/2, -3, 4, &d_i, &d_j);  // CHECK-EXEC: {-4.00, 3.00}

  INIT_GRADIENT(f_static_assert);
  TEST_GRADIENT(f_static_assert, /*numOfDerivativeArgs=*/2, -3, 4, &d_i, &d_j);  // CHECK-EXEC: {1.00, 1.00}
  INIT_GRADIENT(f_type_trait);
  TEST_GRADIENT(f_type_trait, /*numOfDerivativeArgs=*/2, -3, 4, &d_i, &d_j);  // CHECK-EXEC: {4.00, -3.00}

  INIT_GRADIENT(f_infinity);
  TEST_GRADIENT(f_infinity, /*numOfDerivativeArgs=*/2, -3, 4, &d_i, &d_j);  // CHECK-EXEC: {0.00, 1.00}
}
