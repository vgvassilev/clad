// RUN: %cladclang %s -I%S/../../include -oReverseAssignments.out 2>&1 | %filecheck %s
// RUN: ./ReverseAssignments.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr -Xclang -plugin-arg-clad -Xclang -enable-va %s -I%S/../../include -oReverseAssignments.out
// RUN: ./ReverseAssignments.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cmath>

// = y
double f1(double x, double y) {
  x = y;
  return y;
}

//CHECK:   void f1_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:       x = y;
//CHECK-NEXT:       *_d_y += 1;
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_y += *_d_x;
//CHECK-NEXT:           *_d_x = 0.;
//CHECK-NEXT:       }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:   }

// = max(x, y)
double f2(double x, double y) {
  if (x < y)
    x = y;
  return x;
}

//CHECK:   void f2_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:       bool _cond0;
//CHECK-NEXT:       {
//CHECK-NEXT:           _cond0 = x < y;
//CHECK-NEXT:           if (_cond0)
//CHECK-NEXT:               x = y;
//CHECK-NEXT:       }
//CHECK-NEXT:       *_d_x += 1;
//CHECK-NEXT:       if (_cond0) {
//CHECK-NEXT:           *_d_y += *_d_x;
//CHECK-NEXT:           *_d_x = 0.;
//CHECK-NEXT:       }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:   }

// = x^4
double f3(double x, double y) {
  x = x;
  x = x * x;
  y = x * x;
  x = y;
  return y;
}

//CHECK:   void f3_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:     double _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.;
//CHECK-NEXT:       x = x;
//CHECK-NEXT:       double _t0 = x;
//CHECK-NEXT:       x = x * x;
//CHECK-NEXT:       y = x * x;
//CHECK-NEXT:       double _t1 = x;
//CHECK-NEXT:       x = y;
//CHECK-NEXT:       *_d_y += 1;
//CHECK-NEXT:       {
//CHECK-NEXT:           x = _t1;
//CHECK-NEXT:           *_d_y += *_d_x;
//CHECK-NEXT:           *_d_x = 0.;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += *_d_y * x;
//CHECK-NEXT:           *_d_x += x * *_d_y;
//CHECK-NEXT:           *_d_y = 0.;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           x = _t0;
//CHECK-NEXT:           double _r_d1 = *_d_x;
//CHECK-NEXT:           *_d_x = 0.;
//CHECK-NEXT:           *_d_x += _r_d1 * x;
//CHECK-NEXT:           *_d_x += x * _r_d1;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           double _r_d0 = *_d_x;
//CHECK-NEXT:           *_d_x = 0.;
//CHECK-NEXT:           *_d_x += _r_d0;
//CHECK-NEXT:       }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT:   }

// = x
double f4(double x, double y) {
   y = x;
   x = 0;
   return y;
}

//CHECK:   void f4_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:       *_d_x = 0.;
//CHECK-NEXT:     double _d_y0 = *_d_y;
//CHECK-NEXT:           *_d_y = 0.;
//CHECK-NEXT:     y = x;
//CHECK-NEXT:     x = 0;
//CHECK-NEXT:     *_d_y += 1;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += *_d_y;
//CHECK-NEXT:         *_d_y = 0.;
//CHECK-NEXT:       }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT:   }

// = (x < 0 ? (-x * x) : ((y < 0) ? (-x * x) : (x * x)))
double f5(double x, double y) {
  double t = x * x;
  if (x < 0) {
    t = -t;
    return t;
  }
  if (y < 0) {
    double z = t;
    t = -t;
  }
  return t;
}

//CHECK:   void f5_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     bool _cond1 = false;
//CHECK-NEXT:     double z = 0.;
//CHECK-NEXT:     double _d_t = 0.;
//CHECK-NEXT:     double t = x * x;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = x < 0;
//CHECK-NEXT:             if (_cond0) {
//CHECK-NEXT:                 t = -t;
//CHECK-NEXT:                 return;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond1 = y < 0;
//CHECK-NEXT:             if (_cond1) {
//CHECK-NEXT:                 z = t;
//CHECK-NEXT:                 t = -t;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:         _d_t += 1;
//CHECK-NEXT:     });
//CHECK-NEXT:     if (!_cond0)
//CHECK-NEXT:     if (_cond1) {
//CHECK-NEXT:         {
//CHECK-NEXT:             double _r_d1 = _d_t;
//CHECK-NEXT:             _d_t = 0.;
//CHECK-NEXT:             _d_t += -_r_d1;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     if (_cond0) {
//CHECK-NEXT:         _d_t += 1;
//CHECK-NEXT:         {
//CHECK-NEXT:             double _r_d0 = _d_t;
//CHECK-NEXT:             _d_t = 0.;
//CHECK-NEXT:             _d_t += -_r_d0;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += _d_t * x;
//CHECK-NEXT:         *_d_x += x * _d_t;
//CHECK-NEXT:     }
//CHECK-NEXT: }

// = sign(x) * sign(y) * x * x
double f6(double x, double y) {
  double t = x * x;
  if (x < 0) {
    t = -t;
    return t;
  }
  if (y < 0) {
    double z = t;
    t = -t;
  }
  return t;
}

//CHECK:   void f6_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     bool _cond0 = false;
//CHECK-NEXT:     bool _cond1 = false;
//CHECK-NEXT:     double z = 0.;
//CHECK-NEXT:     double _d_t = 0.;
//CHECK-NEXT:     double t = x * x;
//CHECK-NEXT:     clad::forward_sweep([&] {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond0 = x < 0;
//CHECK-NEXT:             if (_cond0) {
//CHECK-NEXT:                 t = -t;
//CHECK-NEXT:                 return;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond1 = y < 0;
//CHECK-NEXT:             if (_cond1) {
//CHECK-NEXT:                 z = t;
//CHECK-NEXT:                 t = -t;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:         _d_t += 1;
//CHECK-NEXT:     });
//CHECK-NEXT:     if (!_cond0)
//CHECK-NEXT:     if (_cond1) {
//CHECK-NEXT:         {
//CHECK-NEXT:             double _r_d1 = _d_t;
//CHECK-NEXT:             _d_t = 0.;
//CHECK-NEXT:             _d_t += -_r_d1;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     if (_cond0) {
//CHECK-NEXT:         _d_t += 1;
//CHECK-NEXT:         {
//CHECK-NEXT:             double _r_d0 = _d_t;
//CHECK-NEXT:             _d_t = 0.;
//CHECK-NEXT:             _d_t += -_r_d0;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += _d_t * x;
//CHECK-NEXT:         *_d_x += x * _d_t;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double f7(double x, double y) {
  double t[] = {1, x, x * x};
  t[0]++;
  t[0]--;
  ++t[0];
  --t[0];
  t[0] = x;
  x = y;
  t[0] += t[1];
  t[0] *= t[1];
  t[0] /= t[1];
  t[0] -= t[1];
  x = ++t[0];
  return t[0]; // == x
}

//CHECK:   void f7_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:       double _d_t[3] = {0};
//CHECK-NEXT:       double t[3] = {1, x, x * x};
//CHECK-NEXT:       t[0]++;
//CHECK-NEXT:       t[0]--;
//CHECK-NEXT:       ++t[0];
//CHECK-NEXT:       --t[0];
//CHECK-NEXT:       t[0] = x;
//CHECK-NEXT:       double _t0 = x;
//CHECK-NEXT:       x = y;
//CHECK-NEXT:       t[0] += t[1];
//CHECK-NEXT:       double _t1 = t[0];
//CHECK-NEXT:       t[0] *= t[1];
//CHECK-NEXT:       double _t2 = t[0];
//CHECK-NEXT:       t[0] /= t[1];
//CHECK-NEXT:       t[0] -= t[1];
//CHECK-NEXT:       x = ++t[0];
//CHECK-NEXT:       _d_t[0] += 1;
//CHECK-NEXT:       {
//CHECK-NEXT:           double _r_d5 = *_d_x;
//CHECK-NEXT:           *_d_x = 0.;
//CHECK-NEXT:           _d_t[0] += _r_d5;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           double _r_d4 = _d_t[0];
//CHECK-NEXT:           _d_t[1] += -_r_d4;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           t[0] = _t2;
//CHECK-NEXT:           double _r_d3 = _d_t[0];
//CHECK-NEXT:           _d_t[0] = 0.;
//CHECK-NEXT:           _d_t[0] += _r_d3 / t[1];
//CHECK-NEXT:           double _r0 = _r_d3 * -t[0] / (t[1] * t[1]);
//CHECK-NEXT:           _d_t[1] += _r0;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           t[0] = _t1;
//CHECK-NEXT:           double _r_d2 = _d_t[0];
//CHECK-NEXT:           _d_t[0] = 0.;
//CHECK-NEXT:           _d_t[0] += _r_d2 * t[1];
//CHECK-NEXT:           _d_t[1] += t[0] * _r_d2;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           double _r_d1 = _d_t[0];
//CHECK-NEXT:           _d_t[1] += _r_d1;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           x = _t0;
//CHECK-NEXT:           *_d_y += *_d_x;
//CHECK-NEXT:           *_d_x = 0.;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           double _r_d0 = _d_t[0];
//CHECK-NEXT:           _d_t[0] = 0.;
//CHECK-NEXT:           *_d_x += _r_d0;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += _d_t[1];
//CHECK-NEXT:           *_d_x += _d_t[2] * x;
//CHECK-NEXT:           *_d_x += x * _d_t[2];
//CHECK-NEXT:       }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:   }

double f8(double x, double y) {
  double t[] = {1, x, y, 1};
  t[3] = (y *= (t[0] = t[1] = t[2]));
  return t[3]; // == y * y
}

//CHECK: void f8_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.;
//CHECK-NEXT:       double _d_t[4] = {0};
//CHECK-NEXT:       double t[4] = {1, x, y, 1};
//CHECK-NEXT:       double _t0 = t[3];
//CHECK-NEXT:       double _t1 = y;
//CHECK-NEXT:       double _t2 = t[0];
//CHECK-NEXT:       double _t3 = t[1];
//CHECK-NEXT:       t[3] = (y *= (t[0] = t[1] = t[2]));
//CHECK-NEXT:       _d_t[3] += 1;
//CHECK-NEXT:       {
//CHECK-NEXT:           t[3] = _t0;
//CHECK-NEXT:           double _r_d0 = _d_t[3];
//CHECK-NEXT:           _d_t[3] = 0.;
//CHECK-NEXT:           *_d_y += _r_d0;
//CHECK-NEXT:           y = _t1;
//CHECK-NEXT:           double _r_d1 = *_d_y;
//CHECK-NEXT:           *_d_y = 0.;
//CHECK-NEXT:           *_d_y += _r_d1 * t[2];
//CHECK-NEXT:           _d_t[0] += y * _r_d1;
//CHECK-NEXT:           t[0] = _t2;
//CHECK-NEXT:           double _r_d2 = _d_t[0];
//CHECK-NEXT:           _d_t[0] = 0.;
//CHECK-NEXT:           _d_t[1] += _r_d2;
//CHECK-NEXT:           t[1] = _t3;
//CHECK-NEXT:           double _r_d3 = _d_t[1];
//CHECK-NEXT:           _d_t[1] = 0.;
//CHECK-NEXT:           _d_t[2] += _r_d3;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += _d_t[1];
//CHECK-NEXT:           *_d_y += _d_t[2];
//CHECK-NEXT:       }
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT: }

double f9(double x, double y) {
  double t = x;
  (t *= x) *= y;
  return t; // x * x * y
}

//CHECK:   void f9_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       double _d_t = 0.;
//CHECK-NEXT:       double t = x;
//CHECK-NEXT:       double _t0 = t;
//CHECK-NEXT:       (t *= x);
//CHECK-NEXT:       double _t1 = t;
//CHECK-NEXT:       t *= y;
//CHECK-NEXT:       _d_t += 1;
//CHECK-NEXT:       {
//CHECK-NEXT:           t = _t1;
//CHECK-NEXT:           double _r_d1 = _d_t;
//CHECK-NEXT:           _d_t = 0.;
//CHECK-NEXT:           _d_t += _r_d1 * y;
//CHECK-NEXT:           *_d_y += t * _r_d1;
//CHECK-NEXT:           t = _t0;
//CHECK-NEXT:           double _r_d0 = _d_t;
//CHECK-NEXT:           _d_t = 0.;
//CHECK-NEXT:           _d_t += _r_d0 * x;
//CHECK-NEXT:           *_d_x += t * _r_d0;
//CHECK-NEXT:       }
//CHECK-NEXT:       *_d_x += _d_t;
//CHECK-NEXT:   }

double f10(double x, double y) {
  double t = x;
  t = x = y;
  return t; // = y
}

//CHECK:   void f10_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:       double _d_t = 0.;
//CHECK-NEXT:       double t = x;
//CHECK-NEXT:       t = x = y;
//CHECK-NEXT:       _d_t += 1;
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += _d_t;
//CHECK-NEXT:           *_d_y += *_d_x;
//CHECK-NEXT:           *_d_x = 0.;
//CHECK-NEXT:           _d_t = 0.;
//CHECK-NEXT:       }
//CHECK-NEXT:       *_d_x += _d_t;
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:   }

double f11(double x, double y) {
  double t = x;
  (t = x) = y;
  return t; // = y
}

//CHECK:   void f11_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       double _d_t = 0.;
//CHECK-NEXT:       double t = x;
//CHECK-NEXT:       (t = x);
//CHECK-NEXT:       t = y;
//CHECK-NEXT:       _d_t += 1;
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_y += _d_t;
//CHECK-NEXT:           _d_t = 0.;
//CHECK-NEXT:           *_d_x += _d_t;
//CHECK-NEXT:           _d_t = 0.;
//CHECK-NEXT:       }
//CHECK-NEXT:       *_d_x += _d_t;
//CHECK-NEXT:   }

double f12(double x, double y) {
  double t;
  (x > y ? (t = x) : (t = y)) *= y;
  return t; // == max(x, y) * y;
}

//CHECK:   void f12_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:       double _t0;
//CHECK-NEXT:       double _t1;
//CHECK-NEXT:       double _d_t = 0.;
//CHECK-NEXT:       double t;
//CHECK-NEXT:     if (x > y)
//CHECK-NEXT:           _t0 = t;
//CHECK-NEXT:       else
//CHECK-NEXT:           _t1 = t;
//CHECK-NEXT:     double *_t2 = &(x > y ? (t = x) : (t = y));
//CHECK-NEXT:       double _t3 = *_t2;
//CHECK-NEXT:       *_t2 *= y;
//CHECK-NEXT:       _d_t += 1;
//CHECK-NEXT:       {
//CHECK-NEXT:           *_t2 = _t3;
//CHECK-NEXT:         double _r_d0 = (x > y ? _d_t : _d_t);
//CHECK-NEXT:         (x > y ? _d_t : _d_t) = 0.;
//CHECK-NEXT:         (x > y ? _d_t : _d_t) += _r_d0 * y;
//CHECK-NEXT:           *_d_y += *_t2 * _r_d0;
//CHECK-NEXT:         if (x > y) {
//CHECK-NEXT:               t = _t0;
//CHECK-NEXT:               *_d_x += _d_t;
//CHECK-NEXT:               _d_t = 0.;
//CHECK-NEXT:           } else {
//CHECK-NEXT:               t = _t1;
//CHECK-NEXT:               *_d_y += _d_t;
//CHECK-NEXT:               _d_t = 0.;
//CHECK-NEXT:           }
//CHECK-NEXT:       }
//CHECK-NEXT:   }

double f13(double x, double y) {
  double t = x * (y = x);
  return t * y; // == x * x * x
}

//CHECK:   void f13_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.;
//CHECK-NEXT:       double _t0 = (y = x);
//CHECK-NEXT:       double _d_t = 0.;
//CHECK-NEXT:       double t = x * _t0;
//CHECK-NEXT:       {
//CHECK-NEXT:           _d_t += 1 * y;
//CHECK-NEXT:           *_d_y += t * 1;
//CHECK-NEXT:       }
//CHECK-NEXT:       {
//CHECK-NEXT:           *_d_x += _d_t * _t0;
//CHECK-NEXT:           *_d_y += x * _d_t;
//CHECK-NEXT:           *_d_x += *_d_y;
//CHECK-NEXT:           *_d_y = 0.;
//CHECK-NEXT:       }
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT:   }

double f14(double i, double j) {
  double& a = i;
  a = 2*i;
  a += i;
  a *= i;
  return i;
}

// CHECK: void f14_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double _d_i0 = *_d_i;
// CHECK-NEXT:     *_d_i = 0.;
// CHECK-NEXT:     double &_d_a = *_d_i;
// CHECK-NEXT:     double &a = i;
// CHECK-NEXT:     a = 2 * i;
// CHECK-NEXT:     a += i;
// CHECK-NEXT:     double _t0 = a;
// CHECK-NEXT:     a *= i;
// CHECK-NEXT:     *_d_i += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         a = _t0;
// CHECK-NEXT:         double _r_d2 = _d_a;
// CHECK-NEXT:         _d_a = 0.;
// CHECK-NEXT:         _d_a += _r_d2 * i;
// CHECK-NEXT:         *_d_i += a * _r_d2;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d1 = _d_a;
// CHECK-NEXT:         *_d_i += _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_a;
// CHECK-NEXT:         _d_a = 0.;
// CHECK-NEXT:         *_d_i += 2 * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_i += _d_i0;
// CHECK-NEXT: }

double f15(double i, double j) {
  double b = i*j;
  double& a = b;
  double& c = i;
  double& d = j;
  a *= i;
  b += 2*i;
  c += 3*i;
  d *= 3*j;
  return a+c+d;
}

// CHECK: void f15_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double _d_i0 = *_d_i;
// CHECK-NEXT:     *_d_i = 0.;
// CHECK-NEXT:     double _d_j0 = *_d_j;
// CHECK-NEXT:     *_d_j = 0.;
// CHECK-NEXT:     double _d_b = 0.;
// CHECK-NEXT:     double b = i * j;
// CHECK-NEXT:     double &_d_a = _d_b;
// CHECK-NEXT:     double &a = b;
// CHECK-NEXT:     double &_d_c = *_d_i;
// CHECK-NEXT:     double &c = i;
// CHECK-NEXT:     double &_d_d = *_d_j;
// CHECK-NEXT:     double &d = j;
// CHECK-NEXT:     double _t0 = a;
// CHECK-NEXT:     a *= i;
// CHECK-NEXT:     b += 2 * i;
// CHECK-NEXT:     double _t1 = c;
// CHECK-NEXT:     c += 3 * i;
// CHECK-NEXT:     double _t2 = d;
// CHECK-NEXT:     d *= 3 * j;
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_a += 1;
// CHECK-NEXT:         _d_c += 1;
// CHECK-NEXT:         _d_d += 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         d = _t2;
// CHECK-NEXT:         double _r_d2 = _d_d;
// CHECK-NEXT:         _d_d = 0.;
// CHECK-NEXT:         _d_d += _r_d2 * (3 * j);
// CHECK-NEXT:         *_d_j += 3 * d * _r_d2;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         c = _t1;
// CHECK-NEXT:         double _r_d1 = _d_c;
// CHECK-NEXT:         *_d_i += 3 * _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_i += 2 * _d_b;
// CHECK-NEXT:     {
// CHECK-NEXT:         a = _t0;
// CHECK-NEXT:         double _r_d0 = _d_a;
// CHECK-NEXT:         _d_a = 0.;
// CHECK-NEXT:         _d_a += _r_d0 * i;
// CHECK-NEXT:         *_d_i += a * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_i += _d_b * j;
// CHECK-NEXT:         *_d_j += i * _d_b;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_i += _d_i0;
// CHECK-NEXT:     *_d_j += _d_j0;
// CHECK-NEXT: }

double f16(double i, double j) {
  double& a = i;
  double& b = a;
  double& c = b;
  c *= 4*j;
  return i;
}

// CHECK: void f16_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double _d_i0 = *_d_i;
// CHECK-NEXT:     *_d_i = 0.;
// CHECK-NEXT:     double &_d_a = *_d_i;
// CHECK-NEXT:     double &a = i;
// CHECK-NEXT:     double &_d_b = _d_a;
// CHECK-NEXT:     double &b = a;
// CHECK-NEXT:     double &_d_c = _d_b;
// CHECK-NEXT:     double &c = b;
// CHECK-NEXT:     double _t0 = c;
// CHECK-NEXT:     c *= 4 * j;
// CHECK-NEXT:     *_d_i += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         c = _t0;
// CHECK-NEXT:         double _r_d0 = _d_c;
// CHECK-NEXT:         _d_c = 0.;
// CHECK-NEXT:         _d_c += _r_d0 * (4 * j);
// CHECK-NEXT:         *_d_j += 4 * c * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_i += _d_i0;
// CHECK-NEXT: }

double f17(double i, double j, double k) {
  j = 2*i;
  return j;
}

// CHECK: void f17_grad_0(double i, double j, double k, double *_d_i) {
// CHECK-NEXT:     double _d_j = 0.;
// CHECK-NEXT:     double _d_k = 0.;
// CHECK-NEXT:     j = 2 * i;
// CHECK-NEXT:     _d_j += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_i += 2 * _d_j;
// CHECK-NEXT:         _d_j = 0.;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f18(double i, double j, double k) {
  k = 2*i + 2*j;
  k += i;
  return k;
}

// CHECK: void f18_grad_0_1(double i, double j, double k, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double _d_k = 0.;
// CHECK-NEXT:     k = 2 * i + 2 * j;
// CHECK-NEXT:     k += i;
// CHECK-NEXT:     _d_k += 1;
// CHECK-NEXT:     *_d_i += _d_k;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_i += 2 * _d_k;
// CHECK-NEXT:         *_d_j += 2 * _d_k;
// CHECK-NEXT:         _d_k = 0.;
// CHECK-NEXT:     }
// CHECK-NEXT: }

double f19(double a, double b) {
  return std::fma(a, b, b);
}

//CHECK: void f19_grad(double a, double b, double *_d_a, double *_d_b) {
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r0 = 0.;
//CHECK-NEXT:         double _r1 = 0.;
//CHECK-NEXT:         double _r2 = 0.;
//CHECK-NEXT:         clad::custom_derivatives::std::fma_pullback(a, b, b, 1, &_r0, &_r1, &_r2);
//CHECK-NEXT:         *_d_a += _r0;
//CHECK-NEXT:         *_d_b += _r1;
//CHECK-NEXT:         *_d_b += _r2;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double f20(double x, double y) {
  auto& r = x;
  r = 3;
  x = r * y;
  return x; // 3y
}

//CHECK: void f20_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:     double &_d_r = *_d_x;
//CHECK-NEXT:     double &r = x;
//CHECK-NEXT:     r = 3;
//CHECK-NEXT:     double _t0 = x;
//CHECK-NEXT:     x = r * y;
//CHECK-NEXT:     *_d_x += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         double _r_d1 = *_d_x;
//CHECK-NEXT:         *_d_x = 0.;
//CHECK-NEXT:         _d_r += _r_d1 * y;
//CHECK-NEXT:         *_d_y += r * _r_d1;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r_d0 = _d_r;
//CHECK-NEXT:         _d_r = 0.;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT: }

double f21 (double x, double y) {
    y = (y++, x);
    return y;
}

//CHECK: void f21_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.;
//CHECK-NEXT:     y = (y++ , x);
//CHECK-NEXT:     *_d_y += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r_d0 = *_d_y;
//CHECK-NEXT:         *_d_y = 0.;
//CHECK-NEXT:         *_d_x += _r_d0;
//CHECK-NEXT:         *_d_y += 0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT: }

double f22(double x, double y) {
  double t = (x = y = x = 0);
  return t;
}

double f23(double x, double y) {
  auto&& list = {1., x+y};
  double res = 5;
  if (x > y) {
    auto& ref = list;
    res = *(std::end(ref) - 1);
  }
  return res;
}

//CHECK: void f23_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     bool _cond0;
//CHECK-NEXT:     clad::array<double> *_d_ref = nullptr;
//CHECK-NEXT:     clad::array<double> *ref = {};
//CHECK-NEXT:     clad::array<double> _d_list = {{2U|2UL}};
//CHECK-NEXT:     clad::array<double> list = {1., x + y};
//CHECK-NEXT:     double _d_res = 0.;
//CHECK-NEXT:     double res = 5;
//CHECK-NEXT:     {
//CHECK-NEXT:         _cond0 = x > y;
//CHECK-NEXT:         if (_cond0) {
//CHECK-NEXT:             _d_ref = &_d_list;
//CHECK-NEXT:             ref = &list;
//CHECK-NEXT:             res = *(std::end(*ref) - 1);
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_res += 1;
//CHECK-NEXT:     if (_cond0) {
//CHECK-NEXT:         {
//CHECK-NEXT:             double _r_d0 = _d_res;
//CHECK-NEXT:             _d_res = 0.;
//CHECK-NEXT:             *(std::end(*_d_ref) - 1) += _r_d0;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += _d_list[1];
//CHECK-NEXT:         *_d_y += _d_list[1];
//CHECK-NEXT:     }
//CHECK-NEXT: }

double constVal(double y, const double x) {
  const double z = y;
  y *= z;
  return y * x;
}

//CHECK: void constVal_grad_0(double y, const double x, double *_d_y) {
//CHECK-NEXT:    double _d_x = 0.;
//CHECK-NEXT:     double _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.;
//CHECK-NEXT:    double _d_z = 0.;
//CHECK-NEXT:    const double z = y;
//CHECK-NEXT:    double _t0 = y;
//CHECK-NEXT:    y *= z;
//CHECK-NEXT:     *_d_y += 1 * x;
//CHECK-NEXT:    {
//CHECK-NEXT:        y = _t0;
//CHECK-NEXT:        double _r_d0 = *_d_y;
//CHECK-NEXT:        *_d_y = 0.;
//CHECK-NEXT:        *_d_y += _r_d0 * z;
//CHECK-NEXT:        _d_z += y * _r_d0;
//CHECK-NEXT:    }
//CHECK-NEXT:    *_d_y += _d_z;
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT:}

double constValConstCast(double y, const double x) {
  double z = const_cast<double&>(x);
  y *= z;
  return y * x;
}

// CHECK: void constValConstCast_grad(double y, const double x, double *_d_y, double *_d_x) {
// CHECK-NEXT:     double _d_y0 = *_d_y;
// CHECK-NEXT:     *_d_y = 0.;
//CHECK-NEXT:    double _d_z = 0.;
//CHECK-NEXT:    double z = const_cast<double &>(x);
//CHECK-NEXT:    double _t0 = y;
//CHECK-NEXT:    y *= z;
//CHECK-NEXT:    {
//CHECK-NEXT:        *_d_y += 1 * x;
//CHECK-NEXT:        *_d_x += y * 1;
//CHECK-NEXT:    }
//CHECK-NEXT:    {
//CHECK-NEXT:        y = _t0;
//CHECK-NEXT:        double _r_d0 = *_d_y;
//CHECK-NEXT:        *_d_y = 0.;
//CHECK-NEXT:        *_d_y += _r_d0 * z;
//CHECK-NEXT:        _d_z += y * _r_d0;
//CHECK-NEXT:    }
//CHECK-NEXT:    *_d_x += _d_z;
// CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT:}

double constValInput(const double x) {
  return x;
}

//CHECK: void constValInput_grad(const double x, double *_d_x) {
//CHECK-NEXT:    *_d_x += 1;
//CHECK-NEXT:}

double f24(double x, double y) {
  double sum{x+y};
  double zero{};
  return sum + zero * x;
}

//CHECK: void f24_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:    double _d_sum = 0.;
//CHECK-NEXT:    double sum{x + y};
//CHECK-NEXT:    double _d_zero = 0.;
//CHECK-NEXT:    double zero{};
//CHECK-NEXT:    {
//CHECK-NEXT:        _d_sum += 1;
//CHECK-NEXT:        *_d_x += zero * 1;
//CHECK-NEXT:    }
//CHECK-NEXT:    {
//CHECK-NEXT:        *_d_x += _d_sum;
//CHECK-NEXT:        *_d_y += _d_sum;
//CHECK-NEXT:    }
//CHECK-NEXT:}

short int f25(short int x, short int y) {
  return x * y;
}

// CHECK: void f25_grad_0(short x, short y, short *_d_x) {
//CHECK-NEXT:    short _d_y = 0;
//CHECK-NEXT:    {
//CHECK-NEXT:        *_d_x += 1 * y;
//CHECK-NEXT:        _d_y += x * 1;
//CHECK-NEXT:    }
//CHECK-NEXT:}

double f29(double x, double y) {
  double a[2] = {x, x * y};
  int k = 0;
  (void)(k++ + 1);
  return a[k] * x;
}

double f30(double x, double y) {
  double a[2] = {x, x * y};
  double t = y;
  int j = 0, k = 0;
  (void)((t *= a[j++] * x) + k++);
  return t + a[j] + k * x;
}

int f31_index(int i) {
  return i;
}

double f31(double x, double y) {
  double a[2] = {x, y};
  a[f31_index(1)] += x * x;
  return a[1];
}

//CHECK: void f31_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_a[2] = {0};
//CHECK-NEXT:     double a[2] = {x, y};
//CHECK-NEXT:     a[f31_index(1)] += x * x;
//CHECK-NEXT:     _d_a[1] += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r_d0 = _d_a[f31_index(1)];
//CHECK-NEXT:         *_d_x += _r_d0 * x;
//CHECK-NEXT:         *_d_x += x * _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += _d_a[0];
//CHECK-NEXT:         *_d_y += _d_a[1];
//CHECK-NEXT:     }
//CHECK-NEXT: }

// /= with a plain-variable divisor, which reaches the pullback un-stored and
// must be cloned into the `(y * y)` denominator instead of being shared with
// the rebuilt primal compound assignment.
double f26(double x, double y) {
  double l = x;
  l /= y;
  return l;
}

//CHECK: void f26_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:    double _d_l = 0.;
//CHECK-NEXT:    double l = x;
//CHECK-NEXT:    double _t0 = l;
//CHECK-NEXT:    l /= y;
//CHECK-NEXT:    _d_l += 1;
//CHECK-NEXT:    {
//CHECK-NEXT:        l = _t0;
//CHECK-NEXT:        double _r_d0 = _d_l;
//CHECK-NEXT:        _d_l = 0.;
//CHECK-NEXT:        _d_l += _r_d0 / y;
//CHECK-NEXT:        double _r0 = _r_d0 * -l / (y * y);
//CHECK-NEXT:        *_d_y += _r0;
//CHECK-NEXT:    }
//CHECK-NEXT:    *_d_x += _d_l;
//CHECK-NEXT:}

// *= with a compound right-hand side, which reaches the pullback un-stored
// and must be parenthesized in the `_r_d0 * (y + 1.)` product so the printed
// derivative keeps the association of the built AST.
double f27(double x, double y) {
  x *= y + 1.;
  return x;
}

//CHECK: void f27_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:    double _t0 = x;
//CHECK-NEXT:    x *= y + 1.;
//CHECK-NEXT:    *_d_x += 1;
//CHECK-NEXT:    {
//CHECK-NEXT:        x = _t0;
//CHECK-NEXT:        double _r_d0 = *_d_x;
//CHECK-NEXT:        *_d_x = 0.;
//CHECK-NEXT:        *_d_x += _r_d0 * (y + 1.);
//CHECK-NEXT:        *_d_y += x * _r_d0;
//CHECK-NEXT:    }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:}

double f28(double x, double y) {
  double t = 0;
  return (t = x * y) ? t * y : y;
}

// CHECK: void f28_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:    double _d_t = 0.;
// CHECK-NEXT:    double t = 0;
// CHECK-NEXT:    bool _cond0 = (t = x * y);
// CHECK-NEXT:    {
// CHECK-NEXT:        if (_cond0) {
// CHECK-NEXT:            _d_t += 1 * y;
// CHECK-NEXT:            *_d_y += t * 1;
// CHECK-NEXT:        } else
// CHECK-NEXT:            *_d_y += 1;
// CHECK-NEXT:        {
// CHECK-NEXT:            *_d_x += _d_t * y;
// CHECK-NEXT:            *_d_y += x * _d_t;
// CHECK-NEXT:            _d_t = 0.;
// CHECK-NEXT:        }
// CHECK-NEXT:    }
// CHECK-NEXT:}

// The right operand of || runs only if the left one is false, and so does its
// reverse.
double f32(double x, double y) {
  double t = x;
  if (x > 2 || (t = x * y))
    return t * t;
  return t;
}

// CHECK: void f32_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:    bool _cond0 = false;
// CHECK-NEXT:    bool _cond1;
// CHECK-NEXT:    bool _cond2 = false;
// CHECK-NEXT:    double _d_t = 0.;
// CHECK-NEXT:    double t = x;
// CHECK-NEXT:    clad::forward_sweep([&] {
// CHECK-NEXT:        {
// CHECK-NEXT:            _cond0 = !(x > 2);
// CHECK-NEXT:            if (_cond0)
// CHECK-NEXT:                _cond1 = (t = x * y);
// CHECK-NEXT:            _cond2 = !_cond0 || _cond1;
// CHECK-NEXT:            if (_cond2)
// CHECK-NEXT:                return;
// CHECK-NEXT:        }
// CHECK-NEXT:        _d_t += 1;
// CHECK-NEXT:    });
// CHECK-NEXT:    {
// CHECK-NEXT:        if (_cond2) {
// CHECK-NEXT:            _d_t += 1 * t;
// CHECK-NEXT:            _d_t += t * 1;
// CHECK-NEXT:        }
// CHECK-NEXT:        {
// CHECK-NEXT:            if (_cond0) {
// CHECK-NEXT:                *_d_x += _d_t * y;
// CHECK-NEXT:                *_d_y += x * _d_t;
// CHECK-NEXT:                _d_t = 0.;
// CHECK-NEXT:            }
// CHECK-NEXT:        }
// CHECK-NEXT:    }
// CHECK-NEXT:    *_d_x += _d_t;
// CHECK-NEXT:}

double f33(double x, double y) {
  double t = x, r = 0;
  for (int i = 0; i < 3; ++i)
    if (i == 1 || (t *= y) > 20)
      r += t;
  return r;
}

// CHECK: void f33_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:    int _d_i = 0;
// CHECK-NEXT:    int i = 0;
// CHECK-NEXT:    double _t1[3];
// CHECK-NEXT:    bool _cond0[3];
// CHECK-NEXT:    bool _cond1;
// CHECK-NEXT:    bool _cond2[3];
// CHECK-NEXT:    double _d_t = 0., _d_r = 0.;
// CHECK-NEXT:    double t = x, r = 0;
// CHECK-NEXT:    unsigned {{int|long|long long}} _t0;
// CHECK-NEXT:    for (i = 0; i < 3; ++i) {
// CHECK-NEXT:        {
// CHECK-NEXT:            _cond0[i] = !(i == 1);
// CHECK-NEXT:            if (_cond0[i]) {
// CHECK-NEXT:                _t1[i] = t;
// CHECK-NEXT:                _cond1 = (t *= y) > 20;
// CHECK-NEXT:            }
// CHECK-NEXT:            _cond2[i] = !_cond0[i] || _cond1;
// CHECK-NEXT:            if (_cond2[i])
// CHECK-NEXT:                r += t;
// CHECK-NEXT:        }
// CHECK-NEXT:    }
// CHECK-NEXT:    _d_r += 1;
// CHECK-NEXT:    for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:        --i;
// CHECK-NEXT:        if (_cond2[i])
// CHECK-NEXT:            _d_t += _d_r;
// CHECK-NEXT:        {
// CHECK-NEXT:            if (_cond0[i]) {
// CHECK-NEXT:                t = _t1[i];
// CHECK-NEXT:                double _r_d0 = _d_t;
// CHECK-NEXT:                _d_t = 0.;
// CHECK-NEXT:                _d_t += _r_d0 * y;
// CHECK-NEXT:                *_d_y += t * _r_d0;
// CHECK-NEXT:            }
// CHECK-NEXT:        }
// CHECK-NEXT:    }
// CHECK-NEXT:    *_d_x += _d_t;
// CHECK-NEXT:}

// The nested && must not read through p when !p is true.
double f34(double x, double y) {
  double a[2] = {x, y};
  double* p = x > 2 ? nullptr : a;
  if (!p || (p[0] > 0 && p[1] > 0))
    return a[0] * a[1];
  return a[1];
}

#define TEST(F, x, y)                                                          \
  {                                                                            \
    result[0] = 0;                                                             \
    result[1] = 0;                                                             \
    auto F##grad = clad::gradient(F);                                          \
    F##grad.execute(x, y, &result[0], &result[1]);                             \
    printf("{%.2f, %.2f}\n", result[0], result[1]);                            \
  }

template<typename FirstArg>
void set_to_zero(FirstArg firstArg) {
  *firstArg = 0;
}

template<typename FirstArg, typename... Args>
void set_to_zero(FirstArg firstArg, Args... args) {
  *firstArg = 0;
  set_to_zero(args...);
}

template<typename FirstArg>
void display(FirstArg firstArg) {
  printf("%.2f", *firstArg);
}

template<typename FirstArg, typename... Args>
void display(FirstArg firstArg, Args... args) {
  printf("%.2f, ", *firstArg);
  display(args...);
}

#define VAR_TEST(F, args, x, y, z, ...) {\
  set_to_zero(__VA_ARGS__);\
  auto d_##F = clad::gradient(F, args);\
  d_##F.execute(x, y, z, __VA_ARGS__);\
  printf("{");\
  display(__VA_ARGS__);\
  printf("}\n");\
}

int main() {
  double result[2] = {};
  TEST(f1, 3, 4); // CHECK-EXEC: {0.00, 1.00}
  TEST(f2, 3, 4); // CHECK-EXEC: {0.00, 1.00} 
  TEST(f3, 2, 100); // CHECK-EXEC: {32.00, 0.00} 
  TEST(f4, 3, 4); // CHECK-EXEC: {1.00, 0.00} 
  TEST(f5, -3, 4); // CHECK-EXEC: {6.00, 0.00} 
  TEST(f6, 3, -4); // CHECK-EXEC: {-6.00, 0.00} 
  TEST(f7, 3, 4); // CHECK-EXEC: {1.00, 0.00}
  TEST(f8, 3, 4); // CHECK-EXEC: {0.00, 8.00}
  TEST(f9, 3, 4); // CHECK-EXEC: {24.00, 9.00}
  TEST(f10, 3, 4); // CHECK-EXEC: {0.00, 1.00}
  TEST(f11, 3, 4); // CHECK-EXEC: {0.00, 1.00}
  TEST(f12, 3, 4); // CHECK-EXEC: {0.00, 8.00}
  TEST(f13, 3, 4); // CHECK-EXEC: {27.00, 0.00}
  TEST(f14, 3, 4);  // CHECK-EXEC: {96.00, 0.00}
  TEST(f15, 3, 4);  // CHECK-EXEC: {30.00, 33.00}
  TEST(f16, 3, 4);  // CHECK-EXEC: {16.00, 12.00}
  VAR_TEST(f17, "i", 3, 4, 5, &result[0]);  // CHECK-EXEC: {2.00}
  VAR_TEST(f18, "i, j", 3, 4, 5, &result[0], &result[1]); // CHECK-EXEC: {3.00, 2.00}
  TEST(f19, 1, 2); // CHECK-EXEC: {2.00, 2.00}
  TEST(f20, 1, 2); // CHECK-EXEC: {0.00, 3.00}
  TEST(f21, 6, 4); // CHECK-EXEC: {1.00, 0.00}
  TEST(f22, 6, 4); // CHECK-EXEC: {0.00, 0.00}
  TEST(f23, 7, 5); // CHECK-EXEC: {1.00, 1.00}

  auto const_test = clad::gradient(constVal, "y");
  double const_test_result = 0;
  const_test.execute(3, 4, &const_test_result);
  printf("%.2f\n", const_test_result); // CHECK-EXEC: 24.00

  auto const_test_const_cast = clad::gradient(constValConstCast);
  double const_test_const_cast_result[2] = {0};
  const_test_const_cast.execute(3, 4, &const_test_const_cast_result[0], &const_test_const_cast_result[1]);
  printf("{%.2f, %.2f}\n", const_test_const_cast_result[0], const_test_const_cast_result[1]); // CHECK-EXEC: {16.00, 24.00}

  auto const_test_input = clad::gradient(constValInput);
  double const_test_input_result = 0;
  const_test_input.execute(3, &const_test_input_result);
  printf("%.2f\n", const_test_input_result); // CHECK-EXEC: 1.00

  TEST(f24, 7, 5); // CHECK-EXEC: {1.00, 1.00}

  auto f25_grad = clad::gradient(f25, "x");
  short int x = 3, y = 4;
  short int grad_x = 0, grad_y = 0;
  f25_grad.execute(x, y, &grad_x, &grad_y);
  printf("{%d, %d}\n", grad_x, grad_y); // CHECK-EXEC: {4, 0}

  TEST(f29, 3, 4); // CHECK-EXEC: {24.00, 9.00}
  TEST(f30, 3, 4); // CHECK-EXEC: {29.00, 12.00}
  TEST(f31, 3, 4); // CHECK-EXEC: {6.00, 1.00}
  TEST(f26, 8, 2); // CHECK-EXEC: {0.50, -2.00}
  TEST(f27, 3, 4); // CHECK-EXEC: {5.00, 3.00}

  TEST(f28, 2, 3); // CHECK-EXEC: {9.00, 12.00}

  TEST(f32, 3, 4); // CHECK-EXEC: {6.00, 0.00}
  TEST(f32, 1, 2); // CHECK-EXEC: {8.00, 4.00}
  TEST(f33, 3, 4); // CHECK-EXEC: {20.00, 27.00}
  TEST(f33, 1, 2); // CHECK-EXEC: {2.00, 1.00}
  TEST(f34, 3, 4); // CHECK-EXEC: {4.00, 3.00}
  TEST(f34, 1, 2); // CHECK-EXEC: {2.00, 1.00}
}
