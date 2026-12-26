// RUN: %cladclang %s -I%S/../../include -oFunctionCalls.out 2>&1 | %filecheck %s
// RUN: ./FunctionCalls.out | %filecheck_exec %s

// A statement that calls a function gets its error from the pullback of that
// function. The statements after it still have an error of their own.

#include "clad/Differentiator/Differentiator.h"
#include "../TestUtils.h"

double sq(double x) { return x * x; }

double straight(double x, double y) {
  double a = sq(x);
  double b = y * y;
  b = b * 3;
  return a + b;
}

// CHECK: void straight_grad(double x, double y, double *_d_x, double *_d_y, double &_final_error) {
// CHECK-NEXT:     double _ret_value0 = 0.;
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = sq(x);
// CHECK-NEXT:     double _d_b = 0.;
// CHECK-NEXT:     double b = y * y;
// CHECK-NEXT:     double _t0 = b;
// CHECK-NEXT:     b = b * 3;
// CHECK-NEXT:     _ret_value0 = a + b;
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_a += 1;
// CHECK-NEXT:         _d_b += 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         _final_error += std::abs(_d_b * b * {{.+}});
// CHECK-NEXT:         b = _t0;
// CHECK-NEXT:         double _r_d0 = _d_b;
// CHECK-NEXT:         _d_b = 0.;
// CHECK-NEXT:         _d_b += _r_d0 * 3;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         _final_error += std::abs(_d_b * b * {{.+}});
// CHECK-NEXT:         *_d_y += _d_b * y;
// CHECK-NEXT:         *_d_y += y * _d_b;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         sq_pullback(x, _d_a, &_r0, _final_error);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
// CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
// CHECK-NEXT:     _final_error += std::abs(1. * _ret_value0 * {{.+}});
// CHECK-NEXT: }

double loop(double x, double y) {
  double s = 0;
  for (int i = 0; i < 3; i++) {
    double t = sq(x);
    s += t * y;
  }
  return s;
}

// CHECK: void loop_grad(double x, double y, double *_d_x, double *_d_y, double &_final_error) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double _t1[3];
// CHECK-NEXT:     double _d_t = 0.;
// CHECK-NEXT:     double t = 0.;
// CHECK-NEXT:     double _t2[3];
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; i++) {
// CHECK-NEXT:         _t1[i] = t , t = sq(x);
// CHECK-NEXT:         _t2[i] = s;
// CHECK-NEXT:         s += t * y;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         i--;
// CHECK-NEXT:         {
// CHECK-NEXT:             _final_error += std::abs(_d_s * s * {{.+}});
// CHECK-NEXT:             s = _t2[i];
// CHECK-NEXT:             _d_t += _d_s * y;
// CHECK-NEXT:             *_d_y += t * _d_s;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r0 = 0.;
// CHECK-NEXT:             sq_pullback(x, _d_t, &_r0, _final_error);
// CHECK-NEXT:             *_d_x += _r0;
// CHECK-NEXT:             _d_t = 0.;
// CHECK-NEXT:             t = _t1[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     _final_error += std::abs(_d_s * s * {{.+}});
// CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
// CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
// CHECK-NEXT: }

double loopInit(double x, double y) {
  double s = 0;
  for (double t = sq(x); t < 100; t = t * y)
    s += t;
  return s;
}

// CHECK: void loopInit_grad(double x, double y, double *_d_x, double *_d_y, double &_final_error) {
// CHECK-NEXT:     double _d_t = 0.;
// CHECK-NEXT:     double t = 0.;
// CHECK-NEXT:     clad::tape<double> _t1 = {};
// CHECK-NEXT:     clad::tape<double> _t2 = {};
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (t = sq(x); t < 100; clad::push(_t1, t) , (t = t * y)) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         clad::push(_t2, s);
// CHECK-NEXT:         s += t;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         for (; _t0; _t0--) {
// CHECK-NEXT:             {
// CHECK-NEXT:                 _final_error += std::abs(_d_t * t * {{.+}});
// CHECK-NEXT:                 t = clad::pop(_t1);
// CHECK-NEXT:                 double _r_d0 = _d_t;
// CHECK-NEXT:                 _d_t = 0.;
// CHECK-NEXT:                 _d_t += _r_d0 * y;
// CHECK-NEXT:                 *_d_y += t * _r_d0;
// CHECK-NEXT:             }
// CHECK-NEXT:             _final_error += std::abs(_d_s * s * {{.+}});
// CHECK-NEXT:             s = clad::pop(_t2);
// CHECK-NEXT:             _d_t += _d_s;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r0 = 0.;
// CHECK-NEXT:             sq_pullback(x, _d_t, &_r0, _final_error);
// CHECK-NEXT:             *_d_x += _r0;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     _final_error += std::abs(_d_s * s * {{.+}});
// CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
// CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
// CHECK-NEXT: }

double branch(double x, double y) {
  double a = sq(x);
  if (x > 0)
    a = a * y;
  else
    a = a + y;
  return a;
}

// CHECK: void branch_grad(double x, double y, double *_d_x, double *_d_y, double &_final_error) {
// CHECK-NEXT:     bool _cond0;
// CHECK-NEXT:     double _t0;
// CHECK-NEXT:     double _t1;
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = sq(x);
// CHECK-NEXT:     {
// CHECK-NEXT:         _cond0 = x > 0;
// CHECK-NEXT:         if (_cond0) {
// CHECK-NEXT:             _t0 = a;
// CHECK-NEXT:             a = a * y;
// CHECK-NEXT:         } else {
// CHECK-NEXT:             _t1 = a;
// CHECK-NEXT:             a = a + y;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_a += 1;
// CHECK-NEXT:     if (_cond0) {
// CHECK-NEXT:         _final_error += std::abs(_d_a * a * {{.+}});
// CHECK-NEXT:         a = _t0;
// CHECK-NEXT:         double _r_d0 = _d_a;
// CHECK-NEXT:         _d_a = 0.;
// CHECK-NEXT:         _d_a += _r_d0 * y;
// CHECK-NEXT:         *_d_y += a * _r_d0;
// CHECK-NEXT:     } else {
// CHECK-NEXT:         _final_error += std::abs(_d_a * a * {{.+}});
// CHECK-NEXT:         a = _t1;
// CHECK-NEXT:         double _r_d1 = _d_a;
// CHECK-NEXT:         _d_a = 0.;
// CHECK-NEXT:         _d_a += _r_d1;
// CHECK-NEXT:         *_d_y += _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r0 = 0.;
// CHECK-NEXT:         sq_pullback(x, _d_a, &_r0, _final_error);
// CHECK-NEXT:         *_d_x += _r0;
// CHECK-NEXT:     }
// CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
// CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
// CHECK-NEXT: }

double condition(double x, double y) {
  double a = 0;
  if ((a = sq(x)) > 1)
    a = a * y;
  return a;
}

// CHECK: void condition_grad(double x, double y, double *_d_x, double *_d_y, double &_final_error) {
// CHECK-NEXT:     double _t0;
// CHECK-NEXT:     bool _cond0;
// CHECK-NEXT:     double _t1;
// CHECK-NEXT:     double _d_a = 0.;
// CHECK-NEXT:     double a = 0;
// CHECK-NEXT:     {
// CHECK-NEXT:         _t0 = a;
// CHECK-NEXT:         _cond0 = (a = sq(x)) > 1;
// CHECK-NEXT:         if (_cond0) {
// CHECK-NEXT:             _t1 = a;
// CHECK-NEXT:             a = a * y;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_a += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         if (_cond0) {
// CHECK-NEXT:             _final_error += std::abs(_d_a * a * {{.+}});
// CHECK-NEXT:             a = _t1;
// CHECK-NEXT:             double _r_d0 = _d_a;
// CHECK-NEXT:             _d_a = 0.;
// CHECK-NEXT:             _d_a += _r_d0 * y;
// CHECK-NEXT:             *_d_y += a * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             a = _t0;
// CHECK-NEXT:             double _r0 = 0.;
// CHECK-NEXT:             sq_pullback(x, _d_a, &_r0, _final_error);
// CHECK-NEXT:             *_d_x += _r0;
// CHECK-NEXT:             _d_a = 0.;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     _final_error += std::abs(_d_a * a * {{.+}});
// CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
// CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
// CHECK-NEXT: }

int main() {
  double dx = 0, dy = 0;

  INIT_ERROR_ESTIMATION(straight);
  TEST_ERROR_ESTIMATION(straight, /*PrecissionType*/float, 2, 3, &dx, &dy); // CHECK-EXEC: {159.00}

  INIT_ERROR_ESTIMATION(loop);
  TEST_ERROR_ESTIMATION(loop, /*PrecissionType*/float, 2, 3, &dx, &dy); // CHECK-EXEC: {264.00}

  INIT_ERROR_ESTIMATION(loopInit);
  TEST_ERROR_ESTIMATION(loopInit, /*PrecissionType*/float, 2, 3, &dx, &dy); // CHECK-EXEC: {452.00}

  INIT_ERROR_ESTIMATION(branch);
  TEST_ERROR_ESTIMATION(branch, /*PrecissionType*/float, 2, 3, &dx, &dy); // CHECK-EXEC: {76.00}

  INIT_ERROR_ESTIMATION(condition);
  TEST_ERROR_ESTIMATION(condition, /*PrecissionType*/float, 2, 3, &dx, &dy); // CHECK-EXEC: {76.00}
}
