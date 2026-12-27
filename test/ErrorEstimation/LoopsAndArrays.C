// RUN: %cladclang -I%S/../../include -oLoopsAndArrays.out %s 2>&1 | %filecheck %s
// RUN: ./LoopsAndArrays.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include "../TestUtils.h"

#include <cmath>

// Arrays in loops
float func(float* p, int n) {
  float sum = 0;
  for (int i = 0; i < n; i++) {
    sum += p[i];
  }
  return sum;
}

//CHECK: void func_grad(float *p, int n, float *_d_p, int *_d_n, double &_final_error) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     clad::tape<float> _t1 = {};
//CHECK-NEXT:     unsigned {{int|long}} p_size = {{0U|0UL}};
//CHECK-NEXT:     float _d_sum = 0.F;
//CHECK-NEXT:     float sum = 0;
//CHECK-NEXT:     unsigned int _t0;
//CHECK-NEXT:     for (i = 0; i < n; i++) {
//CHECK-NEXT:         clad::push(_t1, sum);
//CHECK-NEXT:         sum += p[i];
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_sum += 1;
//CHECK-NEXT:     for (_t0 = n > 0 ? (unsigned {{int|long|long long}})n : 0{{U|UL|ULL}}; _t0; _t0--) {
//CHECK-NEXT:         i--;
//CHECK-NEXT:         {
//CHECK-NEXT:             _final_error += std::abs(_d_sum * sum * {{.+}});
//CHECK-NEXT:             sum = clad::pop(_t1);
//CHECK-NEXT:             float _r_d0 = _d_sum;
//CHECK-NEXT:             _d_p[i] += _r_d0;
//CHECK-NEXT:             p_size = std::max(p_size, static_cast<unsigned {{int|long}}>(i));
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     _final_error += std::abs(_d_sum * sum * {{.+}});
//CHECK-NEXT:     int i0 = 0;
//CHECK-NEXT:     for (; i0 <= p_size; i0++)
//CHECK-NEXT:         _final_error += std::abs(_d_p[i0] * p[i0] * {{.+}});
//CHECK-NEXT: }

float func2(float x) {
  float z;
  for (int i = 0; i < 9; i++) {
    float m = x * x;
    z = m + m;
  }
  return z;
}

//CHECK: void func2_grad(float x, float *_d_x, double &_final_error) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     float _d_m = 0.F;
//CHECK-NEXT:     float m = 0.F;
//CHECK-NEXT:     float _t1[9];
//CHECK-NEXT:     float _d_z = 0.F;
//CHECK-NEXT:     float z;
//CHECK-NEXT:     unsigned int _t0;
//CHECK-NEXT:     for (i = 0; i < 9; i++) {
//CHECK-NEXT:         m = x * x;
//CHECK-NEXT:         _t1[i] = z;
//CHECK-NEXT:         z = m + m;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_z += 1;
//CHECK-NEXT:     for (_t0 = 9{{U|UL|ULL}}; _t0; _t0--) {
//CHECK-NEXT:         i--;
//CHECK-NEXT:         m = x * x;
//CHECK-NEXT:         {
//CHECK-NEXT:             _final_error += std::abs(_d_z * z * {{.+}});
//CHECK-NEXT:             z = _t1[i];
//CHECK-NEXT:             _d_m += _d_z;
//CHECK-NEXT:             _d_m += _d_z;
//CHECK-NEXT:             _d_z = 0.F;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             _final_error += std::abs(_d_m * m * {{.+}});
//CHECK-NEXT:             *_d_x += _d_m * x;
//CHECK-NEXT:             *_d_x += x * _d_m;
//CHECK-NEXT:             _d_m = 0.F;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT: }

float func3(float x, float y) {
  double arr[3];
  arr[0] = x + y;
  arr[1] = x * x;
  arr[2] = arr[0] + arr[1];
  return arr[2];
}

//CHECK: void func3_grad(float x, float y, float *_d_x, float *_d_y, double &_final_error) {
//CHECK-NEXT:     double _d_arr[3] = {0};
//CHECK-NEXT:     double arr[3];
//CHECK-NEXT:     double _t0 = arr[0];
//CHECK-NEXT:     arr[0] = x + y;
//CHECK-NEXT:     double _t1 = arr[1];
//CHECK-NEXT:     arr[1] = x * x;
//CHECK-NEXT:     double _t2 = arr[2];
//CHECK-NEXT:     arr[2] = arr[0] + arr[1];
//CHECK-NEXT:     _d_arr[2] += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(_d_arr[2] * arr[2] * {{.+}});
//CHECK-NEXT:         arr[2] = _t2;
//CHECK-NEXT:         double _r_d2 = _d_arr[2];
//CHECK-NEXT:         _d_arr[2] = 0.;
//CHECK-NEXT:         _d_arr[0] += _r_d2;
//CHECK-NEXT:         _d_arr[1] += _r_d2;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(_d_arr[1] * arr[1] * {{.+}});
//CHECK-NEXT:         arr[1] = _t1;
//CHECK-NEXT:         double _r_d1 = _d_arr[1];
//CHECK-NEXT:         _d_arr[1] = 0.;
//CHECK-NEXT:         *_d_x += _r_d1 * x;
//CHECK-NEXT:         *_d_x += x * _r_d1;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(_d_arr[0] * arr[0] * {{.+}});
//CHECK-NEXT:         arr[0] = _t0;
//CHECK-NEXT:         double _r_d0 = _d_arr[0];
//CHECK-NEXT:         _d_arr[0] = 0.;
//CHECK-NEXT:         *_d_x += _r_d0;
//CHECK-NEXT:         *_d_y += _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
//CHECK-NEXT: }

float func4(float x[10], float y[10]) {
  float sum = 0;
  for (int i = 0; i < 10; i++) {
    x[i] += y[i];
    sum += x[i];
  }
  return sum;
}

//CHECK: void func4_grad(float x[10], float y[10], float *_d_x, float *_d_y, double &_final_error) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     unsigned {{int|long}} x_size = {{0U|0UL}};
//CHECK-NEXT:     float _t1[10];
//CHECK-NEXT:     unsigned {{int|long}} y_size = {{0U|0UL}};
//CHECK-NEXT:     float _t2[10];
//CHECK-NEXT:     float _d_sum = 0.F;
//CHECK-NEXT:     float sum = 0;
//CHECK-NEXT:     unsigned int _t0;
//CHECK-NEXT:     for (i = 0; i < 10; i++) {
//CHECK-NEXT:         _t1[i] = x[i];
//CHECK-NEXT:         x[i] += y[i];
//CHECK-NEXT:         _t2[i] = sum;
//CHECK-NEXT:         sum += x[i];
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_sum += 1;
//CHECK-NEXT:     for (_t0 = 10{{U|UL|ULL}}; _t0; _t0--) {
//CHECK-NEXT:         i--;
//CHECK-NEXT:         {
//CHECK-NEXT:             _final_error += std::abs(_d_sum * sum * {{.+}});
//CHECK-NEXT:             sum = _t2[i];
//CHECK-NEXT:             float _r_d1 = _d_sum;
//CHECK-NEXT:             _d_x[i] += _r_d1;
//CHECK-NEXT:             x_size = std::max(x_size, static_cast<unsigned {{int|long}}>(i));
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             _final_error += std::abs(_d_x[i] * x[i] * {{.+}});
//CHECK-NEXT:             x[i] = _t1[i];
//CHECK-NEXT:             float _r_d0 = _d_x[i];
//CHECK-NEXT:             _d_y[i] += _r_d0;
//CHECK-NEXT:             y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(i));
//CHECK-NEXT:             x_size = std::max(x_size, static_cast<unsigned {{int|long}}>(i));
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     _final_error += std::abs(_d_sum * sum * {{.+}});
//CHECK-NEXT:     int i0 = 0;
//CHECK-NEXT:     for (; i0 <= x_size; i0++)
//CHECK-NEXT:         _final_error += std::abs(_d_x[i0] * x[i0] * {{.+}});
//CHECK-NEXT:     i0 = 0;
//CHECK-NEXT:     for (; i0 <= y_size; i0++)
//CHECK-NEXT:         _final_error += std::abs(_d_y[i0] * y[i0] * {{.+}});
//CHECK-NEXT: }


double func5(double* x, double* y, double* output) {
  output[0] = x[1] * y[2] - x[2] * y[1];
  output[1] = x[2] * y[0] - x[0] * y[2];
  output[2] = x[0] * y[1] - y[0] * x[1];
  return output[0] + output[1] + output[2];
}

//CHECK: void func5_grad(double *x, double *y, double *output, double *_d_x, double *_d_y, double *_d_output, double &_final_error) {
//CHECK-NEXT:     unsigned {{int|long}} output_size = {{0U|0UL}};
//CHECK-NEXT:     unsigned {{int|long}} y_size = {{0U|0UL}};
//CHECK-NEXT:     unsigned {{int|long}} x_size = {{0U|0UL}};
//CHECK-NEXT:     double _ret_value0 = 0.;
//CHECK-NEXT:     double _t0 = output[0];
//CHECK-NEXT:     output[0] = x[1] * y[2] - x[2] * y[1];
//CHECK-NEXT:     double _t1 = output[1];
//CHECK-NEXT:     output[1] = x[2] * y[0] - x[0] * y[2];
//CHECK-NEXT:     double _t2 = output[2];
//CHECK-NEXT:     output[2] = x[0] * y[1] - y[0] * x[1];
//CHECK-NEXT:     _ret_value0 = output[0] + output[1] + output[2];
//CHECK-NEXT:     {
//CHECK-NEXT:         _d_output[0] += 1;
//CHECK-NEXT:         output_size = std::max(output_size, static_cast<unsigned {{int|long}}>(0));
//CHECK-NEXT:         _d_output[1] += 1;
//CHECK-NEXT:         output_size = std::max(output_size, static_cast<unsigned {{int|long}}>(1));
//CHECK-NEXT:         _d_output[2] += 1;
//CHECK-NEXT:         output_size = std::max(output_size, static_cast<unsigned {{int|long}}>(2));
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(_d_output[2] * output[2] * {{.+}});
//CHECK-NEXT:         output[2] = _t2;
//CHECK-NEXT:         double _r_d2 = _d_output[2];
//CHECK-NEXT:         _d_output[2] = 0.;
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(1));
//CHECK-NEXT:         _d_x[0] += _r_d2 * y[1];
//CHECK-NEXT:         x_size = std::max(x_size, static_cast<unsigned {{int|long}}>(0));
//CHECK-NEXT:         _d_y[1] += x[0] * _r_d2;
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(1));
//CHECK-NEXT:         x_size = std::max(x_size, static_cast<unsigned {{int|long}}>(1));
//CHECK-NEXT:         _d_y[0] += -_r_d2 * x[1];
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(0));
//CHECK-NEXT:         _d_x[1] += y[0] * -_r_d2;
//CHECK-NEXT:         x_size = std::max(x_size, static_cast<unsigned {{int|long}}>(1));
//CHECK-NEXT:         output_size = std::max(output_size, static_cast<unsigned {{int|long}}>(2));
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(_d_output[1] * output[1] * {{.+}});
//CHECK-NEXT:         output[1] = _t1;
//CHECK-NEXT:         double _r_d1 = _d_output[1];
//CHECK-NEXT:         _d_output[1] = 0.;
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(0));
//CHECK-NEXT:         _d_x[2] += _r_d1 * y[0];
//CHECK-NEXT:         x_size = std::max(x_size, static_cast<unsigned {{int|long}}>(2));
//CHECK-NEXT:         _d_y[0] += x[2] * _r_d1;
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(0));
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(2));
//CHECK-NEXT:         _d_x[0] += -_r_d1 * y[2];
//CHECK-NEXT:         x_size = std::max(x_size, static_cast<unsigned {{int|long}}>(0));
//CHECK-NEXT:         _d_y[2] += x[0] * -_r_d1;
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(2));
//CHECK-NEXT:         output_size = std::max(output_size, static_cast<unsigned {{int|long}}>(1));
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(_d_output[0] * output[0] * {{.+}});
//CHECK-NEXT:         output[0] = _t0;
//CHECK-NEXT:         double _r_d0 = _d_output[0];
//CHECK-NEXT:         _d_output[0] = 0.;
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(2));
//CHECK-NEXT:         _d_x[1] += _r_d0 * y[2];
//CHECK-NEXT:         x_size = std::max(x_size, static_cast<unsigned {{int|long}}>(1));
//CHECK-NEXT:         _d_y[2] += x[1] * _r_d0;
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(2));
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(1));
//CHECK-NEXT:         _d_x[2] += -_r_d0 * y[1];
//CHECK-NEXT:         x_size = std::max(x_size, static_cast<unsigned {{int|long}}>(2));
//CHECK-NEXT:         _d_y[1] += x[2] * -_r_d0;
//CHECK-NEXT:         y_size = std::max(y_size, static_cast<unsigned {{int|long}}>(1));
//CHECK-NEXT:         output_size = std::max(output_size, static_cast<unsigned {{int|long}}>(0));
//CHECK-NEXT:     }
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     for (; i <= x_size; i++)
//CHECK-NEXT:         _final_error += std::abs(_d_x[i] * x[i] * {{.+}});
//CHECK-NEXT:     i = 0;
//CHECK-NEXT:     for (; i <= y_size; i++)
//CHECK-NEXT:         _final_error += std::abs(_d_y[i] * y[i] * {{.+}});
//CHECK-NEXT:     i = 0;
//CHECK-NEXT:     for (; i <= output_size; i++)
//CHECK-NEXT:         _final_error += std::abs(_d_output[i] * output[i] * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(1. * _ret_value0 * {{.+}});
//CHECK-NEXT: }

double fun(double x) {
    return x*x;
}

//CHECK: void fun_pullback(double x, double _d_y, double *_d_x, double &_final_error) {
//CHECK-NEXT:     double _ret_value0 = 0.;
//CHECK-NEXT:     _ret_value0 = x * x;
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += _d_y * x;
//CHECK-NEXT:         *_d_x += x * _d_y;
//CHECK-NEXT:     }
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(1. * _ret_value0 * {{.+}});
//CHECK-NEXT: }

double func6(double x) {
  double sum = 0;
  for (int i = 1; i < 10; i++)
    sum += fun(x);
  return sum;
}

//CHECK: void func6_grad(double x, double *_d_x, double &_final_error) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _t1[9];
//CHECK-NEXT:     double _d_sum = 0.;
//CHECK-NEXT:     double sum = 0;
//CHECK-NEXT:     unsigned int _t0;
//CHECK-NEXT:     for (i = 1; i < 10; i++) {
//CHECK-NEXT:         _t1[i - 1] = sum;
//CHECK-NEXT:         sum += fun(x);
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_sum += 1;
//CHECK-NEXT:     for (_t0 = 9{{U|UL|ULL}}; _t0; _t0--) {
//CHECK-NEXT:         i--;
//CHECK-NEXT:         sum = _t1[i - 1];
//CHECK-NEXT:         double _r0 = 0.;
//CHECK-NEXT:         fun_pullback(x, _d_sum, &_r0, _final_error);
//CHECK-NEXT:         *_d_x += _r0;
//CHECK-NEXT:     }
//CHECK-NEXT:     _final_error += std::abs(_d_sum * sum * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT: }

// The size update reads the stored ?: condition too.
float func7(float* p, int n) {
  float sum = 0;
  for (int i = 1; i < n; i++)
    sum += p[i + 1 < n ? i + 1 : i];
  return sum;
}

//CHECK: void func7_grad(float *p, int n, float *_d_p, int *_d_n, double &_final_error) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     clad::tape<float> _t1 = {};
//CHECK-NEXT:     clad::tape<bool> _cond0 = {};
//CHECK-NEXT:     unsigned {{int|long}} p_size = {{0U|0UL}};
//CHECK-NEXT:     float _d_sum = 0.F;
//CHECK-NEXT:     float sum = 0;
//CHECK-NEXT:     unsigned int _t0;
//CHECK-NEXT:     for (i = 1; i < n; i++) {
//CHECK-NEXT:         clad::push(_t1, sum);
//CHECK-NEXT:         clad::push(_cond0, i + 1 < n);
//CHECK-NEXT:         sum += p[clad::back(_cond0) ? i + 1 : i];
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_sum += 1;
//CHECK-NEXT:     for (_t0 = n > 1 ? ((unsigned {{int|long|long long}})n - 1{{U|UL|ULL}}) : 0{{U|UL|ULL}}; _t0; _t0--) {
//CHECK-NEXT:         i--;
//CHECK-NEXT:         _final_error += std::abs(_d_sum * sum * {{.+}});
//CHECK-NEXT:         sum = clad::pop(_t1);
//CHECK-NEXT:         float _r_d0 = _d_sum;
//CHECK-NEXT:         _d_p[clad::back(_cond0) ? i + 1 : i] += _r_d0;
//CHECK-NEXT:         p_size = std::max(p_size, static_cast<unsigned {{int|long}}>(clad::back(_cond0) ? i + 1 : i));
//CHECK-NEXT:         clad::pop(_cond0);
//CHECK-NEXT:     }
//CHECK-NEXT:     _final_error += std::abs(_d_sum * sum * {{.+}});
//CHECK-NEXT:     int i0 = 0;
//CHECK-NEXT:     for (; i0 <= p_size; i0++)
//CHECK-NEXT:         _final_error += std::abs(_d_p[i0] * p[i0] * {{.+}});
//CHECK-NEXT: }

int main() {
  float p[] = {1, 2, 3, 4, 5}, dp[5] = {0};
  int dn = 0;
  INIT_ERROR_ESTIMATION(func);
  TEST_ERROR_ESTIMATION(func, /*PrecissionType*/float, p, 5, dp, &dn); // CHECK-EXEC: {50.00}

  float dx = 0, dy = 0;;
  INIT_ERROR_ESTIMATION(func2);
  TEST_ERROR_ESTIMATION(func2, /*PrecissionType*/float, 3, &dx); // CHECK-EXEC: {72.00}

  INIT_ERROR_ESTIMATION(func3);
  TEST_ERROR_ESTIMATION(func3, /*PrecissionType*/float, 2, 6, &dx, &dy); // CHECK-EXEC: {40.00}

  float x_arr[10] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19}; 
  float y_arr[10] = {0, -2, -4, -6, -8, -10, -12, -14, -16, -18};
  float dx_arr[10] = {0}, dy_arr[10] = {0};
  INIT_ERROR_ESTIMATION(func4);
  TEST_ERROR_ESTIMATION(func4, /*PrecissionType*/float, x_arr, y_arr, dx_arr, dy_arr); // CHECK-EXEC: {255.00}

  double x_arr_d[3] = {1, 3, 5}, dx_arr_d[3] = {0};
  double y_arr_d[3] = {0, -2, -4}, dy_arr_d[3] = {0};
  double out[3] = {0}, dout[3] = {0};
  INIT_ERROR_ESTIMATION(func5);
  TEST_ERROR_ESTIMATION(func5, /*PrecissionType*/float, x_arr_d, y_arr_d, out, dx_arr_d, dy_arr_d, dout); // CHECK-EXEC: {48.00}

  double dx_d = 0;
  INIT_ERROR_ESTIMATION(func6);
  TEST_ERROR_ESTIMATION(func6, /*PrecissionType*/float, -3, &dx_d); // CHECK-EXEC: {405.00}

  float p7[] = {1, 2, 3, 4}, dp7[4] = {0};
  INIT_ERROR_ESTIMATION(func7);
  TEST_ERROR_ESTIMATION(func7, /*PrecissionType*/float, p7, 4, dp7, &dn); // CHECK-EXEC: {32.00}
}
