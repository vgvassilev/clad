// RUN: %cladclang -I%S/../../include -oAssignments.out %s 2>&1 | %filecheck %s
// RUN: ./Assignments.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include "../TestUtils.h"

#include <cmath>

float func(float x, float y) {
  x = x + y;
  y = x;
  return y;
}

//CHECK: void func_grad(float x, float y, float *_d_x, float *_d_y, double &_final_error) {
//CHECK-NEXT:     float _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.F;
//CHECK-NEXT:     float _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.F;
//CHECK-NEXT:     float _t0 = x;
//CHECK-NEXT:     x = x + y;
//CHECK-NEXT:     float _t1 = y;
//CHECK-NEXT:     y = x;
//CHECK-NEXT:     *_d_y += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         y = _t1;
//CHECK-NEXT:         *_d_x += *_d_y;
//CHECK-NEXT:         *_d_y = 0.F;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         float _r_d0 = *_d_x;
//CHECK-NEXT:         *_d_x = 0.F;
//CHECK-NEXT:         *_d_x += _r_d0;
//CHECK-NEXT:         *_d_y += _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
//CHECK-NEXT: }

float func2(float x, int y) {
  x = y * x + x * x;
  return x;
}

//CHECK: void func2_grad(float x, int y, float *_d_x, int *_d_y, double &_final_error) {
//CHECK-NEXT:     float _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.F;
//CHECK-NEXT:     float _t0 = x;
//CHECK-NEXT:     x = y * x + x * x;
//CHECK-NEXT:     *_d_x += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         float _r_d0 = *_d_x;
//CHECK-NEXT:         *_d_x = 0.F;
//CHECK-NEXT:         *_d_y += _r_d0 * x;
//CHECK-NEXT:         *_d_x += y * _r_d0;
//CHECK-NEXT:         *_d_x += _r_d0 * x;
//CHECK-NEXT:         *_d_x += x * _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT: }

float func3(int x, int y) {
  x = y;
  return y;
}

//CHECK: void func3_grad(int x, int y, int *_d_x, int *_d_y, double &_final_error) {
//CHECK-NEXT:     int _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0;
//CHECK-NEXT:     int _t0 = x;
//CHECK-NEXT:     x = y;
//CHECK-NEXT:     *_d_y += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         *_d_y += *_d_x;
//CHECK-NEXT:         *_d_x = 0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT: }

float func4(float x, float y) {
  double z = y;
  x = z + y;
  return x;
}

//CHECK: void func4_grad(float x, float y, float *_d_x, float *_d_y, double &_final_error) {
//CHECK-NEXT:     float _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.F;
//CHECK-NEXT:     double _d_z = 0.;
//CHECK-NEXT:     double z = y;
//CHECK-NEXT:     float _t0 = x;
//CHECK-NEXT:     x = z + y;
//CHECK-NEXT:     *_d_x += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         _d_z += *_d_x;
//CHECK-NEXT:         *_d_y += *_d_x;
//CHECK-NEXT:         *_d_x = 0.F;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_y += _d_z;
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
//CHECK-NEXT: }

float func5(float x, float y) {
  int z = 56;
  x = z + y;
  return x;
}

//CHECK: void func5_grad(float x, float y, float *_d_x, float *_d_y, double &_final_error) {
//CHECK-NEXT:     float _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.F;
//CHECK-NEXT:     int _d_z = 0;
//CHECK-NEXT:     int z = 56;
//CHECK-NEXT:     float _t0 = x;
//CHECK-NEXT:     x = z + y;
//CHECK-NEXT:     *_d_x += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         _d_z += *_d_x;
//CHECK-NEXT:         *_d_y += *_d_x;
//CHECK-NEXT:         *_d_x = 0.F;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
//CHECK-NEXT: }

float func6(float x) { return x; }

//CHECK: void func6_grad(float x, float *_d_x, double &_final_error) {
//CHECK-NEXT:     *_d_x += 1;
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT: }

float func7(float x, float y) { return (x * y); }

//CHECK: void func7_grad(float x, float y, float *_d_x, float *_d_y, double &_final_error) {
//CHECK-NEXT:     double _ret_value0 = 0.;
//CHECK-NEXT:     _ret_value0 = (x * y);
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += 1 * y;
//CHECK-NEXT:         *_d_y += x * 1;
//CHECK-NEXT:     }
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(1. * _ret_value0 * {{.+}});
//CHECK-NEXT: }

float func8(int x, int y) {
    x = y * y;
    return x;
}

//CHECK: void func8_grad(int x, int y, int *_d_x, int *_d_y, double &_final_error) {
//CHECK-NEXT:     int _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0;
//CHECK-NEXT:     int _t0 = x;
//CHECK-NEXT:     x = y * y;
//CHECK-NEXT:     *_d_x += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         *_d_y += *_d_x * y;
//CHECK-NEXT:         *_d_y += y * *_d_x;
//CHECK-NEXT:         *_d_x = 0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT: }

float func9(float x, float y) {
  for (int i = 0; i < 2; i++)
    x = x * y, y = x + y;
  return y;
}

//CHECK: void func9_grad(float x, float y, float *_d_x, float *_d_y, double &_final_error) {
//CHECK-NEXT:     float _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.F;
//CHECK-NEXT:     float _d_y0 = *_d_y;
//CHECK-NEXT:     *_d_y = 0.F;
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     float _t1[2];
//CHECK-NEXT:     float _t2[2];
//CHECK-NEXT:     unsigned int _t0;
//CHECK-NEXT:     for (i = 0; i < 2; i++) {
//CHECK-NEXT:         _t1[i] = x;
//CHECK-NEXT:         x = x * y;
//CHECK-NEXT:         _t2[i] = y;
//CHECK-NEXT:         y = x + y;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_y += 1;
//CHECK-NEXT:     for (_t0 = 2U; _t0; _t0--) {
//CHECK-NEXT:         i--;
//CHECK-NEXT:         _final_error += std::abs(*_d_y * y * {{.+}});
//CHECK-NEXT:         y = _t2[i];
//CHECK-NEXT:         float _r_d1 = *_d_y;
//CHECK-NEXT:         *_d_y = 0.F;
//CHECK-NEXT:         *_d_x += _r_d1;
//CHECK-NEXT:         *_d_y += _r_d1;
//CHECK-NEXT:         _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:         x = _t1[i];
//CHECK-NEXT:         float _r_d0 = *_d_x;
//CHECK-NEXT:         *_d_x = 0.F;
//CHECK-NEXT:         *_d_x += _r_d0 * y;
//CHECK-NEXT:         *_d_y += x * _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT:     *_d_y += _d_y0;
//CHECK-NEXT:     _final_error += std::abs(*_d_x * x * {{.+}});
//CHECK-NEXT:     _final_error += std::abs(*_d_y * y * {{.+}});
//CHECK-NEXT: }

float func10(float x, float y) {
  x = x * y, y = x + y, x = y * y;
  return x;
}

float func11(float x, float y) {
  if (x > y)
    x = x * y, y = x + y;
  else
    y = y * y, x = x + y;
  return x * y;
}

float func12(float x, float y) {
  int i;
  for (x = x * y, i = 0; i < 2; i++)
    y = x * y;
  return y;
}

int main() {
  int dxi = 0, dyi = 0;
  float dxf = 0, dyf = 0;

  INIT_ERROR_ESTIMATION(func);
  TEST_ERROR_ESTIMATION(func, /*PrecissionType*/float, 3, 5, &dxf, &dyf); // CHECK-EXEC: {16.00}

  INIT_ERROR_ESTIMATION(func2);
  TEST_ERROR_ESTIMATION(func2, /*PrecissionType*/float, -2, 2, &dxf, &dyi); // CHECK-EXEC: {4.00}

  INIT_ERROR_ESTIMATION(func3);
  TEST_ERROR_ESTIMATION(func3, /*PrecissionType*/float, 8, 4, &dyi, &dyi); // CHECK-EXEC: {0.00}
  
  INIT_ERROR_ESTIMATION(func4);
  TEST_ERROR_ESTIMATION(func4, /*PrecissionType*/float, 0, 9, &dxf, &dyf); // CHECK-EXEC: {36.00}
  
  INIT_ERROR_ESTIMATION(func5);
  TEST_ERROR_ESTIMATION(func5, /*PrecissionType*/float, 5, -7, &dxf, &dyf); // CHECK-EXEC: {56.00}
  
  INIT_ERROR_ESTIMATION(func6);
  TEST_ERROR_ESTIMATION(func6, /*PrecissionType*/float, 3, &dxf); // CHECK-EXEC: {3.00}
  
  INIT_ERROR_ESTIMATION(func7);
  TEST_ERROR_ESTIMATION(func7, /*PrecissionType*/float, 2, 1, &dxf, &dyf); // CHECK-EXEC: {6.00}
  
  INIT_ERROR_ESTIMATION(func8);
  TEST_ERROR_ESTIMATION(func8, /*PrecissionType*/float, -1, 6, &dyi, &dyi); // CHECK-EXEC: {0.00}

  INIT_ERROR_ESTIMATION(func9);
  TEST_ERROR_ESTIMATION(func9, /*PrecissionType*/float, 2, 3, &dxf, &dyf); // CHECK-EXEC: {489.00}

  INIT_ERROR_ESTIMATION(func10);
  TEST_ERROR_ESTIMATION(func10, /*PrecissionType*/float, 2, 3, &dxf, &dyf); // CHECK-EXEC: {621.00}

  INIT_ERROR_ESTIMATION(func11);
  TEST_ERROR_ESTIMATION(func11, /*PrecissionType*/float, 3, 2, &dxf, &dyf); // CHECK-EXEC: {360.00}
  TEST_ERROR_ESTIMATION(func11, /*PrecissionType*/float, 2, 3, &dxf, &dyf); // CHECK-EXEC: {756.00}

  INIT_ERROR_ESTIMATION(func12);
  TEST_ERROR_ESTIMATION(func12, /*PrecissionType*/float, 2, 3, &dxf, &dyf); // CHECK-EXEC: {972.00}
}
