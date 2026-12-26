// RUN: %cladnumdiffclang %s  -I%S/../../include -oTestTypeConversion.out 2>&1 | %filecheck %s
// RUN: ./TestTypeConversion.out | %filecheck_exec %s
// RUN: %cladnumdiffclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s  -I%S/../../include -oTestTypeConversion.out
// RUN: ./TestTypeConversion.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cmath>

#include "../TestUtils.h"

float fn_type_conversion(float z, int a) {
  for (int i = 1; i < a; i++){
    z = z * a;
  }
  return z;
}

void fn_type_conversion_grad(float z, int a, float *_d_z, int *_d_a);
// CHECK: void fn_type_conversion_grad(float z, int a, float *_d_z, int *_d_a) {
// CHECK-NEXT:     float _d_z0 = *_d_z;
// CHECK-NEXT:     *_d_z = 0.F;
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     clad::tape<float> _t1 = {};
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 1; i < a; i++) {
// CHECK-NEXT:         clad::push(_t1, z);
// CHECK-NEXT:         z = z * a;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_z += 1.F;
// CHECK-NEXT:     for (_t0 = a > 1 ? ((unsigned {{int|long|long long}})a - 1{{U|UL|ULL}}) : 0{{U|UL|ULL}}; _t0; _t0--) {
// CHECK-NEXT:         {
// CHECK-NEXT:             z = clad::pop(_t1);
// CHECK-NEXT:             float _r_d0 = *_d_z;
// CHECK-NEXT:             *_d_z = 0.F;
// CHECK-NEXT:             *_d_z += _r_d0 * a;
// CHECK-NEXT:             *_d_a += z * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_z += _d_z0;
// CHECK-NEXT: }

enum class Scale { Two = 2 };

// The adjoint of an enumeration is initialized through the same cast.
float fn_enum_cast(float z, int a) {
  Scale s = Scale(2);
  return z * (int)s;
}

// CHECK: void fn_enum_cast_grad(float z, int a, float *_d_z, int *_d_a) {
// CHECK-NEXT:     Scale _d_s = Scale(0);
// CHECK-NEXT:     Scale s = Scale(2);
// CHECK-NEXT:     *_d_z += 1.F * (int)s;
// CHECK-NEXT: }

#define TEST(F, x, y)                                                 \
  {                                                                   \
    result_0 = 0;                                                     \
    result_1 = 0;                                                     \
    clad::gradient(F);                                                \
    F##_grad(x, y, &result_0, &result_1);                             \
    printf("Result is = {%.2f, %.2f}\n", result_0, (float)result_1);  \
  }

int main() {
  float result_0;
  int result_1;
  INIT_GRADIENT(fn_type_conversion);
  TEST_GRADIENT(fn_type_conversion, /*numOfDerivativeArgs=*/2, 4, 3, &result_0, &result_1); // CHECK-EXEC: {9.00, 24}
  INIT_GRADIENT(fn_enum_cast);
  TEST_GRADIENT(fn_enum_cast, /*numOfDerivativeArgs=*/2, 4, 3, &result_0, &result_1); // CHECK-EXEC: {2.00, 0}
}
