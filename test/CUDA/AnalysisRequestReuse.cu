// RUN: %cladclang_cuda -I%S/../../include --cuda-path=%cudapath \
// RUN:   --cuda-gpu-arch=%cudaarch --cuda-device-only -fsyntax-only %s 2>&1 | %filecheck %s
// REQUIRES: cuda-compile

#include "clad/Differentiator/Differentiator.h"

__device__ double child(double x, double y) {
  double a = y * y;
  double b = x * x;
  for (int i = 0; i < 3; ++i)
    b += x;
  return a + b;
}

__global__ void kernel(double* out, double x, double y) {
  out[0] = child(x, y);
}

// Each kernel must call the device pullback for its own analysis options.
// CHECK-LABEL: void child_pullback_0(
// CHECK:       double _d_a = 0.;
// CHECK-NOT:   [i] = b;
// CHECK-LABEL: void kernel_grad_0_1(
// CHECK:       child_pullback_0(x, y,
// Only x varies, so the adjoint of a is unnecessary.
// CHECK-LABEL: void child_pullback_0_analysis_2212(
// CHECK-NOT:   _d_a
// CHECK-LABEL: void kernel_grad_0_1_analysis_2212(
// CHECK:       child_pullback_0_analysis_2212(x, y,
// Without TBR, the pullback saves b before each update.
// CHECK-LABEL: void child_pullback_0_analysis_2176(
// CHECK:       {{_t[0-9]+}}[i] = b;
// CHECK-LABEL: void kernel_grad_0_1_analysis_2176(
// CHECK:       child_pullback_0_analysis_2176(x, y,

void request() {
  auto a = clad::gradient(kernel, "out, x");
  auto b = clad::gradient<clad::opts::enable_va>(kernel, "out, x");
  auto c = clad::gradient<clad::opts::disable_tbr>(kernel, "out, x");
}
