// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -enable-va %s -I%S/../../include -oVariedAnalysisReversePass.out 2>&1 | %filecheck %s
// RUN: ./VariedAnalysisReversePass.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -enable-va -Xclang -plugin-arg-clad -Xclang -disable-tbr %s -I%S/../../include -oVariedAnalysisReversePass.out
// RUN: ./VariedAnalysisReversePass.out | %filecheck_exec %s

// The reverse pass of a hessian runs the varied analysis it was asked for, so
// the loop counter, which nothing differentiated depends on, gets no adjoint
// (#1665).

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double weightedSum(const double p[], const double w[], int n) {
  double sum = 0;
  for (int i = 0; i < n; i++)
    sum += p[i] * w[i];
  return sum;
}

// CHECK: void weightedSum_pushforward_0_1_pullback(
// CHECK-NOT: _d_d_i
// CHECK-NOT: _d_i0
// CHECK: }

int main() {
  auto hess = clad::hessian(weightedSum, "p[0:1],w[0:1]");
  double p[2] = {1, 2}, w[2] = {3, 4}, result[16] = {};
  hess.execute(p, w, 2, result);
  for (int i = 0; i < 4; i++)
    printf("%.0f %.0f %.0f %.0f\n", result[i * 4], result[i * 4 + 1],
           result[i * 4 + 2], result[i * 4 + 3]);
  // CHECK-EXEC: 0 0 1 0
  // CHECK-EXEC-NEXT: 0 0 0 1
  // CHECK-EXEC-NEXT: 1 0 0 0
  // CHECK-EXEC-NEXT: 0 1 0 0
}
