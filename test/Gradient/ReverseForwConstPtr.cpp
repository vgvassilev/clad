// RUN: %cladclang %s -I%S/../../include -oReverseForwConstPtr.out | FileCheck %s
// RUN: ./ReverseForwConstPtr.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

struct Mat {
  double data[4];
  const double& operator()(int i) const { return data[i]; }
  const double* col(int j) const { return &((*this)(j)); }
};

double f(const Mat& m) {
  const double* p = m.col(1);
  return *p;
}

// CHECK: inline clad::ValueAndAdjoint<const double *, double *> col_reverse_forw(const Mat *self, int j, Mat *_d_this, int _d_j) {
// CHECK-NEXT:     return {&*self(j), const_cast<double *>(&(*_d_this)(j))};
// CHECK-NEXT: }

int main() {
  Mat m{{1, 2, 3, 4}}, dm{{0, 0, 0, 0}};
  clad::gradient(f, "m").execute(m, &dm);
  printf("%.2f %.2f %.2f %.2f\n", dm.data[0], dm.data[1], dm.data[2], dm.data[3]); // CHECK-EXEC: 0.00 1.00 0.00 0.00
  return 0;
}
