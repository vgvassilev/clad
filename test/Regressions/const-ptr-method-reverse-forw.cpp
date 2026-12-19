// RUN: %cladclang %s -I%S/../../include -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

struct Mat {
  double* data;
  const double& operator()(int j) const { return data[j]; }
  const double& get(int j) const { return data[j]; }
  double& get_mut(int j) const { return data[j]; }
  const double* ptr_leaf(int j) const { return &data[j]; }
  const double* col_via_op(int j) const { return &((*this)(j)); }
  const double* col_via_named(int j) const { return &(get(j)); }
  double* col_mut_ptr(int j) const { return &(get_mut(j)); }
  const double* col_chained(int j) const { return col_via_op(j); }
  const double* col_via_ptr(int j) const { return ptr_leaf(j); }
};

double f_op(Mat m, int j) {
  const double* c = m.col_via_op(j);
  return c[0] * c[0];
}

double f_named(Mat m, int j) {
  const double* c = m.col_via_named(j);
  return c[0] * c[0];
}

double f_mut_ptr(Mat m, int j) {
  double* c = m.col_mut_ptr(j);
  return c[0] * c[0];
}

double f_chained(Mat m, int j) {
  const double* c = m.col_chained(j);
  return c[0] * c[0];
}

double f_ptr_chain(Mat m, int j) {
  const double* c = m.col_via_ptr(j);
  return c[0] * c[0];
}

double f_const_ref(const Mat& m, int j) {
  const double* c = m.col_via_op(j);
  return c[0] * c[0];
}

int main() {
  double v[2] = {3.0, 5.0};
  Mat m{v};

  double d1[2]{}, d2[2]{}, d3[2]{}, d4[2]{}, d5[2]{}, d6[2]{};
  Mat dm1{d1}, dm2{d2}, dm3{d3}, dm4{d4}, dm5{d5}, dm6{d6};

  clad::gradient(f_op, "m").execute(m, 1, &dm1);
  clad::gradient(f_named, "m").execute(m, 1, &dm2);
  clad::gradient(f_mut_ptr, "m").execute(m, 1, &dm3);
  clad::gradient(f_chained, "m").execute(m, 1, &dm4);
  clad::gradient(f_ptr_chain, "m").execute(m, 1, &dm5);
  clad::gradient(f_const_ref, "m").execute(m, 1, &dm6);

  std::printf("op:        %.2f %.2f\n", d1[0], d1[1]);
  std::printf("named:     %.2f %.2f\n", d2[0], d2[1]);
  std::printf("mut_ptr:   %.2f %.2f\n", d3[0], d3[1]);
  std::printf("chained:   %.2f %.2f\n", d4[0], d4[1]);
  std::printf("ptr_chain: %.2f %.2f\n", d5[0], d5[1]);
  std::printf("const_ref: %.2f %.2f\n", d6[0], d6[1]);
}

// CHECK-DAG: col_via_op_reverse_forw(&m, j, _d_m, 0)
// CHECK-DAG: col_via_named_reverse_forw(&m, j, _d_m, 0)
// CHECK-DAG: col_mut_ptr_reverse_forw(&m, j, _d_m, 0)
// CHECK-DAG: col_chained_reverse_forw(&m, j, _d_m, 0)
// CHECK-DAG: col_via_ptr_reverse_forw(&m, j, _d_m, 0)
// CHECK-DAG: col_via_op_reverse_forw(&m, j, _d_m, 0)

// CHECK-EXEC: op:        0.00 10.00
// CHECK-EXEC-NEXT: named:     0.00 10.00
// CHECK-EXEC-NEXT: mut_ptr:   0.00 10.00
// CHECK-EXEC-NEXT: chained:   0.00 10.00
// CHECK-EXEC-NEXT: ptr_chain: 0.00 10.00
// CHECK-EXEC-NEXT: const_ref: 0.00 10.00
