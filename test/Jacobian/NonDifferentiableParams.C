// RUN: %cladclang %s -I%S/../../include -oNonDifferentiableParams.out 2>&1 | %filecheck %s
// RUN: ./NonDifferentiableParams.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

enum class Mode { A, B };
enum Unscoped { U1 = 1, U2 = 2 };

void f_enum_front(Mode m, double x, double y, double _clad_out_out[]) {
  double scale = (m == Mode::A ? 2.0 : 3.0);
  _clad_out_out[0] = scale * x + y;
  _clad_out_out[1] = x * y;
}

// CHECK: void f_enum_front_jac(Mode m, double x, double y, double _clad_out_out[], clad::matrix<double> *_d_vector__clad_out_out) {
// CHECK-NEXT:     unsigned long indepVarCount = {{2U|2UL|2ULL}};
// CHECK-NEXT:     clad::array<double> _d_vector_x = clad::one_hot_vector<double>(indepVarCount, {{0U|0UL|0ULL}});
// CHECK-NEXT:     clad::array<double> _d_vector_y = clad::one_hot_vector<double>(indepVarCount, {{1U|1UL|1ULL}});
// CHECK-NEXT:     *_d_vector__clad_out_out = clad::identity_matrix<double>(_d_vector__clad_out_out->rows(), indepVarCount, {{2U|2UL|2ULL}});

// CHECK: void f_enum_front_jac_1(Mode m, double x, double y, double _clad_out_out[], clad::matrix<double> *_d_vector__clad_out_out) {
// CHECK-NEXT:     unsigned long indepVarCount = {{2U|2UL|2ULL}};
// CHECK-NEXT:     clad::array<double> _d_vector_x = clad::one_hot_vector<double>(indepVarCount, {{0U|0UL|0ULL}});
// CHECK-NEXT:     clad::array<double> _d_vector_y = clad::zero_vector<double>(indepVarCount);

void f_enum_mid(double x, Unscoped u, double y, double _clad_out_out[]) {
  _clad_out_out[0] = (u == U1 ? x : 2.0 * x) + y;
  _clad_out_out[1] = x - y;
}

// CHECK: void f_enum_mid_jac(double x, Unscoped u, double y, double _clad_out_out[], clad::matrix<double> *_d_vector__clad_out_out) {
// CHECK-NEXT:     unsigned long indepVarCount = {{2U|2UL|2ULL}};
// CHECK-NEXT:     clad::array<double> _d_vector_x = clad::one_hot_vector<double>(indepVarCount, {{0U|0UL|0ULL}});
// CHECK-NEXT:     clad::array<double> _d_vector_y = clad::one_hot_vector<double>(indepVarCount, {{1U|1UL|1ULL}});

void f_enum_ref(const Mode& m, double x, double _clad_out_out[]) {
  _clad_out_out[0] = (m == Mode::A ? 4.0 : 5.0) * x;
}

// CHECK: void f_enum_ref_jac(const Mode &m, double x, double _clad_out_out[], clad::matrix<double> *_d_vector__clad_out_out) {
// CHECK-NEXT:     unsigned long indepVarCount = {{1U|1UL|1ULL}};
// CHECK-NEXT:     clad::array<double> _d_vector_x = clad::one_hot_vector<double>(indepVarCount, {{0U|0UL|0ULL}});

void f_enum_ptr(const Mode* m, double x, double _clad_out_out[]) {
  _clad_out_out[0] = (*m == Mode::A ? 4.0 : 5.0) * x;
}

double scale_fn(double x) { return 3.0 * x; }

void f_fn_ptr(double (*fn)(double), double x, double _clad_out_out[]) {
  _clad_out_out[0] = fn ? x * 2.0 : x;
}

int main() {
  double out[2];
  clad::matrix<double> res22(2, 2);

  auto d1 = clad::jacobian(f_enum_front);
  d1.execute(Mode::A, 3.0, 4.0, out, &res22);
  printf("{%.2f %.2f %.2f %.2f}\n",
         res22[0][0], res22[0][1], res22[1][0], res22[1][1]);
  // CHECK-EXEC: {2.00 1.00 4.00 3.00}

  auto d1_x = clad::jacobian(f_enum_front, "x");
  clad::matrix<double> res22_x(2, 2);
  d1_x.execute(Mode::B, 3.0, 4.0, out, &res22_x);
  printf("{%.2f %.2f}\n", res22_x[0][0], res22_x[1][0]);
  // CHECK-EXEC: {3.00 4.00}

  auto d2 = clad::jacobian(f_enum_mid);
  d2.execute(3.0, U2, 4.0, out, &res22);
  printf("{%.2f %.2f %.2f %.2f}\n",
         res22[0][0], res22[0][1], res22[1][0], res22[1][1]);
  // CHECK-EXEC: {2.00 1.00 1.00 -1.00}

  clad::matrix<double> res11(1, 1);
  auto d3 = clad::jacobian(f_enum_ref);
  d3.execute(Mode::B, 2.0, out, &res11);
  printf("{%.2f}\n", res11[0][0]);
  // CHECK-EXEC: {5.00}

  Mode ma = Mode::A;
  auto d4 = clad::jacobian(f_enum_ptr);
  d4.execute(&ma, 2.0, out, &res11);
  printf("{%.2f}\n", res11[0][0]);
  // CHECK-EXEC: {4.00}

  auto d5 = clad::jacobian(f_fn_ptr);
  d5.execute(scale_fn, 5.0, out, &res11);
  printf("{%.2f}\n", res11[0][0]);
  // CHECK-EXEC: {2.00}
}
