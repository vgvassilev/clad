// RUN: %cladclang %s -I%S/../../include -oConstParams.out 2>&1 | %filecheck %s
// RUN: ./ConstParams.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

void f_val(const double x, double y, double _clad_out_out[]) {
  _clad_out_out[0] = x * y;
  _clad_out_out[1] = x + 2.0 * y;
}

// CHECK: void f_val_jac(const double x, double y, double _clad_out_out[], clad::matrix<double> *_d_vector__clad_out_out) {
// CHECK-NEXT:     unsigned long indepVarCount = {{2U|2UL|2ULL}};
// CHECK-NEXT:     clad::array<double> _d_vector_x = clad::one_hot_vector<double>(indepVarCount, {{0U|0UL|0ULL}});
// CHECK-NEXT:     clad::array<double> _d_vector_y = clad::one_hot_vector<double>(indepVarCount, {{1U|1UL|1ULL}});
// CHECK-NEXT:     *_d_vector__clad_out_out = clad::identity_matrix<double>(_d_vector__clad_out_out->rows(), indepVarCount, {{2U|2UL|2ULL}});
// CHECK-NEXT:     (*_d_vector__clad_out_out)[0] = _d_vector_x * y + x * _d_vector_y;
// CHECK-NEXT:     _clad_out_out[0] = x * y;
// CHECK-NEXT:     (*_d_vector__clad_out_out)[1] = _d_vector_x + (clad::zero_vector<double>(indepVarCount)) * y + 2. * _d_vector_y;
// CHECK-NEXT:     _clad_out_out[1] = x + 2. * y;
// CHECK-NEXT: }

void f_ref(const double& x, double y, double _clad_out_out[]) {
  _clad_out_out[0] = x * y;
  _clad_out_out[1] = x - y;
}

// CHECK: void f_ref_jac(const double &x, double y, double _clad_out_out[], clad::array<double> *_d_vector_x, clad::matrix<double> *_d_vector__clad_out_out) {
// CHECK-NEXT:     unsigned long indepVarCount = {{2U|2UL|2ULL}};
// CHECK-NEXT:     clad::array<double> _d_vector_y = clad::one_hot_vector<double>(indepVarCount, {{1U|1UL|1ULL}});
// CHECK-NEXT:     *_d_vector_x = clad::one_hot_vector<double>(indepVarCount, {{0U|0UL|0ULL}});
// CHECK-NEXT:     *_d_vector__clad_out_out = clad::identity_matrix<double>(_d_vector__clad_out_out->rows(), indepVarCount, {{2U|2UL|2ULL}});
// CHECK-NEXT:     (*_d_vector__clad_out_out)[0] = *_d_vector_x * y + x * _d_vector_y;
// CHECK-NEXT:     _clad_out_out[0] = x * y;
// CHECK-NEXT:     (*_d_vector__clad_out_out)[1] = *_d_vector_x - _d_vector_y;
// CHECK-NEXT:     _clad_out_out[1] = x - y;
// CHECK-NEXT: }

void f_ptr(const double* x, double y, double _clad_out_out[]) {
  _clad_out_out[0] = x[0] * x[1] + y;
  _clad_out_out[1] = x[0] + 3.0 * x[1] - y;
}

// CHECK: void f_ptr_jac(const double *x, double y, double _clad_out_out[], clad::matrix<double> *_d_vector_x, clad::matrix<double> *_d_vector__clad_out_out) {
// CHECK-NEXT:     unsigned long indepVarCount = _d_vector_x->rows() + {{1U|1UL|1ULL}};
// CHECK-NEXT:     clad::array<double> _d_vector_y = clad::one_hot_vector<double>(indepVarCount, _d_vector_x->rows());
// CHECK-NEXT:     *_d_vector_x = clad::identity_matrix<double>(_d_vector_x->rows(), indepVarCount, {{0U|0UL|0ULL}});
// CHECK-NEXT:     *_d_vector__clad_out_out = clad::identity_matrix<double>(_d_vector__clad_out_out->rows(), indepVarCount, _d_vector_x->rows() + {{1U|1UL|1ULL}});
// CHECK-NEXT:     (*_d_vector__clad_out_out)[0] = (*_d_vector_x)[0] * x[1] + x[0] * (*_d_vector_x)[1] + _d_vector_y;
// CHECK-NEXT:     _clad_out_out[0] = x[0] * x[1] + y;
// CHECK-NEXT:     (*_d_vector__clad_out_out)[1] = (*_d_vector_x)[0] + (clad::zero_vector<double>(indepVarCount)) * x[1] + 3. * (*_d_vector_x)[1] - _d_vector_y;
// CHECK-NEXT:     _clad_out_out[1] = x[0] + 3. * x[1] - y;
// CHECK-NEXT: }

using ConstDouble = const double;
using ConstDoublePtr = const double*;

void f_alias(ConstDouble a, ConstDoublePtr x, double _clad_out_out[]) {
  _clad_out_out[0] = a * x[0];
  _clad_out_out[1] = a + x[1];
}

double helper_const_ref(const double& a, double b) {
  return a * b;
}

void f_calls_const_ref(const double& x, double y, double _clad_out_out[]) {
  _clad_out_out[0] = helper_const_ref(x, y);
  _clad_out_out[1] = x + y;
}

int main() {
  double out[2];

  clad::matrix<double> res_val(2, 2);
  auto df_val = clad::jacobian(f_val);
  df_val.execute(3.0, 4.0, out, &res_val);
  printf("{%.2f %.2f %.2f %.2f}\n",
         res_val[0][0], res_val[0][1], res_val[1][0], res_val[1][1]);
  // CHECK-EXEC: {4.00 3.00 1.00 2.00}

  clad::matrix<double> res_val_sub(2, 2);
  auto df_val_y = clad::jacobian(f_val, "y");
  df_val_y.execute(3.0, 4.0, out, &res_val_sub);
  printf("{%.2f %.2f}\n", res_val_sub[0][0], res_val_sub[1][0]);
  // CHECK-EXEC: {3.00 2.00}

  clad::array<double> dx_ref(2);
  clad::matrix<double> res_ref(2, 2);
  auto df_ref = clad::jacobian(f_ref);
  df_ref.execute(3.0, 4.0, out, &dx_ref, &res_ref);
  printf("{%.2f %.2f %.2f %.2f}\n",
         res_ref[0][0], res_ref[0][1], res_ref[1][0], res_ref[1][1]);
  // CHECK-EXEC: {4.00 3.00 1.00 -1.00}

  clad::array<double> dx_ref_sub(2);
  clad::matrix<double> res_ref_sub(2, 2);
  auto df_ref_y = clad::jacobian(f_ref, "y");
  df_ref_y.execute(3.0, 4.0, out, &dx_ref_sub, &res_ref_sub);
  printf("{%.2f %.2f}\n", res_ref_sub[0][0], res_ref_sub[1][0]);
  // CHECK-EXEC: {3.00 -1.00}

  double x_arr[2] = {2.0, 5.0};
  clad::matrix<double> dx_ptr(2, 3);
  clad::matrix<double> res_ptr(2, 3);
  auto df_ptr = clad::jacobian(f_ptr);
  df_ptr.execute(x_arr, 4.0, out, &dx_ptr, &res_ptr);
  printf("{%.2f %.2f %.2f %.2f %.2f %.2f}\n",
         res_ptr[0][0], res_ptr[0][1], res_ptr[0][2],
         res_ptr[1][0], res_ptr[1][1], res_ptr[1][2]);
  // CHECK-EXEC: {5.00 2.00 1.00 1.00 3.00 -1.00}

  clad::matrix<double> dx_alias(2, 3);
  clad::matrix<double> res_alias(2, 3);
  auto df_alias = clad::jacobian(f_alias);
  df_alias.execute(3.0, x_arr, out, &dx_alias, &res_alias);
  printf("{%.2f %.2f %.2f %.2f %.2f %.2f}\n",
         res_alias[0][0], res_alias[0][1], res_alias[0][2],
         res_alias[1][0], res_alias[1][1], res_alias[1][2]);
  // CHECK-EXEC: {2.00 3.00 0.00 1.00 0.00 1.00}

  clad::array<double> dx_call(2);
  clad::matrix<double> res_call(2, 2);
  auto df_call = clad::jacobian(f_calls_const_ref);
  df_call.execute(3.0, 4.0, out, &dx_call, &res_call);
  printf("{%.2f %.2f %.2f %.2f}\n",
         res_call[0][0], res_call[0][1], res_call[1][0], res_call[1][1]);
  // CHECK-EXEC: {4.00 3.00 1.00 1.00}
}
