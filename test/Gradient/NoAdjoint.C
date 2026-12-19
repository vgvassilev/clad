// RUN: %cladclang %s -I%S/../../include -o %t 2>&1 | %filecheck %s
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

extern "C" int printf(const char*, ...);

int selected = 0;

double generated_middle(const double& x, const double& data, const double& z) {
  return x * data + x * z;
}
double activity(const double& data, double weight) { return data * weight; }
double custom(const double& data, const double& weight) { return data * weight; }
template <class T> T product(const T& data, const T& weight) {
  return data * weight;
}
template <int N> double scaled_product(const double& data, const double& weight) {
  return N * data * weight;
}

namespace impl {
double array_product(const double* data, double weight) {
  return data[0] * weight;
}
} // namespace impl
namespace api {
using impl::array_product;
}

namespace clad::custom_derivatives::api {
// Follow the using-declaration's namespace, including for pointer inputs.
void array_product_pullback(const double* data, double, double seed,
                            clad::no_adjoint, double* d_weight) {
  selected = 5;
  *d_weight += data[0] * seed;
}
} // namespace clad::custom_derivatives::api

namespace clad::custom_derivatives {
// Both namespaces offer the same partial signature. Use the override
// selected by the planner when building the call.
void custom_pullback(const double& data, const double&, double seed,
                     clad::no_adjoint, double* d_weight) {
  *d_weight += data * seed;
}
namespace overrides {
void custom_pullback(const double& data, const double&, double seed,
                     clad::no_adjoint, double* d_weight) {
  *d_weight += 2 * data * seed;
}
} // namespace overrides

// With no matching marker overload, pass a temporary to the full pullback.
// The compact overload cannot say which output it implements.
void activity_pullback(const double& data, double, double seed,
                       double* d_weight) {
  selected = -1;
  *d_weight += data * seed;
}
void activity_pullback(const double& data, double weight, double seed,
                       double* d_data, double* d_weight) {
  selected = 1;
  *d_data += weight * seed;
  *d_weight += data * seed;
}
// The position-preserving marker must win over the full signature and the
// ambiguous compact overload.
template <class T>
void product_pullback(const T& data, const T& weight, T seed,
                      T* d_data, T* d_weight) {
  selected = 2;
  *d_data += weight * seed;
  *d_weight += data * seed;
}
template <class T>
void product_pullback(const T& data, const T&, T seed, T* d_weight) {
  selected = 3;
  *d_weight += data * seed;
}
template <class T>
void product_pullback(const T& data, const T&, T seed,
                      clad::no_adjoint, T* d_weight) {
  selected = 4;
  *d_weight += data * seed;
}
template <int N>
void scaled_product_pullback(::std::integral_constant<int, N>, const double& data,
                             const double&, double seed, clad::no_adjoint,
                             double* d_weight) {
  *d_weight += N * data * seed;
}
} // namespace clad::custom_derivatives

double middle_loss(double x, double fixed_data, double z) {
  double data = fixed_data;
  return generated_middle(x, data, z);
}
double override_loss(double weight) {
  double data = 3;
  return custom(data, weight);
}
double activity_loss(double weight) {
  double data = 3;
  return activity(data, weight);
}
double template_loss(double weight) {
  double data = 3;
  return product(data, weight);
}
double array_loss(const double* data, double weight) {
  return api::array_product(data, weight);
}
double scaled_loss(double fixed_data, double weight) {
  double data = fixed_data;
  return scaled_product<2>(data, weight) + scaled_product<3>(data, weight);
}

double full_template_loss(double data, double weight) {
  return product(data, weight);
}

// Custom members retain the receiver output while omitting a parameter output.
struct Scale {
  double factor;
  double apply(const double& data, double weight) const {
    return factor * data * weight;
  }
};
namespace clad::custom_derivatives::class_functions {
void apply_pullback(const Scale* self, const double& data, double weight, double seed,
                    Scale* d_self, clad::no_adjoint, double* d_weight) {
  selected = 6;
  d_self->factor += data * weight * seed;
  *d_weight += self->factor * data * seed;
}
} // namespace clad::custom_derivatives::class_functions

double method_loss(Scale scale, double weight) {
  double data = 3;
  return scale.apply(data, weight);
}

// The token index in a table lookup has no adjoint. A void pullback still
// needs its slot between the output buffer and the table.
void lookup(double* out, const int* index, const double* table) {
  *out = table[*index];
}

namespace clad::custom_derivatives {
void lookup_pullback(double*, const int* index, const double*, double* d_out,
                     clad::no_adjoint, double* d_table) {
  d_table[*index] += *d_out;
  *d_out = 0;
}
} // namespace clad::custom_derivatives

double lookup_loss(const int* index, const double* table) {
  double out = 0;
  lookup(&out, index, table);
  return out;
}

int main() {
  auto middle = clad::gradient<clad::opts::enable_va>(middle_loss, "x,z");
  auto active = clad::gradient<clad::opts::enable_va>(activity_loss);
  auto tagged = clad::gradient<clad::opts::enable_va>(template_loss);
  auto full = clad::gradient(full_template_loss);
  auto overridden = clad::gradient<clad::opts::enable_va>(override_loss);
  auto array = clad::gradient(array_loss, "weight");
  auto scaled = clad::gradient<clad::opts::enable_va>(scaled_loss, "weight");
  double dx = 0, dz = 0;
  middle.execute(2, 3, 5, &dx, &dz);
  printf("middle marker: %.0f %.0f\n", dx, dz);
  // CHECK-EXEC: middle marker: 8 2
  double dw = 0;
  active.execute(2, &dw);
  printf("activity: %.0f, overload %d\n", dw, selected);
  // CHECK-EXEC: activity: 3, overload 1
  dw = 0;
  tagged.execute(2, &dw);
  printf("tagged template: %.0f, overload %d\n", dw, selected);
  // CHECK-EXEC: tagged template: 3, overload 4
  double dd = 0;
  dw = 0;
  full.execute(3, 2, &dd, &dw);
  printf("full: %.0f %.0f, overload %d\n", dd, dw, selected);
  // CHECK-EXEC: full: 2 3, overload 2
  dw = 0;
  overridden.execute(2, &dw);
  printf("override: %.0f\n", dw);
  // CHECK-EXEC: override: 6
  dw = 0;
  double data[] = {3};
  array.execute(data, 2, &dw);
  printf("array: %.0f, overload %d\n", dw, selected);
  // CHECK-EXEC: array: 3, overload 5
  dw = 0;
  scaled.execute(3, 2, &dw);
  printf("template tags: %.0f\n", dw);
  // CHECK-EXEC: template tags: 15
  auto method = clad::gradient<clad::opts::enable_va>(method_loss);
  Scale d_scale{};
  dw = 0;
  method.execute(Scale{2}, 5, &d_scale, &dw);
  printf("method: %.0f %.0f, overload %d\n", d_scale.factor, dw, selected);
  // CHECK-EXEC: method: 15 6, overload 6
  int index = 1;
  double table[] = {2, 3}, d_table[] = {0, 0};
  clad::gradient(lookup_loss, "table").execute(&index, table, d_table);
  printf("lookup: %.0f %.0f\n", d_table[0], d_table[1]);
  // CHECK-EXEC: lookup: 0 1
}

// CHECK-LABEL: void generated_middle_pullback(const double &x, const double &data, const double &z, double _d_y, double *_d_x, clad::no_adjoint, double *_d_z)
// CHECK-LABEL: void middle_loss_grad_0_2(
// CHECK: generated_middle_pullback(x, data, z, 1, _d_x, clad::no_adjoint(), _d_z);
// CHECK-LABEL: void activity_loss_grad(
// CHECK: clad::custom_derivatives::activity_pullback(data, weight, 1, &_r{{[0-9]+}},
// CHECK-LABEL: void template_loss_grad(
// CHECK: clad::custom_derivatives::product_pullback<double>(data, weight, 1, clad::no_adjoint(),
// CHECK-LABEL: void override_loss_grad(
// CHECK: clad::custom_derivatives::overrides::custom_pullback(data, weight, 1, clad::no_adjoint(), _d_weight);
// CHECK-LABEL: void array_loss_grad_1(
// CHECK-NOT: _d_data
// CHECK: clad::custom_derivatives::api::array_product_pullback(data, weight, 1, clad::no_adjoint(),
// CHECK-LABEL: void scaled_loss_grad_1(
// CHECK-DAG: scaled_product_pullback(std::integral_constant<int, 2>(), data, weight, 1, clad::no_adjoint(),
// CHECK-DAG: scaled_product_pullback(std::integral_constant<int, 3>(), data, weight, 1, clad::no_adjoint(),
// CHECK-LABEL: void lookup_loss_grad_1(
// CHECK: clad::custom_derivatives::lookup_pullback(&out, index, table, &_d_out, clad::no_adjoint(), _d_table);
