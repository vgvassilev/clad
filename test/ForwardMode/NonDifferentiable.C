// RUN: %cladclang %s -I%S/../../include -oNonDifferentiable.out -Xclang -verify 2>&1 | %filecheck %s
// RUN: ./NonDifferentiable.out | %filecheck_exec %s
// expected-no-diagnostics

#define non_differentiable __attribute__((annotate("another_attribute"), annotate("non_differentiable")))

#include "clad/Differentiator/Differentiator.h"

#include <new>

extern "C" int printf(const char* fmt, ...);

class SimpleFunctions1 {
public:
  SimpleFunctions1() noexcept : x(0), y(0) {}
  SimpleFunctions1(double p_x, double p_y) noexcept : x(p_x), y(p_y) {}
  double x;
  non_differentiable double y;
  double mem_fn_1(double i, double j) { return (x + y) * i + i * j * j; }
  non_differentiable double mem_fn_2(double i, double j) { return i * j; }
  double mem_fn_3(double i, double j) { return mem_fn_1(i, j) + i * j; }
  double mem_fn_4(double i, double j) { return mem_fn_2(i, j) + i * j; }
  double mem_fn_5(double i, double j) { return mem_fn_2(i, j) * mem_fn_1(i, j) * i; }
  SimpleFunctions1 operator+(const SimpleFunctions1& other) const {
    return SimpleFunctions1(x + other.x, y + other.y);
  }
};

double fn_s1_mem_fn(double i, double j) {
  SimpleFunctions1 obj(2, 3);
  return obj.mem_fn_1(i, j) + i * j;
}

double fn_s1_field(double i, double j) {
  SimpleFunctions1 obj(2, 3);
  return obj.x * obj.y + i * j;
}

double fn_s1_operator(double i, double j) {
  SimpleFunctions1 obj1(2, 3);
  SimpleFunctions1 obj2(3, 5);
  return (obj1 + obj2).mem_fn_1(i, j);
}

class non_differentiable SimpleFunctions2 {
public:
  SimpleFunctions2() noexcept : x(0), y(0) {}
  SimpleFunctions2(double p_x, double p_y) noexcept : x(p_x), y(p_y) {}
  double x;
  double y;
  double mem_fn(double i, double j) { return (x + y) * i + i * j * j; }
  SimpleFunctions2 operator+(const SimpleFunctions2& other) const {
    return SimpleFunctions2(x + other.x, y + other.y);
  }
};

double fn_s2_mem_fn(double i, double j) {
  SimpleFunctions2 obj(2, 3);
  return obj.mem_fn(i, j) + i * j;
}

double fn_s2_field(double i, double j) {
  SimpleFunctions2 *obj0, obj(2, 3);
  return obj.x * obj.y + i * j;
}

double fn_s2_operator(double i, double j) {
  SimpleFunctions2 obj1(2, 3);
  SimpleFunctions2 obj2(3, 5);
  return (obj1 + obj2).mem_fn(i, j);
}

non_differentiable
double fn_non_diff(double i, double j) {
  return i * j;
}

double fn_non_diff_call(double i, double j) {
  return fn_non_diff(i, j) + i * j;
}

non_differentiable void release(int* p) { delete p; }

// The arguments of a non-differentiable call are cloned as written.
double fn_non_diff_new(double i, double j) {
  release(new (std::nothrow) int(1));
  return i * j;
}

namespace clad {
int argumentCommaCalls = 0;
double& operator,(array<double>&, double& rhs) {
  ++argumentCommaCalls;
  return rhs;
}
} // namespace clad

double assignedArguments(double u, double v) {
  double r = 0, s = 0;
  fn_non_diff(r = u * v, s = u + v);
  return r + s;
}

non_differentiable double opaqueArgument(double x) { return x; }

double conditionalArguments(double u, bool enabled) {
  double r = u;
  opaqueArgument(enabled && (r = u * 3));
  return r;
}

double compoundArguments(double u) {
  double r = u;
  opaqueArgument(r *= u);
  return r;
}

double incrementedArguments(double u) {
  double values[] = {u, u * u};
  double* p = values;
  int i = 0;
  opaqueArgument(i++);
  opaqueArgument(*p++);
  return *p + i * u;
}

double cubedArgument(double u) {
  double r = 0;
  opaqueArgument(r = u * u * u);
  return r;
}

double integerArgument(double u) {
  int i = 0;
  opaqueArgument(i = u);
  return i * u;
}

double writesInHelper(double u) {
  double r = 0;
  opaqueArgument(r = u * u);
  return r;
}

double callsHelper(double u) { return writesInHelper(u) * 2; }

double elvisArgument(double u, double z) {
  double r = 0;
  opaqueArgument(z ?: (r = u * u));
  return r;
}

double compoundPreludeArgument(double u) {
  double r = u;
  opaqueArgument(r *= u * u);
  return r;
}

double stmtExprArgument(double u) {
  double r = 0;
  opaqueArgument(({ r = u * u; }));
  return r;
}

double nestedOverwriteArgument(double u) {
  double r = u;
  opaqueArgument(r = (r = u * u, u));
  return r;
}

double volatileCompoundArgument(double u) {
  volatile double r = u;
  opaqueArgument(r *= u);
  return u;
}

double unsupportedRhsArgument(double u) {
  double r = u;
  opaqueArgument(r *= (u ?: 2.0));
  opaqueArgument(r *= __builtin_choose_expr(true, u, 2.0));
  opaqueArgument(r = ({ u * u; }));
  opaqueArgument(r = 1. + __extension__(u));
  opaqueArgument(r *= (double){1.0});
  return r;
}

double nestedIncrementArgument(double u) {
  double values[] = {u, u * u};
  double* p = values + 1;
  opaqueArgument(*++(p = values));
  return *p;
}

double conditionalOperandArgument(double u, bool enabled) {
  double r = u;
  opaqueArgument(r = enabled ? u * u : 3 * u);
  return r;
}

double argumentGlobal;
struct ArgumentMember {
  non_differentiable double member;
  double value;
};
ArgumentMember argumentGlobalData{};
ArgumentMember* argumentGlobalPointer = &argumentGlobalData;
double unassignableArgument(double u) {
  ArgumentMember data{0, u};
  opaqueArgument(argumentGlobal = u * u);
  opaqueArgument(data.member = u * u);
  return data.value;
}

double unsupportedMemberArgument(double u, double ArgumentMember::* member) {
  ArgumentMember data{0, u};
  ArgumentMember* p = &data;
  opaqueArgument(data.value = data.*member);
  opaqueArgument(data.value = p->*member);
  opaqueArgument(argumentGlobalPointer->value = u * u);
  return u;
}

#define INIT_EXPR(classname)                                                   \
  classname expr_1(2, 3);                                                      \
  classname expr_2(3, 5);

#define TEST_CLASS(classname, name, i, j)                                      \
  auto d_##name = clad::differentiate(&classname::name, "i");                  \
  printf("%.2f\n", d_##name.execute(expr_1, i, j));                            \
  printf("%.2f\n", d_##name.execute(expr_2, i, j));                            \
  printf("\n");

#define TEST_FUNC(name, i, j)                                                  \
  auto d_##name = clad::differentiate(&name, "i");                             \
  printf("%.2f\n", d_##name.execute(i, j));                                    \
  printf("\n");

int main() {
  INIT_EXPR(SimpleFunctions1);

  TEST_CLASS(SimpleFunctions1, mem_fn_1, 3, 5) // CHECK-EXEC: 30.00
                                               // CHECK-EXEC: 33.00

  TEST_CLASS(SimpleFunctions1, mem_fn_3, 3, 5) // CHECK-EXEC: 35.00
                                               // CHECK-EXEC: 38.00

  TEST_CLASS(SimpleFunctions1, mem_fn_4, 3, 5) // CHECK-EXEC: 5.00
                                               // CHECK-EXEC: 5.00

  TEST_CLASS(SimpleFunctions1, mem_fn_5, 3, 5) // CHECK-EXEC: 2700.00
                                                // CHECK-EXEC: 2970.00

  TEST_FUNC(fn_s1_mem_fn, 3, 5) // CHECK-EXEC: 35.00

  TEST_FUNC(fn_s1_field, 3, 5) // CHECK-EXEC: 5.00

  TEST_FUNC(fn_s1_operator, 3, 5) // CHECK-EXEC: 38.00

  TEST_FUNC(fn_s2_mem_fn, 3, 5) // CHECK-EXEC: 5.00

  TEST_FUNC(fn_s2_field, 3, 5) // CHECK-EXEC: 5.00

  TEST_FUNC(fn_s2_operator, 3, 5) // CHECK-EXEC: 0.00

  TEST_FUNC(fn_non_diff_call, 3, 5) // CHECK-EXEC: 5.00

  TEST_FUNC(fn_non_diff_new, 3, 5) // CHECK-EXEC: 5.00

  auto assigned = clad::differentiate(assignedArguments, "u");
  printf("%.2f\n", assigned.execute(2, 3)); // CHECK-EXEC: 4.00
  auto conditional = clad::differentiate(conditionalArguments, "u");
  printf("%.2f\n", conditional.execute(2, false)); // CHECK-EXEC: 1.00
  printf("%.2f\n", conditional.execute(2, true)); // CHECK-EXEC: 3.00
  auto compound = clad::differentiate(compoundArguments, "u");
  printf("%.2f\n", compound.execute(2)); // CHECK-EXEC: 4.00
  auto incremented = clad::differentiate(incrementedArguments, "u");
  printf("%.2f\n", incremented.execute(2)); // CHECK-EXEC: 5.00
  auto assignedVector =
      clad::differentiate<clad::opts::vector_mode>(assignedArguments);
  double du = 0, dv = 0;
  assignedVector.execute(2, 3, &du, &dv);
  printf("%.2f %.2f %d\n", du, dv, clad::argumentCommaCalls); // CHECK-EXEC: 4.00 3.00 0
  auto conditionalVector =
      clad::differentiate<clad::opts::vector_mode>(conditionalArguments, "u");
  du = 0;
  conditionalVector.execute(2, false, &du);
  printf("%.2f\n", du); // CHECK-EXEC: 1.00
  du = 0;
  conditionalVector.execute(2, true, &du);
  printf("%.2f\n", du); // CHECK-EXEC: 3.00
  auto cubed = clad::differentiate(cubedArgument, "u");
  printf("%.2f\n", cubed.execute(2)); // CHECK-EXEC: 12.00
  auto integer = clad::differentiate(integerArgument, "u");
  printf("%.2f\n", integer.execute(2.5)); // CHECK-EXEC: 2.00
  auto helper = clad::differentiate(callsHelper, "u");
  printf("%.2f\n", helper.execute(3)); // CHECK-EXEC: 12.00
  auto elvis = clad::differentiate(elvisArgument, "u");
  printf("%.2f\n", elvis.execute(3, 0)); // CHECK-EXEC: 6.00
  auto compoundPrelude =
      clad::differentiate<clad::opts::vector_mode>(compoundPreludeArgument, "u");
  (void)compoundPrelude;
  auto stmtExpr = clad::differentiate(stmtExprArgument, "u");
  (void)stmtExpr;
  auto nestedOverwrite = clad::differentiate(nestedOverwriteArgument, "u");
  printf("%.2f\n", nestedOverwrite.execute(3)); // CHECK-EXEC: 1.00
  auto volatileCompound = clad::differentiate(volatileCompoundArgument, "u");
  printf("%.2f\n", volatileCompound.execute(3)); // CHECK-EXEC: 1.00
  auto unsupportedRhs = clad::differentiate(unsupportedRhsArgument, "u");
  (void)unsupportedRhs;
  auto nestedIncrement = clad::differentiate(nestedIncrementArgument, "u");
  printf("%.2f\n", nestedIncrement.execute(2)); // CHECK-EXEC: 4.00
  auto conditionalOperand =
      clad::differentiate(conditionalOperandArgument, "u");
  printf("%.2f\n", conditionalOperand.execute(2, true)); // CHECK-EXEC: 4.00
  printf("%.2f\n", conditionalOperand.execute(2, false)); // CHECK-EXEC: 3.00
  auto unassignable = clad::differentiate(unassignableArgument, "u");
  printf("%.2f\n", unassignable.execute(2)); // CHECK-EXEC: 1.00
  auto unsupportedMember =
      clad::differentiate(unsupportedMemberArgument, "u");
  (void)unsupportedMember.execute(2, &ArgumentMember::value);
  printf("%.2f\n", argumentGlobalData.value); // CHECK-EXEC: 4.00

  // CHECK: double mem_fn_1_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions1 _d_this_obj;
  // CHECK-NEXT:     SimpleFunctions1 *_d_this = &_d_this_obj;
  // CHECK-NEXT:     double _t0 = (this->x + this->y);
  // CHECK-NEXT:     double _t1 = i * j;
  // CHECK-NEXT:     return _d_this->x * i + _t0 * _d_i + (_d_i * j + i * _d_j) * j + _t1 * _d_j;
  // CHECK-NEXT: }

  // CHECK: inline clad::ValueAndPushforward<double, double> mem_fn_1_pushforward(SimpleFunctions1 *self, double i, double j, SimpleFunctions1 *_d_this, double _d_i, double _d_j) {
  // CHECK-NEXT:     double _t0 = (self->x + self->y);
  // CHECK-NEXT:     double _t1 = i * j;
  // CHECK-NEXT:     return {_t0 * i + _t1 * j, _d_this->x * i + _t0 * _d_i + (_d_i * j + i * _d_j) * j + _t1 * _d_j};
  // CHECK-NEXT: }

  // CHECK: double mem_fn_3_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions1 _d_this_obj;
  // CHECK-NEXT:     SimpleFunctions1 *_d_this = &_d_this_obj;
  // CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t0 = mem_fn_1_pushforward(this, i, j, _d_this, _d_i, _d_j);
  // CHECK-NEXT:     return _t0.pushforward + _d_i * j + i * _d_j;
  // CHECK-NEXT: }

  // CHECK: double mem_fn_4_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions1 _d_this_obj;
  // CHECK-NEXT:     SimpleFunctions1 *_d_this = &_d_this_obj;
  // CHECK-NEXT:     return _d_i * j + i * _d_j;
  // CHECK-NEXT: }

  // CHECK: double mem_fn_5_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions1 _d_this_obj;
  // CHECK-NEXT:     SimpleFunctions1 *_d_this = &_d_this_obj;
  // CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t0 = mem_fn_1_pushforward(this, i, j, _d_this, _d_i, _d_j);
  // CHECK-NEXT:     double _t1 = this->mem_fn_2(i, j);
  // CHECK-NEXT:     double _t2 = _t1 * _t0.value;
  // CHECK-NEXT:     return (_t1 * _t0.pushforward) * i + _t2 * _d_i;
  // CHECK-NEXT: }

  // CHECK: double fn_s1_mem_fn_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions1 _d_obj{0, 0};
  // CHECK-NEXT:     SimpleFunctions1 obj{2, 3};
  // CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t0 = mem_fn_1_pushforward(&obj, i, j, &_d_obj, _d_i, _d_j);
  // CHECK-NEXT:     return _t0.pushforward + _d_i * j + i * _d_j;
  // CHECK-NEXT: }

  // CHECK: double fn_s1_field_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions1 _d_obj{0, 0};
  // CHECK-NEXT:     SimpleFunctions1 obj{2, 3};
  // CHECK-NEXT:     double &_t0 = obj.y;
  // CHECK-NEXT:     return _d_obj.x * _t0 + _d_i * j + i * _d_j;
  // CHECK-NEXT: }

  // CHECK: inline clad::ValueAndPushforward<SimpleFunctions1, SimpleFunctions1> operator_plus_pushforward(const SimpleFunctions1 *self, const SimpleFunctions1 &other, const SimpleFunctions1 *_d_this, const SimpleFunctions1 &_d_other) {
  // CHECK-NEXT:     return {SimpleFunctions1(self->x + other.x, self->y + other.y), SimpleFunctions1(_d_this->x + _d_other.x, 0.)};
  // CHECK-NEXT: }

  // CHECK: double fn_s1_operator_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions1 _d_obj1{0, 0};
  // CHECK-NEXT:     SimpleFunctions1 obj1{2, 3};
  // CHECK-NEXT:     SimpleFunctions1 _d_obj2{0, 0};
  // CHECK-NEXT:     SimpleFunctions1 obj2{3, 5};
  // CHECK-NEXT:     clad::ValueAndPushforward<SimpleFunctions1, SimpleFunctions1> _t0 = operator_plus_pushforward(&obj1, obj2, &_d_obj1, _d_obj2);
  // CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t1 = mem_fn_1_pushforward(&_t0.value, i, j, &_t0.pushforward, _d_i, _d_j);
  // CHECK-NEXT:     return _t1.pushforward;
  // CHECK-NEXT: }

  // CHECK: double fn_s2_mem_fn_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions2 obj(2, 3);
  // CHECK-NEXT:     return _d_i * j + i * _d_j;
  // CHECK-NEXT: }

  // CHECK: double fn_s2_field_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions2 *obj0, obj(2, 3);
  // CHECK-NEXT:     return _d_i * j + i * _d_j;
  // CHECK-NEXT: }

  // CHECK: double fn_s2_operator_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     SimpleFunctions2 obj1(2, 3);
  // CHECK-NEXT:     SimpleFunctions2 obj2(3, 5);
  // CHECK-NEXT:     return 0;
  // CHECK-NEXT: }

  // CHECK: double fn_non_diff_call_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     return _d_i * j + i * _d_j;
  // CHECK-NEXT: }

  // CHECK: double fn_non_diff_new_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     release(new (std::nothrow) int(1));
  // CHECK-NEXT:     return _d_i * j + i * _d_j;
  // CHECK-NEXT: }

  // CHECK: double assignedArguments_darg0(double u, double v) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     double _d_v = 0;
  // CHECK-NEXT:     double _d_r = 0, _d_s = 0;
  // CHECK-NEXT:     double r = 0, s = 0;
  // CHECK-NEXT:     fn_non_diff(((void)(_d_r = _d_u * v + u * _d_v) , (r = u * v)), ((void)(_d_s = _d_u + _d_v) , (s = u + v)));
  // CHECK-NEXT:     return _d_r + _d_s;
  // CHECK-NEXT: }

  // CHECK: double conditionalArguments_darg0(double u, bool enabled) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     bool _d_enabled = 0;
  // CHECK-NEXT:     double _d_r = _d_u;
  // CHECK-NEXT:     double r = u;
  // CHECK-NEXT:     opaqueArgument(enabled && (((void)(_d_r = _d_u * 3) , (r = u * 3))));
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: double compoundArguments_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     double _d_r = _d_u;
  // CHECK-NEXT:     double r = u;
  // CHECK-NEXT:     opaqueArgument(((void)(_d_r = _d_r * u + r * _d_u) , (r *= u)));
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: double incrementedArguments_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     double _d_values[2] = {_d_u, _d_u * u + u * _d_u};
  // CHECK-NEXT:     double values[2] = {u, u * u};
  // CHECK-NEXT:     double *_d_p = _d_values;
  // CHECK-NEXT:     double *p = values;
  // CHECK-NEXT:     int _d_i = 0;
  // CHECK-NEXT:     int i = 0;
  // CHECK-NEXT:     opaqueArgument(i++);
  // CHECK-NEXT:     opaqueArgument(*((void)_d_p++ , p++));
  // CHECK-NEXT:     return *_d_p + _d_i * u + i * _d_u;
  // CHECK-NEXT: }

  // CHECK: void assignedArguments_dvec(double u, double v, double *_d_u, double *_d_v) {
  // CHECK-NEXT:     unsigned long indepVarCount = 2UL;
  // CHECK-NEXT:     clad::array<double> _d_vector_u = clad::one_hot_vector<double>(indepVarCount, 0UL);
  // CHECK-NEXT:     clad::array<double> _d_vector_v = clad::one_hot_vector<double>(indepVarCount, 1UL);
  // CHECK-NEXT:     clad::array<double> _d_vector_r(clad::zero_vector<int>(indepVarCount)), _d_vector_s(clad::zero_vector<int>(indepVarCount));
  // CHECK-NEXT:     double r = 0, s = 0;
  // CHECK-NEXT:     fn_non_diff(((void)(_d_vector_r = _d_vector_u * v + u * _d_vector_v) , (r = u * v)), ((void)(_d_vector_s = _d_vector_u + _d_vector_v) , (s = u + v)));
  // CHECK-NEXT:     {
  // CHECK-NEXT:         clad::array<double> _d_vector_return(_d_vector_r + _d_vector_s);
  // CHECK-NEXT:         *_d_u = _d_vector_return[0UL];
  // CHECK-NEXT:         *_d_v = _d_vector_return[1UL];
  // CHECK-NEXT:         return;
  // CHECK-NEXT:     }
  // CHECK-NEXT: }

  // CHECK: void conditionalArguments_dvec_0(double u, bool enabled, double *_d_u) {
  // CHECK-NEXT:     unsigned long indepVarCount = 1UL;
  // CHECK-NEXT:     clad::array<double> _d_vector_u = clad::one_hot_vector<double>(indepVarCount, 0UL);
  // CHECK-NEXT:     clad::array<bool> _d_vector_enabled = clad::zero_vector<bool>(indepVarCount);
  // CHECK-NEXT:     clad::array<double> _d_vector_r(_d_vector_u);
  // CHECK-NEXT:     double r = u;
  // CHECK-NEXT:     opaqueArgument(enabled && (((void)(_d_vector_r = _d_vector_u * 3 + u * (clad::zero_vector<int>(indepVarCount))) , (r = u * 3))));
  // CHECK-NEXT:     {
  // CHECK-NEXT:         clad::array<double> _d_vector_return(_d_vector_r);
  // CHECK-NEXT:         *_d_u = _d_vector_return[0UL];
  // CHECK-NEXT:         return;
  // CHECK-NEXT:     }
  // CHECK-NEXT: }

  // CHECK: double cubedArgument_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     double _d_r = 0;
  // CHECK-NEXT:     double r = 0;
  // CHECK-NEXT:     opaqueArgument(((void)(_d_r = (_d_u * u + u * _d_u) * u + (u * u) * _d_u) , (r = u * u * u)));
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: double integerArgument_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     int _d_i = 0;
  // CHECK-NEXT:     int i = 0;
  // CHECK-NEXT:     opaqueArgument(i = u);
  // CHECK-NEXT:     return _d_i * u + i * _d_u;
  // CHECK-NEXT: }

  // CHECK: clad::ValueAndPushforward<double, double> writesInHelper_pushforward(double u, double _d_u) {
  // CHECK-NEXT:     double _d_r = 0;
  // CHECK-NEXT:     double r = 0;
  // CHECK-NEXT:     opaqueArgument(((void)(_d_r = _d_u * u + u * _d_u) , (r = u * u)));
  // CHECK-NEXT:     return {r, _d_r};
  // CHECK-NEXT: }

  // CHECK: double callsHelper_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t0 = writesInHelper_pushforward(u, _d_u);
  // CHECK-NEXT:     return _t0.pushforward * 2;
  // CHECK-NEXT: }

  // CHECK: double elvisArgument_darg0(double u, double z) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     double _d_z = 0;
  // CHECK-NEXT:     double _d_r = 0;
  // CHECK-NEXT:     double r = 0;
  // CHECK-NEXT:     opaqueArgument(z ?: (((void)(_d_r = _d_u * u + u * _d_u) , (r = u * u))));
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: void compoundPreludeArgument_dvec(double u, double *_d_u) {
  // CHECK-NEXT:     unsigned long indepVarCount = 1UL;
  // CHECK-NEXT:     clad::array<double> _d_vector_u = clad::one_hot_vector<double>(indepVarCount, 0UL);
  // CHECK-NEXT:     clad::array<double> _d_vector_r(_d_vector_u);
  // CHECK-NEXT:     double r = u;
  // CHECK-NEXT:     opaqueArgument(r *= u * u);
  // CHECK-NEXT:     {
  // CHECK-NEXT:         clad::array<double> _d_vector_return(_d_vector_r);
  // CHECK-NEXT:         *_d_u = _d_vector_return[0UL];
  // CHECK-NEXT:         return;
  // CHECK-NEXT:     }
  // CHECK-NEXT: }

  // CHECK: double stmtExprArgument_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     double _d_r = 0;
  // CHECK-NEXT:     double r = 0;
  // CHECK-NEXT:     opaqueArgument(({
  // CHECK-NEXT:         r = u * u;
  // CHECK-NEXT:     }));
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: double nestedOverwriteArgument_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     double _d_r = _d_u;
  // CHECK-NEXT:     double r = u;
  // CHECK-NEXT:     opaqueArgument(r = (r = u * u , u));
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: double volatileCompoundArgument_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     volatile double _d_r = _d_u;
  // CHECK-NEXT:     volatile double r = u;
  // CHECK-NEXT:     opaqueArgument(r *= u);
  // CHECK-NEXT:     return _d_u;
  // CHECK-NEXT: }

  // CHECK: double unsupportedRhsArgument_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     double _d_r = _d_u;
  // CHECK-NEXT:     double r = u;
  // CHECK-NEXT:     opaqueArgument(r *= (u ?: 2.));
  // CHECK-NEXT:     opaqueArgument(r *= __builtin_choose_expr(true, u, 2.));
  // CHECK-NEXT:     opaqueArgument(r = ({
  // CHECK-NEXT:         u * u;
  // CHECK-NEXT:     }));
  // CHECK-NEXT:     opaqueArgument(r = 1. + __extension__ (u));
  // CHECK-NEXT:     opaqueArgument(r *= (double){1.});
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: double nestedIncrementArgument_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     double _d_values[2] = {_d_u, _d_u * u + u * _d_u};
  // CHECK-NEXT:     double values[2] = {u, u * u};
  // CHECK-NEXT:     double *_d_p = _d_values + 1;
  // CHECK-NEXT:     double *p = values + 1;
  // CHECK-NEXT:     opaqueArgument(*++(p = values));
  // CHECK-NEXT:     return *_d_p;
  // CHECK-NEXT: }

  // CHECK: double conditionalOperandArgument_darg0(double u, bool enabled) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     bool _d_enabled = 0;
  // CHECK-NEXT:     double _d_r = _d_u;
  // CHECK-NEXT:     double r = u;
  // CHECK-NEXT:     opaqueArgument(((void)(_d_r = enabled ? _d_u * u + u * _d_u : 3 * _d_u) , (r = enabled ? u * u : 3 * u)));
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: double unassignableArgument_darg0(double u) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     ArgumentMember _d_data{0, _d_u};
  // CHECK-NEXT:     ArgumentMember data{0, u};
  // CHECK-NEXT:     opaqueArgument(argumentGlobal = u * u);
  // CHECK-NEXT:     opaqueArgument(data.member = u * u);
  // CHECK-NEXT:     return _d_data.value;
  // CHECK-NEXT: }

  // CHECK: double unsupportedMemberArgument_darg0(double u, double ArgumentMember::*member) {
  // CHECK-NEXT:     double _d_u = 1;
  // CHECK-NEXT:     ArgumentMember _d_data{0, _d_u};
  // CHECK-NEXT:     ArgumentMember data{0, u};
  // CHECK-NEXT:     ArgumentMember *_d_p = &_d_data;
  // CHECK-NEXT:     ArgumentMember *p = &data;
  // CHECK-NEXT:     opaqueArgument(data.value = data .* member);
  // CHECK-NEXT:     opaqueArgument(data.value = p ->* member);
  // CHECK-NEXT:     opaqueArgument(argumentGlobalPointer->value = u * u);
  // CHECK-NEXT:     return _d_u;
  // CHECK-NEXT: }
}
