// RUN: %cladclang %s -I%S/../../include -oNonDifferentiable.out 2>&1 | %filecheck %s
// RUN: ./NonDifferentiable.out | %filecheck_exec %s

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

double fn_non_diff_assign(double i, double j) {
  double r = 0, s = 0;
  fn_non_diff(r = i * j, s = i + j);
  return r + s;
}

double fn_non_diff_compound(double i, double j) {
  double r = i;
  fn_non_diff(r *= j, j);
  return r;
}

double fn_non_diff_increment(double i, double j) {
  double values[] = {i, i * j};
  double* p = values;
  fn_non_diff(*p++, j);
  return *p;
}

double fn_non_diff_logical(double i, double j) {
  double r = i;
  fn_non_diff(j > 0 && (r = i * 3), j);
  return r;
}

double fn_non_diff_conditional(double i, double j) {
  double r = i;
  fn_non_diff(j > 0 ? (r = i * i) : (r = i * 5), j);
  return r;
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

  TEST_FUNC(fn_non_diff_assign, 2, 3) // CHECK-EXEC: 4.00

  TEST_FUNC(fn_non_diff_compound, 2, 3) // CHECK-EXEC: 3.00

  TEST_FUNC(fn_non_diff_increment, 2, 3) // CHECK-EXEC: 3.00

  TEST_FUNC(fn_non_diff_logical, 2, 1) // CHECK-EXEC: 3.00
  printf("%.2f\n", d_fn_non_diff_logical.execute(2, -1)); // CHECK-EXEC: 1.00

  TEST_FUNC(fn_non_diff_conditional, 2, 1) // CHECK-EXEC: 4.00
  printf("%.2f\n", d_fn_non_diff_conditional.execute(2, -1)); // CHECK-EXEC: 5.00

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

  // CHECK: double fn_non_diff_assign_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     double _d_r = 0, _d_s = 0;
  // CHECK-NEXT:     double r = 0, s = 0;
  // CHECK-NEXT:     _d_r = _d_i * j + i * _d_j;
  // CHECK-NEXT:     _d_s = _d_i + _d_j;
  // CHECK-NEXT:     fn_non_diff(r = i * j, s = i + j);
  // CHECK-NEXT:     return _d_r + _d_s;
  // CHECK-NEXT: }

  // CHECK: double fn_non_diff_compound_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     double _d_r = _d_i;
  // CHECK-NEXT:     double r = i;
  // CHECK-NEXT:     _d_r = _d_r * j + r * _d_j;
  // CHECK-NEXT:     fn_non_diff(r *= j, j);
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: double fn_non_diff_increment_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     double _d_values[2] = {_d_i, _d_i * j + i * _d_j};
  // CHECK-NEXT:     double values[2] = {i, i * j};
  // CHECK-NEXT:     double *_d_p = _d_values;
  // CHECK-NEXT:     double *p = values;
  // CHECK-NEXT:     double *_t0 = _d_p++;
  // CHECK-NEXT:     fn_non_diff(*p++, j);
  // CHECK-NEXT:     return *_d_p;
  // CHECK-NEXT: }

  // CHECK: double fn_non_diff_logical_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     double _d_r = _d_i;
  // CHECK-NEXT:     double r = i;
  // CHECK-NEXT:     fn_non_diff((j > 0) && ((_d_r = _d_i * 3) , (r = i * 3)), j);
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }

  // CHECK: double fn_non_diff_conditional_darg0(double i, double j) {
  // CHECK-NEXT:     double _d_i = 1;
  // CHECK-NEXT:     double _d_j = 0;
  // CHECK-NEXT:     double _d_r = _d_i;
  // CHECK-NEXT:     double r = i;
  // CHECK-NEXT:     bool _t0 = j > 0;
  // CHECK-NEXT:     _t0 ? (_d_r = _d_i * i + i * _d_i) : (_d_r = _d_i * 5);
  // CHECK-NEXT:     fn_non_diff(_t0 ? (r = i * i) : (r = i * 5), j);
  // CHECK-NEXT:     return _d_r;
  // CHECK-NEXT: }
}
