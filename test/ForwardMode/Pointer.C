// RUN: %cladclang %s -I%S/../../include -oPointer.out 2>&1 | %filecheck %s
// RUN: ./Pointer.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

#include "../TestUtils.h"
#include <memory>

double fn1(double i, double j) {
  double *p = &i;
  double **q = new double *;
  *q = new (std::nothrow) double;
  **q = j;
  double res = *p * **q;
  delete *q;
  delete q;
  return res;
}

// CHECK: double fn1_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     double *_d_p = &_d_i;
// CHECK-NEXT:     double *p = &i;
// CHECK-NEXT:     double **_d_q = new double *;
// CHECK-NEXT:     double **q = new double *;
// CHECK-NEXT:     *_d_q = new (std::nothrow) double;
// CHECK-NEXT:     *q = new (std::nothrow) double;
// CHECK-NEXT:     **_d_q = _d_j;
// CHECK-NEXT:     **q = j;
// CHECK-NEXT:     double _d_res = *_d_p * **q + *p * **_d_q;
// CHECK-NEXT:     double res = *p * **q;
// CHECK-NEXT:     delete *_d_q;
// CHECK-NEXT:     delete *q;
// CHECK-NEXT:     delete _d_q;
// CHECK-NEXT:     delete q;
// CHECK-NEXT:     return _d_res;
// CHECK-NEXT: }

double fn2(double i, double j) {
  return *(&i) * *(&(*(&j)));
}

// CHECK: double fn2_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     return _d_i * j + i * _d_j;
// CHECK-NEXT: }

double fn3(double i, double j) {
  double *p = new double[2];
  p[0] = i + j;
  p[1] = i*j;
  double res = p[0] + p[1];
  delete[] p;
  return res;
}

// CHECK: double fn3_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     double *_d_p = new double [2];
// CHECK-NEXT:     double *p = new double [2];
// CHECK-NEXT:     _d_p[0] = _d_i + _d_j;
// CHECK-NEXT:     p[0] = i + j;
// CHECK-NEXT:     _d_p[1] = _d_i * j + i * _d_j;
// CHECK-NEXT:     p[1] = i * j;
// CHECK-NEXT:     double _d_res = _d_p[0] + _d_p[1];
// CHECK-NEXT:     double res = p[0] + p[1];
// CHECK-NEXT:     delete [] _d_p;
// CHECK-NEXT:     delete [] p;
// CHECK-NEXT:     return _d_res;
// CHECK-NEXT: }

double fn4(double i, double j) {
  double *p = new double(7*i + j);
  double q = *p + 9*i;
  delete p;
  return q;
}

// CHECK: double fn4_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     double *_d_p = new double(7 * _d_i + _d_j);
// CHECK-NEXT:     double *p = new double(7 * i + j);
// CHECK-NEXT:     double _d_q = *_d_p + 9 * _d_i;
// CHECK-NEXT:     double q = *p + 9 * i;
// CHECK-NEXT:     delete _d_p;
// CHECK-NEXT:     delete p;
// CHECK-NEXT:     return _d_q;
// CHECK-NEXT: }

double fn5(double i, double j) {
  double arr[2] = {7*i, 9*i};
  *(arr + 1) += 11*i;
  int idx1 = 0, idx2 = 1;
  double *p = arr;
  p += 1;
  p = 0 + p;
  *p += 13*i;
  *(p-1) += 17*i;
  return *(arr+idx1) + *(arr+idx2);
}

// CHECK: double fn5_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     double _d_arr[2] = {7 * _d_i, 9 * _d_i};
// CHECK-NEXT:     double arr[2] = {7 * i, 9 * i};
// CHECK-NEXT:     *(_d_arr + 1) += 11 * _d_i;
// CHECK-NEXT:     *(arr + 1) += 11 * i;
// CHECK-NEXT:     int _d_idx1 = 0, _d_idx2 = 0;
// CHECK-NEXT:     int idx1 = 0, idx2 = 1;
// CHECK-NEXT:     double *_d_p = _d_arr;
// CHECK-NEXT:     double *p = arr;
// CHECK-NEXT:     _d_p += 1;
// CHECK-NEXT:     p += 1;
// CHECK-NEXT:     _d_p = _d_p;
// CHECK-NEXT:     p = 0 + p;
// CHECK-NEXT:     *_d_p += 13 * _d_i;
// CHECK-NEXT:     *p += 13 * i;
// CHECK-NEXT:     *(_d_p - 1) += 17 * _d_i;
// CHECK-NEXT:     *(p - 1) += 17 * i;
// CHECK-NEXT:     return *(_d_arr + idx1) + *(_d_arr + idx2);
// CHECK-NEXT: }

struct T {
  double i;
  int j;
};

double fn6 (double i) {
  T* t = new T{i};
  double res = t->i;
  delete t;
  return res;
}

// CHECK: double fn6_darg0(double i) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     T *_d_t = new T({_d_i, /*implicit*/(int)0});
// CHECK-NEXT:     T *t = new T({i, /*implicit*/(int)0});
// CHECK-NEXT:     double _d_res = _d_t->i;
// CHECK-NEXT:     double res = t->i;
// CHECK-NEXT:     delete _d_t;
// CHECK-NEXT:     delete t;
// CHECK-NEXT:     return _d_res;
// CHECK-NEXT: }

double fn7(double i) {
  double *p = (double*)malloc(8UL /*sizeof(double)*/);
  *p = i;
  T *t = (T*)calloc(1, sizeof(T));
  t->i = i;
  double res = *p + t->i;
  p = (double*)realloc(p, 2*sizeof(double));
  p[1] = 2*i;
  res += p[1];
  free(t);
  free(p);
  return res;
}

// CHECK: double fn7_darg0(double i) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<void *, void *> _t0 = clad::custom_derivatives::malloc_pushforward(8UL, 0UL);
// CHECK-NEXT:     double *_d_p = (double *)_t0.pushforward;
// CHECK-NEXT:     double *p = (double *)_t0.value;
// CHECK-NEXT:     *_d_p = _d_i;
// CHECK-NEXT:     *p = i;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<void *, void *> _t1 = clad::custom_derivatives::calloc_pushforward(1, sizeof(T), 0, 0U{{L?}});
// CHECK-NEXT:     T *_d_t = (T *)_t1.pushforward;
// CHECK-NEXT:     T *t = (T *)_t1.value;
// CHECK-NEXT:     _d_t->i = _d_i;
// CHECK-NEXT:     t->i = i;
// CHECK-NEXT:     double _d_res = *_d_p + _d_t->i;
// CHECK-NEXT:     double res = *p + t->i;
// CHECK-NEXT:     {{(clad::)?}}ValueAndPushforward<void *, void *> _t2 = clad::custom_derivatives::realloc_pushforward(p, 2 * sizeof(double), _d_p, 0U{{L?}});
// CHECK-NEXT:     _d_p = (double *)_t2.pushforward;
// CHECK-NEXT:     p = (double *)_t2.value;
// CHECK-NEXT:     _d_p[1] = 2 * _d_i;
// CHECK-NEXT:     p[1] = 2 * i;
// CHECK-NEXT:     _d_res += _d_p[1];
// CHECK-NEXT:     res += p[1];
// CHECK-NEXT:     clad::custom_derivatives::free_pushforward(t, _d_t);
// CHECK-NEXT:     clad::custom_derivatives::free_pushforward(p, _d_p);
// CHECK-NEXT:     return _d_res;
// CHECK-NEXT: }

void* cling_runtime_internal_throwIfInvalidPointer(void *Sema, void *Expr, const void *Arg) {
  return const_cast<void*>(Arg);
}

// CHECK: clad::ValueAndPushforward<void *, void *> cling_runtime_internal_throwIfInvalidPointer_pushforward(void *Sema, void *Expr, const void *Arg, void *_d_Sema, void *_d_Expr, const void *_d_Arg) {
// CHECK-NEXT:     return {const_cast<void *>(Arg), const_cast<void *>(_d_Arg)};
// CHECK-NEXT: }

double fn8(double* params) {
  double arr[] = {3.0};
  return params[0]*params[0] + *(double*)(cling_runtime_internal_throwIfInvalidPointer((void*)0UL, (void*)0UL, arr));
}

// CHECK: double fn8_darg0_0(double *params) {
// CHECK-NEXT:     double _d_arr[1] = {0.};
// CHECK-NEXT:     double arr[1] = {3.};
// CHECK-NEXT:     clad::ValueAndPushforward<void *, void *> _t0 = cling_runtime_internal_throwIfInvalidPointer_pushforward((void *)0UL, (void *)0UL, arr, (void *)0UL, (void *)0UL, _d_arr);
// CHECK-NEXT:     return params[0] + params[0] + *(double *)_t0.pushforward;
// CHECK-NEXT: }

double fn9(double* params, const double *constants) {
  double c0 = *constants;
  return params[0] * c0;
}

// CHECK: double fn9_darg0_0(double *params, const double *constants) {
// CHECK-NEXT:     double _d_c0 = 0.;
// CHECK-NEXT:     double c0 = *constants;
// CHECK-NEXT:     return c0 + params[0] * _d_c0;
// CHECK-NEXT: }

double fn10(double *params, const double *constants) {
  double c0 = *(constants + 0);
  return params[0] * c0;
}

// CHECK: double fn10_darg0_0(double *params, const double *constants) {
// CHECK-NEXT:     double _d_c0 = 0.;
// CHECK-NEXT:     double c0 = *(constants + 0);
// CHECK-NEXT:     return c0 + params[0] * _d_c0;
// CHECK-NEXT: }

double fn11(double x) {
  double buf[1] = {x};
  new (buf) double(buf[0] * x);
  return buf[0] * x;
}

// CHECK: double fn11_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_buf[1] = {_d_x};
// CHECK-NEXT:     double buf[1] = {x};
// CHECK-NEXT:     new (_d_buf) double(_d_buf[0] * x + buf[0] * _d_x);
// CHECK-NEXT:     new (buf) double(buf[0] * x);
// CHECK-NEXT:     return _d_buf[0] * x + buf[0] * _d_x;
// CHECK-NEXT: }

// A class's own placement new: the derivative goes to the derivative's
// storage, not over the object, and the other arguments go to both.
struct Cell {
  double v;
  static void* operator new(std::size_t, void* p, int) { return p; }
};

double fn12(double x) {
  Cell c{x};
  new (&c, 0) Cell{c.v * x};
  return c.v * x;
}

// CHECK: double fn12_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     Cell _d_c{_d_x};
// CHECK-NEXT:     Cell c{x};
// CHECK-NEXT:     double &_t0 = c.v;
// CHECK-NEXT:     new (&_d_c, 0) Cell({_d_c.v * x + _t0 * _d_x});
// CHECK-NEXT:     new (&c, 0) Cell({_t0 * x});
// CHECK-NEXT:     double &_t1 = c.v;
// CHECK-NEXT:     return _d_c.v * x + _t1 * _d_x;
// CHECK-NEXT: }

// std::addressof and __builtin_addressof take the address of their argument,
// and are differentiated as `&` is.
double fn13(double x) {
  double* p = __builtin_addressof(x);
  return *p * 3;
}

// CHECK: double fn13_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double *_d_p = clad_addressof(_d_x);
// CHECK-NEXT:     double *p = __builtin_addressof(x);
// CHECK-NEXT:     return *_d_p * 3;
// CHECK-NEXT: }

// What std::addressof is for: a type whose operator& does not give its
// address. Neither the derivative nor its adjoint calls it.
struct Box {
  double v;
  Box* operator&() { return nullptr; }
  const Box* operator&() const { return nullptr; }
};
double fn14(double x) {
  Box b{x};
  Box* p = std::addressof(b);
  return p->v * p->v;
}

// CHECK: double fn14_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     Box _d_b{_d_x};
// CHECK-NEXT:     Box b{x};
// CHECK-NEXT:     Box *_d_p = clad_addressof(_d_b);
// CHECK-NEXT:     Box *p = std::addressof(b);
// CHECK-NEXT:     double &_t0 = p->v;
// CHECK-NEXT:     double &_t1 = p->v;
// CHECK-NEXT:     return _d_p->v * _t1 + _t0 * _d_p->v;
// CHECK-NEXT: }

// A read through a pointer that the same expression steps is an operand of
// the product rule: it is stored, so that the pointer steps once.
double fn15(double x) {
  double v[4] = {x, 2 * x, 3 * x, 4 * x};
  double* p = v;
  double s = 0;
  for (int i = 0; i < 2; ++i)
    s += *p++ * x;
  return s;
}

// CHECK: double fn15_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_v[4] = {_d_x, 2 * _d_x, 3 * _d_x, 4 * _d_x};
// CHECK-NEXT:     double v[4] = {x, 2 * x, 3 * x, 4 * x};
// CHECK-NEXT:     double *_d_p = _d_v;
// CHECK-NEXT:     double *p = v;
// CHECK-NEXT:     double _d_s = 0;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     {
// CHECK-NEXT:         int _d_i = 0;
// CHECK-NEXT:         for (int i = 0; i < 2; ++i) {
// CHECK-NEXT:             double *_t0 = _d_p++;
// CHECK-NEXT:             double &_t1 = *p++;
// CHECK-NEXT:             _d_s += *_t0 * x + _t1 * _d_x;
// CHECK-NEXT:             s += _t1 * x;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return _d_s;
// CHECK-NEXT: }

// The same for the quotient rule and a pre-increment.
double fn16(double x) {
  double v[2] = {x, 3 * x};
  double* p = v;
  double s = *++p / x;
  return s * *p;
}

// CHECK: double fn16_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     double _d_v[2] = {_d_x, 3 * _d_x};
// CHECK-NEXT:     double v[2] = {x, 3 * x};
// CHECK-NEXT:     double *_d_p = _d_v;
// CHECK-NEXT:     double *p = v;
// CHECK-NEXT:     double *&_t0 = ++_d_p;
// CHECK-NEXT:     double &_t1 = *++p;
// CHECK-NEXT:     double _d_s = (*_t0 * x - _t1 * _d_x) / (x * x);
// CHECK-NEXT:     double s = _t1 / x;
// CHECK-NEXT:     return _d_s * *p + s * *_d_p;
// CHECK-NEXT: }

int main() {
  INIT_DIFFERENTIATE(fn1, "i");
  INIT_DIFFERENTIATE(fn2, "i");
  INIT_DIFFERENTIATE(fn3, "i");
  INIT_DIFFERENTIATE(fn4, "i");
  INIT_DIFFERENTIATE(fn5, "i");
  INIT_DIFFERENTIATE(fn6, "i");
  INIT_DIFFERENTIATE(fn7, "i");

  TEST_DIFFERENTIATE(fn1, 3, 5);  // CHECK-EXEC: {5.00}
  TEST_DIFFERENTIATE(fn2, 3, 5);  // CHECK-EXEC: {5.00}
  TEST_DIFFERENTIATE(fn3, 3, 5);  // CHECK-EXEC: {6.00}
  TEST_DIFFERENTIATE(fn4, 3, 5);  // CHECK-EXEC: {16.00}
  TEST_DIFFERENTIATE(fn5, 3, 5);  // CHECK-EXEC: {57.00}
  TEST_DIFFERENTIATE(fn6, 3);     // CHECK-EXEC: {1.00}
  TEST_DIFFERENTIATE(fn7, 3);     // CHECK-EXEC: {4.00}

  double params[] = {3.0};
  auto fn8_dx = clad::differentiate(fn8, "params[0]");
  double d_param = fn8_dx.execute(params);
  printf("{%.2f}\n", d_param); // CHECK-EXEC: {6.00}

  double constants[] = {5.0};
  auto fn9_dx = clad::differentiate(fn9, "params[0]");
  d_param = fn9_dx.execute(params, constants);
  printf("{%.2f}\n", d_param); // CHECK-EXEC: {5.00}

  auto fn10_dx = clad::differentiate(fn10, "params[0]");
  d_param = fn10_dx.execute(params, constants);
  printf("{%.2f}\n", d_param); // CHECK-EXEC: {5.00}

  INIT_DIFFERENTIATE(fn11, "x");
  TEST_DIFFERENTIATE(fn11, 3); // CHECK-EXEC: {27.00}

  INIT_DIFFERENTIATE(fn12, "x");
  TEST_DIFFERENTIATE(fn12, 3); // CHECK-EXEC: {27.00}

  INIT_DIFFERENTIATE(fn13, "x");
  TEST_DIFFERENTIATE(fn13, 3); // CHECK-EXEC: {3.00}

  INIT_DIFFERENTIATE(fn14, "x");
  TEST_DIFFERENTIATE(fn14, 3); // CHECK-EXEC: {6.00}

  INIT_DIFFERENTIATE(fn15, "x");
  TEST_DIFFERENTIATE(fn15, 3); // CHECK-EXEC: {18.00}

  INIT_DIFFERENTIATE(fn16, "x");
  TEST_DIFFERENTIATE(fn16, 3); // CHECK-EXEC: {9.00}
}
