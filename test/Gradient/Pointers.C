// RUN: %cladclang %s -I%S/../../include -oPointers.out 2>&1 | %filecheck %s
// RUN: ./Pointers.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr -Xclang -plugin-arg-clad -Xclang -enable-va %s -I%S/../../include -oPointers.out
// RUN: ./Pointers.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <memory>

double nonMemFn(double i) {
  return i*i;
}
// CHECK: void nonMemFn_grad(double i, double *_d_i) {
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_i += 1 * i;
// CHECK-NEXT:         *_d_i += i * 1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

struct ParenthesizedMember { double x; };

double parenthesizedMember(double x) {
  ParenthesizedMember s{x};
  ParenthesizedMember* p = &s;
  return (*p).x * x;
}

struct PointerMember { double x; };

double steppedMember(double x) {
  PointerMember arr[2] = {{0.}, {x * x}};
  PointerMember* p = arr;
  return (++p)->x * x;
}

double steppedMemberDecrement(double x) {
  PointerMember arr[2] = {{x * x}, {0.}};
  PointerMember* p = arr + 1;
  return (--p)->x * x;
}

double steppedPointer(double x) {
  double arr[2] = {0., x * x};
  double* p = arr;
  return *(++p) * x;
}

double steppedMemberTwice(double x) {
  PointerMember arr[3] = {{0.}, {0.}, {x * x}};
  PointerMember* p = arr;
  ++p;
  return (++p)->x * x;
}

double steppedSubscript(double x) {
  double arr[2] = {0., x * x};
  double* p = arr;
  return p++[1] * x;
}

double steppedPreSubscript(double x) {
  double arr[2] = {0., x * x};
  double* p = arr;
  return (++p)[0] * x;
}

double readStepped(const double* r) { return *r; }

double steppedPostDeref(double x) {
  double arr[2] = {x * x, 0.};
  double* p = arr;
  return *p++ * x;
}

double steppedPostDecrement(double x) {
  double arr[2] = {0., x * x};
  double* p = arr + 1;
  return *p-- * x;
}

double steppedPostCopy(double x) {
  double arr[2] = {x * x, 0.};
  double* p = arr;
  double* q = p++;
  return *q * x;
}

double steppedPostCall(double x) {
  double arr[2] = {x * x, 0.};
  double* p = arr;
  return readStepped(p++) * x;
}

double steppedInLoop(double x) {
  double arr[3] = {x, x * x, 2 * x};
  double s = 0;
  for (int i = 0; i < 3; ++i) {
    double* q = arr + i;
    s += *q++ * x;
  }
  return s;
}

double minimalPointer(double x) {
  double* const p = &x;
  *p = (*p)*(*p);
  return *p; // x*x
}

// CHECK: void minimalPointer_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:     double *_d_p = _d_x;
// CHECK-NEXT:     double *const p = &x;
// CHECK-NEXT:     double _t0 = *p;
// CHECK-NEXT:     *p = *p * *p;
// CHECK-NEXT:     *_d_p += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         *p = _t0;
// CHECK-NEXT:         double _r_d0 = *_d_p;
// CHECK-NEXT:         *_d_p = 0.;
// CHECK-NEXT:         *_d_p += _r_d0 * *p;
// CHECK-NEXT:         *_d_p += *p * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT: }

double arrayPointer(const double* arr) {
  const double *p = arr;
  p = p + 1;
  double sum = *p;
  p++;
  sum += (*p)*2;
  p += 1;
  sum += (*p)*4;
  ++p;
  sum += (*p)*3;
  p -= 2;
  p = p - 2;
  sum += 5 * (*p);
  return sum; // 5*arr[0] + arr[1] + 2*arr[2] + 4*arr[3] + 3*arr[4]
}

// CHECK: void arrayPointer_grad(const double *arr, double *_d_arr) {
// CHECK-NEXT:     double *_d_p = _d_arr;
// CHECK-NEXT:     const double *p = arr;
// CHECK-NEXT:     double *_t0 = _d_p;
// CHECK-NEXT:     _d_p = _d_p + 1;
// CHECK-NEXT:     p = p + 1;
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum = *p;
// CHECK-NEXT:     _d_p++;
// CHECK-NEXT:     p++;
// CHECK-NEXT:     sum += *p * 2;
// CHECK-NEXT:     double *_t1 = _d_p;
// CHECK-NEXT:     _d_p += 1;
// CHECK-NEXT:     p += 1;
// CHECK-NEXT:     sum += *p * 4;
// CHECK-NEXT:     ++_d_p;
// CHECK-NEXT:     ++p;
// CHECK-NEXT:     sum += *p * 3;
// CHECK-NEXT:     double *_t2 = _d_p;
// CHECK-NEXT:     _d_p -= 2;
// CHECK-NEXT:     p -= 2;
// CHECK-NEXT:     double *_t3 = _d_p;
// CHECK-NEXT:     _d_p = _d_p - 2;
// CHECK-NEXT:     p = p - 2;
// CHECK-NEXT:     sum += 5 * *p;
// CHECK-NEXT:     _d_sum += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d3 = _d_sum;
// CHECK-NEXT:         *_d_p += 5 * _r_d3;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_p = _t3;
// CHECK-NEXT:     _d_p = _t2;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d2 = _d_sum;
// CHECK-NEXT:         *_d_p += _r_d2 * 3;
// CHECK-NEXT:     }
// CHECK-NEXT:     --_d_p;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d1 = _d_sum;
// CHECK-NEXT:         *_d_p += _r_d1 * 4;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_p = _t1;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_sum;
// CHECK-NEXT:         *_d_p += _r_d0 * 2;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_p--;
// CHECK-NEXT:     *_d_p += _d_sum;
// CHECK-NEXT:     _d_p = _t0;
// CHECK-NEXT: }

double pointerParam(const double* arr, size_t n) {
  double sum = 0;
  for (size_t i=0; i < n; ++i) {
    size_t* j = &i;
    sum += arr[0] * (*j);
    arr = arr + 1;
  }
  return sum;
}

// CHECK: void pointerParam_grad_0(const double *arr, size_t n, double *_d_arr) {
// CHECK-NEXT:     size_t _d_n = {{0U|0UL|0ULL}};
// CHECK-NEXT:     size_t _d_i = {{0U|0UL|0ULL}};
// CHECK-NEXT:     size_t i = {{0U|0UL|0ULL}};
// CHECK-NEXT:     clad::tape<size_t *> _t1 = {};
// CHECK-NEXT:     clad::tape<size_t *> _t2 = {};
// CHECK-NEXT:     size_t *_d_j = nullptr;
// CHECK-NEXT:     size_t *j = nullptr;
// CHECK-NEXT:     clad::tape<const double *> _t3 = {};
// CHECK-NEXT:     clad::tape<double *> _t4 = {};
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum = 0;
// CHECK-NEXT:     unsigned {{int|long|long long}} _t0 = 0;
// CHECK-NEXT:     for (i = 0; i < n; ++i) {
// CHECK-NEXT:         _t0++;
// CHECK-NEXT:         clad::push(_t1, _d_j);
// CHECK-NEXT:         _d_j = &_d_i;
// CHECK-NEXT:         clad::push(_t2, j) , j = &i;
// CHECK-NEXT:         sum += arr[0] * *j;
// CHECK-NEXT:         clad::push(_t3, arr);
// CHECK-NEXT:         clad::push(_t4, _d_arr);
// CHECK-NEXT:         _d_arr = _d_arr + 1;
// CHECK-NEXT:         arr = arr + 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_sum += 1;
// CHECK-NEXT:     for (; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             arr = clad::pop(_t3);
// CHECK-NEXT:             _d_arr = clad::pop(_t4);
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_sum;
// CHECK-NEXT:             _d_arr[0] += _r_d0 * *j;
// CHECK-NEXT:             *_d_j += arr[0] * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:         {
// CHECK-NEXT:             _d_j = clad::pop(_t1);
// CHECK-NEXT:             j = clad::pop(_t2);
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

double pointerMultipleParams(const double* a, const double* b) {
  double sum = b[2];
  b = a;
  a = 1+a;
  ++b;
  sum += a[0] + b[0]; // += 2*a[1]
  b++; a++;
  sum += a[0] + b[0]; // += 2*a[2]
  b--; a--;
  sum += a[0] + b[0]; // += 2*a[1]
  --b; --a;
  sum += a[0] + b[0]; // += 2*a[0]
  return sum; // 2*a[0] + 4*a[1] + 2*a[2] + b[2]
}

// CHECK: void pointerMultipleParams_grad(const double *a, const double *b, double *_d_a, double *_d_b) {
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum = b[2];
// CHECK-NEXT:     double *_t0 = _d_b;
// CHECK-NEXT:     _d_b = _d_a;
// CHECK-NEXT:     b = a;
// CHECK-NEXT:     double *_t1 = _d_a;
// CHECK-NEXT:     _d_a = 1 + _d_a;
// CHECK-NEXT:     a = 1 + a;
// CHECK-NEXT:     ++_d_b;
// CHECK-NEXT:     ++b;
// CHECK-NEXT:     sum += a[0] + b[0];
// CHECK-NEXT:     _d_b++;
// CHECK-NEXT:     b++;
// CHECK-NEXT:     _d_a++;
// CHECK-NEXT:     a++;
// CHECK-NEXT:     sum += a[0] + b[0];
// CHECK-NEXT:     _d_b--;
// CHECK-NEXT:     b--;
// CHECK-NEXT:     _d_a--;
// CHECK-NEXT:     a--;
// CHECK-NEXT:     sum += a[0] + b[0];
// CHECK-NEXT:     --_d_b;
// CHECK-NEXT:     --b;
// CHECK-NEXT:     --_d_a;
// CHECK-NEXT:     --a;
// CHECK-NEXT:     sum += a[0] + b[0];
// CHECK-NEXT:     _d_sum += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d3 = _d_sum;
// CHECK-NEXT:         _d_a[0] += _r_d3;
// CHECK-NEXT:         _d_b[0] += _r_d3;
// CHECK-NEXT:     }
// CHECK-NEXT:     ++_d_a;
// CHECK-NEXT:     ++_d_b;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d2 = _d_sum;
// CHECK-NEXT:         _d_a[0] += _r_d2;
// CHECK-NEXT:         _d_b[0] += _r_d2;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_a++;
// CHECK-NEXT:     _d_b++;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d1 = _d_sum;
// CHECK-NEXT:         _d_a[0] += _r_d1;
// CHECK-NEXT:         _d_b[0] += _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_a--;
// CHECK-NEXT:     _d_b--;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_sum;
// CHECK-NEXT:         _d_a[0] += _r_d0;
// CHECK-NEXT:         _d_b[0] += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     --_d_b;
// CHECK-NEXT:     _d_a = _t1;
// CHECK-NEXT:     _d_b = _t0;
// CHECK-NEXT:     _d_b[2] += _d_sum;
// CHECK-NEXT: }

double newAndDeletePointer(double i, double j) {
  double *p = new double(i);
  double *q = new double(j);
  double *r = new double[2];
  r[0] = i + j;
  r[1] = i*j;
  double sum = *p + *q + r[0] + r[1];
  delete p;
  delete q;
  delete [] r;
  return sum;
}

// CHECK: void newAndDeletePointer_grad(double i, double j, double *_d_i, double *_d_j) {
// CHECK-NEXT:     double *_d_p = new double(0.);
// CHECK-NEXT:     double *p = new double(i);
// CHECK-NEXT:     double *_d_q = new double(0.);
// CHECK-NEXT:     double *q = new double(j);
// CHECK-NEXT:     double *_d_r = new double [2](/*implicit*/(double{{[ ]?}}[2])0);
// CHECK-NEXT:     double *r = new double [2];
// CHECK-NEXT:     r[0] = i + j;
// CHECK-NEXT:     r[1] = i * j;
// CHECK-NEXT:     double _d_sum = 0.;
// CHECK-NEXT:     double sum = *p + *q + r[0] + r[1];
// CHECK-NEXT:     _d_sum += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_p += _d_sum;
// CHECK-NEXT:         *_d_q += _d_sum;
// CHECK-NEXT:         _d_r[0] += _d_sum;
// CHECK-NEXT:         _d_r[1] += _d_sum;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d1 = _d_r[1];
// CHECK-NEXT:         _d_r[1] = 0.;
// CHECK-NEXT:         *_d_i += _r_d1 * j;
// CHECK-NEXT:         *_d_j += i * _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_r[0];
// CHECK-NEXT:         _d_r[0] = 0.;
// CHECK-NEXT:         *_d_i += _r_d0;
// CHECK-NEXT:         *_d_j += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_j += *_d_q;
// CHECK-NEXT:     *_d_i += *_d_p;
// CHECK-NEXT:     delete p;
// CHECK-NEXT:     delete _d_p;
// CHECK-NEXT:     delete q;
// CHECK-NEXT:     delete _d_q;
// CHECK-NEXT:     delete [] r;
// CHECK-NEXT:     delete [] _d_r;
// CHECK-NEXT: }

double condNewPointer(double x, int n) {
  double* p = n > 0 ? new double[n]() : nullptr;
  p[0] = x * x;
  double r = p[0];
  delete[] p;
  return r;
}

// CHECK: void condNewPointer_grad_0(double x, int n, double *_d_x) {
// CHECK-NEXT:     int _d_n = 0;
// CHECK-NEXT:     double *_d_p = n > 0 ? new double [n](/*implicit*/(double{{[ ]?}}[])0) : nullptr;
// CHECK-NEXT:     double *p = n > 0 ? new double [n](/*implicit*/(double{{[ ]?}}[])0) : nullptr;
// CHECK-NEXT:     p[0] = x * x;
// CHECK-NEXT:     double _d_r = 0.;
// CHECK-NEXT:     double r = p[0];
// CHECK-NEXT:     _d_r += 1;
// CHECK-NEXT:     _d_p[0] += _d_r;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_p[0];
// CHECK-NEXT:         _d_p[0] = 0.;
// CHECK-NEXT:         *_d_x += _r_d0 * x;
// CHECK-NEXT:         *_d_x += x * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     delete [] p;
// CHECK-NEXT:     delete [] _d_p;
// CHECK-NEXT: }

double placementNewPointer(double x) {
  double buf[1] = {x};
  double* p = buf;
  new (p++) double(buf[0] * x);
  return buf[0] * x;
}

// CHECK: void placementNewPointer_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_buf[1] = {0};
// CHECK-NEXT:     double buf[1] = {x};
// CHECK-NEXT:     double *_d_p = _d_buf;
// CHECK-NEXT:     double *p = buf;
// CHECK-NEXT:     _d_p++;
// CHECK-NEXT:     double *_t0 = p++;
// CHECK-NEXT:     double _t1 = *(double *)_t0;
// CHECK-NEXT:     new (_t0) double(buf[0] * x);
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_buf[0] += 1 * x;
// CHECK-NEXT:         *_d_x += buf[0] * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *(double *)_t0 = _t1;
// CHECK-NEXT:         double _r_d0 = *(double *)(_d_p - 1);
// CHECK-NEXT:         *(double *)(_d_p - 1) = 0.;
// CHECK-NEXT:         _d_buf[0] += _r_d0 * x;
// CHECK-NEXT:         *_d_x += buf[0] * _r_d0;
// CHECK-NEXT:         _d_p--;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += _d_buf[0];
// CHECK-NEXT: }

double placementNewSteppedPointer(double x) {
  double buf[2] = {x, 0.};
  double* p = buf;
  new (++p) double(buf[0] * x);
  return buf[1] * x;
}

// CHECK: void placementNewSteppedPointer_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_buf[2] = {0};
// CHECK-NEXT:     double buf[2] = {x, 0.};
// CHECK-NEXT:     double *_d_p = _d_buf;
// CHECK-NEXT:     double *p = buf;
// CHECK-NEXT:     ++_d_p;
// CHECK-NEXT:     double *_t0 = ++p;
// CHECK-NEXT:     double _t1 = *(double *)_t0;
// CHECK-NEXT:     new (_t0) double(buf[0] * x);
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_buf[1] += 1 * x;
// CHECK-NEXT:         *_d_x += buf[1] * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *(double *)_t0 = _t1;
// CHECK-NEXT:         double _r_d0 = *(double *)_d_p;
// CHECK-NEXT:         *(double *)_d_p = 0.;
// CHECK-NEXT:         _d_buf[0] += _r_d0 * x;
// CHECK-NEXT:         *_d_x += buf[0] * _r_d0;
// CHECK-NEXT:         --_d_p;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += _d_buf[0];
// CHECK-NEXT: }

// The reverse sweep puts back the null p held before it was assigned, and
// the delete runs after the sweep: it deletes the value p was deleted with.
double assignedNewPointer(double x) {
  double* p = nullptr;
  p = new double[2]();
  p[0] = x * x;
  double r = p[0];
  delete[] p;
  return r;
}

// CHECK: void assignedNewPointer_grad(double x, double *_d_x) {
// CHECK-NEXT:     double *_d_p = nullptr;
// CHECK-NEXT:     double *p = nullptr;
// CHECK-NEXT:     double *_t0 = _d_p;
// CHECK-NEXT:     _d_p = new double [2](/*implicit*/(double{{[ ]?}}[2])0);
// CHECK-NEXT:     p = new double [2](/*implicit*/(double{{[ ]?}}[2])0);
// CHECK-NEXT:     p[0] = x * x;
// CHECK-NEXT:     double _d_r = 0.;
// CHECK-NEXT:     double r = p[0];
// CHECK-NEXT:     double *_t1 = p;
// CHECK-NEXT:     double *_t2 = _d_p;
// CHECK-NEXT:     _d_r += 1;
// CHECK-NEXT:     _d_p[0] += _d_r;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = _d_p[0];
// CHECK-NEXT:         _d_p[0] = 0.;
// CHECK-NEXT:         *_d_x += _r_d0 * x;
// CHECK-NEXT:         *_d_x += x * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_p = _t0;
// CHECK-NEXT:     delete [] _t1;
// CHECK-NEXT:     delete [] _t2;
// CHECK-NEXT: }

double condPointerToPointer(double x, int c) {
  double y = 0;
  double* p = &y;
  double* q = &y;
  double** r = c ? &p : &q;
  **r = x * x;
  return y;
}

// CHECK: void condPointerToPointer_grad_0(double x, int c, double *_d_x) {
// CHECK-NEXT:     int _d_c = 0;
// CHECK-NEXT:     double _d_y = 0.;
// CHECK-NEXT:     double y = 0;
// CHECK-NEXT:     double *_d_p = &_d_y;
// CHECK-NEXT:     double *p = &y;
// CHECK-NEXT:     double *_d_q = &_d_y;
// CHECK-NEXT:     double *q = &y;
// CHECK-NEXT:     double **_d_r = c ? &_d_p : &_d_q;
// CHECK-NEXT:     double **r = c ? &p : &q;
// CHECK-NEXT:     **r = x * x;
// CHECK-NEXT:     _d_y += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         double _r_d0 = **_d_r;
// CHECK-NEXT:         **_d_r = 0.;
// CHECK-NEXT:         *_d_x += _r_d0 * x;
// CHECK-NEXT:         *_d_x += x * _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT: }

struct T {
  double x;
  int y;
};

double structPointer (double x) {
  T* t = new T{x};
  double res = t->x;
  delete t;
  return res;
}

// CHECK: void structPointer_grad(double x, double *_d_x) {
// CHECK-NEXT:     T *_d_t = new T({0., /*implicit*/(int)0});
// CHECK-NEXT:     T *t = new T({x, /*implicit*/(int)0});
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = t->x;
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     _d_t->x += _d_res;
// CHECK-NEXT:     *_d_x += (*_d_t).x;
// CHECK-NEXT:     delete t;
// CHECK-NEXT:     delete _d_t;
// CHECK-NEXT: }

double cStyleMemoryAlloc(double x, size_t n) {
  T* t = (T*)malloc(sizeof(T) * n);
  memset(t, 0, n * sizeof(T));
  t->x = x;
  double* p = (double*)calloc(1, sizeof(double));
  *p = x;
  double res = t->x + *p;
  p = (double*)realloc(p, 2*sizeof(double));
  p[1] = 2*x;
  res += p[1];
  free(p);
  free(t);
  return res;
}

// CHECK: void cStyleMemoryAlloc_grad_0(double x, size_t n, double *_d_x) {
// CHECK-NEXT:     size_t _d_n = {{0U|0UL|0ULL}};
// CHECK-NEXT:     T *_d_t = (T *)malloc(sizeof(T) * n);
// CHECK-NEXT:     memset(_d_t, 0, sizeof(T) * n);
// CHECK-NEXT:     T *t = (T *)malloc(sizeof(T) * n);
// CHECK-NEXT:     memset(_d_t, 0, n * sizeof(T));
// CHECK-NEXT:     memset(t, 0, n * sizeof(T));
// CHECK-NEXT:     double _t0 = t->x;
// CHECK-NEXT:     t->x = x;
// CHECK-NEXT:     double *_d_p = (double *)calloc(1, sizeof(double));
// CHECK-NEXT:     {{__size_t|size_t|unsigned long long|unsigned long|unsigned int}} _p_size0 = 1 * sizeof(double);
// CHECK-NEXT:     double *p = (double *)calloc(1, sizeof(double));
// CHECK-NEXT:     double _t1 = *p;
// CHECK-NEXT:     *p = x;
// CHECK-NEXT:     double _d_res = 0.;
// CHECK-NEXT:     double res = t->x + *p;
// CHECK-NEXT:     {{__size_t|size_t|unsigned long long|unsigned long|unsigned int}} _t2 = _p_size0;
// CHECK-NEXT:     {{__size_t|size_t|unsigned long long|unsigned long|unsigned int}} _t3 = 2 * sizeof(double);
// CHECK-NEXT:     _p_size0 = _t3;
// CHECK-NEXT:     _d_p = (double *)realloc(_d_p, 2 * sizeof(double));
// CHECK-NEXT:     memset(_d_p, 0, 2 * sizeof(double));
// CHECK-NEXT:     p = (double *)realloc(p, 2 * sizeof(double));
// CHECK-NEXT:     double _t4 = p[1];
// CHECK-NEXT:     p[1] = 2 * x;
// CHECK-NEXT:     double _t5 = res;
// CHECK-NEXT:     res += p[1];
// CHECK-NEXT:     _d_res += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         res = _t5;
// CHECK-NEXT:         double _r_d3 = _d_res;
// CHECK-NEXT:         _d_p[1] += _r_d3;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         p[1] = _t4;
// CHECK-NEXT:         double _r_d2 = _d_p[1];
// CHECK-NEXT:         _d_p[1] = 0.;
// CHECK-NEXT:         *_d_x += 2 * _r_d2;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         p = (double *)clad::reverse_realloc(p, _t2, _t3, false);
// CHECK-NEXT:         _d_p = (double *)clad::reverse_realloc(_d_p, _t2, _t3, true);
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_t->x += _d_res;
// CHECK-NEXT:         *_d_p += _d_res;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *p = _t1;
// CHECK-NEXT:         double _r_d1 = *_d_p;
// CHECK-NEXT:         *_d_p = 0.;
// CHECK-NEXT:         *_d_x += _r_d1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         t->x = _t0;
// CHECK-NEXT:         double _r_d0 = _d_t->x;
// CHECK-NEXT:         _d_t->x = 0.;
// CHECK-NEXT:         *_d_x += _r_d0;
// CHECK-NEXT:     }
// CHECK-NEXT:     free(p);
// CHECK-NEXT:     free(_d_p);
// CHECK-NEXT:     free(t);
// CHECK-NEXT:     free(_d_t);
// CHECK-NEXT: }

double* ptrValFn (double* x, int n) {
  x += n;
  return x;
}

// CHECK: clad::ValueAndAdjoint<double *, double *> ptrValFn_reverse_forw(double *x, int n, double *_d_x, int _d_n, clad::restore_tracker &_tracker0) {
// CHECK-NEXT:     _d_x += n;
// CHECK-NEXT:     x += n;
// CHECK-NEXT:     return {x, _d_x};
// CHECK-NEXT: }

// CHECK: void ptrValFn_pullback(double *x, int n, double *_d_x, int *_d_n) {
// CHECK-NEXT:     double *_t0 = _d_x;
// CHECK-NEXT:     _d_x += n;
// CHECK-NEXT:     x += n;
// CHECK-NEXT:     _d_x = _t0;
// CHECK-NEXT: }

double nestedPtrFn (double x, double y) {
  double arr[] = {x, y}; 
  double* z = ptrValFn(arr, 1);
  return *z;
}

// CHECK: void nestedPtrFn_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     clad::restore_tracker _tracker0 = {};
// CHECK-NEXT:     double _d_arr[2] = {0};
// CHECK-NEXT:     double arr[2] = {x, y};
// CHECK-NEXT:     _tracker0.clear();
// CHECK-NEXT:     clad::ValueAndAdjoint<double *, double *> _t0 = ptrValFn_reverse_forw(arr, 1, _d_arr, 0, _tracker0);
// CHECK-NEXT:     double *_d_z = _t0.adjoint;
// CHECK-NEXT:     double *z = _t0.value;
// CHECK-NEXT:     *_d_z += 1;
// CHECK-NEXT:     {
// CHECK-NEXT:         _tracker0.restore();
// CHECK-NEXT:         int _r0 = 0;
// CHECK-NEXT:         ptrValFn_pullback(arr, 1, _d_arr, &_r0);
// CHECK-NEXT:         _tracker0.restore();
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[0];
// CHECK-NEXT:         *_d_y += _d_arr[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

double listInitPtrFn (double x, double y) {
  double* ptr{&x};
  *ptr += y;
  return *ptr;
}

// CHECK:  void listInitPtrFn_grad(double x, double y, double *_d_x, double *_d_y) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:      double *_d_ptr{_d_x};
// CHECK-NEXT:      double *ptr{&x};
// CHECK-NEXT:      *ptr += y;
// CHECK-NEXT:      *_d_ptr += 1;
// CHECK-NEXT:      {
// CHECK-NEXT:          double _r_d0 = *_d_ptr;
// CHECK-NEXT:          *_d_y += _r_d0;
// CHECK-NEXT:      }
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT:  }

struct Node {
  Node* prev = nullptr;
  double value = 1;
};

double nestedStruct(double x) {
  Node node;
  node.value = x;
  Node new_node;
  new_node.prev = &node;
  return new_node.prev->value;
}

// CHECK:  void nestedStruct_grad(double x, double *_d_x) {
// CHECK-NEXT:      Node _d_node = {nullptr, 0.};
// CHECK-NEXT:      Node node;
// CHECK-NEXT:      node.value = x;
// CHECK-NEXT:      Node _d_new_node = {nullptr, 0.};
// CHECK-NEXT:      Node new_node;
// CHECK-NEXT:      Node *_t0 = _d_new_node.prev;
// CHECK-NEXT:      _d_new_node.prev = &_d_node;
// CHECK-NEXT:      new_node.prev = &node;
// CHECK-NEXT:      _d_new_node.prev->value += 1;
// CHECK-NEXT:      _d_new_node.prev = _t0;
// CHECK-NEXT:      {
// CHECK-NEXT:          double _r_d0 = _d_node.value;
// CHECK-NEXT:          _d_node.value = 0.;
// CHECK-NEXT:          *_d_x += _r_d0;
// CHECK-NEXT:      }
// CHECK-NEXT:  }

struct StructWithPtr {
  double* ptr;
};
double pointerAliasing(double x) {
  StructWithPtr s{&x};
  return s.ptr[0] * 3.0; 
}


// A parameter named like the adjoint of another: the reverse_forw names that
// adjoint _d_x0, as the pullback does.
void scaleBy(double* x, double _d_x) { x[0] *= _d_x; }
double callScale(double a, double k) {
  double v[1] = {a};
  scaleBy(v, k);
  return v[0] * v[0];
}

double constPtrTable(const double* a) {
  const double* ptrs[2] = {a, a + 1};
  const double* p = ptrs[1];
  return *ptrs[0] * *p;
}

double constPtrTableVLA(const double* a, int n) {
  #pragma clang diagnostic push
  #pragma clang diagnostic ignored "-Wunknown-warning-option"
  #pragma clang diagnostic ignored "-Wvla-cxx-extension"
  const double* ptrs[n];
  #pragma clang diagnostic pop
  ptrs[0] = a;
  ptrs[1] = a + 1;
  const double* p = ptrs[1];
  return *ptrs[0] * *p;
}

#define NON_MEM_FN_TEST(var)\
res[0]=0;\
var.execute(5,res);\
printf("%.2f\n", res[0]);

// std::addressof and __builtin_addressof take the address of their argument,
// and are differentiated as `&` is.
double viaBuiltinAddressof(double x) {
  double* p = __builtin_addressof(x);
  return *p * 3;
}

// What std::addressof is for: a type whose operator& does not give its
// address. Neither the derivative nor its adjoint calls it.
struct Box {
  double v;
  Box* operator&() { return nullptr; }
  const Box* operator&() const { return nullptr; }
};
double viaAddressofOfBox(double x) {
  Box b{x};
  Box* p = std::addressof(b);
  return p->v * p->v;
}

int main() {
  auto nonMemFnPtr = &nonMemFn;
  auto nonMemFnPtrToPtr = &nonMemFnPtr;
  auto nonMemFnPtrToPtrToPtr = &nonMemFnPtrToPtr;
  auto nonMemFnIndirectPtr = nonMemFnPtr;
  auto nonMemFnIndirectIndirectPtr = nonMemFnIndirectPtr;

  double res[2];

  auto d_nonMemFn = clad::gradient(nonMemFn, "i");
  auto d_nonMemFnPar = clad::gradient((nonMemFn), "i");
  auto d_nonMemFnPtr = clad::gradient(nonMemFnPtr, "i");
  auto d_nonMemFnPtrToPtr = clad::gradient(*nonMemFnPtrToPtr, "i");
  auto d_nonMemFnPtrToPtrPar = clad::gradient((*(nonMemFnPtrToPtr)), "i");
  auto d_nonMemFnPtrToPtr_1 = clad::gradient(**&nonMemFnPtrToPtr, "i");
  auto d_nonMemFnPtrToPtr_1Par = clad::gradient(**(&nonMemFnPtrToPtr), "i");
  auto d_nonMemFnPtrToPtr_1ParPar = clad::gradient(*(*(&nonMemFnPtrToPtr)), "i");
  auto d_nonMemFnPtrToPtrToPtr = clad::gradient(**nonMemFnPtrToPtrToPtr, "i");
  auto d_nonMemFnPtrToPtrToPtr_1 = clad::gradient(***&nonMemFnPtrToPtrToPtr, "i");
  auto d_nonMemFnPtrToPtrToPtr_1Par = clad::gradient(***(&nonMemFnPtrToPtrToPtr), "i");
  auto d_nonMemFnPtrToPtrToPtr_1ParPar = clad::gradient(*(**(&nonMemFnPtrToPtrToPtr)), "i");
  auto d_nonMemFnPtrToPtrToPtr_1ParParPar = clad::gradient((*(**((&nonMemFnPtrToPtrToPtr)))), "i");
  auto d_nonMemFnIndirectPtr = clad::gradient(nonMemFnIndirectPtr, "i");
  auto d_nonMemFnIndirectIndirectPtr = clad::gradient(nonMemFnIndirectIndirectPtr, "i");
  auto d_nonMemFnStaticCast = clad::gradient(static_cast<decltype(&nonMemFn)>(nonMemFn), "i");
  auto d_nonMemFnReinterpretCast = clad::gradient(reinterpret_cast<decltype(&nonMemFn)>(nonMemFn), "i");
  auto d_nonMemFnCStyleCast = clad::gradient((decltype(&nonMemFn))(nonMemFn), "i");


  NON_MEM_FN_TEST(d_nonMemFn); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPar); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtr); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtr); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtrPar); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtr_1); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtr_1Par); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtr_1ParPar); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtrToPtr); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtrToPtr_1); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtrToPtr_1Par); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtrToPtr_1ParPar); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnPtrToPtrToPtr_1ParParPar); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnIndirectPtr); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnIndirectIndirectPtr); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnStaticCast); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnReinterpretCast); // CHECK-EXEC: 10.00

  NON_MEM_FN_TEST(d_nonMemFnCStyleCast); // CHECK-EXEC: 10.00

  // Pointer operation tests.
  auto d_minimalPointer = clad::gradient(minimalPointer, "x");
  NON_MEM_FN_TEST(d_minimalPointer); // CHECK-EXEC: 10.00

  auto d_arrayPointer = clad::gradient(arrayPointer, "arr");
  double arr[5] = {1, 2, 3, 4, 5};
  double d_arr[5] = {0, 0, 0, 0, 0};
  d_arrayPointer.execute(arr, d_arr);
  printf("%.2f %.2f %.2f %.2f %.2f\n", d_arr[0], d_arr[1], d_arr[2], d_arr[3], d_arr[4]); // CHECK-EXEC: 5.00 1.00 2.00 4.00 3.00

  auto d_pointerParam = clad::gradient(pointerParam, "arr");
  d_arr[0] = d_arr[1] = d_arr[2] = d_arr[3] = d_arr[4] = 0;
  d_pointerParam.execute(arr, 5, d_arr);
  printf("%.2f %.2f %.2f %.2f %.2f\n", d_arr[0], d_arr[1], d_arr[2], d_arr[3], d_arr[4]); // CHECK-EXEC: 0.00 1.00 2.00 3.00 4.00

  auto d_pointerMultipleParams = clad::gradient(pointerMultipleParams);
  double b_arr[5] = {1, 2, 3, 4, 5};
  double d_b_arr[5] = {0, 0, 0, 0, 0};
  d_arr[0] = d_arr[1] = d_arr[2] = d_arr[3] = d_arr[4] = 0;
  d_pointerMultipleParams.execute(arr, b_arr, d_arr, d_b_arr);
  printf("%.2f %.2f %.2f %.2f %.2f\n", d_arr[0], d_arr[1], d_arr[2], d_arr[3], d_arr[4]); // CHECK-EXEC: 2.00 4.00 2.00 0.00 0.00
  printf("%.2f %.2f %.2f %.2f %.2f\n", d_b_arr[0], d_b_arr[1], d_b_arr[2], d_b_arr[3], d_b_arr[4]); // CHECK-EXEC: 0.00 0.00 1.00 0.00 0.00

  auto d_newAndDeletePointer = clad::gradient(newAndDeletePointer);
  double d_i = 0, d_j = 0;
  d_newAndDeletePointer.execute(5, 7, &d_i, &d_j);
  printf("%.2f %.2f\n", d_i, d_j); // CHECK-EXEC: 9.00 7.00

  auto d_condNewPointer = clad::gradient(condNewPointer, "x");
  double d_x = 0;
  d_condNewPointer.execute(5, 2, &d_x);
  printf("%.2f\n", d_x); // CHECK-EXEC: 10.00

  auto d_placementNewPointer = clad::gradient(placementNewPointer);
  d_x = 0;
  d_placementNewPointer.execute(3, &d_x);
  printf("%.2f\n", d_x); // CHECK-EXEC: 27.00

  auto d_placementNewSteppedPointer =
      clad::gradient(placementNewSteppedPointer);
  d_x = 0;
  d_placementNewSteppedPointer.execute(3, &d_x);
  printf("%.2f\n", d_x); // CHECK-EXEC: 27.00

  auto d_assignedNewPointer = clad::gradient(assignedNewPointer);
  d_x = 0;
  d_assignedNewPointer.execute(5, &d_x);
  printf("%.2f\n", d_x); // CHECK-EXEC: 10.00

  auto d_condPointerToPointer = clad::gradient(condPointerToPointer, "x");
  d_x = 0;
  d_condPointerToPointer.execute(3, 1, &d_x);
  printf("%.2f\n", d_x); // CHECK-EXEC: 6.00

  auto d_structPointer = clad::gradient(structPointer);
  d_x = 0;
  d_structPointer.execute(5, &d_x);
  printf("%.2f\n", d_x); // CHECK-EXEC: 1.00

  auto d_cStyleMemoryAlloc = clad::gradient<clad::opts::disable_tbr, clad::opts::disable_va>(cStyleMemoryAlloc, "x");
  d_x = 0;
  d_cStyleMemoryAlloc.execute(5, 7, &d_x);
  printf("%.2f\n", d_x); // CHECK-EXEC: 4.00

  auto d_nestedPtrFn = clad::gradient(nestedPtrFn);
  d_i = 0; d_j = 0;
  d_nestedPtrFn.execute(5, 7, &d_i, &d_j);
  printf("%.2f %.2f\n", d_i, d_j); // CHECK-EXEC: 0.00 1.00

  auto d_listInitPtrFn = clad::gradient(listInitPtrFn);
  d_i = 0; d_j = 0;
  d_listInitPtrFn.execute(5, 7, &d_i, &d_j);
  printf("%.2f %.2f\n", d_i, d_j); // CHECK-EXEC: 1.00 1.00

  auto d_nestedStruct = clad::gradient(nestedStruct);
  NON_MEM_FN_TEST(d_nestedStruct); // CHECK-EXEC: 1.00

  auto d_ptrAliasing = clad::gradient(pointerAliasing);
  double d_x_1750 = 0;
  d_ptrAliasing.execute(5.0, &d_x_1750);
  printf("%.2f\n", d_x_1750); // CHECK-EXEC: 3.00

  auto d_parenthesizedMember = clad::gradient(parenthesizedMember);
  double d_parenthesized_x = 0;
  d_parenthesizedMember.execute(2, &d_parenthesized_x);
  printf("%.2f\n", d_parenthesized_x); // CHECK-EXEC: 4.00

  // (a k)^2: {2 a k^2, 2 a^2 k}
  double d_a = 0, d_k = 0;
  clad::gradient(callScale).execute(2, 3, &d_a, &d_k);
  printf("%.2f %.2f\n", d_a, d_k); // CHECK-EXEC: 36.00 24.00

  double table[2] = {2, 3}, d_table[2] = {0, 0};
  clad::gradient(constPtrTable).execute(table, d_table);
  printf("%.2f %.2f\n", d_table[0], d_table[1]); // CHECK-EXEC: 3.00 2.00

  d_table[0] = d_table[1] = 0;
  clad::gradient(constPtrTableVLA, "a").execute(table, 2, d_table);
  printf("%.2f %.2f\n", d_table[0], d_table[1]); // CHECK-EXEC: 3.00 2.00

  double d_bao = 0, d_box = 0;
  clad::gradient(viaBuiltinAddressof).execute(3, &d_bao);
  clad::gradient(viaAddressofOfBox).execute(3, &d_box);
  printf("%.2f %.2f\n", d_bao, d_box); // CHECK-EXEC: 3.00 6.00

  auto d_steppedMember = clad::gradient(steppedMember);
  double d_stepped_x = 0;
  d_steppedMember.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedMemberDecrement = clad::gradient(steppedMemberDecrement);
  d_stepped_x = 0;
  d_steppedMemberDecrement.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedPointer = clad::gradient(steppedPointer);
  d_stepped_x = 0;
  d_steppedPointer.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedMemberTwice = clad::gradient(steppedMemberTwice);
  d_stepped_x = 0;
  d_steppedMemberTwice.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedSubscript = clad::gradient(steppedSubscript);
  d_stepped_x = 0;
  d_steppedSubscript.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedPreSubscript = clad::gradient(steppedPreSubscript);
  d_stepped_x = 0;
  d_steppedPreSubscript.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedPostDeref = clad::gradient(steppedPostDeref);
  d_stepped_x = 0;
  d_steppedPostDeref.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedPostDecrement = clad::gradient(steppedPostDecrement);
  d_stepped_x = 0;
  d_steppedPostDecrement.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedPostCopy = clad::gradient(steppedPostCopy);
  d_stepped_x = 0;
  d_steppedPostCopy.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedPostCall = clad::gradient(steppedPostCall);
  d_stepped_x = 0;
  d_steppedPostCall.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 12.00

  auto d_steppedInLoop = clad::gradient(steppedInLoop);
  d_stepped_x = 0;
  d_steppedInLoop.execute(2, &d_stepped_x);
  printf("%.2f\n", d_stepped_x); // CHECK-EXEC: 24.00
}

// CHECK: void parenthesizedMember_grad(double x, double *_d_x) {
// CHECK-NEXT:     ParenthesizedMember _d_s = {0.};
// CHECK-NEXT:     ParenthesizedMember s{x};
// CHECK-NEXT:     ParenthesizedMember *_d_p = &_d_s;
// CHECK-NEXT:     ParenthesizedMember *p = &s;
// CHECK-NEXT:     {
// CHECK-NEXT:         (*_d_p).x += 1 * x;
// CHECK-NEXT:         *_d_x += (*p).x * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += _d_s.x;
// CHECK-NEXT: }

// CHECK: void scaleBy_reverse_forw(double *x, double _d_x, double *_d_x0, double _d__d_x, clad::restore_tracker &_tracker0) {

// CHECK: void constPtrTable_grad(const double *a, double *_d_a) {
// CHECK-NEXT:     double *_d_ptrs[2] = {_d_a, _d_a + 1};
// CHECK-NEXT:     const double *ptrs[2] = {a, a + 1};
// CHECK-NEXT:     double *_d_p = _d_ptrs[1];
// CHECK-NEXT:     const double *p = ptrs[1];
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_ptrs[0] += 1 * *p;
// CHECK-NEXT:         *_d_p += *ptrs[0] * 1;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void constPtrTableVLA_grad_0(const double *a, int n, double *_d_a) {
// CHECK-NEXT:     int _d_n = 0;
// CHECK-NEXT:     const double *ptrs[n];
// CHECK-NEXT:     double *_d_ptrs[n];
// CHECK-NEXT:     clad::zero_init(_d_ptrs, n);
// CHECK-NEXT:     double *_t0 = _d_ptrs[0];
// CHECK-NEXT:     _d_ptrs[0] = _d_a;
// CHECK-NEXT:     ptrs[0] = a;
// CHECK-NEXT:     double *_t1 = _d_ptrs[1];
// CHECK-NEXT:     _d_ptrs[1] = _d_a + 1;
// CHECK-NEXT:     ptrs[1] = a + 1;
// CHECK-NEXT:     double *_d_p = _d_ptrs[1];
// CHECK-NEXT:     const double *p = ptrs[1];
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_ptrs[0] += 1 * *p;
// CHECK-NEXT:         *_d_p += *ptrs[0] * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_ptrs[1] = _t1;
// CHECK-NEXT:     _d_ptrs[0] = _t0;
// CHECK-NEXT: }

// CHECK: void viaBuiltinAddressof_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_x0 = *_d_x;
// CHECK-NEXT:     *_d_x = 0.;
// CHECK-NEXT:     double *_d_p = clad_addressof(*_d_x);
// CHECK-NEXT:     double *p = __builtin_addressof(x);
// CHECK-NEXT:     *_d_p += 1 * 3;
// CHECK-NEXT:     *_d_x += _d_x0;
// CHECK-NEXT: }

// CHECK: void viaAddressofOfBox_grad(double x, double *_d_x) {
// CHECK-NEXT:     Box _d_b = {0.};
// CHECK-NEXT:     Box b{x};
// CHECK-NEXT:     Box *_d_p = clad_addressof(_d_b);
// CHECK-NEXT:     Box *p = std::addressof(b);
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_p->v += 1 * p->v;
// CHECK-NEXT:         _d_p->v += p->v * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     *_d_x += _d_b.v;
// CHECK-NEXT: }

// CHECK: void steppedMember_grad(double x, double *_d_x) {
// CHECK-NEXT:     PointerMember _d_arr{{.*}};
// CHECK-NEXT:     PointerMember arr{{.*}};
// CHECK-NEXT:     PointerMember *_d_p = _d_arr;
// CHECK-NEXT:     PointerMember *p = arr;
// CHECK-NEXT:     ++_d_p;
// CHECK-NEXT:     double _t0 = (++p)->x;
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_p->x += 1 * x;
// CHECK-NEXT:         --_d_p;
// CHECK-NEXT:         *_d_x += _t0 * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[1].x * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[1].x;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void steppedMemberDecrement_grad(double x, double *_d_x) {
// CHECK-NEXT:     PointerMember _d_arr{{.*}};
// CHECK-NEXT:     PointerMember arr{{.*}};
// CHECK-NEXT:     PointerMember *_d_p = _d_arr + 1;
// CHECK-NEXT:     PointerMember *p = arr + 1;
// CHECK-NEXT:     --_d_p;
// CHECK-NEXT:     double _t0 = (--p)->x;
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_p->x += 1 * x;
// CHECK-NEXT:         ++_d_p;
// CHECK-NEXT:         *_d_x += _t0 * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[0].x * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[0].x;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void steppedPointer_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_arr[2] = {0};
// CHECK-NEXT:     double arr[2] = {0., x * x};
// CHECK-NEXT:     double *_d_p = _d_arr;
// CHECK-NEXT:     double *p = arr;
// CHECK-NEXT:     ++_d_p;
// CHECK-NEXT:     double _t0 = *++p;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_p += 1 * x;
// CHECK-NEXT:         --_d_p;
// CHECK-NEXT:         *_d_x += _t0 * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void steppedMemberTwice_grad(double x, double *_d_x) {
// CHECK-NEXT:     PointerMember _d_arr{{.*}};
// CHECK-NEXT:     PointerMember arr{{.*}};
// CHECK-NEXT:     PointerMember *_d_p = _d_arr;
// CHECK-NEXT:     PointerMember *p = arr;
// CHECK-NEXT:     ++_d_p;
// CHECK-NEXT:     ++p;
// CHECK-NEXT:     ++_d_p;
// CHECK-NEXT:     double _t0 = (++p)->x;
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_p->x += 1 * x;
// CHECK-NEXT:         --_d_p;
// CHECK-NEXT:         *_d_x += _t0 * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     --_d_p;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[2].x * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[2].x;
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void steppedSubscript_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_arr[2] = {0};
// CHECK-NEXT:     double arr[2] = {0., x * x};
// CHECK-NEXT:     double *_d_p = _d_arr;
// CHECK-NEXT:     double *p = arr;
// CHECK-NEXT:     _d_p++;
// CHECK-NEXT:     double _t0 = p++[1];
// CHECK-NEXT:     {
// CHECK-NEXT:         (_d_p - 1)[1] += 1 * x;
// CHECK-NEXT:         _d_p--;
// CHECK-NEXT:         *_d_x += _t0 * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void steppedPreSubscript_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_arr[2] = {0};
// CHECK-NEXT:     double arr[2] = {0., x * x};
// CHECK-NEXT:     double *_d_p = _d_arr;
// CHECK-NEXT:     double *p = arr;
// CHECK-NEXT:     ++_d_p;
// CHECK-NEXT:     double _t0 = (++p)[0];
// CHECK-NEXT:     {
// CHECK-NEXT:         _d_p[0] += 1 * x;
// CHECK-NEXT:         --_d_p;
// CHECK-NEXT:         *_d_x += _t0 * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void steppedPostDeref_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_arr[2] = {0};
// CHECK-NEXT:     double arr[2] = {x * x, 0.};
// CHECK-NEXT:     double *_d_p = _d_arr;
// CHECK-NEXT:     double *p = arr;
// CHECK-NEXT:     _d_p++;
// CHECK-NEXT:     double _t0 = *p++;
// CHECK-NEXT:     {
// CHECK-NEXT:         *(_d_p - 1) += 1 * x;
// CHECK-NEXT:         _d_p--;
// CHECK-NEXT:         *_d_x += _t0 * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[0] * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[0];
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void steppedPostDecrement_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_arr[2] = {0};
// CHECK-NEXT:     double arr[2] = {0., x * x};
// CHECK-NEXT:     double *_d_p = _d_arr + 1;
// CHECK-NEXT:     double *p = arr + 1;
// CHECK-NEXT:     _d_p--;
// CHECK-NEXT:     double _t0 = *p--;
// CHECK-NEXT:     {
// CHECK-NEXT:         *(_d_p + 1) += 1 * x;
// CHECK-NEXT:         _d_p++;
// CHECK-NEXT:         *_d_x += _t0 * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[1];
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void steppedPostCopy_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_arr[2] = {0};
// CHECK-NEXT:     double arr[2] = {x * x, 0.};
// CHECK-NEXT:     double *_d_p = _d_arr;
// CHECK-NEXT:     double *p = arr;
// CHECK-NEXT:     _d_p++;
// CHECK-NEXT:     double *_d_q = (_d_p - 1);
// CHECK-NEXT:     double *q = p++;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_q += 1 * x;
// CHECK-NEXT:         *_d_x += *q * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_p--;
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[0] * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[0];
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: inline void readStepped_pullback(const double *r, double _d_y, double *_d_r) {
// CHECK-NEXT:     *_d_r += _d_y;
// CHECK-NEXT: }

// CHECK: void steppedPostCall_grad(double x, double *_d_x) {
// CHECK-NEXT:     double _d_arr[2] = {0};
// CHECK-NEXT:     double arr[2] = {x * x, 0.};
// CHECK-NEXT:     double *_d_p = _d_arr;
// CHECK-NEXT:     double *p = arr;
// CHECK-NEXT:     _d_p++;
// CHECK-NEXT:     double *_t0 = p++;
// CHECK-NEXT:     double _t1 = readStepped(_t0);
// CHECK-NEXT:     {
// CHECK-NEXT:         readStepped_pullback(_t0, 1 * x, (_d_p - 1));
// CHECK-NEXT:         p--;
// CHECK-NEXT:         _d_p--;
// CHECK-NEXT:         *_d_x += _t1 * 1;
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[0] * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[0];
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: void steppedInLoop_grad(double x, double *_d_x) {
// CHECK-NEXT:     int _d_i = 0;
// CHECK-NEXT:     int i = 0;
// CHECK-NEXT:     double *_t1[3];
// CHECK-NEXT:     double *_d_q = nullptr;
// CHECK-NEXT:     double *q = nullptr;
// CHECK-NEXT:     double _t2[3];
// CHECK-NEXT:     double _d_arr[3] = {0};
// CHECK-NEXT:     double arr[3] = {x, x * x, 2 * x};
// CHECK-NEXT:     double _d_s = 0.;
// CHECK-NEXT:     double s = 0;
// CHECK-NEXT:     unsigned int _t0;
// CHECK-NEXT:     for (i = 0; i < 3; ++i) {
// CHECK-NEXT:         _t1[i] = _d_q;
// CHECK-NEXT:         _d_q = _d_arr + i;
// CHECK-NEXT:         q = arr + i;
// CHECK-NEXT:         _d_q++;
// CHECK-NEXT:         _t2[i] = *q++;
// CHECK-NEXT:         s += _t2[i] * x;
// CHECK-NEXT:     }
// CHECK-NEXT:     _d_s += 1;
// CHECK-NEXT:     for (_t0 = 3U; _t0; _t0--) {
// CHECK-NEXT:         --i;
// CHECK-NEXT:         {
// CHECK-NEXT:             double _r_d0 = _d_s;
// CHECK-NEXT:             *(_d_q - 1) += _r_d0 * x;
// CHECK-NEXT:             _d_q--;
// CHECK-NEXT:             *_d_x += _t2[i] * _r_d0;
// CHECK-NEXT:         }
// CHECK-NEXT:         _d_q = _t1[i];
// CHECK-NEXT:     }
// CHECK-NEXT:     {
// CHECK-NEXT:         *_d_x += _d_arr[0];
// CHECK-NEXT:         *_d_x += _d_arr[1] * x;
// CHECK-NEXT:         *_d_x += x * _d_arr[1];
// CHECK-NEXT:         *_d_x += 2 * _d_arr[2];
// CHECK-NEXT:     }
// CHECK-NEXT: }
