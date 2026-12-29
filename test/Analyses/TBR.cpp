// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s -I%S/../../include -oTBR.out | %filecheck %s
// RUN: ./TBR.out | %filecheck_exec %s
// RUN: %cladclang %s -I%S/../../include -oTBR.out
// RUN: ./TBR.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr \
// RUN:   -Xclang -plugin-arg-clad -Xclang -fenable-analysis=activity %s \
// RUN:   -I%S/../../include -oTBR.out
// RUN: ./TBR.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

double f1(double x) {
  double t = 1;
  for (int i = 0; i < 3; i++)
    t *= x;
  return t;
} // == x^3

//CHECK: void f1_grad(double x, double *_d_x) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _t1[3];
//CHECK-NEXT:     double _d_t = 0.;
//CHECK-NEXT:     double t = 1;
//CHECK-NEXT:     unsigned int _t0;
//CHECK-NEXT:     for (i = 0; i < 3; i++) {
//CHECK-NEXT:         _t1[i] = t;
//CHECK-NEXT:         t *= x;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_t += 1;
//CHECK-NEXT:     for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
//CHECK-NEXT:         i--;
//CHECK-NEXT:         t = _t1[i];
//CHECK-NEXT:         double _r_d0 = _d_t;
//CHECK-NEXT:         _d_t = 0.;
//CHECK-NEXT:         _d_t += _r_d0 * x;
//CHECK-NEXT:         *_d_x += t * _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double f2(double val) {
  double res = 0;
  for (int i=1; i<5; ++i) {
    if (i == 3)
      continue;
    res += i * val;
  }
  return res;
}

//CHECK: void f2_grad(double val, double *_d_val) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     clad::tape<bool> _cond0 = {};
//CHECK-NEXT:     clad::tape<unsigned {{int|long}}> _t1 = {};
//CHECK-NEXT:     double _d_res = 0.;
//CHECK-NEXT:     double res = 0;
//CHECK-NEXT:     unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:     for (i = 1; i < 5; ++i) {
//CHECK-NEXT:         _t0++;
//CHECK-NEXT:         {
//CHECK-NEXT:             clad::push(_cond0, i == 3);
//CHECK-NEXT:             if (clad::back(_cond0)) {
//CHECK-NEXT:                 clad::push(_t1, {{1U|1UL}});
//CHECK-NEXT:                 continue;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:         res += i * val;
//CHECK-NEXT:         clad::push(_t1, {{2U|2UL}});
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_res += 1;
//CHECK-NEXT:     for (; _t0; _t0--) {
//CHECK-NEXT:         --i;
//CHECK-NEXT:         switch (clad::pop(_t1)) {
//CHECK-NEXT:           case {{2U|2UL}}:
//CHECK-NEXT:             ;
//CHECK-NEXT:             {
//CHECK-NEXT:                 _d_i += _d_res * val;
//CHECK-NEXT:                 *_d_val += i * _d_res;
//CHECK-NEXT:             }
//CHECK-NEXT:             {
//CHECK-NEXT:                 if (clad::back(_cond0))
//CHECK-NEXT:                   case {{1U|1UL}}:
//CHECK-NEXT:                     ;
//CHECK-NEXT:                 clad::pop(_cond0);
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT: }

double f3(double x){
  double i = 1;
  double j = 0;
  double res = 0;
  res += i*x;
  if(j)
    j++;
  else if(i)
    res += i*x;
  else if(j)
    i++;
  return res;
}

//CHECK: void f3_grad(double x, double *_d_x) {
//CHECK-NEXT:     bool _cond0;
//CHECK-NEXT:     bool _cond1;
//CHECK-NEXT:     bool _cond2;
//CHECK-NEXT:     double _d_i = 0.;
//CHECK-NEXT:     double i = 1;
//CHECK-NEXT:     double _d_j = 0.;
//CHECK-NEXT:     double j = 0;
//CHECK-NEXT:     double _d_res = 0.;
//CHECK-NEXT:     double res = 0;
//CHECK-NEXT:     res += i * x;
//CHECK-NEXT:     {
//CHECK-NEXT:         _cond0 = j;
//CHECK-NEXT:         if (_cond0)
//CHECK-NEXT:             j++;
//CHECK-NEXT:         else {
//CHECK-NEXT:             _cond1 = i;
//CHECK-NEXT:             if (_cond1)
//CHECK-NEXT:                 res += i * x;
//CHECK-NEXT:             else {
//CHECK-NEXT:                 _cond2 = j;
//CHECK-NEXT:                 if (_cond2)
//CHECK-NEXT:                     i++;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_res += 1;
//CHECK-NEXT:     if (!_cond0)
//CHECK-NEXT:         if (_cond1) {
//CHECK-NEXT:             _d_i += _d_res * x;
//CHECK-NEXT:             *_d_x += i * _d_res;
//CHECK-NEXT:         } else if (_cond2)
//CHECK-NEXT:             i--;
//CHECK-NEXT:     {
//CHECK-NEXT:         _d_i += _d_res * x;
//CHECK-NEXT:         *_d_x += i * _d_res;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double f4(double x, double y) {
  double arr[4];
  double res = y;
  arr[0] = x;
  int i = 0;
  res *= arr[i];
  arr[0] = 0; // This test primarily checks if this arr[0] gets stored
  return res;
} // x * y

//CHECK: void f4_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_arr[4] = {0};
//CHECK-NEXT:     double arr[4];
//CHECK-NEXT:     double _d_res = 0.;
//CHECK-NEXT:     double res = y;
//CHECK-NEXT:     arr[0] = x;
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _t0 = res;
//CHECK-NEXT:     res *= arr[i];
//CHECK-NEXT:     double _t1 = arr[0];
//CHECK-NEXT:     arr[0] = 0;
//CHECK-NEXT:     _d_res += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         arr[0] = _t1;
//CHECK-NEXT:         double _r_d2 = _d_arr[0];
//CHECK-NEXT:         _d_arr[0] = 0.;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         res = _t0;
//CHECK-NEXT:         double _r_d1 = _d_res;
//CHECK-NEXT:         _d_res = 0.;
//CHECK-NEXT:         _d_res += _r_d1 * arr[i];
//CHECK-NEXT:         _d_arr[i] += res * _r_d1;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r_d0 = _d_arr[0];
//CHECK-NEXT:         _d_arr[0] = 0.;
//CHECK-NEXT:         *_d_x += _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_y += _d_res;
//CHECK-NEXT: }

double f5(double x, double y) {
  double& ref = x;
  double z = y * ref;
  x = z; // `x` should be stored because `ref` has been used
  ref -= y; // `ref` should not be stored because `x` has already been stored
  return ref; // x * y - y
}

//CHECK: void f5_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:     double &_d_ref = *_d_x;
//CHECK-NEXT:     double &ref = x;
//CHECK-NEXT:     double _d_z = 0.;
//CHECK-NEXT:     double z = y * ref;
//CHECK-NEXT:     double _t0 = x;
//CHECK-NEXT:     x = z;
//CHECK-NEXT:     ref -= y;
//CHECK-NEXT:     _d_ref += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r_d0 = _d_ref;
//CHECK-NEXT:         *_d_y += -_r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         _d_z += *_d_x;
//CHECK-NEXT:         *_d_x = 0.;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_y += _d_z * ref;
//CHECK-NEXT:         _d_ref += y * _d_z;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT: }

double f6(double x, double y) {
  double arr[4];
  arr[0] = y;
  x *= arr[0]; // arr[0] gets used
  int i = 0;
  arr[i] = 0; // tbr should make an asumption that arr[i] might be arr[0]
  return x; // x * y
}

//CHECK: void f6_grad(double x, double y, double *_d_x, double *_d_y) {
//CHECK-NEXT:     double _d_x0 = *_d_x;
//CHECK-NEXT:     *_d_x = 0.;
//CHECK-NEXT:     double _d_arr[4] = {0};
//CHECK-NEXT:     double arr[4];
//CHECK-NEXT:     arr[0] = y;
//CHECK-NEXT:     double _t0 = x;
//CHECK-NEXT:     x *= arr[0];
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _t1 = arr[i];
//CHECK-NEXT:     arr[i] = 0;
//CHECK-NEXT:     *_d_x += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         arr[i] = _t1;
//CHECK-NEXT:         double _r_d2 = _d_arr[i];
//CHECK-NEXT:         _d_arr[i] = 0.;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         x = _t0;
//CHECK-NEXT:         double _r_d1 = *_d_x;
//CHECK-NEXT:         *_d_x = 0.;
//CHECK-NEXT:         *_d_x += _r_d1 * arr[0];
//CHECK-NEXT:         _d_arr[0] += x * _r_d1;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r_d0 = _d_arr[0];
//CHECK-NEXT:         _d_arr[0] = 0.;
//CHECK-NEXT:         *_d_y += _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_x0;
//CHECK-NEXT: }


struct Buf { 
  double* p;
};

double f7(double x) {
  double s[2] = {0, 0};
  Buf b{s};
  b.p[0] = x * x;
  b.p[1] = 3 * x;
  return b.p[0] + b.p[1];
}

//CHECK: void f7_grad(double x, double *_d_x) {
//CHECK-NEXT:     double _d_s[2] = {0};
//CHECK-NEXT:     double s[2] = {0, 0};
//CHECK-NEXT:     Buf _d_b = {_d_s};
//CHECK-NEXT:     Buf b{s};
//CHECK-NEXT:     b.p[0] = x * x;
//CHECK-NEXT:     b.p[1] = 3 * x;
//CHECK-NEXT:     {
//CHECK-NEXT:         _d_b.p[0] += 1;
//CHECK-NEXT:         _d_b.p[1] += 1;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r_d1 = _d_b.p[1];
//CHECK-NEXT:         _d_b.p[1] = 0.;
//CHECK-NEXT:         *_d_x += 3 * _r_d1;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r_d0 = _d_b.p[0];
//CHECK-NEXT:         _d_b.p[0] = 0.;
//CHECK-NEXT:         *_d_x += _r_d0 * x;
//CHECK-NEXT:         *_d_x += x * _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT: }

struct Wrapper {
  double val;
  Wrapper(const double& v) : val(v) {}
};

double f8(double x) {
  double t = x;
  double s = t * t;
  Wrapper w(t); // `w` only reads `t`
  s += w.val;
  t = 5; // `t` should be stored because `t * t` uses it
  return s; // x^2 + x
}

//CHECK: void f8_grad(double x, double *_d_x) {
//CHECK-NEXT:     double _d_t = 0.;
//CHECK-NEXT:     double t = x;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = t * t;
//CHECK-NEXT:     Wrapper w(t);
//CHECK-NEXT:     Wrapper _d_w(_d_t);
//CHECK-NEXT:     s += w.val;
//CHECK-NEXT:     double _t0 = t;
//CHECK-NEXT:     t = 5;
//CHECK-NEXT:     _d_s += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         t = _t0;
//CHECK-NEXT:         _d_t = 0.;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         double _r_d0 = _d_s;
//CHECK-NEXT:         _d_w.val += _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     constructor_pullback(t, &_d_w, &_d_t);
//CHECK-NEXT:     {
//CHECK-NEXT:         _d_t += _d_s * t;
//CHECK-NEXT:         _d_t += t * _d_s;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_x += _d_t;
//CHECK-NEXT: }

struct Indexed {
  double x;
};

double memberSubscript(double a) {
  Indexed arr[3] = {{a}, {a * a}, {1.}};
  double sum = 0;
  for (int i = 0; i < 3; ++i)
    sum += arr[i].x * a;
  return sum;
}

//CHECK: void memberSubscript_grad(double a, double *_d_a) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     Indexed _d_arr[3] = {{[{]}}{0.}, {0.}, {0.}};
//CHECK-NEXT:     Indexed arr[3] = {{[{]}}{a}, {a * a}, {1.}};
//CHECK-NEXT:     double _d_sum = 0.;
//CHECK-NEXT:     double sum = 0;
//CHECK-NEXT:     unsigned int _t0;
//CHECK-NEXT:     for (i = 0; i < 3; ++i) {
//CHECK-NEXT:         sum += arr[i].x * a;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_sum += 1;
//CHECK-NEXT:     for (_t0 = 3{{U|UL|ULL}}; _t0; _t0--) {
//CHECK-NEXT:         --i;
//CHECK-NEXT:         double _r_d0 = _d_sum;
//CHECK-NEXT:         _d_arr[i].x += _r_d0 * a;
//CHECK-NEXT:         *_d_a += arr[i].x * _r_d0;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_a += _d_arr[0].x;
//CHECK-NEXT:         *_d_a += _d_arr[1].x * a;
//CHECK-NEXT:         *_d_a += a * _d_arr[1].x;
//CHECK-NEXT:     }
//CHECK-NEXT: }

// m(i, j) and m.at(i) only give an element of a member array. Clad reads and
// writes them directly, as it does `a[i]`, with no reverse_forw, and stores an
// element only where it is overwritten after a non-linear read.
struct Mat {
  double e[4] = {};
  double& operator()(int i, int j) { return e[i + 2 * j]; }
  double& at(int i) { return e[i]; }
};

double pureAccessor(double x) {
  Mat m;
  m(0, 1) = x;
  m.at(1) = x;
  double y = m(0, 1) * m.at(1);
  m.at(2) = 5;
  return y + m(0, 1) * x;
}

//CHECK: void pureAccessor_grad(double x, double *_d_x) {
//CHECK-NOT: reverse_forw
//CHECK: double y = m(0, 1) * m.at(1);
//CHECK-NEXT: double _t{{[0-9]+}} = m.at(2);
//CHECK-NEXT: m.at(2) = 5;

// at() reads through a pointer, outside its object: its calls stay calls.
struct PtrView {
  double* p;
  double& at(int i) { return p[i]; }
};

double pointerAccessor(double x) {
  double buf[2] = {x, 1};
  PtrView v{buf};
  return v.at(0) * v.at(0);
}

//CHECK: void pointerAccessor_grad(double x, double *_d_x) {
//CHECK: at_reverse_forw(&v, 0

// at() picks the element with a member, which the adjoint object does not
// hold, or with a static counter, which changes from call to call: their
// calls stay calls.
struct Shifted {
  double e[3];
  int off;
  double& at(int i) { return e[i + off]; }
};
struct Rotating {
  double e[2];
  double& at(int i) {
    static int k = 0;
    return e[(i + k++) % 2];
  }
};

double memberIndex(double x) {
  Shifted s{{x, x, 1}, 1};
  Rotating r{{x, x}};
  return s.at(0) * s.at(1) + r.at(0);
}

//CHECK: void memberIndex_grad(double x, double *_d_x) {
//CHECK: at_reverse_forw(&s, 0
//CHECK: at_reverse_forw(&r, 0

double doWhileLocal(double x) {
  double a[3] = {x, x * x, 2 * x};
  double s = 0;
  int i = 0;
  do {
    double t = a[i];
    s += t * x;
    ++i;
  } while (i < 3);
  return s;
}

//CHECK: void doWhileLocal_grad(double x, double *_d_x) {
//CHECK-NEXT:     clad::tape<double> _t1 = {};
//CHECK-NEXT:     double _d_t = 0.;
//CHECK-NEXT:     double t = 0.;
//CHECK-NEXT:     double _d_a[3] = {0};
//CHECK-NEXT:     double a[3] = {x, x * x, 2 * x};
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = 0;
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     unsigned {{int|long}} _t0 = 0;
//CHECK-NEXT:     do {
//CHECK-NEXT:         _t0++;
//CHECK-NEXT:         clad::push(_t1, t) , t = a[i];
//CHECK-NEXT:         s += t * x;
//CHECK-NEXT:         ++i;
//CHECK-NEXT:     } while (i < 3);
//CHECK-NEXT:     _d_s += 1;
//CHECK-NEXT:     do {
//CHECK-NEXT:         {
//CHECK-NEXT:             --i;
//CHECK-NEXT:             {
//CHECK-NEXT:                 _d_t += _d_s * x;
//CHECK-NEXT:                 *_d_x += t * _d_s;
//CHECK-NEXT:             }
//CHECK-NEXT:             {
//CHECK-NEXT:                 _d_a[i] += _d_t;
//CHECK-NEXT:                 _d_t = 0.;
//CHECK-NEXT:                 t = clad::pop(_t1);
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:         _t0--;
//CHECK-NEXT:     } while (_t0);
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += _d_a[0];
//CHECK-NEXT:         *_d_x += _d_a[1] * x;
//CHECK-NEXT:         *_d_x += x * _d_a[1];
//CHECK-NEXT:         *_d_x += 2 * _d_a[2];
//CHECK-NEXT:     }
//CHECK-NEXT: }

double counterComparison(double x) {
  double s = 0;
  for (int i = 0; i < 4; ++i)
    s += (i < 3) * x + x * (i == 1);
  return s;
}

//CHECK: void counterComparison_grad(double x, double *_d_x) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = 0;
//CHECK-NEXT:     unsigned {{int|long|long long}} _t0;
//CHECK-NEXT:     for (i = 0; i < 4; ++i) {
//CHECK-NEXT:         s += (i < 3) * x + x * (i == 1);
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_s += 1;
//CHECK-NEXT:     for (_t0 = 4U; _t0; _t0--) {
//CHECK-NEXT:         --i;
//CHECK-NEXT:         *_d_x += (i < 3) * _d_s;
//CHECK-NEXT:         *_d_x += _d_s * (i == 1);
//CHECK-NEXT:     }
//CHECK-NEXT: }

double counterLogicalOr(double x) {
  double s = 0;
  for (int i = 0; i < 4; ++i)
    s += (i < 1 || i == 2) * x;
  return s;
}

//CHECK: void counterLogicalOr_grad(double x, double *_d_x) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = 0;
//CHECK-NEXT:     unsigned {{int|long|long long}} _t0;
//CHECK-NEXT:     for (i = 0; i < 4; ++i) {
//CHECK-NEXT:         s += (i < 1 || i == 2) * x;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_s += 1;
//CHECK-NEXT:     for (_t0 = 4U; _t0; _t0--) {
//CHECK-NEXT:         --i;
//CHECK-NEXT:         *_d_x += (i < 1 || i == 2) * _d_s;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double counterLogicalOrRight(double x) {
  double s = 0;
  for (int i = 0; i < 4; ++i)
    s += (x < 0 || i == 2) * x;
  return s;
}

//CHECK: void counterLogicalOrRight_grad(double x, double *_d_x) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = 0;
//CHECK-NEXT:     unsigned {{int|long|long long}} _t0;
//CHECK-NEXT:     for (i = 0; i < 4; ++i) {
//CHECK-NEXT:         s += (x < 0 || i == 2) * x;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_s += 1;
//CHECK-NEXT:     for (_t0 = 4U; _t0; _t0--) {
//CHECK-NEXT:         --i;
//CHECK-NEXT:         *_d_x += (x < 0 || i == 2) * _d_s;
//CHECK-NEXT:     }
//CHECK-NEXT: }

void addIfBelow(int n, double& s, double x) {
  bool m = n < 2;
  s += m * x;
}

double counterInCallee(double x) {
  double s = 0;
  for (int i = 0; i < 4; ++i)
    addIfBelow(i, s, x);
  return s;
}

//CHECK: void counterInCallee_grad(double x, double *_d_x) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = 0;
//CHECK-NEXT:     unsigned {{int|long|long long}} _t0;
//CHECK-NEXT:     for (i = 0; i < 4; ++i) {
//CHECK-NEXT:         addIfBelow(i, s, x);
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_s += 1;
//CHECK-NEXT:     for (_t0 = 4U; _t0; _t0--) {
//CHECK-NEXT:         --i;
//CHECK-NEXT:         int _r0 = 0;
//CHECK-NEXT:         double _r1 = 0.;
//CHECK-NEXT:         addIfBelow_pullback(i, s, x, &_r0, &_d_s, &_r1);
//CHECK-NEXT:         _d_i += _r0;
//CHECK-NEXT:         *_d_x += _r1;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double conditionWrite(double x) {
  int k = 1;
  double s = k * x * x;
  if (++k > 1)
    s += k * x * x;
  return s;
}

//CHECK: void conditionWrite_grad(double x, double *_d_x) {
//CHECK-NEXT:     bool _cond0;
//CHECK-NEXT:     int _d_k = 0;
//CHECK-NEXT:     int k = 1;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = k * x * x;
//CHECK-NEXT:     {
//CHECK-NEXT:         _cond0 = ++k > 1;
//CHECK-NEXT:         if (_cond0)
//CHECK-NEXT:             s += k * x * x;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_s += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         if (_cond0) {
//CHECK-NEXT:             _d_k += _d_s * x * x;
//CHECK-NEXT:             *_d_x += k * _d_s * x;
//CHECK-NEXT:             *_d_x += k * x * _d_s;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             --k;
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         _d_k += _d_s * x * x;
//CHECK-NEXT:         *_d_x += k * _d_s * x;
//CHECK-NEXT:         *_d_x += k * x * _d_s;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double logicalOperandWrite(double x) {
  int k = 1;
  double y = k * x * x;
  bool b = x > 3 && (k = 5);
  k = 7;
  return y * k + b;
}

//CHECK: void logicalOperandWrite_grad(double x, double *_d_x) {
//CHECK-NEXT:     bool _cond0;
//CHECK-NEXT:     double _d_cond0;
//CHECK-NEXT:     _d_cond0 = 0.;
//CHECK-NEXT:     bool _cond1;
//CHECK-NEXT:     int _t0;
//CHECK-NEXT:     int _d_k = 0;
//CHECK-NEXT:     int k = 1;
//CHECK-NEXT:     double _d_y = 0.;
//CHECK-NEXT:     double y = k * x * x;
//CHECK-NEXT:     {
//CHECK-NEXT:         _cond1 = x > 3;
//CHECK-NEXT:         if (_cond1) {
//CHECK-NEXT:             _t0 = k;
//CHECK-NEXT:             _cond0 = (k = 5);
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     bool _cond2 = _cond1 && _cond0;
//CHECK-NEXT:     bool _d_b = false;
//CHECK-NEXT:     bool b = _cond2;
//CHECK-NEXT:     int _t1 = k;
//CHECK-NEXT:     k = 7;
//CHECK-NEXT:     {
//CHECK-NEXT:         _d_y += 1 * k;
//CHECK-NEXT:         _d_k += y * 1;
//CHECK-NEXT:         _d_b += 1;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         k = _t1;
//CHECK-NEXT:         _d_k = 0;
//CHECK-NEXT:     }
//CHECK-NEXT:     if (_cond1) {
//CHECK-NEXT:         _d_k += _d_cond0;
//CHECK-NEXT:         k = _t0;
//CHECK-NEXT:         _d_k = 0;
//CHECK-NEXT:         _d_cond0 = 0.;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         _d_k += _d_y * x * x;
//CHECK-NEXT:         *_d_x += k * _d_y * x;
//CHECK-NEXT:         *_d_x += k * x * _d_y;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double counterRemainder(double x) {
  double s = 0;
  for (int i = 0; i < 4; ++i)
    s += (i % 2) * x + x * (i % 3);
  return s;
}

//CHECK: void counterRemainder_grad(double x, double *_d_x) {
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = 0;
//CHECK-NEXT:     unsigned {{int|long|long long}} _t0;
//CHECK-NEXT:     for (i = 0; i < 4; ++i) {
//CHECK-NEXT:         s += (i % 2) * x + x * (i % 3);
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_s += 1;
//CHECK-NEXT:     for (_t0 = 4U; _t0; _t0--) {
//CHECK-NEXT:         --i;
//CHECK-NEXT:         *_d_x += (i % 2) * _d_s;
//CHECK-NEXT:         *_d_x += _d_s * (i % 3);
//CHECK-NEXT:     }
//CHECK-NEXT: }

double logicalConditionWrite(double x) {
  int k = 1;
  double s = k * x * x;
  if (x > 1 && ++k > 1)
    s += k * x * x;
  return s;
}

//CHECK: void logicalConditionWrite_grad(double x, double *_d_x) {
//CHECK-NEXT:     bool _cond0;
//CHECK-NEXT:     double _d_cond0;
//CHECK-NEXT:     _d_cond0 = 0.;
//CHECK-NEXT:     bool _cond1;
//CHECK-NEXT:     bool _cond2;
//CHECK-NEXT:     int _d_k = 0;
//CHECK-NEXT:     int k = 1;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = k * x * x;
//CHECK-NEXT:     {
//CHECK-NEXT:         {
//CHECK-NEXT:             _cond1 = x > 1;
//CHECK-NEXT:             if (_cond1)
//CHECK-NEXT:                 _cond0 = ++k > 1;
//CHECK-NEXT:         }
//CHECK-NEXT:         _cond2 = _cond1 && _cond0;
//CHECK-NEXT:         if (_cond2)
//CHECK-NEXT:             s += k * x * x;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_s += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         if (_cond2) {
//CHECK-NEXT:             _d_k += _d_s * x * x;
//CHECK-NEXT:             *_d_x += k * _d_s * x;
//CHECK-NEXT:             *_d_x += k * x * _d_s;
//CHECK-NEXT:         }
//CHECK-NEXT:         {
//CHECK-NEXT:             if (_cond1) {
//CHECK-NEXT:                 --k;
//CHECK-NEXT:                 _d_cond0 = 0.;
//CHECK-NEXT:             }
//CHECK-NEXT:         }
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         _d_k += _d_s * x * x;
//CHECK-NEXT:         *_d_x += k * _d_s * x;
//CHECK-NEXT:         *_d_x += k * x * _d_s;
//CHECK-NEXT:     }
//CHECK-NEXT: }

double comparisonIndex(double x) {
  double a[2] = {x, 3 * x};
  int i = 0;
  double s = 0;
  if (a[i] > 0)
    s = x;
  i = 1;
  return s + a[i];
}

//CHECK: void comparisonIndex_grad(double x, double *_d_x) {
//CHECK-NEXT:     bool _cond0;
//CHECK-NEXT:     double _d_a[2] = {0};
//CHECK-NEXT:     double a[2] = {x, 3 * x};
//CHECK-NEXT:     int _d_i = 0;
//CHECK-NEXT:     int i = 0;
//CHECK-NEXT:     double _d_s = 0.;
//CHECK-NEXT:     double s = 0;
//CHECK-NEXT:     {
//CHECK-NEXT:         _cond0 = a[i] > 0;
//CHECK-NEXT:         if (_cond0)
//CHECK-NEXT:             s = x;
//CHECK-NEXT:     }
//CHECK-NEXT:     i = 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         _d_s += 1;
//CHECK-NEXT:         _d_a[i] += 1;
//CHECK-NEXT:     }
//CHECK-NEXT:     _d_i = 0;
//CHECK-NEXT:     if (_cond0) {
//CHECK-NEXT:         *_d_x += _d_s;
//CHECK-NEXT:         _d_s = 0.;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         *_d_x += _d_a[0];
//CHECK-NEXT:         *_d_x += 3 * _d_a[1];
//CHECK-NEXT:     }
//CHECK-NEXT: }

struct Addressed {
  double x;
};

double addressOfMember(double a) {
  Addressed s{a};
  double y = (&s)->x * a;
  (&s)->x = 0;
  return y;
}

//CHECK: void addressOfMember_grad(double a, double *_d_a) {
//CHECK-NEXT:     Addressed _d_s = {0.};
//CHECK-NEXT:     Addressed s{a};
//CHECK-NEXT:     double _d_y = 0.;
//CHECK-NEXT:     double y = (&s)->x * a;
//CHECK-NEXT:     double _t0 = (&s)->x;
//CHECK-NEXT:     (&s)->x = 0;
//CHECK-NEXT:     _d_y += 1;
//CHECK-NEXT:     {
//CHECK-NEXT:         (&s)->x = _t0;
//CHECK-NEXT:         double _r_d0 = (&_d_s)->x;
//CHECK-NEXT:         (&_d_s)->x = 0.;
//CHECK-NEXT:     }
//CHECK-NEXT:     {
//CHECK-NEXT:         (&_d_s)->x += _d_y * a;
//CHECK-NEXT:         *_d_a += (&s)->x * _d_y;
//CHECK-NEXT:     }
//CHECK-NEXT:     *_d_a += _d_s.x;
//CHECK-NEXT: }

// Three paths meet after the chain and only the middle one reads t. What it
// recorded must outlive the visit of the last one, or t is not stored before it
// is overwritten.
double middleBranch(double x) {
  double t = x, s = 0;
  if (x < 0)
    s = 1;
  else if (x < 5)
    s = t * t;
  else
    s = 2;
  t = 7;
  return s + t;
}

//CHECK: void middleBranch_grad(double x, double *_d_x) {
//CHECK:     double _t0 = t;
//CHECK-NEXT:     t = 7;
//CHECK:     t = _t0;
//CHECK: }

// The same join after a switch, where the variable to restore is the counter.
double middleCase(double x) {
  double a[2] = {x, x * x}, s = 0;
  for (int i = 0; i < 2; ++i) {
    switch (i) {
    case 0:
      break;
    case 1:
      s = a[i];
      break;
    default:
      break;
    }
  }
  return s;
}

// And after a loop left from two places.
double middleBreak(double x) {
  double t = x, s = 0;
  for (int i = 0; i < 4; ++i) {
    if (i == 1) {
      s = t * t;
      break;
    }
    if (x > 90)
      break;
  }
  t = 7;
  return s + t;
}

#define TEST(F, x) { \
  result[0] = 0; \
  auto F##grad = clad::gradient<clad::opts::enable_tbr>(F);\
  F##grad.execute(x, result);\
  printf("{%.2f}\n", result[0]); \
}

#define TEST2(F, x, y) { \
  result[0] = 0; result[1] = 0; \
  auto F##grad = clad::gradient<clad::opts::enable_tbr>(F);\
  F##grad.execute(x, y, &result[0], &result[1]);\
  printf("{%.2f, %.2f}\n", result[0], result[1]); \
}

double doWhileStartingWithWhile(double x) {
  double a[3] = {x, x * x, 2 * x};
  double u = 0, s = 0;
  int i = 0, j = 0;
  do {
    while (j < 2) {
      u = a[i];
      ++j;
    }
    s += u * x;
    j = 0;
    ++i;
  } while (i < 3);
  return s;
}

int main() {
  double result[2] = {};
  TEST(f1, 3); // CHECK-EXEC: {27.00}
  TEST(f2, 3); // CHECK-EXEC: {7.00}
  TEST(f3, 3); // CHECK-EXEC: {2.00}
  TEST2(f4, 3, 4) // CHECK-EXEC: {4.00, 3.00}
  TEST2(f5, 8, 3) // CHECK-EXEC: {3.00, 7.00}
  TEST2(f6, 5, 2) // CHECK-EXEC: {2.00, 5.00}
  TEST(f7, 2); // CHECK-EXEC: {7.00}
  TEST(f8, 2); // CHECK-EXEC: {5.00}
  TEST(memberSubscript, 2); // CHECK-EXEC: {17.00}
  TEST(pureAccessor, 2); // CHECK-EXEC: {9.00}
  TEST(pointerAccessor, 2); // CHECK-EXEC: {4.00}
  TEST(memberIndex, 2); // CHECK-EXEC: {2.00}
  TEST(doWhileLocal, 2); // CHECK-EXEC: {24.00}
  TEST(doWhileStartingWithWhile, 2); // CHECK-EXEC: {24.00}
  TEST(counterComparison, 2); // CHECK-EXEC: {4.00}
  TEST(counterLogicalOr, 2); // CHECK-EXEC: {2.00}
  TEST(counterLogicalOrRight, 2); // CHECK-EXEC: {1.00}
  TEST(counterInCallee, 2); // CHECK-EXEC: {2.00}
  TEST(conditionWrite, 2); // CHECK-EXEC: {12.00}
  TEST(logicalOperandWrite, 2); // CHECK-EXEC: {28.00}
  TEST(logicalOperandWrite, 4); // CHECK-EXEC: {56.00}
  TEST(counterRemainder, 2); // CHECK-EXEC: {5.00}
  TEST(logicalConditionWrite, 2); // CHECK-EXEC: {12.00}
  TEST(comparisonIndex, 2); // CHECK-EXEC: {4.00}
  TEST(addressOfMember, 2); // CHECK-EXEC: {4.00}
  TEST(middleBranch, 3); // CHECK-EXEC: {6.00}
  TEST(middleCase, 3); // CHECK-EXEC: {6.00}
  TEST(middleBreak, 3); // CHECK-EXEC: {6.00}
}
