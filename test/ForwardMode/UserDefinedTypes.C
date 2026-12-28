// RUN: %cladclang %s -I%S/../../include -oUserDefinedTypes.out | %filecheck %s
// RUN: ./UserDefinedTypes.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"

#include <complex>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "../TestUtils.h"
#include "../PrintOverloads.h"

std::pair<double, double> fn1(double i, double j) {
  std::pair<double, double> c(3, 5), d({7.00, 9.00});
  std::pair<double, double> e = d;
  c.first += i;
  c.second += 2 * i + j;
  d.first += 2 * i;
  d.second += i;
  c.first += d.first;
  c.second += d.second;
  return c;
}

// CHECK: std::pair<double, double> fn1_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     std::pair<double, double> _d_c{0, 0}, _d_d{0., 0.};
// CHECK-NEXT:     std::pair<double, double> c{3, 5}, d{7., 9.};
// CHECK-NEXT:     std::pair<double, double> _d_e = _d_d;
// CHECK-NEXT:     std::pair<double, double> e = d;
// CHECK-NEXT:     _d_c.first += _d_i;
// CHECK-NEXT:     c.first += i;
// CHECK-NEXT:     _d_c.second += 2 * _d_i + _d_j;
// CHECK-NEXT:     c.second += 2 * i + j;
// CHECK-NEXT:     _d_d.first += 2 * _d_i;
// CHECK-NEXT:     d.first += 2 * i;
// CHECK-NEXT:     _d_d.second += _d_i;
// CHECK-NEXT:     d.second += i;
// CHECK-NEXT:     _d_c.first += _d_d.first;
// CHECK-NEXT:     c.first += d.first;
// CHECK-NEXT:     _d_c.second += _d_d.second;
// CHECK-NEXT:     c.second += d.second;
// CHECK-NEXT:     return _d_c;
// CHECK-NEXT: }

std::pair<double, double> fn2(double i, double j) {
  std::pair<double, double> c, d;
  std::pair<double, double> e = d;
  return std::pair<double, double>();
}

// CHECK: std::pair<double, double> fn2_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     std::pair<double, double> _d_c, _d_d;
// CHECK-NEXT:     std::pair<double, double> c, d;
// CHECK-NEXT:     std::pair<double, double> _d_e = _d_d;
// CHECK-NEXT:     std::pair<double, double> e = d;
// CHECK-NEXT:     return std::pair<double, double>();
// CHECK-NEXT: }

std::pair<double, double> fn3(double i, double j) {
  std::pair<double, double> c, d;
  std::pair<double, double> e = d;
  return {};
}

// CHECK: std::pair<double, double> fn3_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     std::pair<double, double> _d_c, _d_d;
// CHECK-NEXT:     std::pair<double, double> c, d;
// CHECK-NEXT:     std::pair<double, double> _d_e = _d_d;
// CHECK-NEXT:     std::pair<double, double> e = d;
// CHECK-NEXT:     return {};
// CHECK-NEXT: }

std::pair<double, double> fn4(double i, double j) {
  std::pair<double, double> c, d;
  std::pair<double, double> e = d;
  return std::pair<double, double>(1, 3);
}

// CHECK: std::pair<double, double> fn4_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     std::pair<double, double> _d_c, _d_d;
// CHECK-NEXT:     std::pair<double, double> c, d;
// CHECK-NEXT:     std::pair<double, double> _d_e = _d_d;
// CHECK-NEXT:     std::pair<double, double> e = d;
// CHECK-NEXT:     return std::pair<double, double>(0, 0);
// CHECK-NEXT: }

template<typename T, unsigned N>
struct Tensor {
  T data[N] = {};

  Tensor() : data() {}
  
  ~Tensor() {}

  void updateTo(T val) {
    for (int i=0; i<N; ++i)
      data[i] = val;
  }

  T sum() {
    T res = 0;
    for (int i=0; i<N; ++i)
      res += data[i];
    return res;
  }

  Tensor& operator=(const Tensor& t) {
    for (unsigned i=0; i<N; ++i)
      data[i] = t.data[i];
    return *this;
  }

  T& operator[](std::size_t idx) {
    return data[idx];
  }

  const T& operator[](std::size_t idx) const {
    return data[idx];
  }

  void operator()(T val) {
    for (unsigned i=0; i<N; ++i)
      data[i] = val;
  }
  
  Tensor& operator++() {
    for (unsigned i=0; i<N; ++i)
      data[i]+=1;
    return *this;
  }
  
  Tensor operator++(int) {
    Tensor temp;
    for (unsigned i=0; i<N; ++i)
      temp.data[i] += 1;
    return temp;
  }
  
  Tensor& operator--() {
    for (unsigned i=0; i<N; ++i)
      data[i] += 1;
    return *this;
  }

  Tensor operator--(int) {
    Tensor temp;
    for (unsigned i=0; i<N; ++i)
      temp.data[i] -= 1;
    return temp;
  }

  Tensor* operator->() { return this; }
  Tensor* operator&() { return this; }
};

template<typename T, unsigned N>
Tensor<T, N> operator-(const Tensor<T, N>& t) {
  Tensor<T, N> res;
  for (unsigned i=0; i<N; ++i)
    res.data[i] = -t.data[i];
  return res;
};

template<typename T, unsigned N>
Tensor<T, N> operator+(const Tensor<T, N>& t) {
  Tensor<T, N> res;
  for (unsigned i=0; i<N; ++i)
    res.data[i] = +t.data[i];
  return res;
};

template<typename T, unsigned N>
Tensor<T, N> operator+(const Tensor<T, N>& a, const Tensor<T, N>& b) {
  Tensor<T, N> res;
  for (unsigned i=0; i<N; ++i)
    res.data[i] = a.data[i] + b.data[i];
  return res;
};

template<typename T, unsigned N>
Tensor<T, N> operator-(const Tensor<T, N>& a, const Tensor<T, N>& b) {
  Tensor<T, N> res;
  for (unsigned i=0; i<N; ++i)
    res.data[i] = a.data[i] - b.data[i];
  return res;
};

template<typename T, unsigned N>
Tensor<T, N> operator*(const Tensor<T, N>& a, const Tensor<T, N>& b) {
  Tensor<T, N> res;
  for (unsigned i=0; i<N; ++i)
    res.data[i] = a.data[i] * b.data[i];
  return res;
};

template<typename T, unsigned N>
Tensor<T, N> operator*(double val, const Tensor<T, N>& b) {
  Tensor<T, N> res;
  for (unsigned i=0; i<N; ++i)
    res.data[i] = val * b.data[i];
  return res;
};

template<typename T, unsigned N>
Tensor<T, N> operator/(const Tensor<T, N>& a, const Tensor<T, N>& b) {
  Tensor<T, N> res;
  for (unsigned i=0; i<N; ++i)
    res.data[i] = a.data[i] / b.data[i];
  return res;
};

template<typename T, unsigned N>
Tensor<T, N> operator^(const Tensor<T, N>& a, const Tensor<T, N>& b) {
  Tensor<T, N> res;
  for (unsigned i=0; i<N; ++i)
    res.data[i] = std::pow(a.data[i], b.data[i]);
  return res;
};

template<typename T, unsigned N>
Tensor<T, N>& operator+=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  lhs = lhs + rhs;
  return lhs;
}

template<typename T, unsigned N>
Tensor<T, N>& operator-=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  lhs = lhs - rhs;
  return lhs;
}

template<typename T, unsigned N>
Tensor<T, N>& operator*=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  lhs = lhs * rhs;
  return lhs;
}

template<typename T, unsigned N>
Tensor<T, N>& operator/=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  lhs = lhs / rhs;
  return lhs;
}

template<typename T, unsigned N>
Tensor<T, N>& operator^=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  lhs = lhs / rhs;
  return lhs;
}

template<typename T, unsigned N>
Tensor<T, N> operator%(const Tensor<T, N>& a, const Tensor<T, N>& b) {
  return a;
};

template<typename T, unsigned N>
Tensor<T, N>& operator%=(Tensor<T, N>& a, const Tensor<T, N>& b) {
  return a;
};

template<typename T, unsigned N>
void operator~(const Tensor<T, N>& a) {};

template<typename T, unsigned N>
bool operator<(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  T lsum, rsum;
  lsum = rsum = 0;
  for (unsigned i=0; i<N; ++i) {
    lsum += lhs.data[i];
    rsum += lhs.data[i];
  }
  // FIXME: Add support for differentiating comparison operators.
  // return lsum < rsum;
  return 1;
}

template<typename T, unsigned N>
bool operator>(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  T lsum, rsum;
  lsum = rsum = 0;
  for (unsigned i=0; i<N; ++i) {
    lsum += lhs.data[i];
    rsum += lhs.data[i];
  }
  // FIXME: Add support for differentiating comparison operators.
  // return lsum > rsum;
  return 1;
}

template<typename T, unsigned N>
bool operator==(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs < rhs) && !(lhs > rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator<=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return (lhs < rhs) || (lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator>=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return (lhs > rhs) || (lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator!=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator<<(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator>>(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator<<=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator>>=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}


template<typename T, unsigned N>
bool operator&&(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator||(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator&(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator|(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator&=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
bool operator|=(Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {
  // FIXME: Add support for differentiating comparison operators.
  // return !(lhs == rhs);
  return 1;
}

template<typename T, unsigned N>
void operator,(const Tensor<T, N>& lhs, const Tensor<T, N>& rhs) {}

template<typename T, unsigned N>
void operator!(const Tensor<T, N>& lhs) {}

template<typename T, unsigned N>
T sum(Tensor<T, N>& t) {
  T res = 0;
  for (int i=0; i<N; ++i)
    res += t.data[i];
  return res;
}

Tensor<double, 5> fn5(double i, double j) {
  Tensor<double, 5> T;
  for (int l=0; l<5; ++l) {
    T.data[l] = (l+1)*i;
  }
  return T;
} 

// CHECK: Tensor<double, 5> fn5_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     Tensor<double, 5> _d_T;
// CHECK-NEXT:     Tensor<double, 5> T;
// CHECK-NEXT:     {
// CHECK-NEXT:         int _d_l = 0;
// CHECK-NEXT:         for (int l = 0; l < 5; ++l) {
// CHECK-NEXT:             int _t0 = (l + 1);
// CHECK-NEXT:             _d_T.data[l] = (_d_l + 0) * i + _t0 * _d_i;
// CHECK-NEXT:             T.data[l] = _t0 * i;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return _d_T;
// CHECK-NEXT: }

using TensorD5 = Tensor<double, 5>;

double fn6(TensorD5 t, double i) {
  double res = 3*t.sum();
  t.updateTo(i*i);
  res += sum(t);
  return res;
}

// CHECK: inline clad::ValueAndPushforward<double, double> sum_pushforward(Tensor<double, 5> *self, Tensor<double, 5> *_d_this) {
// CHECK-NEXT:     double _d_res = 0;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     {
// CHECK-NEXT:         int _d_i = 0;
// CHECK-NEXT:         for (int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_res += _d_this->data[i];
// CHECK-NEXT:             res += self->data[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {res, _d_res};
// CHECK-NEXT: }

// CHECK: inline void updateTo_pushforward(Tensor<double, 5> *self, double val, Tensor<double, 5> *_d_this, double _d_val) {
// CHECK-NEXT:     {
// CHECK-NEXT:         int _d_i = 0;
// CHECK-NEXT:         for (int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_this->data[i] = _d_val;
// CHECK-NEXT:             self->data[i] = val;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<double, double> sum_pushforward(Tensor<double, 5{{U?}}> &t, Tensor<double, 5{{U?}}> &_d_t) {
// CHECK-NEXT:     double _d_res = 0;
// CHECK-NEXT:     double res = 0;
// CHECK-NEXT:     {
// CHECK-NEXT:         int _d_i = 0;
// CHECK-NEXT:         for (int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_res += _d_t.data[i];
// CHECK-NEXT:             res += t.data[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {res, _d_res};
// CHECK-NEXT: }

// CHECK: double fn6_darg1(TensorD5 t, double i) {
// CHECK-NEXT:     TensorD5 _d_t = {};
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t0 = sum_pushforward(& t, & _d_t);
// CHECK-NEXT:     double _d_res = 3 * _t0.pushforward;
// CHECK-NEXT:     double res = 3 * _t0.value;
// CHECK-NEXT:     updateTo_pushforward(& t, i * i, & _d_t, _d_i * i + i * _d_i);
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t1 = sum_pushforward(t, _d_t);
// CHECK-NEXT:     _d_res += _t1.pushforward;
// CHECK-NEXT:     res += _t1.value;
// CHECK-NEXT:     return _d_res;
// CHECK-NEXT: }

TensorD5 fn7(double i, double j) {
  TensorD5 t;
  t.updateTo(7*i*j);
  return t;
}

// CHECK: TensorD5 fn7_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     TensorD5 _d_t;
// CHECK-NEXT:     TensorD5 t;
// CHECK-NEXT:     double _t0 = 7 * i;
// CHECK-NEXT:     updateTo_pushforward(& t, _t0 * j, & _d_t, (7 * _d_i) * j + _t0 * _d_j);
// CHECK-NEXT:     return _d_t;
// CHECK-NEXT: }

using complexD = std::complex<double>;

complexD fn8(double i, TensorD5 t) {
  t.updateTo(i*i);
  complexD c;
  c.real(7*t.sum());
  c.imag(9*sum(t));
  return c;
}

// CHECK: void real_pushforward({{.*}} [[__val:.*]], std{{(::__1)?}}::complex<double> *_d_this, {{.*}} [[_d___val:[a-zA-Z_]*]]){{.*}} {
// CHECK-NEXT:     {{(__real)?}} _d_this->[[_M_value:.*]] = [[_d___val]];
// CHECK-NEXT:     {{(__real)?}} self->[[_M_value]] = [[__val]];
// CHECK-NEXT: }

// CHECK: void imag_pushforward({{.*}} [[__val:.*]], std{{(::__1)?}}::complex<double> *_d_this, {{.*}} [[_d___val:[a-zA-Z_]*]]){{.*}} {
// CHECK-NEXT:     {{(__imag)?}} _d_this->[[_M_value:.*]] = [[_d___val]];
// CHECK-NEXT:     {{(__imag)?}} self->[[_M_value]] = [[__val]];
// CHECK-NEXT: }

// CHECK: complexD fn8_darg0(double i, TensorD5 t) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     TensorD5 _d_t = {};
// CHECK-NEXT:     updateTo_pushforward(& t, i * i, & _d_t, _d_i * i + i * _d_i);
// CHECK-NEXT:     complexD _d_c{0., 0.};
// CHECK-NEXT:     complexD c{0., 0.};
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t0 = sum_pushforward(& t, & _d_t);
// CHECK-NEXT:     std::real_pushforward(&c, 7 * _t0.value, &_d_c, 7 * _t0.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t1 = sum_pushforward(t, _d_t);
// CHECK-NEXT:     std::imag_pushforward(&c, 9 * _t1.value, &_d_c, 9 * _t1.pushforward);
// CHECK-NEXT:     return _d_c;
// CHECK-NEXT: }

complexD fn9(double i, complexD c) {
  complexD r;
  c.real(i*i);
  c.imag(c.real()*c.real());
  r.real(i*c.real());
  r.imag(c.real()*c.imag());
  return r;
}

// CHECK: constexpr clad::ValueAndPushforward<double, double> real_pushforward({{.*}}self, const std{{(::__1)?}}::complex<double> *_d_this){{.*}} {
// CHECK-NEXT:     return {{[{](__real )?}}self->[[_M_value:[a-zA-Z_]+]],{{( __real)?}} _d_this->[[_M_value:[a-zA-Z_]+]]};
// CHECK-NEXT: }

// CHECK: constexpr clad::ValueAndPushforward<double, double> imag_pushforward({{.*}}self, const std{{(::__1)?}}::complex<double> *_d_this){{.*}} {
// CHECK-NEXT:     return {{[{](__imag )?}}self->[[_M_value:[a-zA-Z_]+]],{{( __imag)?}} _d_this->[[_M_value:[a-zA-Z_]+]]};
// CHECK-NEXT: }

// CHECK: complexD fn9_darg0(double i, complexD c) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     complexD _d_c = clad::zero_like(c);
// CHECK-NEXT:     complexD _d_r{0., 0.};
// CHECK-NEXT:     complexD r{0., 0.};
// CHECK-NEXT:     std::real_pushforward(&c, i * i, &_d_c, _d_i * i + i * _d_i);
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t0 = std::real_pushforward(&c, &_d_c);
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t1 = std::real_pushforward(&c, &_d_c);
// CHECK-NEXT:     double &_t2 = _t0.value;
// CHECK-NEXT:     double &_t3 = _t1.value;
// CHECK-NEXT:     std::imag_pushforward(&c, _t2 * _t3, &_d_c, _t0.pushforward * _t3 + _t2 * _t1.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t4 = std::real_pushforward(&c, &_d_c);
// CHECK-NEXT:     double &_t5 = _t4.value;
// CHECK-NEXT:     std::real_pushforward(&r, i * _t5, &_d_r, _d_i * _t5 + i * _t4.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t6 = std::real_pushforward(&c, &_d_c);
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t7 = std::imag_pushforward(&c, &_d_c);
// CHECK-NEXT:     double &_t8 = _t6.value;
// CHECK-NEXT:     double &_t9 = _t7.value;
// CHECK-NEXT:     std::imag_pushforward(&r, _t8 * _t9, &_d_r, _t6.pushforward * _t9 + _t8 * _t7.pushforward);
// CHECK-NEXT:     return _d_r;
// CHECK-NEXT: }

std::complex<double> fn10(double i, double j) {
  std::complex<double> c1, c2;
  c1.real(2 * i);
  c1.imag(5 * i);
  c2.real(5 * i);
  c2.imag(2 * i);
  c1 = c1 + c2;
  c1 += c2;
  return c1 + c1;
}

// CHECK: constexpr clad::ValueAndPushforward<{{(std::)?}}complex<double> &, {{(std::)?}}complex<double> &> operator_equal_pushforward({{.*}}complex<double> &{{&?}}param, {{.*}}complex<double> *_d_this, {{.*}}complex<double> &{{&?}}_d_param) noexcept {
// CHECK:    return {({{.*}}complex<double> &)*self, ({{.*}}complex<double> &)*_d_this};
// CHECK-NEXT:  }

// CHECK: clad::ValueAndPushforward<{{.*}}complex<double> &, {{.*}}complex<double> &> operator_plus_equal_pushforward({{.*}}self, const complex<double> &__[[PARAM:.*]], std::complex<double> *_d_this, const complex<double> &_d___[[PARAM]]){{.*}} {
// CHECK:    return {({{.*}}complex<double> &)*self, ({{.*}}complex<double> &)*_d_this};
// CHECK-NEXT:  }

// CHECK:  inline clad::ValueAndPushforward<{{(std::)?}}complex<double>, {{(std::)?}}complex<double> > operator_plus_pushforward(const complex<double> &__x, const complex<double> &__y, const complex<double> &_d___x, const complex<double> &_d___y) {{.*}}{
// CHECK:           clad::ValueAndPushforward<{{(std::)?}}complex<double> &, {{(std::)?}}complex<double> &> _t0 = {{(std::)?}}operator_plus_equal_pushforward(&__{{t|r}}, __y, &_d___{{t|r}}, _d___y);
// CHECK-NEXT:      return {__{{t|r}}, _d___{{t|r}}};
// CHECK-NEXT:  }

// CHECK: std::complex<double> fn10_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     std::complex<double> _d_c1{0., 0.}, _d_c2{0., 0.};
// CHECK-NEXT:     std::complex<double> c1{0., 0.}, c2{0., 0.};
// CHECK-NEXT:     std::real_pushforward(&c1, 2 * i, &_d_c1, 2 * _d_i);
// CHECK-NEXT:     std::imag_pushforward(&c1, 5 * i, &_d_c1, 5 * _d_i);
// CHECK-NEXT:     std::real_pushforward(&c2, 5 * i, &_d_c2, 5 * _d_i);
// CHECK-NEXT:     std::imag_pushforward(&c2, 2 * i, &_d_c2, 2 * _d_i);
// CHECK-NEXT:     clad::ValueAndPushforward<{{(std::)?}}complex<double>, {{(std::)?}}complex<double> > _t0 = std::operator_plus_pushforward(c1, c2, _d_c1, _d_c2);
// CHECK-NEXT:     clad::ValueAndPushforward<{{(std::)?}}complex<double> &, {{(std::)?}}complex<double> &> _t1 = std::operator_equal_pushforward(&c1, {{(static_cast<std(::__1)?::complex<double> &&>\(_t0.value\))|(_t0.value)}}, &_d_c1, {{(static_cast<std(::__1)?::complex<double> &&>\(_t0.pushforward\))|(_t0.pushforward)}});
// CHECK-NEXT:     clad::ValueAndPushforward<{{(std::)?}}complex<double> &, {{(std::)?}}complex<double> &> _t2 = std::operator_plus_equal_pushforward(&c1, c2, &_d_c1, _d_c2);
// CHECK-NEXT:     clad::ValueAndPushforward<{{(std::)?}}complex<double>, {{(std::)?}}complex<double> > _t3 = std::operator_plus_pushforward(c1, c1, _d_c1, _d_c1);
// CHECK-NEXT:     return _t3.pushforward;
// CHECK-NEXT: }

// CHECK: inline void operator_call_pushforward(Tensor<double, 5> *self, double val, Tensor<double, 5> *_d_this, double _d_val) {
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_this->data[i] = _d_val;
// CHECK-NEXT:             self->data[i] = val;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<double &, double &> operator_subscript_pushforward(Tensor<double, 5> *self, std::size_t idx, Tensor<double, 5> *_d_this, std::size_t _d_idx) {
// CHECK-NEXT:     return {(double &)self->data[idx], (double &)_d_this->data[idx]};
// CHECK-NEXT: }

// CHECK: inline clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> operator_equal_pushforward(Tensor<double, 5> *self, const Tensor<double, 5> &t, Tensor<double, 5> *_d_this, const Tensor<double, 5> &_d_t) {
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_this->data[i] = _d_t.data[i];
// CHECK-NEXT:             self->data[i] = t.data[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {(Tensor<double, 5> &)*self, (Tensor<double, 5> &)*_d_this};
// CHECK-NEXT: }

// CHECK-NEXT: clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > operator_plus_pushforward(const Tensor<double, 5{{U?}}> &a, const Tensor<double, 5{{U?}}> &b, const Tensor<double, 5{{U?}}> &_d_a, const Tensor<double, 5{{U?}}> &_d_b) {
// CHECK-NEXT:     Tensor<double, 5{{U?}}> _d_res;
// CHECK-NEXT:     Tensor<double, 5{{U?}}> res;
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_res.data[i] = _d_a.data[i] + _d_b.data[i];
// CHECK-NEXT:             res.data[i] = a.data[i] + b.data[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {res, _d_res};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > operator_minus_pushforward(const Tensor<double, 5{{U?}}> &a, const Tensor<double, 5{{U?}}> &b, const Tensor<double, 5{{U?}}> &_d_a, const Tensor<double, 5{{U?}}> &_d_b) {
// CHECK-NEXT:     Tensor<double, 5{{U?}}> _d_res;
// CHECK-NEXT:     Tensor<double, 5{{U?}}> res;
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_res.data[i] = _d_a.data[i] - _d_b.data[i];
// CHECK-NEXT:             res.data[i] = a.data[i] - b.data[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {res, _d_res};
// CHECK-NEXT: }

// CHECK-NEXT: clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > operator_star_pushforward(const Tensor<double, 5{{U?}}> &a, const Tensor<double, 5{{U?}}> &b, const Tensor<double, 5{{U?}}> &_d_a, const Tensor<double, 5{{U?}}> &_d_b) {
// CHECK-NEXT:     Tensor<double, 5{{U?}}> _d_res;
// CHECK-NEXT:     Tensor<double, 5{{U?}}> res;
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             const double _t0 = a.data[i];
// CHECK-NEXT:             const double _t1 = b.data[i];
// CHECK-NEXT:             _d_res.data[i] = _d_a.data[i] * _t1 + _t0 * _d_b.data[i];
// CHECK-NEXT:             res.data[i] = _t0 * _t1;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {res, _d_res};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > operator_minus_pushforward(const Tensor<double, 5{{U?}}> &t, const Tensor<double, 5{{U?}}> &_d_t) {
// CHECK-NEXT:     Tensor<double, 5{{U?}}> _d_res;
// CHECK-NEXT:     Tensor<double, 5{{U?}}> res;
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_res.data[i] = -_d_t.data[i];
// CHECK-NEXT:             res.data[i] = -t.data[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {res, _d_res};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > operator_slash_pushforward(const Tensor<double, 5{{U?}}> &a, const Tensor<double, 5{{U?}}> &b, const Tensor<double, 5{{U?}}> &_d_a, const Tensor<double, 5{{U?}}> &_d_b) {
// CHECK-NEXT:     Tensor<double, 5{{U?}}> _d_res;
// CHECK-NEXT:     Tensor<double, 5{{U?}}> res;
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             const double _t0 = a.data[i];
// CHECK-NEXT:             const double _t1 = b.data[i];
// CHECK-NEXT:             _d_res.data[i] = (_d_a.data[i] * _t1 - _t0 * _d_b.data[i]) / (_t1 * _t1);
// CHECK-NEXT:             res.data[i] = _t0 / _t1;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {res, _d_res};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > operator_caret_pushforward(const Tensor<double, 5{{U?}}> &a, const Tensor<double, 5{{U?}}> &b, const Tensor<double, 5{{U?}}> &_d_a, const Tensor<double, 5{{U?}}> &_d_b) {
// CHECK-NEXT:     Tensor<double, 5{{U?}}> _d_res;
// CHECK-NEXT:     Tensor<double, 5{{U?}}> res;
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             {{(clad::)?}}ValueAndPushforward<double, double> _t0 = clad::custom_derivatives::std::pow_pushforward(a.data[i], b.data[i], _d_a.data[i], _d_b.data[i]);
// CHECK-NEXT:             _d_res.data[i] = _t0.pushforward;
// CHECK-NEXT:             res.data[i] = _t0.value;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {res, _d_res};
// CHECK-NEXT: }

// CHECK-NEXT: clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> operator_plus_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t0 = operator_plus_pushforward(lhs, rhs, _d_lhs, _d_rhs);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t1 = operator_equal_pushforward(& lhs, _t0.value, & _d_lhs, _t0.pushforward);
// CHECK-NEXT:     return {(Tensor<double, 5{{U?}}> &)lhs, (Tensor<double, 5{{U?}}> &)_d_lhs};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> operator_minus_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:   clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t0 = operator_minus_pushforward(lhs, rhs, _d_lhs, _d_rhs);
// CHECK-NEXT:   clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t1 = operator_equal_pushforward(& lhs, _t0.value, & _d_lhs, _t0.pushforward);
// CHECK-NEXT:   return {(Tensor<double, 5{{U?}}> &)lhs, (Tensor<double, 5{{U?}}> &)_d_lhs};
// CHECK-NEXT: }

// CHECK: inline clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> operator_plus_plus_pushforward(Tensor<double, 5> *self, Tensor<double, 5> *_d_this) {
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_this->data[i] += 0;
// CHECK-NEXT:             self->data[i] += 1;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {(Tensor<double, 5> &)*self, (Tensor<double, 5> &)*_d_this};
// CHECK-NEXT: }

// CHECK: inline clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> operator_minus_minus_pushforward(Tensor<double, 5> *self, Tensor<double, 5> *_d_this) {
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_this->data[i] += 0;
// CHECK-NEXT:             self->data[i] += 1;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {(Tensor<double, 5> &)*self, (Tensor<double, 5> &)*_d_this};
// CHECK-NEXT: }

// CHECK: inline clad::ValueAndPushforward<Tensor<double, 5>, Tensor<double, 5> > operator_plus_plus_pushforward(Tensor<double, 5> *self, int param, Tensor<double, 5> *_d_this, int _d_param) {
// CHECK-NEXT:     Tensor<double, 5> _d_temp;
// CHECK-NEXT:     Tensor<double, 5> temp;
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_temp.data[i] += 0;
// CHECK-NEXT:             temp.data[i] += 1;
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {temp, _d_temp};
// CHECK-NEXT: }

TensorD5 fn11(double i, double j) {
  TensorD5 a, b;
  a(7*i);
  b(9*i);
  a[0] += 11*i;
  b[0] += 13*i;
  TensorD5 res1, res2;
  res1 = a + b + (a*b) + (-a) - b + a/a;
  TensorD5 one;
  one(1);
  res2 = (a+b)^(one);
  res1 += res2;
  res1 -= a*b;
  ++res1;
  ++res2;
  --res1;
  --res2;
  res1++;
  res2++;
  return res1;
}

// CHECK: TensorD5 fn11_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     TensorD5 _d_a, _d_b;
// CHECK-NEXT:     TensorD5 a, b;
// CHECK-NEXT:     operator_call_pushforward(& a, 7 * i, & _d_a, 7 * _d_i);
// CHECK-NEXT:     operator_call_pushforward(& b, 9 * i, & _d_b, 9 * _d_i);
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t0 = operator_subscript_pushforward(& a, 0, & _d_a, 0);
// CHECK-NEXT:     _t0.pushforward += 11 * _d_i;
// CHECK-NEXT:     _t0.value += 11 * i;
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t1 = operator_subscript_pushforward(& b, 0, & _d_b, 0);
// CHECK-NEXT:     _t1.pushforward += 13 * _d_i;
// CHECK-NEXT:     _t1.value += 13 * i;
// CHECK-NEXT:     TensorD5 _d_res1, _d_res2;
// CHECK-NEXT:     TensorD5 res1, res2;
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t2 = operator_plus_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t3 = operator_star_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t4 = operator_plus_pushforward(_t2.value, _t3.value, _t2.pushforward, _t3.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t5 = operator_minus_pushforward(a, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t6 = operator_plus_pushforward(_t4.value, _t5.value, _t4.pushforward, _t5.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t7 = operator_minus_pushforward(_t6.value, b, _t6.pushforward, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t8 = operator_slash_pushforward(a, a, _d_a, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t9 = operator_plus_pushforward(_t7.value, _t8.value, _t7.pushforward, _t8.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t10 = operator_equal_pushforward(& res1, _t9.value, & _d_res1, _t9.pushforward);
// CHECK-NEXT:     TensorD5 _d_one;
// CHECK-NEXT:     TensorD5 one;
// CHECK-NEXT:     operator_call_pushforward(& one, 1, & _d_one, 0);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t11 = operator_plus_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t12 = operator_caret_pushforward(_t11.value, one, _t11.pushforward, _d_one);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t13 = operator_equal_pushforward(& res2, _t12.value, & _d_res2, _t12.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> _t14 = operator_plus_equal_pushforward(res1, res2, _d_res1, _d_res2);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t15 = operator_star_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> _t16 = operator_minus_equal_pushforward(res1, _t15.value, _d_res1, _t15.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t17 = operator_plus_plus_pushforward(& res1, & _d_res1);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t18 = operator_plus_plus_pushforward(& res2, & _d_res2);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t19 = operator_minus_minus_pushforward(& res1, & _d_res1);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t20 = operator_minus_minus_pushforward(& res2, & _d_res2);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5>, Tensor<double, 5> > _t21 = operator_plus_plus_pushforward(& res1, 0, & _d_res1, 0);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5>, Tensor<double, 5> > _t22 = operator_plus_plus_pushforward(& res2, 0, & _d_res2, 0);
// CHECK-NEXT:     return _d_res1;
// CHECK-NEXT: }

TensorD5 fn12(double i, double j) {
  TensorD5 a, b;
  a(7*i);
  b(9*i);
  a[0] += 11*i;
  b[0] += 13*i;
  TensorD5 res1;
  TensorD5 one;
  one(1);
  res1(0);
  res1 += a;
  res1 *= b;
  res1 /= a;
  res1 -= b;
  res1 += a*a/a;
  res1[1] += 17*i;
  res1 ^= one;
  res1 = res1 = res1;
  return res1;
}

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> operator_star_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t0 = operator_star_pushforward(lhs, rhs, _d_lhs, _d_rhs);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t1 = operator_equal_pushforward(& lhs, _t0.value, & _d_lhs, _t0.pushforward);
// CHECK-NEXT:     return {(Tensor<double, 5{{U?}}> &)lhs, (Tensor<double, 5{{U?}}> &)_d_lhs};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> operator_slash_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t0 = operator_slash_pushforward(lhs, rhs, _d_lhs, _d_rhs);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t1 = operator_equal_pushforward(& lhs, _t0.value, & _d_lhs, _t0.pushforward);
// CHECK-NEXT:     return {(Tensor<double, 5{{U?}}> &)lhs, (Tensor<double, 5{{U?}}> &)_d_lhs};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> operator_caret_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t0 = operator_slash_pushforward(lhs, rhs, _d_lhs, _d_rhs);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t1 = operator_equal_pushforward(& lhs, _t0.value, & _d_lhs, _t0.pushforward);
// CHECK-NEXT:     return {(Tensor<double, 5{{U?}}> &)lhs, (Tensor<double, 5{{U?}}> &)_d_lhs};
// CHECK-NEXT: }

// CHECK: TensorD5 fn12_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     TensorD5 _d_a, _d_b;
// CHECK-NEXT:     TensorD5 a, b;
// CHECK-NEXT:     operator_call_pushforward(& a, 7 * i, & _d_a, 7 * _d_i);
// CHECK-NEXT:     operator_call_pushforward(& b, 9 * i, & _d_b, 9 * _d_i);
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t0 = operator_subscript_pushforward(& a, 0, & _d_a, 0);
// CHECK-NEXT:     _t0.pushforward += 11 * _d_i;
// CHECK-NEXT:     _t0.value += 11 * i;
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t1 = operator_subscript_pushforward(& b, 0, & _d_b, 0);
// CHECK-NEXT:     _t1.pushforward += 13 * _d_i;
// CHECK-NEXT:     _t1.value += 13 * i;
// CHECK-NEXT:     TensorD5 _d_res1;
// CHECK-NEXT:     TensorD5 res1;
// CHECK-NEXT:     TensorD5 _d_one;
// CHECK-NEXT:     TensorD5 one;
// CHECK-NEXT:     operator_call_pushforward(& one, 1, & _d_one, 0);
// CHECK-NEXT:     operator_call_pushforward(& res1, 0, & _d_res1, 0);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> _t2 = operator_plus_equal_pushforward(res1, a, _d_res1, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> _t3 = operator_star_equal_pushforward(res1, b, _d_res1, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> _t4 = operator_slash_equal_pushforward(res1, a, _d_res1, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> _t5 = operator_minus_equal_pushforward(res1, b, _d_res1, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t6 = operator_star_pushforward(a, a, _d_a, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t7 = operator_slash_pushforward(_t6.value, a, _t6.pushforward, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> _t8 = operator_plus_equal_pushforward(res1, _t7.value, _d_res1, _t7.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t9 = operator_subscript_pushforward(& res1, 1, & _d_res1, 0);
// CHECK-NEXT:     _t9.pushforward += 17 * _d_i;
// CHECK-NEXT:     _t9.value += 17 * i;
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> _t10 = operator_caret_equal_pushforward(res1, one, _d_res1, _d_one);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t11 = operator_equal_pushforward(& res1, res1, & _d_res1, _d_res1);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t12 = operator_equal_pushforward(& res1, _t11.value, & _d_res1, _t11.pushforward);
// CHECK-NEXT:     return _d_res1;
// CHECK-NEXT: }

TensorD5 fn13(double i, double j) {
  TensorD5 a, b;
  a[0] = i*j;
  b[0] = i*i;
  a[0] += (a<b) + (a>b);
  b[0] += (a<=b) + (a>=b);
  a[0] += (a==b) + (a != b);
  a, b;
  !a;
  auto ap = &a;
  ap->data[1] = 7*i;
  auto b_data = b->data;
  b_data[1] = i*j;
  a = a % b;
  a %= b;
  ~a;
  a[2] = (a<<b) + (a>>b);
  b[2] = (a&&b) + (a||b);
  a <<= b;
  b >>= a;
  a[3] = (a&b) + (a|b);
  a |= b;
  b &= a;
  return a + b;
}

// CHECK: clad::ValueAndPushforward<bool, bool> operator_less_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     double _d_lsum, _d_rsum;
// CHECK-NEXT:     double lsum, rsum;
// CHECK-NEXT:     _d_lsum = _d_rsum = 0;
// CHECK-NEXT:     lsum = rsum = 0;
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_lsum += _d_lhs.data[i];
// CHECK-NEXT:             lsum += lhs.data[i];
// CHECK-NEXT:             _d_rsum += _d_lhs.data[i];
// CHECK-NEXT:             rsum += lhs.data[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_greater_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     double _d_lsum, _d_rsum;
// CHECK-NEXT:     double lsum, rsum;
// CHECK-NEXT:     _d_lsum = _d_rsum = 0;
// CHECK-NEXT:     lsum = rsum = 0;
// CHECK-NEXT:     {
// CHECK-NEXT:         unsigned int _d_i = 0;
// CHECK-NEXT:         for (unsigned int i = 0; i < 5U; ++i) {
// CHECK-NEXT:             _d_lsum += _d_lhs.data[i];
// CHECK-NEXT:             lsum += lhs.data[i];
// CHECK-NEXT:             _d_rsum += _d_lhs.data[i];
// CHECK-NEXT:             rsum += lhs.data[i];
// CHECK-NEXT:         }
// CHECK-NEXT:     }
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_less_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_greater_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_equal_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_exclaim_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: void operator_comma_pushforward(const Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, const Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT: }

// CHECK: void operator_exclaim_pushforward(const Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &_d_lhs) {
// CHECK-NEXT: }

// CHECK: inline clad::ValueAndPushforward<Tensor<double, 5> *, Tensor<double, 5> *> operator_amp_pushforward(Tensor<double, 5> *self, Tensor<double, 5> *_d_this) {
// CHECK-NEXT:     return {self, _d_this};
// CHECK-NEXT: }

// CHECK: inline clad::ValueAndPushforward<Tensor<double, 5> *, Tensor<double, 5> *> operator_arrow_pushforward(Tensor<double, 5> *self, Tensor<double, 5> *_d_this) {
// CHECK-NEXT:     return {self, _d_this};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > operator_percent_pushforward(const Tensor<double, 5{{U?}}> &a, const Tensor<double, 5{{U?}}> &b, const Tensor<double, 5{{U?}}> &_d_a, const Tensor<double, 5{{U?}}> &_d_b) {
// CHECK-NEXT:     return {a, _d_a};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> operator_percent_equal_pushforward(Tensor<double, 5{{U?}}> &a, const Tensor<double, 5{{U?}}> &b, Tensor<double, 5{{U?}}> &_d_a, const Tensor<double, 5{{U?}}> &_d_b) {
// CHECK-NEXT:     return {(Tensor<double, 5{{U?}}> &)a, (Tensor<double, 5{{U?}}> &)_d_a};
// CHECK-NEXT: }

// CHECK: void operator_tilde_pushforward(const Tensor<double, 5{{U?}}> &a, const Tensor<double, 5{{U?}}> &_d_a) {
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_less_less_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_greater_greater_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_AmpAmp_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_pipe_pipe_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_less_less_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_greater_greater_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_amp_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_pipe_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_pipe_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: clad::ValueAndPushforward<bool, bool> operator_amp_equal_pushforward(Tensor<double, 5{{U?}}> &lhs, const Tensor<double, 5{{U?}}> &rhs, Tensor<double, 5{{U?}}> &_d_lhs, const Tensor<double, 5{{U?}}> &_d_rhs) {
// CHECK-NEXT:     return {(bool)1, (bool)0};
// CHECK-NEXT: }

// CHECK: TensorD5 fn13_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     TensorD5 _d_a, _d_b;
// CHECK-NEXT:     TensorD5 a, b;
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t0 = operator_subscript_pushforward(& a, 0, & _d_a, 0);
// CHECK-NEXT:     _t0.pushforward = _d_i * j + i * _d_j;
// CHECK-NEXT:     _t0.value = i * j;
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t1 = operator_subscript_pushforward(& b, 0, & _d_b, 0);
// CHECK-NEXT:     _t1.pushforward = _d_i * i + i * _d_i;
// CHECK-NEXT:     _t1.value = i * i;
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t2 = operator_subscript_pushforward(& a, 0, & _d_a, 0);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t3 = operator_less_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t4 = operator_greater_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     _t2.pushforward += _t3.pushforward + _t4.pushforward;
// CHECK-NEXT:     _t2.value += _t3.value + _t4.value;
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t5 = operator_subscript_pushforward(& b, 0, & _d_b, 0);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t6 = operator_less_equal_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t7 = operator_greater_equal_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     _t5.pushforward += _t6.pushforward + _t7.pushforward;
// CHECK-NEXT:     _t5.value += _t6.value + _t7.value;
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t8 = operator_subscript_pushforward(& a, 0, & _d_a, 0);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t9 = operator_equal_equal_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t10 = operator_exclaim_equal_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     _t8.pushforward += _t9.pushforward + _t10.pushforward;
// CHECK-NEXT:     _t8.value += _t9.value + _t10.value;
// CHECK-NEXT:     operator_comma_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     operator_exclaim_pushforward(a, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> *, Tensor<double, 5> *> _t11 = operator_amp_pushforward(& a, & _d_a);
// CHECK-NEXT:     Tensor<double, 5> *_d_ap = _t11.pushforward;
// CHECK-NEXT:     Tensor<double, 5> *ap = _t11.value;
// CHECK-NEXT:     _d_ap->data[1] = 7 * _d_i;
// CHECK-NEXT:     ap->data[1] = 7 * i;
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> *, Tensor<double, 5> *> _t12 = operator_arrow_pushforward(& b, & _d_b);
// CHECK-NEXT:     double *_d_b_data = _t12.pushforward->data;
// CHECK-NEXT:     double *b_data = _t12.value->data;
// CHECK-NEXT:     _d_b_data[1] = _d_i * j + i * _d_j;
// CHECK-NEXT:     b_data[1] = i * j;
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t13 = operator_percent_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5> &, Tensor<double, 5> &> _t14 = operator_equal_pushforward(& a, _t13.value, & _d_a, _t13.pushforward);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}> &, Tensor<double, 5{{U?}}> &> _t15 = operator_percent_equal_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     operator_tilde_pushforward(a, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t16 = operator_subscript_pushforward(& a, 2, & _d_a, 0);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t17 = operator_less_less_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t18 = operator_greater_greater_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     _t16.pushforward = _t17.pushforward + _t18.pushforward;
// CHECK-NEXT:     _t16.value = _t17.value + _t18.value;
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t19 = operator_subscript_pushforward(& b, 2, & _d_b, 0);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t20 = operator_AmpAmp_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t21 = operator_pipe_pipe_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     _t19.pushforward = _t20.pushforward + _t21.pushforward;
// CHECK-NEXT:     _t19.value = _t20.value + _t21.value;
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t22 = operator_less_less_equal_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t23 = operator_greater_greater_equal_pushforward(b, a, _d_b, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<double &, double &> _t24 = operator_subscript_pushforward(& a, 3, & _d_a, 0);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t25 = operator_amp_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t26 = operator_pipe_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     _t24.pushforward = _t25.pushforward + _t26.pushforward;
// CHECK-NEXT:     _t24.value = _t25.value + _t26.value;
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t27 = operator_pipe_equal_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     clad::ValueAndPushforward<bool, bool> _t28 = operator_amp_equal_pushforward(b, a, _d_b, _d_a);
// CHECK-NEXT:     clad::ValueAndPushforward<Tensor<double, 5{{U?}}>, Tensor<double, 5{{U?}}> > _t29 = operator_plus_pushforward(a, b, _d_a, _d_b);
// CHECK-NEXT:     return _t29.pushforward;
// CHECK-NEXT: }

using vectorD = std::vector<double>;

double fn14(double i, double j) {
  vectorD v;
  v.resize(5, 0);
  v[0] = 9 * i;
  v[1] = 11 * i;
  auto b = std::begin(v);
  auto e = std::end(v);
  auto res = std::accumulate(b, e, 0.00);
  return res;
}

// CHECK: double fn14_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     vectorD _d_v;
// CHECK-NEXT:     vectorD v;
// CHECK-NEXT:     clad::custom_derivatives::class_functions::resize_pushforward(&v, 5, 0, &_d_v, 0, 0);
// CHECK-NEXT:     {{.*}}ValueAndPushforward<{{.*}}, {{.*}}> _t0 = clad::custom_derivatives::class_functions::operator_subscript_pushforward(&v, 0, &_d_v, 0);
// CHECK-NEXT:     _t0.pushforward = 9 * _d_i;
// CHECK-NEXT:     _t0.value = 9 * i;
// CHECK-NEXT:     {{.*}}ValueAndPushforward<{{.*}}, {{.*}}> _t1 = clad::custom_derivatives::class_functions::operator_subscript_pushforward(&v, 1, &_d_v, 0);
// CHECK-NEXT:     _t1.pushforward = 11 * _d_i;
// CHECK-NEXT:     _t1.value = 11 * i;
// CHECK-NEXT:     clad::ValueAndPushforward<{{.*}}, {{.*}}> _t2 = std::begin_pushforward(v, _d_v);
// CHECK-NEXT:     {{.*}} _d_b = _t2.pushforward;
// CHECK-NEXT:     {{.*}} b = _t2.value;
// CHECK-NEXT:     clad::ValueAndPushforward<{{.*}}, {{.*}}> _t3 = std::end_pushforward(v, _d_v);
// CHECK-NEXT:     {{.*}} _d_e = _t3.pushforward;
// CHECK-NEXT:     {{.*}} e = _t3.value;
// CHECK-NEXT:     clad::ValueAndPushforward<double, double> _t4 = std::accumulate_pushforward(b, e, 0., _d_b, _d_e, 0.);
// CHECK-NEXT:     double _d_res = _t4.pushforward;
// CHECK-NEXT:     double res = _t4.value;
// CHECK-NEXT:     return _d_res;
// CHECK-NEXT: }

using pairdd = std::pair<double, double>;
using pair_of_pairdd = std::pair<pairdd, pairdd>;

double fn15(pairdd u, pairdd v) {
  return u.first + 2*v.first;
}

// CHECK: double fn15_darg0_first(pairdd u, pairdd v) {
// CHECK-NEXT:     pairdd _d_u = clad::zero_like(u);
// CHECK-NEXT:     _d_u.first = 1;
// CHECK-NEXT:     pairdd _d_v = clad::zero_like(v);
// CHECK-NEXT:     return _d_u.first + 2 * _d_v.first;
// CHECK-NEXT: }

double fn16(pair_of_pairdd u, pair_of_pairdd v) {
  return u.first.first + 2*v.second.second;
}

// CHECK: double fn16_darg1_second_second(pair_of_pairdd u, pair_of_pairdd v) {
// CHECK-NEXT:     pair_of_pairdd _d_u = clad::zero_like(u);
// CHECK-NEXT:     pair_of_pairdd _d_v = clad::zero_like(v);
// CHECK-NEXT:     _d_v.second.second = 1;
// CHECK-NEXT:     return _d_u.first.first + 2 * _d_v.second.second;
// CHECK-NEXT: }


struct A {
  double mem;
  A(double p_mem = 0) : mem(p_mem) {}
};

struct B : public A {
  double mem;
  B(double p_mem = 0) : A(0), mem(p_mem) {}
};

double fn17(A a, B b) {
  return a.mem * b.mem;
}

// CHECK: double fn17_darg1_mem(A a, B b) {
// CHECK-NEXT:     A _d_a = clad::zero_like(a);
// CHECK-NEXT:     B _d_b = clad::zero_like(b);
// CHECK-NEXT:     _d_b.mem = 1;
// CHECK-NEXT:     double &_t0 = a.mem;
// CHECK-NEXT:     double &_t1 = b.mem;
// CHECK-NEXT:     return _d_a.mem * _t1 + _t0 * _d_b.mem;
// CHECK-NEXT: }

double fn18(double i, double j) {
  A v[2] = {2, 3};
  v[0] = 9 * i;
  return v[0].mem;
}

// CHECK: double fn18_darg0(double i, double j) {
// CHECK-NEXT:     double _d_i = 1;
// CHECK-NEXT:     double _d_j = 0;
// CHECK-NEXT:     A _d_v[2] = {0, 0};
// CHECK-NEXT:     A v[2] = {2, 3};
// CHECK-NEXT:     clad::ValueAndPushforward<A &, A &> _t0 = operator_equal_pushforward(&v[0], 9 * i, &_d_v[0], 9 * _d_i);
// CHECK-NEXT:     return _d_v[0].mem;
// CHECK-NEXT: }

struct MoveOnly {
  double value;

  explicit MoveOnly(double x) : value(x) {}
  MoveOnly(const MoveOnly&) = delete;
  MoveOnly(MoveOnly&&) = default;
};

namespace clad::custom_derivatives::class_functions {
clad::ValueAndPushforward<MoveOnly, MoveOnly>
constructor_pushforward(clad::Tag<MoveOnly>, double x, double d_x) {
  return {MoveOnly(x), MoveOnly(d_x)};
}
} // namespace clad::custom_derivatives::class_functions

double moveOnlySquare(double x) {
  MoveOnly object(x);
  return object.value * object.value;
}

// CHECK: double moveOnlySquare_darg0(double x) {
// CHECK: constructor_pushforward
// CHECK: MoveOnly _d_object(static_cast<MoveOnly &&>(_t0.pushforward));
// CHECK: MoveOnly object(static_cast<MoveOnly &&>(_t0.value));

template<unsigned N>
void print(const Tensor<double, N>& t) {
  for (int i=0; i<N; ++i) {
    test_utils::print(t.data[i]);
    if (i != N-1)
      printf(", ");
  }
}

// The tangent of a default-initialized aggregate starts at zero, not at the
// values its default member initializers give.
struct Gain {
  double k = 3;
  double scale(double x) const { return k * x * x; }
};
double fn19(double x) {
  Gain g;
  return g.scale(x);
}

// An integer has no tangent to construct with: the tangent object takes the
// integer's value, which the constructor checks.
struct Sliced {
  double ds;
  int n;
  Sliced(double ds_, int n_) : ds(ds_), n(n_) {
    if (n_ <= 0)
      throw std::invalid_argument("n must be > 0");
  }
  double step() const { return ds / n; }
};
double fnSliced(double x) {
  Sliced s(x, 4);
  return s.step();
}

// CHECK: double fnSliced_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     Sliced _d_s{_d_x, 4};
// CHECK-NEXT:     Sliced s{x, 4};

// An integer that sets a real is a constant: its tangent stays 0.
struct FromInt {
  double v;
  FromInt(int n) : v(n) {}
};
double fnFromInt(double x) {
  FromInt s(3);
  return s.v * x;
}

// CHECK: double fnFromInt_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     FromInt _d_s(0);
// CHECK-NEXT:     FromInt s(3);

// An integer handed on to a member's constructor that only counts with it.
struct Count {
  int n;
  Count(int n_) : n(n_) {
    if (n_ <= 0)
      throw std::invalid_argument("n must be > 0");
  }
};
struct Mesh {
  double ds;
  Count c;
  Mesh(double ds_, int n_) : ds(ds_), c(n_) {}
};
double fnMesh(double x) {
  Mesh m(x, 4);
  return m.ds / m.c.n;
}

// CHECK: double fnMesh_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     Mesh _d_m{_d_x, 4};
// CHECK-NEXT:     Mesh m{x, 4};

// Handed on to a constructor that makes a real of it, or computed with, the
// integer is not only a count: its tangent stays 0.
struct HoldsFromInt {
  FromInt f;
  HoldsFromInt(int n) : f(n) {}
};
struct MeshNext {
  Count c;
  MeshNext(int n) : c(n + 1) {}
};
double fnNotCounts(double x) {
  HoldsFromInt h(3);
  MeshNext m(0);
  return h.f.v * m.c.n * x;
}

// CHECK: double fnNotCounts_darg0(double x) {
// CHECK-NEXT:     double _d_x = 1;
// CHECK-NEXT:     HoldsFromInt _d_h(0);
// CHECK-NEXT:     HoldsFromInt h(3);
// CHECK-NEXT:     MeshNext _d_m(0);
// CHECK-NEXT:     MeshNext m(0);

int main() {
  INIT_DIFFERENTIATE(fn1, "i");
  INIT_DIFFERENTIATE(fn2, "i");
  INIT_DIFFERENTIATE(fn3, "i");
  INIT_DIFFERENTIATE(fn4, "i");
  INIT_DIFFERENTIATE(fn5, "i");
  INIT_DIFFERENTIATE(fn6, "i");
  INIT_DIFFERENTIATE(fn7, "i");
  INIT_DIFFERENTIATE(fn8, "i");
  INIT_DIFFERENTIATE(fn9, "i");
  INIT_DIFFERENTIATE(fn10, "i");
  INIT_DIFFERENTIATE(fn11, "i");
  INIT_DIFFERENTIATE(fn12, "i");
  INIT_DIFFERENTIATE(fn13, "i");
  INIT_DIFFERENTIATE(fn14, "i");
  INIT_DIFFERENTIATE(fn15, "u.first");
  INIT_DIFFERENTIATE(fn16, "v.second.second");
  INIT_DIFFERENTIATE(fn17, "b.mem");
  INIT_DIFFERENTIATE(fn18, "i");
  INIT_DIFFERENTIATE(fn19, "x");
  auto d_move_only = clad::differentiate(moveOnlySquare, "x");

  TensorD5 t;
  t.updateTo(5);
  complexD c(3, 5);

  TEST_DIFFERENTIATE(fn1, 3, 5);  // CHECK-EXEC: {3.00, 3.00}
  TEST_DIFFERENTIATE(fn2, 3, 5);  // CHECK-EXEC: {0.00, 0.00}
  TEST_DIFFERENTIATE(fn3, 3, 5);  // CHECK-EXEC: {0.00, 0.00}
  TEST_DIFFERENTIATE(fn4, 3, 5);  // CHECK-EXEC: {0.00, 0.00}
  TEST_DIFFERENTIATE(fn5, 3, 5);  // CHECK-EXEC: {1.00, 2.00, 3.00, 4.00, 5.00}
  TEST_DIFFERENTIATE(fn6, t, 3);  // CHECK-EXEC: {30.00}
  TEST_DIFFERENTIATE(fn7, 3, 5);  // CHECK-EXEC: {35.00, 35.00, 35.00, 35.00, 35.00}
  TEST_DIFFERENTIATE(fn8, 3, t);  // CHECK-EXEC: {210.00, 270.00}
  TEST_DIFFERENTIATE(fn9, 3, c);  // CHECK-EXEC: {27.00, 1458.00}
  TEST_DIFFERENTIATE(fn10, 3, 5); // CHECK-EXEC: {24.00, 18.00}
  TEST_DIFFERENTIATE(fn11, 3, 5); // CHECK-EXEC: {40.00, 16.00, 16.00, 16.00, 16.00}
  TEST_DIFFERENTIATE(fn12, 3, 5); // CHECK-EXEC: {18.00, 24.00, 7.00, 7.00, 7.00}
  TEST_DIFFERENTIATE(fn13, 3, 5); // CHECK-EXEC: {11.00, 12.00, 0.00, 0.00, 0.00}
  TEST_DIFFERENTIATE(fn14, 3, 5); // CHECK-EXEC: {20.00}
  TEST_DIFFERENTIATE(fn15, pairdd(), pairdd());                   // CHECK-EXEC: {1.00}
  TEST_DIFFERENTIATE(fn16, pair_of_pairdd(), pair_of_pairdd());   // CHECK-EXEC: {2.00}
  TEST_DIFFERENTIATE(fn17, A(3.00), B(5.00));   // CHECK-EXEC: {3.00}
  TEST_DIFFERENTIATE(fn18, 7, 3);   // CHECK-EXEC: {9.00}
  TEST_DIFFERENTIATE(fn19, 2);   // CHECK-EXEC: {12.00}

  printf("%.2f\n", clad::differentiate(fnSliced, 0).execute(2)); // CHECK-EXEC: 0.25
  printf("%.2f\n", clad::differentiate(fnFromInt, 0).execute(2)); // CHECK-EXEC: 3.00
  printf("%.2f\n", clad::differentiate(fnMesh, 0).execute(2)); // CHECK-EXEC: 0.25
  printf("%.2f\n", clad::differentiate(fnNotCounts, 0).execute(2)); // CHECK-EXEC: 3.00
  printf("move-only: %.4f\n", d_move_only.execute(3.0)); // CHECK-EXEC: move-only: 6.0000
}
