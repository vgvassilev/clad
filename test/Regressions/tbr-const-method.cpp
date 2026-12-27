// RUN: %cladclang %s -I%S/../../include -otbr-const-method.out
// RUN: ./tbr-const-method.out | %filecheck_exec %s
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s \
// RUN:   -I%S/../../include -otbr-const-method.out
// RUN: ./tbr-const-method.out | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

struct Number {
  double v;
  double square() const { return v * v; }
};

struct Ref {
  double* p;
  double& get() const { return *p; }
};

struct Scale {
  double k;
  double operator()(double y) const { return k * y; }
};

double overwritten(double x) {
  Number n{x};
  double r = n.square();
  n.v = 1;
  return r;
}

double in_loop(double x) {
  Number n{x};
  for (int i = 0; i < 2; ++i)
    n.v = n.square() * x;
  return n.v;
}

double through_reference(double x) {
  double b = x;
  Ref r{&b};
  r.get() = r.get() * r.get();
  r.get() = r.get() * x;
  return r.get();
}

double const_operator(double x) {
  Scale s{x};
  double r = s(x);
  s.k = 1;
  return r;
}

#define TEST(F)                                                                \
  {                                                                            \
    double dx = 0;                                                             \
    clad::gradient(F).execute(2, &dx);                                         \
    printf("%.2f\n", dx);                                                      \
  }

int main() {
  TEST(overwritten)       // CHECK-EXEC: 4.00
  TEST(in_loop)           // CHECK-EXEC-NEXT: 448.00
  TEST(through_reference) // CHECK-EXEC-NEXT: 12.00
  TEST(const_operator)    // CHECK-EXEC-NEXT: 4.00
}
