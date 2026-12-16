// RUN: %cladclang -std=c++17 -I%S/../../include %s -o %t
// RUN: %t | %filecheck_exec %s

// The reverse sweep of a checkpointed loop runs its body again, so it reads
// every value the body reads, not only those an adjoint needs. TBR once took
// such a value to be unneeded: the index was not stepped back, a value written
// after the loop was not put back, and every recomputed iteration read what
// the forward sweep left.

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double g(double* p, const double* x) { return p[0] * x[0] * x[0]; }

// The trapezoidal integral of p[0] * x^2 over [0, 1] in ten steps, as RooFit
// generates one: the index is only a factor of the step size. The reverse
// sweeps of the three loops step the index back in different ways.

double counted(double* p, int) {
  double res = 0.0;
  double x[1];
  const int n = 10;
  double eps = 1.0 / n;
#pragma clad checkpoint loop
  for (int i = 0; i < n; ++i) {
    x[0] = eps * i;
    double a = g(p, x);
    x[0] = eps * (i + 1);
    double b = g(p, x);
    res += (a + b) * 0.5 * eps;
  }
  return res;
}

double runtime_bound(double* p, int n) {
  double res = 0.0;
  double x[1];
  double eps = 1.0 / 10;
#pragma clad checkpoint loop
  for (int i = 0; i < n; ++i) {
    x[0] = eps * i;
    double a = g(p, x);
    x[0] = eps * (i + 1);
    double b = g(p, x);
    res += (a + b) * 0.5 * eps;
  }
  return res;
}

double not_counted(double* p, int n) {
  double res = 0.0;
  double x[1];
  double eps = 1.0 / 10;
#pragma clad checkpoint loop
  for (int i = 0; i < n; i += 1) {
    x[0] = eps * i;
    double a = g(p, x);
    x[0] = eps * (i + 1);
    double b = g(p, x);
    res += (a + b) * 0.5 * eps;
  }
  return res;
}

// The integral in a callee, whose pullback TBR analyses while it is planned.

double callee(double* p, int n) { return runtime_bound(p, n); }

// The index read through a sum.

double summed(double* p, int n) {
  double res = 0.0;
  double x[1];
#pragma clad checkpoint loop
  for (int i = 0; i < n; ++i) {
    x[0] = 1.0 + i;
    res += g(p, x);
  }
  return res;
}

// The index read by a condition.

double branched(double* p, int n) {
  double res = 0.0;
  double x[1];
#pragma clad checkpoint loop
  for (int i = 0; i < n; ++i) {
    x[0] = 2.0;
    if (i < 2)
      res += g(p, x);
  }
  return res;
}

// The index read by a declaration of two variables, which the CFG splits.

double declared(double* p, int n) {
  double res = 0.0;
  double x[1];
#pragma clad checkpoint loop
  for (int i = 0; i < n; ++i) {
    double a = i, b = 2 * i;
    x[0] = a + b;
    res += g(p, x);
  }
  return res;
}

// A value the loop reads, written again after the loop.

double overwritten(double* p, int n) {
  double res = 0.0;
  double x[1];
  double c = 1.0;
  int i = 0;
#pragma clad checkpoint loop
  while (i < n) {
    x[0] = 1.0 + c;
    res += g(p, x);
    ++i;
  }
  c = 3.0;
  x[0] = c;
  res += g(p, x);
  return res;
}

// Elements read through pointers the function never writes, and written
// after the loop.

struct Point {
  double v;
};

double pointed(double* p, int n) {
  double res = 0.0;
  double x[1];
  double buf[3] = {1.0, 2.0, 3.0};
  Point pt{1.0};
  double* w = buf;
  Point* q = &pt;
#pragma clad checkpoint loop
  for (int i = 0; i < n; ++i) {
    x[0] = w[i] + *w + q->v;
    res += g(p, x);
  }
  w[0] = 5.0;
  q->v = 5.0;
  return res;
}

// The index read in a loop inside the checkpointed one.

double nested(double* p, int n) {
  double res = 0.0;
  double x[1];
#pragma clad checkpoint loop
  for (int i = 0; i < n; ++i) {
    int k = 0;
    do {
      x[0] = 1.0 + i + k;
      res += g(p, x);
      ++k;
    } while (k < 2);
  }
  return res;
}

// A checkpointed loop inside another one, which declares the inner index.

double both_checkpointed(double* p, int n) {
  double res = 0.0;
  double x[1];
#pragma clad checkpoint loop
  for (int i = 0; i < n; ++i) {
#pragma clad checkpoint loop
    for (int j = 0; j < 2; ++j) {
      x[0] = 1.0 + i + j;
      res += g(p, x);
    }
  }
  return res;
}

int main() {
  double p[1] = {2.0};
  double dp[1] = {0};
  auto d_counted = clad::gradient(counted, "p");
  d_counted.execute(p, 10, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 0.335000

  dp[0] = 0;
  auto d_runtime_bound = clad::gradient(runtime_bound, "p");
  d_runtime_bound.execute(p, 10, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 0.335000

  dp[0] = 0;
  auto d_not_counted = clad::gradient(not_counted, "p");
  d_not_counted.execute(p, 10, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 0.335000

  dp[0] = 0;
  auto d_callee = clad::gradient(callee, "p");
  d_callee.execute(p, 10, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 0.335000

  // 1 + 4 + 9.
  dp[0] = 0;
  auto d_summed = clad::gradient(summed, "p");
  d_summed.execute(p, 3, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 14.000000

  // 4 for each of the first two iterations.
  dp[0] = 0;
  auto d_branched = clad::gradient(branched, "p");
  d_branched.execute(p, 4, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 8.000000

  // 0 + 9 + 36.
  dp[0] = 0;
  auto d_declared = clad::gradient(declared, "p");
  d_declared.execute(p, 3, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 45.000000

  // 4 for each of the four iterations, and 9 after them.
  dp[0] = 0;
  auto d_overwritten = clad::gradient(overwritten, "p");
  d_overwritten.execute(p, 4, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 25.000000

  // 9 + 16 + 25.
  dp[0] = 0;
  auto d_pointed = clad::gradient(pointed, "p");
  d_pointed.execute(p, 3, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 50.000000

  // (1 + 4) + (4 + 9).
  dp[0] = 0;
  auto d_nested = clad::gradient(nested, "p");
  d_nested.execute(p, 2, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 18.000000

  // As nested.
  dp[0] = 0;
  auto d_both_checkpointed = clad::gradient(both_checkpointed, "p");
  d_both_checkpointed.execute(p, 2, dp);
  printf("%.6f\n", dp[0]); // CHECK-EXEC: 18.000000
}
