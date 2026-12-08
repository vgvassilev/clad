// RUN: %cladclang %s -I%S/../../include -o %t -Xclang -plugin-arg-clad \
// RUN:   -Xclang -fgenerate-source-file=%t.inc
// RUN: %t | %filecheck_exec %s
// RUN: clang++ -std=c++17 -D__CLAD__=1 -Wno-unknown-attributes -Werror=unused-value -I%S/../../include \
// RUN:   -I%clad_gen_incl -DGENERATED='"%t.inc"' %s -o %t && %t
// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -disable-tbr %s -I%S/../../include -o %t
// RUN: %t | %filecheck_exec %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

double statement(double x) {
  double a[3] = {x, x * x, 2 * x};
  double s = 0, t = 1;
  int j = 0;
  s += a[j] * x, t *= a[j++] * s;
  return s * t;
}

double loop_body(double x, int n) {
  double a[3] = {x, x * x, 2 * x};
  double s = 0, t = 1;
  int j = 0;
  while (j < n)
    s += a[j] * x, t *= a[j++] * s;
  return s * t;
}

double increment(double x, int n) {
  double a[3] = {x, x * x, 2 * x};
  double s = 0, t = 1;
  int j = 0;
  for (; j < n; s += a[j] * x, t *= a[j++] * s) {
  }
  return s * t;
}

double discarded_value(double x) {
  double a[] = {x, 3 * x, 5 * x};
  int j = 0;
  return (static_cast<void>(j++ + 1), a[j++] * x);
}

double conditional(double x, bool select) {
  double a[] = {x, 3 * x, 5 * x};
  int j = 0;
  return (++j, select ? a[j++] * x : x);
}

int flag;
struct Guard {
  Guard() { flag = 1; }
  ~Guard() { flag = 2; }
};

double& ref(double& x) { return x; }

double reference_result(double x) {
  double a[] = {x, 3 * x, 5 * x};
  double result;
  Guard(), result = ref(a[flag]) * x;
  return result;
}

double temporary(double x) {
  double a[] = {1., 3., 5.};
  int j = 1;
  double result;
  Guard(), (j = 0, result = a[(flag + j++) % 3] * x);
  return result;
}

#ifdef GENERATED
#include GENERATED
int main() {
  double ds = 0, db = 0, di = 0;
  statement_grad(-2, &ds);
  loop_body_grad_0(-2, 1, &db);
  increment_grad_0(-2, 1, &di);
  if (ds != 80 || db != 80 || di != 80)
    return 1;

  double dx = 0;
  temporary_grad(2, &dx);
  if (dx != 3 || flag != 2)
    return 1;
  dx = 0;
  reference_result_grad(2, &dx);
  return dx != 12 || flag != 2;
}
#else
int main() {
  double dx = 0;
  clad::gradient(statement).execute(-2, &dx);
  std::printf("statement: %.17g\n", dx);
  // CHECK-EXEC: statement: 80{{$}}

  auto body = clad::gradient(loop_body, "x");
  auto inc = clad::gradient(increment, "x");
  // One iteration gives x^5 and two give x^9 * (1 + x)^2.
  for (int n = 0; n <= 2; ++n) {
    double db = 0, di = 0;
    body.execute(-2, n, &db);
    inc.execute(-2, n, &di);
    std::printf("%d iterations: %.17g %.17g\n", n, db, di);
  }
  // CHECK-EXEC: 0 iterations: 0 0{{$}}
  // CHECK-EXEC-NEXT: 1 iterations: 80 80{{$}}
  // CHECK-EXEC-NEXT: 2 iterations: 3328 3328{{$}}

  dx = 0;
  clad::gradient(discarded_value).execute(-2, &dx);
  std::printf("discarded value: %.0f\n", dx);
  // CHECK-EXEC: discarded value: -12

  auto cond = clad::gradient(conditional, "x");
  double dt = 0, df = 0;
  cond.execute(-2, true, &dt);
  cond.execute(-2, false, &df);
  std::printf("conditional: %.0f %.0f\n", dt, df);
  // CHECK-EXEC: conditional: -12 1

  dx = 0;
  clad::gradient(temporary).execute(2, &dx);
  std::printf("temporary: %.0f\n", dx);
  // CHECK-EXEC: temporary: 3

  dx = 0;
  clad::gradient(reference_result).execute(2, &dx);
  std::printf("reference result: %.0f\n", dx);
  // CHECK-EXEC: reference result: 12
}
#endif
