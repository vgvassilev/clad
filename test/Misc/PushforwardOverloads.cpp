// REQUIRES: clang-repl
// UNSUPPORTED: clang-14, clang-15, clang-16, clang-17, clang-18
// RUN: cat %s | %clang-repl -Xcc -fplugin=%cladlib -Xcc -I%S/../../include \
// RUN:   -Xcc -I%clad_gen_incl -Xcc -DGENERATED_TYPE=int -Xcc -DCUSTOM_TYPE=double \
// RUN:   2>&1 | %filecheck %s
// RUN: cat %s | %clang-repl -Xcc -fplugin=%cladlib -Xcc -I%S/../../include \
// RUN:   -Xcc -I%clad_gen_incl -Xcc -DGENERATED_TYPE=double -Xcc -DCUSTOM_TYPE=int \
// RUN:   2>&1 | %filecheck %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>

template <class T> double scale(double x, T n) { return x * x * n; }
namespace clad::custom_derivatives { \
  using V = ValueAndPushforward<double, double>; \
  template <class T> V scale_pushforward(double x, T n, double dx, T dn) { \
    return {x * x * n, 2 * x * dx * n + x * x * dn}; \
  } \
}

double first(double x) { return scale(x, GENERATED_TYPE(3)); }
double second(double x) { return scale(x, CUSTOM_TYPE(3)); }
std::printf("first = %.2f\n", clad::differentiate<2>(first, 0).execute(4.));
// CHECK: first = 6.00

namespace clad::custom_derivatives { \
  ValueAndPushforward<V, V> scale_pushforward_pushforward( \
      double, CUSTOM_TYPE, double, CUSTOM_TYPE, \
      double, CUSTOM_TYPE, double, CUSTOM_TYPE) { \
    return {{0., 0.}, {0., 83.}}; \
  } \
}
std::printf("second = %.2f\n", clad::differentiate<2>(second, 0).execute(4.));
std::printf("again = %.2f\n", clad::differentiate<2>(first, 0).execute(4.));
// CHECK: second = 83.00
// CHECK: again = 6.00
%quit
