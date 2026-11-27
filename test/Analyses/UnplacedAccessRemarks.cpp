// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=tbr \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 \
// RUN:   | grep -E "may read or write|cannot tell|CLAD1008" | %filecheck %s

// A read or a call argument whose memory the access layer cannot name makes
// TBR keep every value it could see. -Rclad-analysis=tbr says where.

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"

#include <vector>

double* pick(double* a);

// *p may read a[0], which the write after it changes: a[0] is kept.
double readUnplaced(double x) {
  double a[2] = {x, x};
  double* p = pick(a);
  double r = *p * *p;
  // CHECK: UnplacedAccessRemarks.cpp:[[@LINE-1]]:14: remark: clad keeps values for the reverse sweep that this may read or write
  // CHECK: note: clad cannot tell which memory this reads
  // CHECK: note: to avoid this, make it an access to memory clad can tell apart (CLAD1008)
  a[0] = 0;
  return r;
}

void zero(double* p) { *p = 0; }

// zero may write a[0] through what pick returns: a[0] is kept for the
// product the reverse sweep reads it in.
double writeUnplaced(double x) {
  double a[2] = {x, x};
  double r = a[0] * a[0];
  zero(pick(a));
  // CHECK: UnplacedAccessRemarks.cpp:[[@LINE-1]]:8: remark: clad keeps values for the reverse sweep that this may read or write
  // CHECK: note: clad cannot tell which memory an argument of this call refers to, which the callee writes
  // CHECK: note: to avoid this, make it an access to memory clad can tell apart (CLAD1008)
  return r;
}

double sqRef(const double& v) { return v * v; }
double* where = nullptr;
// What a global pointer points to: the layer does not follow it.
double& at(double* a) { return where[0]; }

// sqRef reads what at returns a reference to, which may be a[0], and the
// write after the call changes a[0]: a[0] is kept.
double callReadUnplaced(double x) {
  double a[2] = {x, x};
  double r = sqRef(at(a));
  // CHECK: UnplacedAccessRemarks.cpp:[[@LINE-1]]:14: remark: clad keeps values for the reverse sweep that this may read or write
  // CHECK: note: clad cannot tell which memory an argument of this call refers to, which the callee reads
  // CHECK: note: to avoid this, make it an access to memory clad can tell apart (CLAD1008)
  a[0] = 0;
  return r;
}

// *i reads through what begin() returns, memory clad cannot place. What
// the loop condition reads of it is needed as the reverse sweep runs the
// loop back, and res is kept for it: the report still points at *i.
double overList(double x) {
  double res = 0;
  auto&& range = {1, 2, 3};
  for (auto i = range.begin(); i != range.end(); i++)
    res += x * (*i);
  // CHECK: UnplacedAccessRemarks.cpp:[[@LINE-1]]:17: remark: clad keeps values for the reverse sweep that this may read or write
  // CHECK: note: clad cannot tell which memory this reads
  // CHECK: note: to avoid this, make it an access to memory clad can tell apart (CLAD1008)
  return res;
}

// An element of a std::vector, passed by reference, is memory the layer
// names: nothing is reported, and the sum after it keeps nothing.
double vectorElement(double x) {
  std::vector<double> v(1);
  v[0] = x;
  double m = 0;
  for (int i = 0; i < 1; i++)
    m = std::max(m, v[i]);
  double s = 0;
  for (int i = 0; i < 1; i++)
    s += v[i];
  return m + s;
}
// CHECK-NOT: CLAD1008

int main() {
  auto a = clad::gradient(readUnplaced);
  auto b = clad::gradient(writeUnplaced);
  auto d = clad::gradient(callReadUnplaced);
  auto e = clad::gradient(overList);
  auto c = clad::gradient(vectorElement);
}
