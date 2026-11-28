// RUN: %cladclang %s -I%S/../../include -oAccessCheck.out 2>&1 | %filecheck %s
// RUN: ./AccessCheck.out 2>&1 | %filecheck_exec %s

// clad::check_access runs a function with every load and store it makes
// checked against its access summary, and against where the analysis said
// the expression making it lands: the location, and the elements in the
// iteration it is in. A summary, a pointer offset or a shifted index the
// analysis got wrong shows at the access.

#include "clad/Differentiator/AccessCheck.h"
#include "clad/Differentiator/Differentiator.h"

#include <cstdio>

// q is p + 1: q[0] is p[1], q[1] is p[2].
void viaOffset(double* p) {
  double* q = p + 1;
  q[0] = q[0] * 2;
  q[1] = 3;
}

// Each iteration reads a[i + 1] and writes a[i].
void shiftDown(double* a, int n) {
  for (int i = 0; i < n - 1; ++i)
    a[i] = a[i + 1];
}

// p moves within a: after `p += 1`, p[0] is a[1]. Its target is known, its
// offset no longer, so the access is somewhere in *a, not at *a[0].
void moved(double* a) {
  double* p = a;
  p += 1;
  p[0] = 2;
}

// The callee moves p through the reference it is bound to.
void stepRef(double*& q) { q += 1; }
void movedByCallee(double* a) {
  double* p = a;
  stepRef(p);
  p[0] = 3;
}

// Each case below is one where the summary was wrong, and a gradient computed
// from it with it.

// The write to p[k % 2] may miss p[1], so p[1] is read as it was on entry:
// p's IN region has to hold it. It did not while an inexact write counted as
// covering what it might write.
void squareSecond(double* p, int k) {
  p[k % 2] = 1;
  p[1] = p[1] * p[1];
}

// The constructor reads q[0]: p's READ and IN regions have to hold it. They
// did not while a constructor's pointer arguments were walked as values.
struct Snap {
  double v;
  explicit Snap(const double* q) : v(q[0]) {}
};
void squareInPlace(double* p) {
  Snap s(p);
  p[0] = s.v * s.v;
}

// A local reference to *b writes *b: b's WRITE region has to hold it.
struct Pair {
  double v[2];
};
void viaLocalReference(double k, Pair* b) {
  Pair& r = *b;
  r.v[1] = k * r.v[1];
}

int main() {
  double p[3] = {1, 2, 0};
  clad::check_access(viaOffset).execute(p);
  double a[4] = {1, 2, 3, 4};
  clad::check_access(shiftDown).execute(a, 4);
  double m[3] = {0, 0, 0}, c[3] = {0, 0, 0};
  clad::access_check::Buffer BM(m, 3), BC(c, 3);
  clad::check_access(moved).execute(m);
  clad::check_access(movedByCallee).execute(c);
  double s[2] = {3, 4};
  clad::check_access(squareSecond).execute(s, 0);
  double t[1] = {3};
  clad::check_access(squareInPlace).execute(t);
  Pair pr = {{1, 2}};
  clad::check_access(viaLocalReference).execute(2.0, &pr);
  std::printf("%.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f %zu %d\n", p[1], p[2],
              a[2], m[1], c[1], s[1], t[0], pr.v[1],
              clad::access_check::Violations,
              clad::access_check::Checked > 20);
  // CHECK-EXEC-NOT: clad access check
  // CHECK-EXEC: 4.0 3.0 4.0 2.0 3.0 16.0 9.0 4.0 0 1
}
