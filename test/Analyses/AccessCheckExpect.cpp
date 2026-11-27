// RUN: %cladclang %s -I%S/../../include -oAccessCheckExpect.out 2>&1 | %filecheck %s
// RUN: ./AccessCheckExpect.out 2>&1 | %filecheck_exec %s

// Beyond the summaries, the checked clone checks each access against where
// the analysis said the expression making it lands: the location, and the
// elements in the iteration it is in. A pointer offset or a shifted index
// the analysis got wrong shows at the access.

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

int main() {
  double p[3] = {1, 2, 0};
  clad::check_access(viaOffset).execute(p);
  double a[4] = {1, 2, 3, 4};
  clad::check_access(shiftDown).execute(a, 4);
  double m[3] = {0, 0, 0}, c[3] = {0, 0, 0};
  clad::access_check::Buffer BM(m, 3), BC(c, 3);
  clad::check_access(moved).execute(m);
  clad::check_access(movedByCallee).execute(c);
  std::printf("%.1f %.1f %.1f %.1f %.1f %zu %d\n", p[1], p[2], a[2], m[1],
              c[1], clad::access_check::Violations,
              clad::access_check::Checked > 20);
  // CHECK-EXEC-NOT: clad access check
  // CHECK-EXEC: 4.0 3.0 4.0 2.0 3.0 0 1
}
