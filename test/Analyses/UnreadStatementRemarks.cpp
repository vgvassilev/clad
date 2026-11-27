// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=liveness \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 | %filecheck %s

// A gradient or a pullback does not compute the value its function returns.
// A statement that computes only that, and is not a call, clad still runs in
// the forward sweep: -Rclad-analysis=liveness says so.

#include "clad/Differentiator/Differentiator.h"

double dist2(int d, const double* a, const double* b) {
  double dist = 0;
  for (int i = 0; i < d; i++)
    dist += (a[i] - b[i]) * (a[i] - b[i]);
  // CHECK: :[[@LINE-2]]:3: remark: clad runs this in the forward sweep, although nothing reads what it computes there
  // CHECK: :[[@LINE-3]]:3: note: this is not a call, and clad leaves out of the forward sweep only calls so far
  // CHECK: :[[@LINE-4]]:3: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
  return dist;
}

// The loop's sum is scaled before it is returned: the reverse of the return
// reads it.
double scaled(int d, const double* a) {
  double s = 0;
  for (int i = 0; i < d; i++)
    s += a[i] * a[i];
  return 2 * s;
}

// What the loop writes, a caller sees.
double into(int d, const double* a, double* out) {
  for (int i = 0; i < d; i++)
    out[i] = a[i] * a[i];
  return out[0];
}

// A pointer to the sum could read it anywhere.
double viaPointer(int d, const double* a) {
  double s = 0;
  double* p = &s;
  for (int i = 0; i < d; i++)
    s += a[i] * a[i];
  return *p;
}

// The pullbacks of dist2 and of the others are planned as calls of f. Only
// dist2's loop is reported.
double f(const double* a, const double* b, double* out) {
  return dist2(3, a, b) + scaled(3, a) + into(3, a, out) + viaPointer(3, a);
}

void grad() { clad::gradient(f); }

// The same in a body clad generates: the pullback of the pushforward of
// shifted runs the loop of the pushforward for {dist, _d_dist}. The remark
// lands on that loop's block in the generated code, which has its lines only
// once it is printed.
double shifted(int d, const double* a, double t) {
  double dist = 0;
  for (int i = 0; i < d; i++)
    dist += (a[i] - t) * (a[i] - t);
  return dist;
}

double g(double t, const double* a) { return shifted(3, a, t); }
double g_darg0(double t, const double* a);

void second() {
  clad::differentiate(g, "t");
  clad::gradient(g_darg0, "a");
}

// CHECK: <clad generated code>:{{[0-9]+}}:{{[0-9]+}}: remark: clad runs this in the forward sweep, although nothing reads what it computes there
// CHECK: <clad generated code>:{{[0-9]+}}:{{[0-9]+}}: note: this is not a call, and clad leaves out of the forward sweep only calls so far
// CHECK: <clad generated code>:{{[0-9]+}}:{{[0-9]+}}: note: to avoid this, make it a call whose results nothing reads (CLAD1006)
// CHECK-NOT: remark:
