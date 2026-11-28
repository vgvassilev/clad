// RUN: %cladclang %s -I%S/../../include -Xclang -plugin-arg-clad -Xclang -fdump-analysis=access -oCallEdges.out 2>&1 | FileCheck %s
// RUN: ./CallEdges.out | %filecheck_exec %s

// For each call in a differentiated function, the access analysis says
// whether the callee's pullback needs saved state, and whether the call
// contributes nothing to the derivative.
//
// state=needed when the callee writes memory that the caller read before the
// call (the reverse of those earlier statements runs after the pullback and
// needs the old values), or memory the callee reads before writing it (a
// pullback that re-runs the callee needs the values it started from).
//
// dead=yes when the call's value is unused and everything it writes is a
// local of the caller that nothing reads afterwards.

#include "clad/Differentiator/Differentiator.h"

#include "clad/Differentiator/STLBuiltins.h"

#include <cstdio>
#include <vector>

// Writes out[0, n), reads only x.
void scale(const double* x, double* out, int n) {
  for (int i = 0; i < n; ++i)
    out[i] = 2 * x[i];
}

// Reads acc[0] before writing it.
void accum(double* acc, double v) { acc[0] = acc[0] * v; }

// The callee only produces b: nothing to save.
double outputOnly(double x) {
  double a[3] = {x, x, x};
  double b[3];
  scale(a, b, 3);
  return b[0] * b[1];
}
// CHECK: call-edge: outputOnly -> scale: state=none dead=no

// The callee overwrites a[1], which t's reverse reads.
double overwritesRead(double x) {
  double a[2] = {x, 1};
  double t = a[0] * a[1];
  accum(&a[1], x);
  return t + a[1];
}
// CHECK: call-edge: overwritesRead -> accum: state=needed dead=no

// The callee reads acc[0] before it writes it: its replay needs the old value
// even though the caller read nothing before the call.
double readsBeforeWrite(double x) {
  double a[1] = {x};
  accum(a, x);
  return a[0];
}
// CHECK: call-edge: readsBeforeWrite -> accum: state=needed dead=no

// In a loop, an earlier iteration's reads come before the call.
double inLoop(double x) {
  double a[2] = {x, x};
  double s = 0;
  for (int i = 0; i < 2; ++i) {
    s += a[0] * a[1];
    scale(a, a, 1);
  }
  return s;
}
// CHECK: call-edge: inLoop -> scale: state=needed dead=no

// Nothing reads junk afterwards: the call contributes nothing.
double deadCall(double x) {
  double a[2] = {x, x};
  double junk[2];
  scale(a, junk, 2);
  return a[0] * x;
}
// CHECK: call-edge: deadCall -> scale: state=none dead=yes

// The same call writing the caller's own output is visible to its caller.
void writesParam(const double* x, double* out) { scale(x, out, 2); }
double callsWritesParam(double x) {
  double a[2] = {x, x}, b[2];
  writesParam(a, b);
  return b[0];
}
// CHECK: call-edge: writesParam -> scale: state=none dead=no

// Containers are recognized by a property: a class whose own const operator[]
// returns a reference has its elements modeled as an array. v.data() of a
// contiguous one points to those elements.

// data() hands w's elements to the callee, which only writes them.
double vecData(double x) {
  std::vector<double> v(3, x);
  std::vector<double> w(3);
  scale(v.data(), w.data(), 3);
  return w[0] * w[1];
}
// CHECK: call-edge: vecData -> scale: state=none dead=no

// The callee writes v[0] through a reference to the vector, after t read it.
void scaleFirst(std::vector<double>& v) { v[0] = v[0] * 3; }
double vecByRef(double x) {
  std::vector<double> v(2, x);
  double t = v[0] * v[1];
  scaleFirst(v);
  return t + v[0];
}
// CHECK: call-edge: vecByRef -> scaleFirst: state=needed dead=no

// A user type with an element accessor: the callee writes only b[1], which
// nothing read before the call.
struct Buf {
  double d[4];
  double& operator[](int i) { return d[i]; }
  const double& operator[](int i) const { return d[i]; }
};
void setSecond(Buf& b, double x) { b[1] = x; }
double userBuf(double x) {
  Buf b{{x, 0, 0, 0}};
  setSecond(b, x);
  return b[0] * b[1];
}
// CHECK: call-edge: userBuf -> setSecond: state=none dead=no

// operator[] that inserts, as a map's does, has no const overload: the type
// is not a container here, and a call that gets it by reference may write
// anything in it.
struct Table {
  double val[4] = {0, 0, 0, 0};
  int used = 0;
  double& operator[](int i) {
    if (i >= used)
      used = i + 1;
    return val[i];
  }
};
void putSecond(Table& t, double x) { t[1] = x; }
double mapLike(double x) {
  Table t;
  t[0] = x;
  putSecond(t, x);
  return t[0] * t[1];
}
// CHECK: call-edge: mapLike -> putSecond: state=needed dead=no

// Writes p[k % 2], an element the analysis cannot name, then squares p[1].
// The first write may miss p[1], so p[1] is still read as it was on entry.
void squareSecond(double* p, int k) {
  p[k % 2] = 1;
  p[1] = p[1] * p[1];
}

// The callee's replay squares a[1] again unless a is restored first.
double unnamedWrite(double x) {
  double a[2] = {x, x};
  squareSecond(a, 0);
  return a[1];
}
// CHECK: call-edge: unnamedWrite -> squareSecond: state=needed dead=no

// A constructor reads what its pointer and reference arguments point to. A call
// that constructs from a buffer and then overwrites it reads the buffer
// before writing it, so its pullback, which replays it, needs the old value.
struct Snap {
  double v;
  explicit Snap(const double* q) : v(q[0]) {}
};

void squareInPlace(double* p) {
  Snap s(p);
  p[0] = s.v * s.v;
}

double viaPointer(double x) {
  double a[1] = {x};
  squareInPlace(a);
  return a[0];
}
// CHECK: call-edge: viaPointer -> squareInPlace: state=needed dead=no

int main() {
  double d = 0;
  clad::gradient(outputOnly).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 12.00
  d = 0;
  clad::gradient(overwritesRead).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 2.00
  d = 0;
  clad::gradient(readsBeforeWrite).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 3.00
  d = 0;
  clad::gradient(inLoop).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 9.00
  d = 0;
  clad::gradient(deadCall).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 3.00
  d = 0;
  clad::gradient(callsWritesParam).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 2.00
  d = 0;
  clad::gradient(vecData).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 12.00
  d = 0;
  clad::gradient(vecByRef).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 6.00
  d = 0;
  clad::gradient(userBuf).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 3.00
  d = 0;
  clad::gradient(mapLike).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 3.00
  d = 0;
  clad::gradient(unnamedWrite).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 3.00
  d = 0;
  clad::gradient(viaPointer).execute(1.5, &d);
  std::printf("%.2f\n", d); // CHECK-EXEC: 3.00
}
