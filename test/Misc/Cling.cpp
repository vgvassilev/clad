// REQUIRES: cling
// %cling stands for a path and carries no flags, so the include paths are
// named here -- and clad's public headers expand a table that is rendered into
// the build directory, not committed beside them.
// RUN: cat %s | %cling -D__CLAD__ -I%S/../../include -I%clad_gen_incl 2>&1 \
// RUN:   | FileCheck %s --implicit-check-not "clad generated code" \
// RUN:     --implicit-check-not "error:"

// Clad inside cling, asked for derivatives the way ROOT asks: a derivative
// it can build, one it cannot, and a session that carries on afterwards.

#include "clad/Differentiator/Differentiator.h"
extern "C" int printf(const char*, ...);
#pragma clad OFF

double h(double x) { return x * x * x; }
// Neither copyable nor default-constructible, so clad has no way to declare
// its adjoint and Sema rejects the declaration clad writes.
struct Uncopyable { double v; Uncopyable(double v) : v(v) {} Uncopyable(const Uncopyable&) = delete; };
double f(double x) { Uncopyable u(x); u.v = u.v * x; return u.v; }

#pragma clad ON
void h_req() { clad::gradient(h); }
#pragma clad OFF
double dh = 0;
h_grad(2, &dh);
printf("dh = %.17g\n", dh);
// CHECK: {{^}}dh = 12{{$}}

double sq(double x) { return x * x; }

template <class G> void check(const char* name, const G& g, double dx) {
  bool valid = g.getFunctionPtr() != nullptr;
  if (valid)
    g.execute(4., &dx);
  printf("%s %d %.17g\n", name, valid, dx);
}

#pragma clad ON
auto global = clad::gradient(sq);
namespace N {
auto var = clad::gradient(sq);
}
namespace N {
auto make() { return clad::gradient(sq); }
}
auto fromNamespace = N::make();
struct C {
  static auto make() { return clad::gradient(sq); }
};
auto fromClass = C::make();
auto makeFree() { return clad::gradient(sq); }
auto fromFree = makeFree();
#pragma clad OFF
auto disabled = clad::gradient(sq);

check("global", global, 5.);
check("namespace variable", N::var, 7.);
check("namespace function", fromNamespace, 9.);
check("static method", fromClass, 11.);
check("free function", fromFree, 3.);
check("disabled", disabled, 17.);
// CHECK: {{^}}global 1 13{{$}}
// CHECK-NEXT: {{^}}namespace variable 1 15{{$}}
// CHECK-NEXT: {{^}}namespace function 1 17{{$}}
// CHECK-NEXT: {{^}}static method 1 19{{$}}
// CHECK-NEXT: {{^}}free function 1 11{{$}}
// CHECK-NEXT: {{^}}disabled 0 17{{$}}

#pragma clad ON
void f_req() { clad::gradient(f); }
#pragma clad OFF
// The code the error is about is generated and has not been printed, so it
// has no line of its own to point at.
// CHECK: {{^}}error: no matching constructor for initialization of 'Uncopyable'
// CHECK-NEXT: {{^input_line_[0-9]+}}:1:{{[0-9]+}}: note: in the code clad generated for this statement
// CHECK-NEXT: double f(double x) {{.*}}
// CHECK-NEXT: {{^ +\^~+$}}
// CHECK-NEXT: {{^input_line_[0-9]+}}:1:16: note: in the derivative of 'f' requested here
// CHECK-NEXT: void f_req() { clad::gradient(f); }

printf("still running\n");
// CHECK: still running
