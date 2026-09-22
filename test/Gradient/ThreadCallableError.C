// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -verify 2>&1

#include "clad/Differentiator/Differentiator.h"
#include "clad/Differentiator/STLBuiltins.h"

#include <functional>
#include <thread>

// Multiple call operators: resolveThreadCallable cannot pick one.
struct OverloadedCallable {
  void operator()() const {}
  void operator()(int) const {}
};

double f_unresolved(double x) {
  std::thread t(OverloadedCallable{}); // expected-error {{failed to resolve callable of type 'OverloadedCallable' passed to std::thread}}
  t.join();
  return x * x;
}

void thread_noop() {}

// Outside the differentiated fn so we only hit the thread diagnostic.
std::function<void()> g_std_function = thread_noop; // expected-warning 0-1 {{gradient uses a global variable 'g_std_function'}}

double f_std_function(double x) {
  std::thread t(g_std_function); // expected-error {{failed to resolve callable of type 'std::function}}
  t.join();
  return x * x;
}

double f_lambda(double x) {
  auto worker = []() {};
  // expected-warning@-1 0-1 {{statement kind 'LambdaExpr' is not supported}}
  // Remapped Sema notes from `_d_worker`:
  // expected-error@* 0-2 {{declaration of variable '_d_worker' with deduced type 'auto' requires an initializer}}
  // expected-note@* 0-4 {{in the code clad generated for this statement}}
  // expected-note@* 0-4 {{in the derivative of 'f_lambda' requested here}}
  // expected-note@* 0-20 {{unnamed type used in template argument was declared here}}
  std::thread t(worker); // expected-error {{reverse-mode differentiation of std::thread with a lambda callable is not supported yet}}
  t.join();
  return x * x;
}

double f_detach(double x) {
  std::thread t(thread_noop);
  t.detach(); // expected-error {{detach is not supported in reverse-mode AD of std::thread}}
  return x * x;
}

// The thread runs on its own copy of the functor, gone by the time a tracker
// could put back what the call operator wrote into it.
struct CountingSquare {
  int calls;
  void operator()(double& r) {
    ++calls;
    r = r * r;
  }
};

double f_nonconst_functor(double x) {
  std::thread t(CountingSquare{0}, std::ref(x)); // expected-error {{reverse-mode differentiation of std::thread requires the call operator of 'CountingSquare' to be const}}
  t.join();
  return x;
}

void square_ptr(double* p) { *p = *p * *p; }

// The reverse_forw of run_square records what it writes for its caller, in a
// tracker the worker would write from another thread.
void run_square(double* p) {
  std::thread t(square_ptr, p); // expected-error {{reverse-mode differentiation of std::thread is not supported in a function whose writes clad records for its caller}}
  t.join();
}

double f_thread_in_callee(double x) {
  run_square(&x);
  return x;
}

// A custom pullback without a custom reverse_forw that takes a tracker: what
// the worker writes would not be put back for the pullback.
void square_ref(double& r) { r = r * r; }

namespace clad {
namespace custom_derivatives {
void square_ref_pullback(double& r, double* d_r) { *d_r = 2 * r * *d_r; }
} // namespace custom_derivatives
} // namespace clad

double f_custom_pullback_worker(double x) {
  std::thread t(square_ref, std::ref(x)); // expected-error {{cannot record what the callable passed to std::thread writes; its gradient would be wrong}}
  t.join();
  return x;
}

struct MoveOnlySquare {
  MoveOnlySquare() {}
  MoveOnlySquare(MoveOnlySquare&&) {}
  void operator()(double& r) const { r = r * r; }
};

double f_move_only_functor(double x) {
  std::thread t(MoveOnlySquare{}, std::ref(x)); // expected-error {{reverse-mode differentiation of std::thread requires a temporary callable of type 'MoveOnlySquare' to be copyable}}
  t.join();
  return x;
}

struct CLAD_NONDIFFERENTIABLE Opaque {
  int v;
};

void square_opaque(double& r, Opaque /*o*/) { r = r * r; }

double f_opaque_arg(double x) {
  std::thread t(square_opaque, std::ref(x), Opaque{1}); // expected-error {{cannot run the reverse_forw of the callable passed to std::thread on the thread}}
  t.join();
  return x;
}

void square_marked(double& r, CLAD_NONDIFFERENTIABLE double /*k*/) {
  r = r * r;
}

double f_marked_param(double x) {
  std::thread t(square_marked, std::ref(x), x); // expected-error {{failed to differentiate the callable passed to std::thread}}
  t.join();
  return x;
}

int main() {
  clad::gradient(f_unresolved);
  clad::gradient(f_std_function);
  clad::gradient(f_lambda);
  clad::gradient(f_detach);
  clad::gradient(f_nonconst_functor);
  clad::gradient(f_thread_in_callee);
  clad::gradient(f_custom_pullback_worker);
  clad::gradient(f_move_only_functor);
  clad::gradient(f_opaque_arg);
  clad::gradient(f_marked_param);
  return 0;
}
