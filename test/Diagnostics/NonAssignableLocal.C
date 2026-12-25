// RUN: %cladclang -std=c++14 -Wno-c++17-extensions %s -I%S/../../include -fsyntax-only -Xclang -verify
// RUN: %cladclang -std=c++17 %s -I%S/../../include -fsyntax-only -Xclang -verify

#include "clad/Differentiator/Differentiator.h"

// Before C++20, the old name need not refer to the object constructed in
// its storage. The const member is independent of the differentiated value.
struct Tagged {
  double x;
  const int tag = 0;
};

double tagged(double x) {
  double r = 0;
  for (int i = 0; i < 2; ++i) {
    Tagged u{x, i}; // expected-error {{cannot differentiate local variable 'u' of type 'Tagged': reverse mode cannot assign or safely reconstruct it in place}}
    r += u.x * u.x;
  }
  return r;
}

struct Guard {
  double x;
  Guard& operator=(const Guard&) = delete;
  ~Guard() {}
};

struct Pinned {
  double x;
  Pinned() = default;
  explicit Pinned(double v) : x(v) {}
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;
};

double unsupported(double x) {
  double r = 0;
  for (int i = 0; i < 2; ++i) {
    Guard g{x}; // expected-error {{cannot differentiate local variable 'g' of type 'Guard': reverse mode cannot assign or safely reconstruct it in place}}
    Pinned p(x); // expected-error {{cannot differentiate local variable 'p' of type 'Pinned': reverse mode cannot assign or safely reconstruct it in place}}
    r += g.x + p.x;
  }
  return r;
}

// The destructor writes through the reference, which the reverse sweep would
// not see.
struct Scale {
  double& r;
  ~Scale() { r *= 2; }
  Scale& operator=(const Scale&) = delete;
};

double unusedNonTrivial(double x) {
  double r = x;
  for (int i = 0; i < 2; ++i) {
    Scale s{r}; // expected-error {{cannot differentiate local variable 's' of type 'Scale': its constructor or destructor may write to something the reverse sweep does not undo}}
  }
  return r;
}

int main() {
  clad::gradient(tagged);
  clad::gradient(unsupported);
  clad::gradient(unusedNonTrivial);
}
