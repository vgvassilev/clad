// RUN: %cladclang -Xclang -plugin-arg-clad -Xclang -Rclad-analysis=tbr \
// RUN:   -fsyntax-only %s -I%S/../../include 2>&1 \
// RUN:   | grep -E "saves every argument|non-const reference|CLAD1004" \
// RUN:   | %filecheck %s

// TBR saves an argument a constructor takes by non-const reference, whatever
// the constructor does with it. -Rclad-analysis=tbr says so at the argument.

#include "clad/Differentiator/Differentiator.h"

struct Box {
  double v;
  Box(double& x) : v(x) { x = 0; }
};

double takesRef(double x) {
  double y = x;
  Box b(y);
  // CHECK: ConstructorReferenceRemarks.cpp:[[@LINE-1]]:9: remark: clad saves every argument of this call for the reverse sweep
  // CHECK: note: the constructor takes this argument by non-const reference, which clad does not yet look into, so it saves it
  // CHECK: note: to avoid this, make it a call clad can look inside (CLAD1004)
  return b.v * b.v;
}

int main() { auto g = clad::gradient(takesRef); }
