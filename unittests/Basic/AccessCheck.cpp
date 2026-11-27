#include "clad/Differentiator/AccessCheck.h"

#include "gtest/gtest.h"

#include <cstddef>

namespace ac = clad::access_check;

// The violations a statement adds.
template <typename F> static std::size_t violations(F Fn) {
  std::size_t Before = ac::Violations;
  Fn();
  return ac::Violations - Before;
}

// A frame for `void f(double* p, int n)` whose summary reads and writes
// p[0, n) and reads p[0] before writing it.
TEST(AccessCheck, RegionsFollowParameters) {
  double buf[4] = {1, 2, 3, 4};
  ac::Frame F("f", /*NumLocs=*/1, /*NumParams=*/2);
  F.locName(0, "*p");
  F.param(1, 3);
  F.base(0, buf, 0, sizeof(double));
  F.rule(0, 'R', false, -1, 0, 1, 0);
  F.rule(0, 'W', false, -1, 0, 1, 0);
  F.rule(0, 'I', false, -1, 0, -1, 1);
  EXPECT_EQ(violations([&] { ac::rd(buf[0]); }), 0u);
  EXPECT_EQ(violations([&] { ac::wr(buf[2]) = 5; }), 0u);
  // Element 3 is at n, outside [0, n).
  EXPECT_EQ(violations([&] { ac::wr(buf[3]) = 5; }), 1u);
  // Read after this frame wrote it: not an entry read.
  EXPECT_EQ(violations([&] { ac::rd(buf[2]); }), 0u);
  // Read before any write: element 1 is not in IN.
  EXPECT_EQ(violations([&] { ac::rd(buf[1]); }), 1u);
}

// A callee's local is the callee's own: its caller's summary need not
// mention it, and the caller does not check it.
TEST(AccessCheck, LocalsBelongToTheirFrame) {
  ac::Frame Caller("caller", 1, 0);
  Caller.locName(0, "a");
  double a[2] = {0, 0};
  ac::Local GA(Caller, 0, a, sizeof(a), sizeof(double));
  Caller.rule(0, 'W', true, -1, 0, -1, 0);
  {
    ac::Frame Callee("callee", 2, 0);
    Callee.locName(0, "*p");
    Callee.locName(1, "t");
    Callee.base(0, a, 0, sizeof(double));
    Callee.rule(0, 'W', false, -1, 0, -1, 1);
    double t = 0;
    ac::Local GT(Callee, 1, &t, sizeof(t), sizeof(t));
    Callee.rule(1, 'W', true, -1, 0, -1, 0);
    Callee.rule(1, 'R', true, -1, 0, -1, 0);
    // The callee's local: checked by the callee alone.
    EXPECT_EQ(violations([&] { ac::wr(t) = 1; }), 0u);
    // The caller's a[0] through p: the callee allows [0, 1), the caller all
    // of a.
    EXPECT_EQ(violations([&] { ac::wr(a[0]) = 1; }), 0u);
    // a[1]: the callee's summary says it writes only p[0]. The extent of p
    // comes from the caller's registration of a.
    EXPECT_EQ(violations([&] { ac::wr(a[1]) = 1; }), 1u);
  }
  // Back in the caller: the callee's frame and its local are gone.
  EXPECT_EQ(violations([&] { ac::wr(a[1]) = 2; }), 0u);
}

// A local is written by its declaration: a read after it is not an entry
// read, even where the summary has nothing for it in IN.
TEST(AccessCheck, DeclarationWritesLocal) {
  ac::Frame F("f", 1, 0);
  F.locName(0, "y");
  double y = 2;
  ac::Local GY(F, 0, &y, sizeof(y), sizeof(y));
  F.rule(0, 'R', true, -1, 0, -1, 0);
  EXPECT_EQ(violations([&] { ac::rd(y); }), 0u);
}

// A caller's local written by a callee through a pointer the caller's
// summary does not account for is a violation of the caller's summary.
TEST(AccessCheck, CalleeWriteMustBeInCallerSummary) {
  ac::Frame Caller("caller", 1, 0);
  Caller.locName(0, "y");
  double y = 1;
  ac::Local GY(Caller, 0, &y, sizeof(y), sizeof(y));
  Caller.rule(0, 'R', true, -1, 0, -1, 0);
  {
    // The callee reaches y through a pointer it was handed inside a struct:
    // it has no location for it, so only the caller checks the write.
    ac::Frame Callee("callee", 0, 0);
    EXPECT_EQ(violations([&] { ac::wr(y) = 2; }), 1u);
  }
}

// Memory no frame registered, a temporary or a heap block, is not checked.
TEST(AccessCheck, UnregisteredMemoryIsNotChecked) {
  ac::Frame F("f", 0, 0);
  double* h = new double(1);
  EXPECT_EQ(violations([&] { ac::rw(*h) += 1; }), 0u);
  delete h;
}

// A pointee of unknown extent takes the extent of the block it points
// into, and does not take an address in another block above it.
TEST(AccessCheck, BlocksBoundPointees) {
  double* in = new double[2]{1, 2};
  double* scratch = new double[2]{0, 0};
  ac::Buffer BIn(in, 2);
  ac::heap(scratch, 2 * sizeof(double));
  ac::Frame F("f", 1, 0);
  F.locName(0, "*in");
  F.base(0, in, 0, sizeof(double));
  F.rule(0, 'R', false, -1, 0, -1, 2);
  F.rule(0, 'I', false, -1, 0, -1, 2);
  EXPECT_EQ(violations([&] { ac::rd(in[1]); }), 0u);
  // The scratch block is no part of *in, wherever the allocator put it.
  EXPECT_EQ(violations([&] { ac::wr(scratch[1]) = 1; }), 0u);
  ac::removeBlock(scratch);
  delete[] scratch;
  delete[] in;
}

// An expression the analysis resolved to an element is checked to land
// there, and to be in the location it named.
TEST(AccessCheck, ExpectedElement) {
  double a[4] = {0, 0, 0, 0};
  double b = 0;
  ac::Frame F("f", 2, 0);
  F.locName(0, "a");
  F.locName(1, "b");
  ac::Local GA(F, 0, a, sizeof(a), sizeof(double));
  ac::Local GB(F, 1, &b, sizeof(b), sizeof(b));
  F.rule(0, 'W', true, -1, 0, -1, 0);
  F.rule(1, 'W', true, -1, 0, -1, 0);
  // a[2], said to be a[i] with i = 2.
  EXPECT_EQ(violations([&] { ac::wr1(F, a[2], 0, false, 2, 3) = 1; }), 0u);
  // a[3], said to be a[i] with i = 2.
  EXPECT_EQ(violations([&] { ac::wr1(F, a[3], 0, false, 2, 3) = 1; }), 1u);
  // b, said to be in a.
  EXPECT_EQ(violations([&] { ac::wr1(F, b, 0, true, 0, 0) = 1; }), 1u);
}

// A container's elements are registered at each access from its buffer.
TEST(AccessCheck, ContainerElements) {
  double data[3] = {0, 0, 0};
  ac::Frame F("f", 1, 0);
  F.locName(0, "v[]");
  F.rule(0, 'W', false, -1, 0, -1, 2);
  F.elems(0, data, 3, sizeof(double));
  EXPECT_EQ(violations([&] { ac::wr(data[1]) = 1; }), 0u);
  EXPECT_EQ(violations([&] { ac::wr(data[2]) = 1; }), 1u);
  // Re-registered, the buffer replaces the old one.
  double other[2] = {0, 0};
  F.elems(0, other, 2, sizeof(double));
  EXPECT_EQ(violations([&] { ac::wr(data[1]) = 1; }), 0u);
  EXPECT_EQ(violations([&] { ac::wr(other[1]) = 1; }), 0u);
}

// An access spanning several elements checks each of them.
TEST(AccessCheck, WideAccess) {
  struct P {
    double x, y;
  } pair[2] = {};
  ac::Frame F("f", 1, 0);
  F.locName(0, "*q");
  F.base(0, reinterpret_cast<double*>(pair), sizeof(pair), sizeof(double));
  F.rule(0, 'R', false, -1, 0, -1, 2);
  F.rule(0, 'I', false, -1, 0, -1, 2);
  EXPECT_EQ(violations([&] { ac::rd(pair[0]); }), 0u);
  // pair[1] covers elements 2 and 3, both outside.
  EXPECT_EQ(violations([&] { ac::rd(pair[1]); }), 4u);
}
