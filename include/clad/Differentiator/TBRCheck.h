//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang-based Automatic Differentiator
//
// Runtime of -fcheck-tbr: checks that each value a reverse sweep reads is
// the one the forward sweep had where the statement ran.
//------------------------------------------------------------------------------

#ifndef CLAD_DIFFERENTIATOR_TBRCHECK_H
#define CLAD_DIFFERENTIATOR_TBRCHECK_H

#include <cstddef>
#include <cstdio>
#include <cstring>
#include <vector>

namespace clad {
namespace tbr_check {
/// The bytes of the values snapshots took, last on top.
inline std::vector<unsigned char>& tape() {
  static std::vector<unsigned char> T;
  return T;
}
/// The mismatches found and the values compared so far.
inline std::size_t Violations = 0;
inline std::size_t Checked = 0;
} // namespace tbr_check

/// Records the value of \p X before the statement whose reverse reads it
/// runs in the forward sweep.
template <typename T> void tbr_snap(const T& X) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
  const auto* B = (const unsigned char*)&X;
  tbr_check::tape().insert(tbr_check::tape().end(), B, B + sizeof(T));
}

/// Checks, where the reverse of that statement is done, that \p X still has
/// the value recorded: a store TBR left out, or a wrong restore, shows here.
template <typename T> void tbr_compare(const T& X, const char* What) {
  std::vector<unsigned char>& Tape = tbr_check::tape();
  ++tbr_check::Checked;
  if (Tape.size() < sizeof(T)) {
    ++tbr_check::Violations;
    std::fprintf(stderr, "clad tbr check: no recorded value for %s\n", What);
    return;
  }
  const unsigned char* Rec = Tape.data() + Tape.size() - sizeof(T);
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
  bool Same = std::memcmp(Rec, (const void*)&X, sizeof(T)) == 0;
  Tape.resize(Tape.size() - sizeof(T));
  if (!Same) {
    ++tbr_check::Violations;
    std::fprintf(stderr,
                 "clad tbr check: the reverse sweep reads %s with a value the "
                 "forward sweep had changed\n",
                 What);
  }
}

/// As tbr_snap, for a read the reverse sweep makes under a guard: \p X is
/// null where the guard does not hold, and the record says so.
template <typename T> void tbr_snap_if(const T* X) {
  if (X) {
    tbr_snap(*X);
  } else {
    T Absent{};
    tbr_snap(Absent);
  }
  tbr_snap(static_cast<unsigned char>(X != nullptr));
}

/// As tbr_compare, for a record of tbr_snap_if: it compares only where the
/// guard held at both points.
template <typename T> void tbr_compare_if(const T* X, const char* What) {
  std::vector<unsigned char>& Tape = tbr_check::tape();
  if (Tape.size() < 1 + sizeof(T)) {
    ++tbr_check::Violations;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
    std::fprintf(stderr, "clad tbr check: no recorded value for %s\n", What);
    return;
  }
  bool Held = Tape.back() != 0;
  Tape.pop_back();
  if (Held && X) {
    tbr_compare(*X, What);
    return;
  }
  Tape.resize(Tape.size() - sizeof(T));
}
} // namespace clad

#endif // CLAD_DIFFERENTIATOR_TBRCHECK_H
