//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang-based Automatic Differentiator
//
// Runtime of CLAD_CHECK_SKIPPED_STORES: checks the stores of outputs the
// forward sweep of a pullback leaves out (DiffRequest::isDeadOutputStore).
//------------------------------------------------------------------------------

#ifndef CLAD_DIFFERENTIATOR_SKIPPEDSTORECHECK_H
#define CLAD_DIFFERENTIATOR_SKIPPEDSTORECHECK_H

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <limits>
#include <map>
#include <type_traits>
#include <utility>
#include <vector>

namespace clad {
namespace skipped_store_check {
/// How many left-out stores ran, and how many would have changed memory.
struct Stats {
  std::size_t Skipped = 0;
  std::size_t Changed = 0;
  Stats() = default;
  Stats(const Stats&) = delete;
  Stats& operator=(const Stats&) = delete;
  Stats(Stats&&) = delete;
  Stats& operator=(Stats&&) = delete;
  ~Stats() {
    if (Skipped)
      std::fprintf(stderr,
                   "clad: skipped output stores: %zu, %zu would have changed "
                   "memory\n",
                   Skipped, Changed);
  }
};
inline Stats& stats() {
  static Stats S;
  return S;
}

/// Puts a value no computation keeps unnoticed in \p Loc: NaN for a
/// floating-point type, a fixed bit pattern for an integer one; anything
/// else stays.
template <typename T>
typename std::enable_if<std::is_floating_point<T>::value>::type poison(T& Loc) {
  Loc = std::numeric_limits<T>::quiet_NaN();
}
template <typename T>
typename std::enable_if<std::is_integral<T>::value>::type poison(T& Loc) {
  Loc = static_cast<T>(0x5a5a5a5a);
}
template <typename T>
typename std::enable_if<!std::is_arithmetic<T>::value>::type poison(T&) {}

/// What the store site poisoned under CLAD_POISON_SITE kept: how many values
/// and how many bytes.
struct Poisoned {
  std::size_t Values = 0;
  std::size_t Bytes = 0;
  Poisoned() = default;
  Poisoned(const Poisoned&) = delete;
  Poisoned& operator=(const Poisoned&) = delete;
  Poisoned(Poisoned&&) = delete;
  Poisoned& operator=(Poisoned&&) = delete;
  ~Poisoned() {
    if (Values)
      std::fprintf(stderr, "clad: poisoned store site: %zu values, %zu bytes\n",
                   Values, Bytes);
  }
};
inline Poisoned& poisoned() {
  static Poisoned P;
  return P;
}

/// What each store site counted under CLAD_STORE_BYTES kept over the run,
/// printed largest first at exit with the total: where the memory a
/// derivative keeps goes.
struct SiteBytes {
  struct Row {
    std::size_t Values = 0;
    std::size_t Bytes = 0;
  };
  /// By the site's description, a string literal of the generated code.
  std::map<const char*, Row> Rows;
  SiteBytes() = default;
  SiteBytes(const SiteBytes&) = delete;
  SiteBytes& operator=(const SiteBytes&) = delete;
  SiteBytes(SiteBytes&&) = delete;
  SiteBytes& operator=(SiteBytes&&) = delete;
  ~SiteBytes() {
    std::vector<std::pair<const char*, Row>> Sorted(Rows.begin(), Rows.end());
    std::sort(Sorted.begin(), Sorted.end(), [](const auto& A, const auto& B) {
      return A.second.Bytes > B.second.Bytes;
    });
    std::size_t Total = 0;
    for (const auto& [What, R] : Sorted) {
      Total += R.Bytes;
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
      std::fprintf(stderr, "clad store bytes: %zu bytes, %zu values: %s\n",
                   R.Bytes, R.Values, What);
    }
    if (!Sorted.empty())
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-vararg)
      std::fprintf(stderr, "clad store bytes: %zu bytes in all\n", Total);
  }
};
inline SiteBytes& site_bytes() {
  static SiteBytes S;
  return S;
}
} // namespace skipped_store_check

/// Counts what the store site \p What keeps, under CLAD_STORE_BYTES, and
/// passes on a copy of \p V.
template <typename T> T counted_store(const T& V, const char* What) {
  skipped_store_check::SiteBytes::Row& R =
      skipped_store_check::site_bytes().Rows[What];
  ++R.Values;
  R.Bytes += sizeof(T);
  return V;
}

/// Stands for the value a tape keeps at the store site CLAD_POISON_SITE
/// names: a poisoned one, so that a run whose result does not change shows
/// the site keeps memory nothing needs.
template <typename T> T poisoned_value(const T& V) {
  skipped_store_check::Poisoned& P = skipped_store_check::poisoned();
  ++P.Values;
  P.Bytes += sizeof(T);
  T R = V;
  skipped_store_check::poison(R);
  return R;
}

/// Stands for `Tracker.store(Loc)` at that site: records a poisoned value
/// for \p Loc, which keeps its own.
template <typename Tracker, typename T>
void store_poisoned(Tracker& Tr, T& Loc) {
  skipped_store_check::Poisoned& P = skipped_store_check::poisoned();
  ++P.Values;
  P.Bytes += sizeof(T);
  T V = Loc;
  skipped_store_check::poison(Loc);
  Tr.store(Loc);
  Loc = V;
}

/// Stands for a store the forward sweep of a pullback leaves out: compares
/// what \p Loc holds with \p Value, which the store would have written, and
/// poisons \p Loc, so that a read of it the analysis missed shows in the
/// result.
template <typename T, typename V>
void check_skipped_store(T& Loc, const V& Value) {
  skipped_store_check::Stats& S = skipped_store_check::stats();
  ++S.Skipped;
  if (!(Loc == static_cast<T>(Value)))
    ++S.Changed;
  skipped_store_check::poison(Loc);
}
} // namespace clad

#endif // CLAD_DIFFERENTIATOR_SKIPPEDSTORECHECK_H
