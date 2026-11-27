//--------------------------------------------------------------------*- C++ -*-
// clad - the C++ Clang-based Automatic Differentiator
//
// Runtime of clad::check_access: compares the memory a run touches with the
// access summary clad's analysis computed for each function on the stack.
//------------------------------------------------------------------------------

#ifndef CLAD_DIFFERENTIATOR_ACCESSCHECK_H
#define CLAD_DIFFERENTIATOR_ACCESSCHECK_H

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace clad {
namespace access_check {

/// One end of a region: Off, plus the value of integer parameter Param of
/// the function when Param is not negative.
struct Bound {
  int Param;
  long long Off;
};

/// What a summary allows for one location: Read, Write or In (read before
/// the function writes it), over elements [Lo, Hi) or all of them.
struct Rule {
  unsigned Loc;
  char Set;
  bool Whole;
  Bound Lo, Hi;
};

/// Where a location of a frame is at run time. Elements are ElemSize bytes
/// from Lo. Hi is one past the object, or null where the extent is not
/// known: a pointer parameter's pointee that no enclosing frame registered.
struct Base {
  const char* Lo;
  const char* Hi;
  std::size_t ElemSize;
  unsigned Loc;
  bool Local;
};

/// The largest element index a pointee of unknown extent is taken to have.
/// A frame's own temporaries lie below its pointer arguments on a stack that
/// grows down, and heap blocks lie far from the stack, so a pointee's region
/// does not take them.
constexpr long long UnknownExtentElems = 1LL << 20;

class Frame;

/// What the runs of one function touched of one of its locations by one kind
/// of access, against what its summary claimed: the precision the static
/// analysis left on the table.
struct Gap {
  /// The elements runs touched, as a hull.
  long long SeenLo = 0, SeenHi = -1;
  /// The largest region a summary rule claimed for one call, in elements;
  /// -1 for the whole object.
  long long Claimed = 0;
  /// Calls that touched the location.
  std::size_t Calls = 0;
  /// Why the analysis could not bound it, when it recorded a reason.
  std::string Why;
};
/// Keyed by function, location and R or W.
inline std::map<std::tuple<std::string, std::string, char>, Gap>& gaps() {
  static std::map<std::tuple<std::string, std::string, char>, Gap> G;
  return G;
}

/// A block of memory whose extent is known though no frame owns it: what
/// checked code allocates with new, and the buffers a caller of the checked
/// function registers with Buffer. A pointee of unknown extent takes the
/// extent of the block it points into, and never covers another block.
struct Block {
  const char* Lo;
  const char* Hi;
};
inline std::vector<Block>& blocks() {
  static std::vector<Block> B;
  return B;
}
/// The latest block holding \p P, or null.
inline const Block* blockOf(const char* P) {
  std::vector<Block>& B = blocks();
  for (std::size_t I = B.size(); I-- > 0;)
    if (P >= B[I].Lo && P < B[I].Hi)
      return &B[I];
  return nullptr;
}
inline void addBlock(const void* P, std::size_t Bytes) {
  const auto* Lo = static_cast<const char*>(P);
  if (Lo && Bytes)
    blocks().push_back({Lo, Lo + Bytes});
}
inline void removeBlock(const void* P) {
  std::vector<Block>& B = blocks();
  for (std::size_t I = B.size(); I-- > 0;)
    if (B[I].Lo == P) {
      B.erase(B.begin() + static_cast<std::ptrdiff_t>(I));
      return;
    }
}

/// The innermost frame being checked, the number of violations so far, and
/// the number of accesses checked against a summary, to tell a clean run
/// from one that checked nothing.
inline thread_local Frame* Top = nullptr;
/// Numbers frames, so that a frame is told from one that reused its storage.
inline unsigned long long NextSerial = 0;
inline std::size_t Violations = 0;
inline std::size_t Checked = 0;

/// The frame of one call of a checked function: its summary, what its
/// locations are at run time, and what it has written.
class Frame {
  const char* m_Name;
  Frame* m_Parent;
  unsigned long long m_Serial;

public:
  /// A read of the def-use graph: the writes whose value it may read, as
  /// definition sites; whether that may be a callee's write, or the value
  /// from before the call; and where it is.
  struct Use {
    std::vector<int> Defs;
    bool Call = false;
    bool Entry = false;
    const char* Where = "?";
  };
  std::map<int, Use> Uses;
  std::map<int, const char*> Sites;

private:
  std::vector<const char*> m_LocNames;
  std::vector<long long> m_Params;
  std::vector<Rule> m_Rules;
  std::vector<Base> m_Bases;
  /// The (location, element) pairs written during this call, a callee's
  /// writes included.
  std::set<std::pair<unsigned, long long>> m_Written;
  /// The hull of the elements this call touched, per (location, R or W).
  std::map<std::pair<unsigned, char>, std::pair<long long, long long>> m_Seen;
  /// Why the analysis could not bound a location, per location.
  std::map<unsigned, std::string> m_Why;
  /// The number of elements of each location registered with an extent.
  std::map<unsigned, long long> m_Count;

  void see(unsigned Loc, char Set, long long Elem) {
    auto [It, New] = m_Seen.try_emplace({Loc, Set}, Elem, Elem);
    if (!New) {
      It->second.first = std::min(It->second.first, Elem);
      It->second.second = std::max(It->second.second, Elem);
    }
  }

  /// The most elements a rule for (\p Loc, \p Set) claims in this call, or
  /// -1 for the whole object.
  [[nodiscard]] long long claimed(unsigned Loc, char Set) const {
    long long Most = 0;
    for (const Rule& R : m_Rules)
      if (R.Loc == Loc && R.Set == Set) {
        if (R.Whole)
          return -1;
        Most = std::max(Most, eval(R.Hi) - eval(R.Lo));
      }
    return Most;
  }

  /// Adds what this call touched to gaps().
  void foldGaps() const {
    for (const auto& [Key, Range] : m_Seen) {
      Gap& G = gaps()[{m_Name, m_LocNames.at(Key.first), Key.second}];
      if (G.SeenHi < G.SeenLo) {
        G.SeenLo = Range.first;
        G.SeenHi = Range.second;
      } else {
        G.SeenLo = std::min(G.SeenLo, Range.first);
        G.SeenHi = std::max(G.SeenHi, Range.second);
      }
      long long C = claimed(Key.first, Key.second);
      // The whole of an object of known size is that many elements.
      auto N = m_Count.find(Key.first);
      if (C < 0 && N != m_Count.end())
        C = N->second;
      if (C < 0 || G.Claimed < 0)
        G.Claimed = -1;
      else
        G.Claimed = std::max(G.Claimed, C);
      ++G.Calls;
      auto W = m_Why.find(Key.first);
      if (W != m_Why.end() && G.Why.empty())
        G.Why = W->second;
    }
  }

public:
  Frame(const char* Name, unsigned NumLocs, unsigned NumParams)
      : m_Name(Name), m_Parent(Top), m_Serial(NextSerial++),
        m_LocNames(NumLocs, "?"), m_Params(NumParams, 0) {
    Top = this;
  }
  ~Frame() {
    foldGaps();
    Top = m_Parent;
  }
  Frame(const Frame&) = delete;
  Frame& operator=(const Frame&) = delete;
  Frame(Frame&&) = delete;
  Frame& operator=(Frame&&) = delete;

  [[nodiscard]] Frame* parent() const { return m_Parent; }
  [[nodiscard]] unsigned long long serial() const { return m_Serial; }
  [[nodiscard]] const char* name() const { return m_Name; }

  void locName(unsigned Loc, const char* Name) { m_LocNames.at(Loc) = Name; }
  void why(unsigned Loc, const char* Why) { m_Why[Loc] = Why; }
  void param(unsigned Idx, long long Value) { m_Params.at(Idx) = Value; }
  void rule(unsigned Loc, char Set, bool Whole, int LoParam, long long LoOff,
            int HiParam, long long HiOff) {
    m_Rules.push_back({Loc, Set, Whole, {LoParam, LoOff}, {HiParam, HiOff}});
  }

  /// Registers location \p Loc at \p P, \p Bytes long, or of unknown extent
  /// when \p Bytes is zero: then the extent of the enclosing frames' object
  /// that holds \p P, if any.
  void base(unsigned Loc, const void* P, std::size_t Bytes,
            std::size_t ElemSize, bool Local = false) {
    if (!P || !ElemSize)
      return;
    const auto* Lo = static_cast<const char*>(P);
    const char* Hi = Bytes ? Lo + Bytes : nullptr;
    if (!Hi)
      for (const Frame* F = m_Parent; F && !Hi; F = F->m_Parent)
        if (const Base* B = F->exactBaseOf(Lo))
          Hi = B->Hi;
    if (!Hi)
      if (const Block* B = blockOf(Lo))
        Hi = B->Hi;
    m_Bases.push_back({Lo, Hi, ElemSize, Loc, Local});
    if (Hi)
      m_Count[Loc] = (Hi - Lo) / static_cast<std::ptrdiff_t>(ElemSize);
  }
  /// Re-registers \p Loc, a container's elements, at its current buffer.
  void elems(unsigned Loc, const void* Data, std::size_t Count,
             std::size_t ElemSize) {
    unbase(Loc);
    if (Count)
      base(Loc, Data, Count * ElemSize, ElemSize);
  }
  void unbase(unsigned Loc) {
    for (std::size_t I = m_Bases.size(); I-- > 0;)
      if (m_Bases[I].Loc == Loc) {
        m_Bases.erase(m_Bases.begin() + static_cast<std::ptrdiff_t>(I));
        return;
      }
  }
  /// Records elements [0, \p Count) of \p Loc as written by this frame.
  void markWritten(unsigned Loc, long long Count) {
    for (long long E = 0; E < Count; ++E)
      m_Written.insert({Loc, E});
  }
  void unbaseLocal(const void* P) {
    for (std::size_t I = m_Bases.size(); I-- > 0;)
      if (m_Bases[I].Local && m_Bases[I].Lo == P) {
        m_Bases.erase(m_Bases.begin() + static_cast<std::ptrdiff_t>(I));
        return;
      }
  }

  /// A registered object of known extent holding \p P, latest first.
  [[nodiscard]] const Base* exactBaseOf(const char* P) const {
    for (std::size_t I = m_Bases.size(); I-- > 0;) {
      const Base& B = m_Bases[I];
      if (B.Hi && P >= B.Lo && P < B.Hi)
        return &B;
    }
    return nullptr;
  }

  /// The base \p P falls in, or null: an object of known extent first, then
  /// the nearest pointee of unknown extent at or below \p P.
  [[nodiscard]] const Base* baseOf(const char* P) const {
    if (const Base* B = exactBaseOf(P))
      return B;
    const Base* Best = nullptr;
    // An address in a block is not in a pointee that starts outside it.
    const Block* PB = blockOf(P);
    for (const Base& B : m_Bases)
      if (!B.Hi && P >= B.Lo && (!PB || B.Lo >= PB->Lo) &&
          (P - B.Lo) / static_cast<std::ptrdiff_t>(B.ElemSize) <
              UnknownExtentElems &&
          (!Best || B.Lo > Best->Lo))
        Best = &B;
    return Best;
  }

  [[nodiscard]] long long eval(const Bound& B) const {
    if (B.Param < 0)
      return B.Off;
    return m_Params.at(static_cast<std::size_t>(B.Param)) + B.Off;
  }

  [[nodiscard]] bool allows(unsigned Loc, char Set, long long Elem) const {
    for (const Rule& R : m_Rules)
      if (R.Loc == Loc && R.Set == Set &&
          (R.Whole || (Elem >= eval(R.Lo) && Elem < eval(R.Hi))))
        return true;
    return false;
  }

  void report(const char* What, unsigned Loc, long long Elem,
              const char* Set) const {
    ++Violations;
    std::fprintf(stderr,
                 "clad access check: %s: %s of %s[%lld] is outside its %s "
                 "region\n",
                 m_Name, What, m_LocNames.at(Loc), Elem, Set);
  }

  /// Checks that an access of \p Bytes at \p P is where the analysis said
  /// the expression making it is: location \p Loc, elements [\p Lo, \p Hi)
  /// of it, or any element when \p Whole. Only an address this frame can
  /// attribute is checked.
  void expect(const void* P, std::size_t Bytes, unsigned Loc, bool Whole,
              long long Lo, long long Hi) {
    const auto* A = static_cast<const char*>(P);
    const Base* B = baseOf(A);
    if (!B)
      return;
    auto Size = static_cast<long long>(B->ElemSize);
    long long First = (A - B->Lo) / Size;
    long long Last = (A + (Bytes ? Bytes : 1) - 1 - B->Lo) / Size;
    ++Checked;
    if (B->Loc != Loc) {
      ++Violations;
      std::fprintf(stderr,
                   "clad access check: %s: an access the analysis puts in %s "
                   "is in %s[%lld]\n",
                   m_Name, m_LocNames.at(Loc), m_LocNames.at(B->Loc), First);
      return;
    }
    if (!Whole && (First < Lo || Last >= Hi)) {
      ++Violations;
      std::fprintf(stderr,
                   "clad access check: %s: an access the analysis puts in "
                   "%s[%lld, %lld) is at %s[%lld]\n",
                   m_Name, m_LocNames.at(Loc), Lo, Hi, m_LocNames.at(Loc),
                   First);
    }
  }

  /// Checks an access to element \p Elem of \p Loc against the summary.
  void check(unsigned Loc, long long Elem, bool IsRead, bool IsWrite) {
    ++Checked;
    if (IsRead)
      see(Loc, 'R', Elem);
    if (IsWrite)
      see(Loc, 'W', Elem);
    if (IsRead) {
      if (!allows(Loc, 'R', Elem))
        report("read", Loc, Elem, "READ");
      if (!m_Written.count({Loc, Elem}) && !allows(Loc, 'I', Elem))
        report("entry read", Loc, Elem, "IN");
    }
    if (IsWrite) {
      if (!allows(Loc, 'W', Elem))
        report("write", Loc, Elem, "WRITE");
      m_Written.insert({Loc, Elem});
    }
  }
};

/// Checks an access of \p Bytes at \p P in every frame from the innermost
/// out to the one that owns \p P as a local: the frames that called that
/// one cannot see it.
inline void access(const void* P, std::size_t Bytes, bool IsRead,
                   bool IsWrite) {
  const auto* Lo = static_cast<const char*>(P);
  for (Frame* F = Top; F; F = F->parent()) {
    const Base* B = F->baseOf(Lo);
    if (!B)
      continue;
    long long First = (Lo - B->Lo) / static_cast<long long>(B->ElemSize);
    long long Last = (Lo + (Bytes ? Bytes : 1) - 1 - B->Lo) /
                     static_cast<long long>(B->ElemSize);
    bool Local = B->Local;
    unsigned Loc = B->Loc;
    for (long long E = First; E <= Last; ++E)
      F->check(Loc, E, IsRead, IsWrite);
    if (Local)
      return;
  }
}

/// The address of \p X as the registry takes it. A C-style cast: the type
/// may be qualified in ways no named cast drops alone, as a `T* __restrict`
/// object is.
template <typename T> const void* addressOf(T& X) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
  return (const void*)&X;
}

/// A load of \p X.
template <typename T> T& rd(T& X) {
  access(addressOf(X), sizeof(T), /*IsRead=*/true, /*IsWrite=*/false);
  return X;
}
/// The target of a store to \p X.
template <typename T> T& wr(T& X) {
  access(addressOf(X), sizeof(T), /*IsRead=*/false, /*IsWrite=*/true);
  return X;
}
/// A read-modify-write of \p X: a compound assignment or an increment.
template <typename T> T& rw(T& X) {
  access(addressOf(X), sizeof(T), /*IsRead=*/true, /*IsWrite=*/true);
  return X;
}

/// rd, wr and rw for an expression the analysis resolved to one location of
/// frame \p F: also check the access lands where it said, elements
/// [\p Lo, \p Hi) of location \p Loc in this iteration, or anywhere in it
/// when \p Whole.
template <typename T>
T& rd1(Frame& F, T& X, unsigned Loc, bool Whole, long long Lo, long long Hi) {
  F.expect(addressOf(X), sizeof(T), Loc, Whole, Lo, Hi);
  return rd(X);
}
template <typename T>
T& wr1(Frame& F, T& X, unsigned Loc, bool Whole, long long Lo, long long Hi) {
  F.expect(addressOf(X), sizeof(T), Loc, Whole, Lo, Hi);
  return wr(X);
}
template <typename T>
T& rw1(Frame& F, T& X, unsigned Loc, bool Whole, long long Lo, long long Hi) {
  F.expect(addressOf(X), sizeof(T), Loc, Whole, Lo, Hi);
  return rw(X);
}

/// The result of a new expression in checked code, registered as a block.
template <typename T> T* heap(T* P, std::size_t Bytes) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
  addBlock((const void*)P, Bytes);
  return P;
}

/// Registers a buffer the checked function is handed, for its lifetime, so
/// the pointer parameter it is passed to has its extent.
class Buffer {
  const void* m_P;

public:
  template <typename T>
  Buffer(T* P, std::size_t Count)
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
      : m_P((const void*)P) {
    addBlock(m_P, Count * sizeof(T));
  }
  ~Buffer() { removeBlock(m_P); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&&) = delete;
  Buffer& operator=(Buffer&&) = delete;
};

/// The calls the checked clone of a function makes to describe its frame.
/// Free functions, so the generated code needs no member calls.
inline void locName(Frame& F, unsigned Loc, const char* Name) {
  F.locName(Loc, Name);
}
inline void why(Frame& F, unsigned Loc, const char* Why) { F.why(Loc, Why); }

/// Prints the precision gaps the runs so far showed: locations whose summary
/// claims the whole object, or more elements than the runs touched, with the
/// reason the analysis recorded. Whole-object claims come first: they are
/// where clad watches or saves everything for want of a bound.
inline void reportGaps(std::FILE* Out = stderr) {
  std::vector<
      std::pair<const std::tuple<std::string, std::string, char>*, const Gap*>>
      Rows;
  for (const auto& E : gaps()) {
    const Gap& G = E.second;
    long long Seen = G.SeenHi - G.SeenLo + 1;
    if (G.Claimed < 0 || G.Claimed > Seen)
      Rows.push_back({&E.first, &G});
  }
  std::stable_sort(Rows.begin(), Rows.end(), [](const auto& A, const auto& B) {
    return (A.second->Claimed < 0) > (B.second->Claimed < 0);
  });
  for (const auto& [Key, G] : Rows) {
    std::fprintf(Out, "clad access gap: %s: %s of %s: summary claims ",
                 std::get<0>(*Key).c_str(),
                 std::get<2>(*Key) == 'W' ? "write" : "read",
                 std::get<1>(*Key).c_str());
    if (G->Claimed < 0)
      std::fprintf(Out, "the whole object");
    else
      std::fprintf(Out, "%lld elements", G->Claimed);
    std::fprintf(Out, ", runs touched [%lld, %lld] in %zu calls", G->SeenLo,
                 G->SeenHi, G->Calls);
    if (!G->Why.empty())
      std::fprintf(Out, "; %s", G->Why.c_str());
    std::fprintf(Out, "\n");
  }
}
inline void param(Frame& F, unsigned Idx, long long Value) {
  F.param(Idx, Value);
}
inline void rule(Frame& F, unsigned Loc, int Set, bool Whole, int LoParam,
                 long long LoOff, int HiParam, long long HiOff) {
  F.rule(Loc, static_cast<char>(Set), Whole, LoParam, LoOff, HiParam, HiOff);
}
template <typename T>
void base(Frame& F, unsigned Loc, T* P, std::size_t Bytes,
          std::size_t ElemSize) {
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
  F.base(Loc, (const void*)P, Bytes, ElemSize);
}

/// Registers a local of the current frame for its lifetime. The guard comes
/// right after the declaration, whose initialization has then written the
/// local, as the access summary has it.
class Local {
  Frame& m_F;
  const void* m_P;

public:
  template <typename T>
  Local(Frame& F, unsigned Loc, T* Ptr, std::size_t Bytes, std::size_t ElemSize)
      // NOLINTNEXTLINE(cppcoreguidelines-pro-type-cstyle-cast)
      : m_F(F), m_P((const void*)Ptr) {
    const void* P = m_P;
    F.base(Loc, P, Bytes, ElemSize, /*Local=*/true);
    if (ElemSize)
      F.markWritten(Loc, static_cast<long long>(Bytes / ElemSize));
  }
  ~Local() { m_F.unbaseLocal(m_P); }
  Local(const Local&) = delete;
  Local& operator=(const Local&) = delete;
  Local(Local&&) = delete;
  Local& operator=(Local&&) = delete;
};

/// Checks the def-use graph: each checked read must see a write the graph
/// lists for it, or, where it allows, the value from before the call.
namespace du {
/// Who wrote a byte last, as each frame live then saw it: the frame's own
/// definition site, or kCall for a callee's write.
struct Writer {
  unsigned long long Serial;
  int Site;
};
constexpr int kCall = -1;
/// A write the graph has no definition for.
constexpr int kNoSite = -2;
inline std::map<const char*, std::vector<Writer>>& last() {
  static std::map<const char*, std::vector<Writer>> M;
  return M;
}
inline std::size_t Violations = 0;
inline std::size_t Checked = 0;

inline void def(Frame& F, const void* P, std::size_t Bytes, int Site) {
  const auto* B = static_cast<const char*>(P);
  for (std::size_t I = 0; I != Bytes; ++I) {
    std::vector<Writer>& W = last()[B + I];
    W.clear();
    W.push_back({F.serial(), Site});
    for (Frame* G = F.parent(); G; G = G->parent())
      W.push_back({G->serial(), kCall});
  }
}

inline void use(Frame& F, const void* P, int UseId) {
  ++Checked;
  const Frame::Use& U = F.Uses[UseId];
  int Site = kNoSite;
  bool Seen = false;
  auto It = last().find(static_cast<const char*>(P));
  if (It != last().end())
    for (const Writer& W : It->second)
      if (W.Serial == F.serial()) {
        Site = W.Site;
        Seen = true;
        break;
      }
  bool Ok = !Seen ? U.Entry
            : Site == kCall
                ? U.Call
                : std::find(U.Defs.begin(), U.Defs.end(), Site) != U.Defs.end();
  if (Ok)
    return;
  ++Violations;
  const char* From = !Seen             ? "the value from before the call"
                     : Site == kCall   ? "a callee's write"
                     : Site == kNoSite ? "a write the graph has no node for"
                                       : F.Sites[Site];
  std::fprintf(stderr, "clad def-use check: %s: the read at %s saw %s%s\n",
               F.name(), U.Where, From,
               Seen && Site >= 0 ? ", which is not among its definitions" : "");
}

inline void useRule(Frame& F, int UseId, int Entry, int Call,
                    const char* Where) {
  Frame::Use& U = F.Uses[UseId];
  U.Entry = Entry != 0;
  U.Call = Call != 0;
  U.Where = Where;
}
inline void allow(Frame& F, int UseId, int Site) {
  F.Uses[UseId].Defs.push_back(Site);
}
inline void site(Frame& F, int Site, const char* Where) {
  F.Sites[Site] = Where;
}
} // namespace du

template <typename T> T& du_rd(Frame& F, T& X, int UseId) {
  du::use(F, addressOf(X), UseId);
  return X;
}
template <typename T> T& du_wr(Frame& F, T& X, int Site) {
  du::def(F, addressOf(X), sizeof(T), Site);
  return X;
}
template <typename T> T& du_rw(Frame& F, T& X, int UseId, int Site) {
  du::use(F, addressOf(X), UseId);
  du::def(F, addressOf(X), sizeof(T), Site);
  return X;
}
template <typename T> void du_decl(Frame& F, T& X, int Site) {
  du::def(F, addressOf(X), sizeof(T), Site);
}
inline void du_use(Frame& F, int UseId, int Entry, int Call,
                   const char* Where) {
  du::useRule(F, UseId, Entry, Call, Where);
}
inline void du_allow(Frame& F, int UseId, int Site) {
  du::allow(F, UseId, Site);
}
inline void du_site(Frame& F, int Site, const char* Where) {
  du::site(F, Site, Where);
}

} // namespace access_check
} // namespace clad

#endif // CLAD_DIFFERENTIATOR_ACCESSCHECK_H
