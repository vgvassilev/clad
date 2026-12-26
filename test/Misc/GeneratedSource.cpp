// -fgenerate-source-file writes the derivatives clad generates for the
// translation unit to a file, once, at its end. A custom derivative, already
// in the user's source, is not written, and nothing is written after an error.
// Each derivative is printed inside the namespaces clad declared it in, so
// that included after the source, the file compiles with plain clang.
//
// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -plugin-arg-clad \
// RUN:   -Xclang -fgenerate-source-file=%t.derivatives.cpp > /dev/null 2>&1
// RUN: FileCheck --input-file=%t.derivatives.cpp \
// RUN:   --implicit-check-not=userWrote_darg0 %s
// RUN: echo '#include "%s"' > %t.harness.cpp
// RUN: echo '#include "%t.derivatives.cpp"' >> %t.harness.cpp
// RUN: clang++ -std=c++17 -fsyntax-only -D__CLAD__=1 -Wno-unknown-attributes \
// RUN:   -I%S/../../include -I%clad_gen_incl %t.harness.cpp
// RUN: rm -f %t.error.cpp
// RUN: not %cladclang %s -I%S/../../include -fsyntax-only -DERROR \
// RUN:   -Xclang -plugin-arg-clad -Xclang -fgenerate-source-file=%t.error.cpp \
// RUN:   > /dev/null 2>&1
// RUN: not ls %t.error.cpp
// Without a file name, the derivatives go to Derivatives.cpp.
// RUN: rm -rf %t.dir && mkdir %t.dir && cd %t.dir && %cladclang %s \
// RUN:   -I%S/../../include -fsyntax-only -Xclang -plugin-arg-clad \
// RUN:   -Xclang -fgenerate-source-file > /dev/null 2>&1
// RUN: FileCheck --input-file=%t.dir/Derivatives.cpp \
// RUN:   --implicit-check-not=userWrote_darg0 %s
// RUN: %cladclang %s -I%S/../../include -fsyntax-only -Xclang -plugin-arg-clad \
// RUN:   -Xclang -fgenerate-source-file=%t.missing/out.cpp 2>&1 \
// RUN:   | FileCheck --check-prefix=NOWRITE %s
// NOWRITE: warning: could not write the derivatives to '{{.*}}missing{{.}}out.cpp'
// RUN: %cladclang %s -I%S/../../include -fsyntax-only -DUNWRITABLE \
// RUN:   -Xclang -plugin-arg-clad -Xclang -fgenerate-source-file=%t.unwritable.cpp \
// RUN:   2>&1 | FileCheck --check-prefix=UNWRITABLE %s

#include "clad/Differentiator/Differentiator.h"
#include <cstdio>
#include <utility>

namespace geo {
namespace detail {
inline double norm2(double x, double y) { return x * x + y * y; }
} // namespace detail
} // namespace geo

namespace lit {
inline double operator""_k(long double v) {
  return static_cast<double>(v) * 1000;
}
} // namespace lit
namespace m {
inline double sq(double x) { return x * x; }
} // namespace m

namespace {
inline double scaled(double k, double x) { return k * x; }
} // namespace

// The derivatives clad generates for f are written.
double f(double x, double y) {
  using namespace lit;
  using m::sq;
  return geo::detail::norm2(x, y) + sq(x) * 2.0_k + scaled(3, y);
}

// CHECK: namespace geo {
// CHECK-NEXT: namespace detail {
// CHECK-NEXT: norm2_pushforward(double x, double y, double _d_x, double _d_y)
// CHECK: namespace {
// CHECK-NEXT: scaled_pushforward(double k, double x, double _d_k, double _d_x)
// CHECK: f_darg0(double x, double y)
// CHECK: f_grad(double x, double y, double *_d_x, double *_d_y)

// A custom derivative is the user's, already in their source: not written
// again.
double userWrote(double x) { return x * x; }
namespace clad {
namespace custom_derivatives {
double userWrote_darg0(double x) { return 2 * x; }
} // namespace custom_derivatives
} // namespace clad

// The adjoint of a global is written as a declaration.
double scale = 2;
double timesScale(double x) { return scale * x; }

// CHECK: double _d_scale = 0.;

// A variable clad declares with the type of an expression: written inside
// namespace lib, `value_type` means nothing outside it.
namespace lib {
struct Pair {
  using value_type = double;
  double a;
};
template <class T> typename T::value_type first(const T& p) { return p.a; }
} // namespace lib
double viaTypedef(double x) {
  lib::Pair p{x};
  return lib::first(p) * x;
}

// CHECK: void viaTypedef_grad(double x, double *_d_x)
// CHECK: lib::Pair::value_type _t0 = lib::first(p);

// Vector mode seeds its tangents with function templates whose argument the
// call cannot deduce: the call names it.
double twoArgs(double x, double y) { return x * y; }

// CHECK: void twoArgs_dvec(double x, double y, double *_d_x, double *_d_y)
// CHECK: clad::one_hot_vector<double>(indepVarCount, 0UL);

// A call that had to name its template argument, as 1 and x deduce int and
// double, has its derivatives named with it too.
template <class T> T maxOf(T a, T b) { return a > b ? a : b; }
namespace clad {
namespace custom_derivatives {
template <class T> void maxOf_pullback(T a, T b, T d_y, T* d_a, T* d_b) {
  if (a > b)
    *d_a += d_y;
  else
    *d_b += d_y;
}
template <class T>
ValueAndPushforward<T, T> maxOf_pushforward(T a, T b, T d_a, T d_b) {
  return a > b ? ValueAndPushforward<T, T>{a, d_a}
               : ValueAndPushforward<T, T>{b, d_b};
}
} // namespace custom_derivatives
} // namespace clad
double viaMax(double x) { return maxOf<double>(1, x) * x; }

// CHECK: void viaMax_grad(double x, double *_d_x)
// CHECK: clad::custom_derivatives::maxOf_pullback<double>(1, x,
// CHECK: double viaMax_darg0(double x)
// CHECK: clad::custom_derivatives::maxOf_pushforward<double>(1, x,

// The same for a function that is not a template: its pullback takes T from
// x and from the seed 1, and U from 2 and, through a pointer, from &_r1.
double scaleBy(double x, double k) { return x * k; }
double scaleOnly(double x, double k) { return x * k; }
namespace clad {
namespace custom_derivatives {
template <class T, class U>
void scaleBy_pullback(T x, U k, T d_y, T* d_x, U* d_k) {
  *d_x += d_y * k;
  *d_k += d_y * x;
}
template <class U>
void scaleOnly_pullback(double x, U k, double d_y, double* d_x, U* d_k) {
  *d_x += d_y * k;
  *d_k += d_y * x;
}
} // namespace custom_derivatives
} // namespace clad
double viaScale(double x) { return scaleBy(x, 2) + scaleOnly(x, 2); }

// CHECK: void viaScale_grad(double x, double *_d_x)
// CHECK: clad::custom_derivatives::scaleBy_pullback<double, double>(x, 2,
// CHECK: clad::custom_derivatives::scaleOnly_pullback<double>(x, 2,

// A member function's derivative is a free function taking the object.
namespace geo {
struct Scale {
  double k;
  double apply(double x) const { return k * x * x; }
};
} // namespace geo
double viaMember(double x) {
  geo::Scale s{3};
  return s.apply(x);
}

// CHECK: namespace geo {
// CHECK-NEXT: void apply_pullback(const geo::Scale *self, double x, double _d_y, geo::Scale *_d_this, double *_d_x)
// CHECK: geo::apply_pullback(&s, x, 1., &_d_s, &_r0);

// A constructor's derivative is a free function too.
namespace geo {
struct Point {
  double x, y;
  Point(double x_, double y_) : x(x_), y(y_) {}
};
} // namespace geo
double viaCtor(double x) {
  geo::Point p(x, 2 * x);
  return p.x * p.y;
}

// CHECK: void constructor_pullback(double x_, double y_, geo::Point *_d_this, double *_d_x_, double *_d_y_)
// CHECK: geo::constructor_pullback(x, 2 * x, &_d_p, &_r0, &_r1);

// The call names the class a custom constructor derivative takes the tag of
// from outside its namespace.
namespace geo {
struct Wrap {
  double v;
  Wrap(double x) : v(x) {}
};
} // namespace geo
namespace clad {
namespace custom_derivatives {
namespace class_functions {
clad::ValueAndAdjoint<geo::Wrap, geo::Wrap>
constructor_reverse_forw(clad::Tag<geo::Wrap>, double x, double d_x) {
  return {geo::Wrap(x), geo::Wrap(0.)};
}
void constructor_pullback(double x, geo::Wrap* d_this, double* d_x) {
  *d_x += d_this->v;
}
} // namespace class_functions
} // namespace custom_derivatives
} // namespace clad
double viaCustomCtor(double x) {
  geo::Wrap w(x);
  return w.v * x;
}

// CHECK: constructor_reverse_forw(clad::Tag<geo::Wrap>(), x, 0.)

// A callee's default argument names a type as its namespace sees it; the
// derivative's call qualifies it.
namespace lib {
struct Opts {
  double k = 2;
};
inline double scaled(double x, Opts o = Opts()) { return o.k * x * x; }
} // namespace lib
double viaDefault(double x) { return lib::scaled(x); }

// CHECK: lib::scaled_pullback(x, lib::Opts(), 1., &_r0, &_r1);

// A member function names static members without a qualifier; its free
// derivative qualifies them.
namespace geo {
struct Gain {
  static constexpr double base = 2;
  static int order() { return 2; }
  double k;
  double apply(double x) const { return base * k * x / order(); }
};
} // namespace geo
double viaStatic(double x) {
  geo::Gain g{3};
  return g.apply(x);
}

// CHECK: void apply_pullback(const geo::Gain *self, double x, double _d_y, geo::Gain *_d_this, double *_d_x)
// CHECK: double _t0 = geo::Gain::order();
// CHECK: _d_this->k += geo::Gain::base * _d_y / _t0 * x;

// A type of an unnamed namespace is named through the namespace around it.
namespace geo {
namespace {
using Real = double;
} // namespace
inline double area(double x) {
  Real s = x;
  return s * s;
}
} // namespace geo
double viaUnnamed(double x) { return geo::area(x); }

// CHECK: geo::Real s = x;

// The type of a variable is written as the derivative's scope sees it: an
// enumeration argument substituted from a template's parameter.
namespace lib {
enum class Order { C, F };
template <class T, Order O> struct Box {
  T v;
};
template <class T, Order O> Box<T, O> twice(const Box<T, O>& b) {
  return {2 * b.v};
}
} // namespace lib
double viaSubstituted(double x) {
  lib::Box<double, lib::Order::F> b{x};
  auto r = lib::twice(b);
  return r.v * x;
}

// CHECK: lib::Box<double, lib::Order::F> r = lib::twice(b);

// So is an alias `auto` was deduced as, in its own namespace rather than
// that of the type it names.
namespace lib {
namespace other {
struct Single {
  double v;
};
} // namespace other
using Plain = other::Single;
inline Plain make(double x) { return {x * x}; }
} // namespace lib
double viaDeduced(double x) {
  auto const p = lib::make(x);
  return p.v;
}

// CHECK: const lib::Plain p = lib::make(x);

// A deduced return type may name an alias only the function sees; the
// signature of a derivative spells what it stands for.
namespace lib {
template <class T> struct Cell {
  T v;
};
template <class U, class V>
decltype(auto) times(const Cell<U>& a, const Cell<V>& b) {
  using P = decltype(std::declval<U>() * std::declval<V>());
  Cell<P> r{a.v * b.v};
  return r;
}
} // namespace lib
double viaLocalAlias(double x) {
  lib::Cell<double> a{x}, b{3};
  return lib::times(a, b).v;
}

// CHECK: void times_pullback({{.*}}, lib::Cell<double> _d_y,
// CHECK: clad::ValueAndPushforward<lib::Cell<double>, lib::Cell<double> > times_pushforward(

// A base a class names through a using-declaration is qualified where the
// derivative of a constructor that does more than build it builds it in
// place.
namespace lib {
namespace mix {
struct Span {
  double l;
  int n;
  Span(double x, int n_) : l(x), n(n_) {}
};
} // namespace mix
using mix::Span;
struct Piece : Span {
  Piece(double x, int n) : Span(x, n) { l = 2 * l; }
  double step() const { return l / n; }
};
} // namespace lib
double viaUsedBase(double x) {
  lib::Piece s(x, 2);
  return s.step();
}

// CHECK: new (static_cast<lib::mix::Span *>(_this)) lib::mix::Span({x, n});

// A free derivative reads a private member through an explicit instantiation
// of clad::member_access, where access checking does not apply. The writer
// says so, and how to read it directly.
namespace geo {
class Hidden {
  double m_k = 2;

public:
  double scaled(double x) const { return m_k * x; }
};
} // namespace geo
double readsPrivate(const geo::Hidden& h, double x) { return h.scaled(x); }

// CHECK: template struct clad::member_access<clad::member_key<geo::Hidden, double, 0>, &geo::Hidden::m_k>;
// CHECK: void scaled_pullback(const geo::Hidden *self, double x, double _d_y, geo::Hidden *_d_this, double *_d_x)
// CHECK: clad::member<geo::Hidden, double, 0>(*_d_this) += _d_y * x;
// UNWRITABLE-DAG: warning: the derivative 'scaled_pullback' reads 'm_k', which is private in 'geo::Hidden', through an explicit instantiation of clad::member_access
// UNWRITABLE-DAG: note: to read it directly, declare the derivative in 'Hidden': void scaled_pullback(double x, double _d_y, geo::Hidden *_d_this, double *_d_x) const;

// A member's type spelled with a typedef of its class, which can be as private
// as the member, is spelled as what it stands for.
namespace geo {
class Tuned {
  using Real = double;
  Real m_k = 2;

public:
  double scaled(double x) const { return m_k * x; }
};
} // namespace geo
double readsTuned(const geo::Tuned& t, double x) { return t.scaled(x); }

// CHECK: template struct clad::member_access<clad::member_key<geo::Tuned, double, 0>, &geo::Tuned::m_k>;

#ifdef UNWRITABLE
// A constructor's derivative builds the object and takes no `self`: it reads
// the private member it sets, with nowhere to declare it instead. A typedef
// outside the class names the member's type as it stands.
using Value = double;
class Holder {
  Value m_v;

public:
  Holder(double v) : m_v(v * v) {}
  double get() const { return m_v; }
};
double viaHolder(double x) {
  Holder h(x);
  return h.get();
}
auto g_viaHolder = clad::gradient(viaHolder);
// UNWRITABLE-DAG: warning: the derivative 'constructor_pullback' reads 'm_v', which is private in 'Holder', through an explicit instantiation of clad::member_access

// What the source cannot say is reported: a member clad adds to a class,
// which only the class can declare, and a private member function a free
// derivative calls, which clad::member_access does not open.
class Helped {
  double twice(double x) const { return 2 * x; }

public:
  double apply(double x) const { return twice(x) * x; }
};
double viaHelper(const Helped& h, double x) { return h.apply(x); }
auto g_viaHelper = clad::gradient(viaHelper, "x");
// UNWRITABLE-DAG: warning: the derivative 'apply_pullback' reads 'twice', which is not public in 'Helped'; read back as source it does not compile
struct Plain {
  double f(double x) { return x * x; }
};
auto d_member = clad::differentiate(&Plain::f, 0);
auto sq = [](double x) { return x * x; };
auto d_lambda = clad::differentiate(sq, 0);
// UNWRITABLE-DAG: warning: the derivative 'operator_call_darg0' is a member clad adds to a lambda's closure type; read back as source it does not compile
// UNWRITABLE-DAG: warning: the derivative 'f_darg0' is a member clad adds to 'Plain'; read back as source it does not compile: declare it in the class
#endif

#ifdef ERROR
double broken(double x) { return undeclared(x); }
#endif

auto d_f = clad::differentiate(f, "x");
auto g_f = clad::gradient(f);
auto d_userWrote = clad::differentiate(userWrote, "x");
auto g_timesScale = clad::gradient(timesScale);
auto g_viaTypedef = clad::gradient(viaTypedef);
auto d_twoArgs = clad::differentiate<clad::opts::vector_mode>(twoArgs, "x,y");
auto g_viaMax = clad::gradient(viaMax);
auto d_viaMax = clad::differentiate(viaMax, "x");
auto g_viaScale = clad::gradient(viaScale);
auto g_viaMember = clad::gradient(viaMember);
auto g_viaCtor = clad::gradient(viaCtor);
auto g_viaCustomCtor = clad::gradient(viaCustomCtor);
auto g_viaDefault = clad::gradient(viaDefault);
auto g_viaStatic = clad::gradient(viaStatic);
auto g_viaUnnamed = clad::gradient(viaUnnamed);
auto g_viaSubstituted = clad::gradient(viaSubstituted);
auto g_viaDeduced = clad::gradient(viaDeduced);
auto g_viaLocalAlias = clad::gradient(viaLocalAlias);
auto d_viaLocalAlias = clad::differentiate(viaLocalAlias, "x");
auto g_viaUsedBase = clad::gradient(viaUsedBase);
auto g_readsPrivate = clad::gradient(readsPrivate, "x");
auto g_readsTuned = clad::gradient(readsTuned, "x");
