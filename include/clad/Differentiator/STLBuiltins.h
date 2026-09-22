#ifndef CLAD_STL_BUILTINS_H
#define CLAD_STL_BUILTINS_H

#include <array>
#include <clad/Differentiator/Array.h>
#include <clad/Differentiator/BuiltinDerivatives.h>
#include <clad/Differentiator/Differentiator.h>
#include <clad/Differentiator/FunctionTraits.h>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <iosfwd>
#include <iterator>
#include <memory>
#if __cplusplus >= 201703L
#include <optional>
#endif
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace clad {

#if __cplusplus >= 201703L
// nullopt_t has no default constructor; its zero adjoint is the sentinel.
inline ::std::nullopt_t zero_like(const ::std::nullopt_t&) {
  return ::std::nullopt;
}
#endif

namespace zero_like_detail {
template <class T, class = void> struct result {};
} // namespace zero_like_detail

template <class T1, class T2>
auto zero_like(const ::std::pair<T1, T2>& value)
    -> decltype(::std::pair<T1, T2>{
        ::std::declval<typename zero_like_detail::result<T1>::type>(),
        ::std::declval<typename zero_like_detail::result<T2>::type>()}) {
  return {zero_like(value.first), zero_like(value.second)};
}

namespace zero_like_detail {
// Define this after the pair overload so nested pairs participate in lookup.
template <class T>
struct result<T, decltype(static_cast<void>(
                     zero_like(::std::declval<const T&>())))> {
  using type = decltype(zero_like(::std::declval<const T&>()));
};
} // namespace zero_like_detail

#if !CLAD_HAS_CONTIGUOUS_RANGE
// The standard containers that keep their elements in one contiguous array.
// From C++20 on, std::ranges::contiguous_range says so. std::vector<bool>
// packs its elements into bits.
template <class T, class A>
struct is_contiguous_container<::std::vector<T, A>>
    : ::std::integral_constant<bool, !::std::is_same<T, bool>::value> {};
template <class T, ::std::size_t N>
struct is_contiguous_container<::std::array<T, N>> : ::std::true_type {};
template <class C, class Tr, class A>
struct is_contiguous_container<::std::basic_string<C, Tr, A>>
    : ::std::true_type {};
#endif

// zero_init specializations

// std::pair<T1, T2> is almost trivially copyable. Specialize it.
template <class T1, class T2> void zero_init(std::pair<T1, T2>& p) {
  zero_init(p.first);
  zero_init(p.second);
}

//  is almost trivially copyable. Specialize it.
template <class T> void zero_init(typename std::allocator<T>&) {
  // do nothing, unclear if allocators have differentiable properties.
}

// Mark a library type non-differentiable (opaque) by specializing clad::Tag for
// it and annotating the specialization: the `non_differentiable` attribute
// cannot be attached to a type declared in a header we do not own. clad then
// treats the type as opaque and never clones its member bodies to synthesize a
// derivative -- which for these primitives would be ill-formed. A custom
// derivative, if present, still wins. Add your own non-differentiable library
// types the same way.
template <class C, class Tr, class A>
class CLAD_NONDIFFERENTIABLE Tag<::std::basic_string<C, Tr, A>> {};
template <class T> class CLAD_NONDIFFERENTIABLE Tag<::std::allocator<T>> {};
// The stream family is non-differentiable I/O. Marking it lets clad treat a
// stream operation (`os << x`, a streambuf method) as opaque instead of
// descending into sentry/streambuf/scope_guard/char_traits machinery. Only
// forward declarations (<iosfwd>) are needed to name the templates.
template <class C, class Tr>
class CLAD_NONDIFFERENTIABLE Tag<::std::basic_ostream<C, Tr>> {};
template <class C, class Tr>
class CLAD_NONDIFFERENTIABLE Tag<::std::basic_istream<C, Tr>> {};
template <class C, class Tr>
class CLAD_NONDIFFERENTIABLE Tag<::std::basic_streambuf<C, Tr>> {};
template <class C, class Tr>
class CLAD_NONDIFFERENTIABLE Tag<::std::basic_ios<C, Tr>> {};
template <> class CLAD_NONDIFFERENTIABLE Tag<::std::ios_base> {};

/// \ingroup rules
namespace custom_derivatives {

namespace helpers {
template <typename From, typename To> class is_implicitly_convertible {
private:
  static void test(To);

  template <typename F, typename = decltype(test(::std::declval<F>()))>
  static ::std::true_type try_convert(int);

  template <typename> static ::std::false_type try_convert(...);

public:
  static constexpr bool value = decltype(try_convert<From>(0))::value;
};
template <class T, typename U = void> struct is_iterator : ::std::false_type {};

template <class T>
struct is_iterator<
    T, typename ::std::enable_if<!::std::is_same<
           typename ::std::iterator_traits<T>::value_type, void>::value>::type>
    : ::std::true_type {
  using type = bool;
};

template <typename T, typename = void>
struct is_std_smart_ptr : ::std::false_type {};

template <typename T>
struct is_std_smart_ptr<::std::unique_ptr<T>> : ::std::true_type {};

template <typename T>
struct is_std_smart_ptr<::std::weak_ptr<T>> : ::std::true_type {};

// Some systems have a common base class for std::weak_ptr and std::shared_ptr,
// so we also accept types, to which std::shared_ptr can be converted
// implicitly.
template <typename U>
struct is_std_smart_ptr<
    U, ::std::enable_if_t<is_implicitly_convertible<
           ::std::shared_ptr<typename U::element_type>, U>::value>>
    : ::std::true_type {};
} // namespace helpers

namespace class_functions {

#if __cplusplus >= 201703L
// Copying nullopt or constructing an empty optional carries no gradient.
inline void constructor_pullback(const ::std::nullopt_t&,
                                 ::std::nullopt_t* /*d_this*/,
                                 ::std::nullopt_t* /*d_nullopt*/) {}

template <typename T>
void constructor_pullback(::std::nullopt_t, ::std::optional<T>* /*d_this*/,
                          ::std::nullopt_t* /*d_nullopt*/) {}
#endif

// vector forward mode

template <typename T>
void clear_pushforward(::std::vector<T>* v, ::std::vector<T>* d_v) {
  d_v->clear();
  v->clear();
}

template <typename T>
void resize_pushforward(::std::vector<T>* v,
                        typename ::std::vector<T>::size_type sz,
                        ::std::vector<T>* d_v,
                        typename ::std::vector<T>::size_type d_sz) {
  d_v->resize(sz, T());
  v->resize(sz);
}

template <typename T, typename U>
void resize_pushforward(::std::vector<T>* v,
                        typename ::std::vector<T>::size_type sz, U val,
                        ::std::vector<T>* d_v,
                        typename ::std::vector<T>::size_type d_sz, U d_val) {
  d_v->resize(sz, d_val);
  v->resize(sz, val);
}

template <typename T>
ValueAndPushforward<typename ::std::initializer_list<T>::iterator,
                    typename ::std::initializer_list<T>::iterator>
begin_pushforward(const ::std::initializer_list<T>* il,
                  const ::std::initializer_list<T>* d_il) {
  return {il->begin(), d_il->begin()};
}

template <typename T>
ValueAndPushforward<typename ::std::initializer_list<T>::iterator,
                    typename ::std::initializer_list<T>::iterator>
end_pushforward(const ::std::initializer_list<T>* il,
                const ::std::initializer_list<T>* d_il) {
  return {il->end(), d_il->end()};
}

template <typename T>
clad::ValueAndPushforward<::std::vector<T>, ::std::vector<T>>
constructor_pushforward(
    clad::Tag<::std::vector<T>>, typename ::std::vector<T>::size_type n,
    const typename ::std::vector<T>::allocator_type& alloc,
    typename ::std::vector<T>::size_type d_n,
    const typename ::std::vector<T>::allocator_type& d_alloc) {
  ::std::vector<T> v(n, alloc);
  ::std::vector<T> d_v(n, 0, alloc);
  return {v, d_v};
}

template <typename T>
clad::ValueAndPushforward<::std::vector<T>, ::std::vector<T>>
constructor_pushforward(
    clad::Tag<::std::vector<T>>, typename ::std::vector<T>::size_type n, T val,
    const typename ::std::vector<T>::allocator_type& alloc,
    typename ::std::vector<T>::size_type d_n, T d_val,
    const typename ::std::vector<T>::allocator_type& d_alloc) {
  ::std::vector<T> v(n, val, alloc);
  ::std::vector<T> d_v(n, d_val, alloc);
  return {v, d_v};
}

template <typename T>
clad::ValueAndPushforward<::std::vector<T>, ::std::vector<T>>
constructor_pushforward(
    clad::Tag<::std::vector<T>>, ::std::initializer_list<T> list,
    const typename ::std::vector<T>::allocator_type& alloc,
    ::std::initializer_list<T> dlist,
    const typename ::std::vector<T>::allocator_type& dalloc) {
  ::std::vector<T> v(list, alloc);
  ::std::vector<T> d_v(dlist, dalloc);
  return {v, d_v};
}

template <typename T>
clad::ValueAndPushforward<::std::vector<T>, ::std::vector<T>>
constructor_pushforward(clad::Tag<::std::vector<T>>,
                        typename ::std::vector<T>::size_type n,
                        typename ::std::vector<T>::size_type d_n) {
  ::std::vector<T> v(n);
  ::std::vector<T> d_v(n, 0);
  return {v, d_v};
}

template <typename T>
clad::ValueAndPushforward<::std::vector<T>, ::std::vector<T>>
constructor_pushforward(clad::Tag<::std::vector<T>>,
                        typename ::std::vector<T>::size_type n, T val,
                        typename ::std::vector<T>::size_type d_n, T d_val) {
  ::std::vector<T> v(n, val);
  ::std::vector<T> d_v(n, d_val);
  return {v, d_v};
}

template <typename T>
clad::ValueAndPushforward<::std::vector<T>, ::std::vector<T>>
constructor_pushforward(clad::Tag<::std::vector<T>>,
                        ::std::initializer_list<T> list,
                        ::std::initializer_list<T> dlist) {
  ::std::vector<T> v(list);
  ::std::vector<T> d_v(dlist);
  return {v, d_v};
}

template <typename T>
ValueAndPushforward<T&, T&> operator_subscript_pushforward(
    ::std::vector<T>* v, typename ::std::vector<T>::size_type idx,
    ::std::vector<T>* d_v, typename ::std::vector<T>::size_type d_idx) {
  return {(*v)[idx], (*d_v)[idx]};
}

template <typename T>
ValueAndPushforward<const T&, const T&> operator_subscript_pushforward(
    const ::std::vector<T>* v, typename ::std::vector<T>::size_type idx,
    const ::std::vector<T>* d_v, typename ::std::vector<T>::size_type d_idx) {
  return {(*v)[idx], (*d_v)[idx]};
}

template <typename T>
ValueAndPushforward<T&, T&>
at_pushforward(::std::vector<T>* v, typename ::std::vector<T>::size_type idx,
               ::std::vector<T>* d_v,
               typename ::std::vector<T>::size_type d_idx) {
  return {(*v)[idx], (*d_v)[idx]};
}

template <typename T>
ValueAndPushforward<const T&, const T&> at_pushforward(
    const ::std::vector<T>* v, typename ::std::vector<T>::size_type idx,
    const ::std::vector<T>* d_v, typename ::std::vector<T>::size_type d_idx) {
  return {(*v)[idx], (*d_v)[idx]};
}

template <typename T>
clad::ValueAndPushforward<::std::vector<T>&, ::std::vector<T>&>
operator_equal_pushforward(::std::vector<T>* a, const ::std::vector<T>& param,
                           ::std::vector<T>* d_a,
                           const ::std::vector<T>& d_param) noexcept {
  (*a) = param;
  (*d_a) = d_param;
  return {*a, *d_a};
}

template <typename T>
inline clad::ValueAndPushforward<const T&, const T&>
front_pushforward(const ::std::vector<T>* a,
                  const ::std::vector<T>* d_a) noexcept {
  return {a->front(), d_a->front()};
}

template <typename T>
inline clad::ValueAndPushforward<T&, T&>
front_pushforward(::std::vector<T>* a, ::std::vector<T>* d_a) noexcept {
  return {a->front(), d_a->front()};
}

template <typename T>
inline clad::ValueAndPushforward<const T&, const T&>
back_pushforward(const ::std::vector<T>* a,
                 const ::std::vector<T>* d_a) noexcept {
  return {a->back(), d_a->back()};
}

template <typename T>
inline clad::ValueAndPushforward<T&, T&>
back_pushforward(::std::vector<T>* a, ::std::vector<T>* d_a) noexcept {
  return {a->back(), d_a->back()};
}

template <typename T>
ValueAndPushforward<typename ::std::vector<T>::iterator,
                    typename ::std::vector<T>::iterator>
begin_pushforward(::std::vector<T>* v, ::std::vector<T>* d_v) {
  return {v->begin(), d_v->begin()};
}

template <typename T>
ValueAndPushforward<typename ::std::vector<T>::iterator,
                    typename ::std::vector<T>::iterator>
end_pushforward(::std::vector<T>* v, ::std::vector<T>* d_v) {
  return {v->end(), d_v->end()};
}

template <typename T>
ValueAndPushforward<typename ::std::vector<T>::iterator,
                    typename ::std::vector<T>::iterator>
erase_pushforward(::std::vector<T>* v,
                  typename ::std::vector<T>::const_iterator pos,
                  ::std::vector<T>* d_v,
                  typename ::std::vector<T>::const_iterator d_pos) {
  return {v->erase(pos), d_v->erase(d_pos)};
}

template <typename T, typename U>
ValueAndPushforward<typename ::std::vector<T>::iterator,
                    typename ::std::vector<T>::iterator>
insert_pushforward(::std::vector<T>* v,
                   typename ::std::vector<T>::const_iterator pos, U u,
                   ::std::vector<T>* d_v,
                   typename ::std::vector<T>::const_iterator d_pos, U d_u) {
  return {v->insert(pos, u), d_v->insert(d_pos, d_u)};
}

template <typename T, typename U>
ValueAndPushforward<typename ::std::vector<T>::iterator,
                    typename ::std::vector<T>::iterator>
insert_pushforward(::std::vector<T>* v,
                   typename ::std::vector<T>::const_iterator pos,
                   ::std::initializer_list<U> list, ::std::vector<T>* d_v,
                   typename ::std::vector<T>::const_iterator d_pos,
                   ::std::initializer_list<U> d_list) {
  return {v->insert(pos, list), d_v->insert(d_pos, d_list)};
}

template <typename T, typename U>
ValueAndPushforward<typename ::std::vector<T>::iterator,
                    typename ::std::vector<T>::iterator>
insert_pushforward(::std::vector<T>* v,
                   typename ::std::vector<T>::const_iterator pos, U first,
                   U last, ::std::vector<T>* d_v,
                   typename ::std::vector<T>::const_iterator d_pos, U d_first,
                   U d_last) {
  return {v->insert(pos, first, last), d_v->insert(d_pos, d_first, d_last)};
}

template <typename T, typename U>
void assign_pushforward(::std::vector<T>* v,
                        typename ::std::vector<T>::size_type n, const U& val,
                        ::std::vector<T>* d_v,
                        typename ::std::vector<T>::size_type /*d_n*/,
                        const U& d_val) {
  v->assign(n, val);
  d_v->assign(n, d_val);
}

template <typename T, typename U>
void assign_pushforward(::std::vector<T>* v, U first, U last,
                        ::std::vector<T>* d_v, U d_first, U d_last) {
  v->assign(first, last);
  d_v->assign(d_first, d_last);
}

template <typename T, typename U>
void assign_pushforward(::std::vector<T>* v, ::std::initializer_list<U> list,
                        ::std::vector<T>* d_v,
                        ::std::initializer_list<U> d_list) {
  v->assign(list);
  d_v->assign(d_list);
}

template <typename T>
void reserve_pushforward(::std::vector<T>* v,
                         typename ::std::vector<T>::size_type n,
                         ::std::vector<T>* d_v,
                         typename ::std::vector<T>::size_type /*d_n*/) {
  v->reserve(n);
  d_v->reserve(n);
}

template <typename T>
void reserve_reverse_forw(::std::vector<T>* v,
                          typename ::std::vector<T>::size_type n,
                          ::std::vector<T>* d_v,
                          typename ::std::vector<T>::size_type /*d_n*/) {
  v->reserve(n);
}

template <typename T>
void shrink_to_fit_pushforward(::std::vector<T>* v, ::std::vector<T>* d_v) {
  v->shrink_to_fit();
  d_v->shrink_to_fit();
}

template <typename T, typename U>
void push_back_pushforward(::std::vector<T>* v, U val, ::std::vector<T>* d_v,
                           U d_val) {
  v->push_back(val);
  d_v->push_back(d_val);
}

template <typename T>
void pop_back_pushforward(::std::vector<T>* v, ::std::vector<T>* d_v) noexcept {
  v->pop_back();
  d_v->pop_back();
}

template <typename T>
clad::ValueAndPushforward<::std::size_t, ::std::size_t>
size_pushforward(const ::std::vector<T>* v,
                 const ::std::vector<T>* d_v) noexcept {
  return {v->size(), 0};
}

template <typename T>
clad::ValueAndPushforward<::std::size_t, ::std::size_t>
capacity_pushforward(const ::std::vector<T>* v,
                     const ::std::vector<T>* d_v) noexcept {
  return {v->capacity(), 0};
}

// array forward mode

template <typename T, ::std::size_t N>
constexpr clad::ValueAndPushforward<T&, T&>
operator_subscript_pushforward(::std::array<T, N>* a, ::std::size_t i,
                               ::std::array<T, N>* d_a,
                               ::std::size_t d_i) noexcept {
  return {(*a)[i], (*d_a)[i]};
}

template <typename T, ::std::size_t N>
constexpr clad::ValueAndPushforward<T&, T&>
at_pushforward(::std::array<T, N>* a, ::std::size_t i, ::std::array<T, N>* d_a,
               ::std::size_t d_i) noexcept {
  return {(*a)[i], (*d_a)[i]};
}

template <typename T, ::std::size_t N>
constexpr clad::ValueAndPushforward<const T&, const T&>
operator_subscript_pushforward(const ::std::array<T, N>* a, ::std::size_t i,
                               const ::std::array<T, N>* d_a,
                               ::std::size_t d_i) noexcept {
  return {(*a)[i], (*d_a)[i]};
}

template <typename T, ::std::size_t N>
constexpr clad::ValueAndPushforward<const T&, const T&>
at_pushforward(const ::std::array<T, N>* a, ::std::size_t i,
               const ::std::array<T, N>* d_a, ::std::size_t d_i) noexcept {
  return {(*a)[i], (*d_a)[i]};
}

template <typename T, ::std::size_t N>
constexpr clad::ValueAndPushforward<::std::array<T, N>&, ::std::array<T, N>&>
operator_equal_pushforward(::std::array<T, N>* a,
                           const ::std::array<T, N>& param,
                           ::std::array<T, N>* d_a,
                           const ::std::array<T, N>& d_param) noexcept {
  (*a) = param;
  (*d_a) = d_param;
  return {*a, *d_a};
}

template <typename T, ::std::size_t N>
inline constexpr clad::ValueAndPushforward<const T&, const T&>
front_pushforward(const ::std::array<T, N>* a,
                  const ::std::array<T, N>* d_a) noexcept {
  return {a->front(), d_a->front()};
}

template <typename T, ::std::size_t N>
inline constexpr clad::ValueAndPushforward<T&, T&>
front_pushforward(::std::array<T, N>* a, ::std::array<T, N>* d_a) noexcept {
  return {a->front(), d_a->front()};
}

template <typename T, ::std::size_t N>
inline constexpr clad::ValueAndPushforward<const T&, const T&>
back_pushforward(const ::std::array<T, N>* a,
                 const ::std::array<T, N>* d_a) noexcept {
  return {a->back(), d_a->back()};
}

template <typename T, ::std::size_t N>
inline constexpr clad::ValueAndPushforward<T&, T&>
back_pushforward(::std::array<T, N>* a, ::std::array<T, N>* d_a) noexcept {
  return {a->back(), d_a->back()};
}

template <typename T, typename U, ::std::size_t N>
void fill_pushforward(::std::array<T, N>* a, const U& u,
                      ::std::array<T, N>* d_a, const U& d_u) {
  a->fill(u);
  d_a->fill(d_u);
}

template <typename T, ::std::size_t N>
clad::ValueAndPushforward<::std::size_t, ::std::size_t>
size_pushforward(const ::std::array<T, N>* a,
                 const ::std::array<T, N>* d_a) noexcept {
  return {a->size(), 0};
}

// vector reverse mode
// more can be found in tests: test/Gradient/STLCustomDerivatives.C

template <typename T, typename... Args>
CLAD_ELIDABLE_REVERSE_FORW
    clad::ValueAndAdjoint<::std::vector<T>, ::std::vector<T>>
    constructor_reverse_forw(clad::Tag<::std::vector<T>>, Args...);

template <typename T, typename... Args>
CLAD_ELIDABLE_REVERSE_FORW
    clad::ValueAndAdjoint<::std::allocator<T>, ::std::allocator<T>>
    constructor_reverse_forw(clad::Tag<::std::allocator<T>>, Args...);

template <typename T, typename U, typename... Args>
CLAD_ELIDABLE_REVERSE_FORW
    clad::ValueAndAdjoint<::std::pair<T, U>, ::std::pair<T, U>>
    constructor_reverse_forw(clad::Tag<::std::pair<T, U>>, Args...);

template <typename T, typename U, typename pU>
void push_back_reverse_forw(::std::vector<T>* v, U val, ::std::vector<T>* d_v,
                            pU /*d_val*/) {
  v->push_back(val);
  d_v->push_back(0);
}

template <typename T, typename U, typename pU>
void push_back_pullback(::std::vector<T>* v, U val, ::std::vector<T>* d_v,
                        pU* d_val) {
  *d_val += d_v->back();
  d_v->pop_back();
}

template <typename T>
void resize_reverse_forw(::std::vector<T>* v,
                         typename ::std::vector<T>::size_type sz,
                         ::std::vector<T>* d_v,
                         typename ::std::vector<T>::size_type /*d_sz*/) {
  v->resize(sz);
  d_v->resize(sz);
}

template <typename T>
void resize_pullback(::std::vector<T>* v,
                     typename ::std::vector<T>::size_type /*sz*/,
                     ::std::vector<T>* d_v,
                     typename ::std::vector<T>::size_type* /*d_sz*/) {
  d_v->resize(v->size());
}

template <typename T>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<T&, T&>
operator_subscript_reverse_forw(::std::vector<T>* vec,
                                typename ::std::vector<T>::size_type idx,
                                ::std::vector<T>* d_vec,
                                typename ::std::vector<T>::size_type d_idx);

// The element of a const vector is const, but its adjoint is not: the
// adjoint vector is written.
template <typename T>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<const T&, T&>
operator_subscript_reverse_forw(const ::std::vector<T>* vec,
                                typename ::std::vector<T>::size_type idx,
                                ::std::vector<T>* d_vec,
                                typename ::std::vector<T>::size_type d_idx);

template <typename T, typename P,
          ::std::enable_if_t<::std::is_arithmetic<T>::value, int> = 0>
void operator_subscript_pullback(const ::std::vector<T>* vec,
                                 typename ::std::vector<T>::size_type idx,
                                 P d_y, ::std::vector<T>* d_vec,
                                 typename ::std::vector<T>::size_type* d_idx) {
  (*d_vec)[idx] += d_y;
}

// Empty on purpose: a record element's adjoint is accumulated in place,
// through the reference into d_vec that operator_subscript_reverse_forw hands
// back, so adding d_y here would count it twice -- and a record need not have
// the += the arithmetic overload uses.
template <typename T, typename P,
          ::std::enable_if_t<!::std::is_arithmetic<T>::value, int> = 0>
void operator_subscript_pullback(const ::std::vector<T>* vec,
                                 typename ::std::vector<T>::size_type idx,
                                 P d_y, ::std::vector<T>* d_vec,
                                 typename ::std::vector<T>::size_type* d_idx) {}

template <typename T>
CLAD_NOOP_DERIVATIVE void operator_subscript_pullback(
    ::std::vector<T>* vec, typename ::std::vector<T>::size_type idx,
    ::std::vector<T>* d_vec, typename ::std::vector<T>::size_type* d_idx);

template <typename T>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<T&, T&>
at_reverse_forw(::std::vector<T>* vec, typename ::std::vector<T>::size_type idx,
                ::std::vector<T>* d_vec,
                typename ::std::vector<T>::size_type d_idx);

template <typename T, typename P>
void at_pullback(const ::std::vector<T>* vec,
                 typename ::std::vector<T>::size_type idx, P d_y,
                 ::std::vector<T>* d_vec,
                 typename ::std::vector<T>::size_type* d_idx) {
  (*d_vec)[idx] += d_y;
}

template <typename T>
CLAD_NOOP_DERIVATIVE void
at_pullback(::std::vector<T>* vec, typename ::std::vector<T>::size_type idx,
            ::std::vector<T>* d_vec,
            typename ::std::vector<T>::size_type* d_idx);

template <typename T, typename U>
void constructor_pullback(
    typename ::std::vector<T>::size_type count, const U& val,
    const typename ::std::vector<T>::allocator_type& alloc,
    ::std::vector<T>* d_this, typename ::std::vector<T>::size_type* d_count,
    U* d_val, typename ::std::vector<T>::allocator_type* d_alloc) {
  for (unsigned i = 0; i < count; ++i)
    *d_val += (*d_this)[i];
  d_this->clear();
}

// A specialization for std::initializer_list (which is replaced with
// clad::array).
template <typename T>
void constructor_pullback(
    clad::array<T> init, const typename ::std::vector<T>::allocator_type& alloc,
    ::std::vector<T>* d_this, clad::array<T>* d_init,
    typename ::std::vector<T>::allocator_type* d_alloc) {
  for (unsigned i = 0; i < init.size(); ++i) {
    (*d_init)[i] += (*d_this)[i];
    (*d_this)[i] = 0;
  }
}

// A specialization for std::initializer_list (which is replaced with
// clad::array).
template <typename T>
void constructor_pullback(clad::array<T> init, ::std::vector<T>* d_this,
                          clad::array<T>* d_init) {
  for (unsigned i = 0; i < init.size(); ++i) {
    (*d_init)[i] += (*d_this)[i];
    (*d_this)[i] = 0;
  }
}

template <typename T, typename U, typename dU>
void assign_pullback(::std::vector<T>* v,
                     typename ::std::vector<T>::size_type n, U /*val*/,
                     ::std::vector<T>* d_v,
                     typename ::std::vector<T>::size_type* /*d_n*/, dU* d_val) {
  for (typename ::std::vector<T>::size_type i = 0; i < n; ++i) {
    (*d_val) += (*d_v)[i];
    (*d_v)[i] = 0;
  }
}

template <typename T>
CLAD_NOOP_DERIVATIVE void
reserve_pullback(::std::vector<T>* v, typename ::std::vector<T>::size_type n,
                 ::std::vector<T>* d_v,
                 typename ::std::vector<T>::size_type* /*d_n*/) noexcept;

template <typename T>
CLAD_NOOP_DERIVATIVE void
shrink_to_fit_pullback(::std::vector<T>* /*v*/,
                       ::std::vector<T>* /*d_v*/) noexcept;

template <typename T>
void shrink_to_fit_reverse_forw(::std::vector<T>* v,
                                ::std::vector<T>* /*d_v*/) {
  v->shrink_to_fit();
}

// The element count does not depend on the element values, so these mirror
// size_pushforward/capacity_pushforward, which report a zero derivative.
// Without them clad differentiates the standard library implementation of
// size()/capacity(), which is pointer arithmetic over the internal members and
// whose pullback is only empty by accident of how the header is written.
template <typename T, typename P>
CLAD_NOOP_DERIVATIVE void size_pullback(const ::std::vector<T>* /*v*/,
                                        P /*d_y*/,
                                        ::std::vector<T>* /*d_v*/) noexcept;

template <typename T, typename P>
CLAD_NOOP_DERIVATIVE void capacity_pullback(const ::std::vector<T>* /*v*/,
                                            P /*d_y*/,
                                            ::std::vector<T>* /*d_v*/) noexcept;

// array reverse mode

template <typename T, ::std::size_t N>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<T&, T&>
operator_subscript_reverse_forw(::std::array<T, N>* arr,
                                typename ::std::array<T, N>::size_type idx,
                                ::std::array<T, N>* d_arr,
                                typename ::std::array<T, N>::size_type d_idx);

template <typename T, ::std::size_t N, typename P>
void operator_subscript_pullback(
    const ::std::array<T, N>* arr, typename ::std::array<T, N>::size_type idx,
    P d_y, ::std::array<T, N>* d_arr,
    typename ::std::array<T, N>::size_type* d_idx) {
  (*d_arr)[idx] += d_y;
}
template <typename T, ::std::size_t N>
CLAD_NOOP_DERIVATIVE void operator_subscript_pullback(
    ::std::array<T, N>* arr, typename ::std::array<T, N>::size_type idx,
    ::std::array<T, N>* d_arr, typename ::std::array<T, N>::size_type* d_idx);
template <typename T, ::std::size_t N>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<T&, T&> at_reverse_forw(
    ::std::array<T, N>* arr, typename ::std::array<T, N>::size_type idx,
    ::std::array<T, N>* d_arr, typename ::std::array<T, N>::size_type d_idx);

template <typename T, ::std::size_t N, typename P>
void at_pullback(const ::std::array<T, N>* arr,
                 typename ::std::array<T, N>::size_type idx, P d_y,
                 ::std::array<T, N>* d_arr,
                 typename ::std::array<T, N>::size_type* d_idx) {
  (*d_arr)[idx] += d_y;
}
template <typename T, ::std::size_t N>
CLAD_NOOP_DERIVATIVE void
at_pullback(::std::array<T, N>* arr, typename ::std::array<T, N>::size_type idx,
            ::std::array<T, N>* d_arr,
            typename ::std::array<T, N>::size_type* d_idx);
template <typename T, ::std::size_t N>
void fill_reverse_forw(::std::array<T, N>* a,
                       const typename ::std::array<T, N>::value_type& u,
                       ::std::array<T, N>* d_a,
                       const typename ::std::array<T, N>::value_type& d_u) {
  a->fill(u);
  d_a->fill(0);
}
template <typename T, ::std::size_t N>
void fill_pullback(::std::array<T, N>* arr,
                   const typename ::std::array<T, N>::value_type& u,
                   ::std::array<T, N>* d_arr,
                   typename ::std::array<T, N>::value_type* d_u) {
  for (size_t i = 0; i < N; ++i) {
    typename ::std::array<T, N>::value_type r_d0 = (*d_arr)[i];
    (*d_arr)[i] = 0;
    *d_u += r_d0;
  }
}
template <typename T, ::std::size_t N>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<T&, T&>
back_reverse_forw(::std::array<T, N>* arr, ::std::array<T, N>* d_arr) noexcept;

template <typename T, ::std::size_t N>
void back_pullback(const ::std::array<T, N>* arr,
                   typename ::std::array<T, N>::value_type d_u,
                   ::std::array<T, N>* d_arr) noexcept {
  (*d_arr)[d_arr->size() - 1] += d_u;
}
template <typename T, ::std::size_t N>
CLAD_NOOP_DERIVATIVE void back_pullback(::std::array<T, N>* arr,
                                        ::std::array<T, N>* d_arr) noexcept;
template <typename T, ::std::size_t N>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<T&, T&>
front_reverse_forw(::std::array<T, N>* arr, ::std::array<T, N>* d_arr) noexcept;
template <typename T, ::std::size_t N>
void front_pullback(const ::std::array<T, N>* arr,
                    typename ::std::array<T, N>::value_type d_u,
                    ::std::array<T, N>* d_arr) {
  (*d_arr)[0] += d_u;
}
template <typename T, ::std::size_t N>
void constructor_pullback(const ::std::array<T, N>& arr,
                          ::std::array<T, N>* d_this,
                          ::std::array<T, N>* d_arr) {
  for (size_t i = 0; i < N; ++i)
    (*d_arr)[i] += (*d_this)[i];
}
template <typename T>
void constructor_pullback(typename ::std::vector<T>::size_type count,
                          ::std::vector<T>* d_this,
                          typename ::std::vector<T>::size_type* d_count) {
  d_this->clear();
}

template <typename T>
void constructor_pullback(
    typename ::std::vector<T>::size_type count,
    const typename ::std::vector<T>::allocator_type& alloc,
    ::std::vector<T>* d_this, typename ::std::vector<T>::size_type* d_count,
    typename ::std::vector<T>::allocator_type* d_alloc) {
  d_this->clear();
}
// tuple forward mode

template <typename... Args1, typename... Args2>
clad::ValueAndPushforward<::std::tuple<Args1...>&, ::std::tuple<Args1...>&>
operator_equal_pushforward(::std::tuple<Args1...>* tu,
                           ::std::tuple<Args2...>&& in,
                           ::std::tuple<Args1...>* d_tu,
                           ::std::tuple<Args2...>&& d_in) noexcept {
  ::std::tuple<Args1...>& t1 = (*tu = in);
  ::std::tuple<Args1...>& t2 = (*d_tu = d_in);
  return {t1, t2};
}

// std::unique_ptr<T> custom derivatives...
template <typename T, typename U>
CLAD_ELIDABLE_REVERSE_FORW
    clad::ValueAndAdjoint<::std::unique_ptr<T>, ::std::unique_ptr<T>>
    constructor_reverse_forw(clad::Tag<::std::unique_ptr<T>>, U* p, U* d_p);

template <typename T>
CLAD_NOOP_DERIVATIVE void
constructor_pullback(T* p, ::std::unique_ptr<T>* dthis, T* dp) noexcept;

// operator* custom derivatives
template <typename T>
CLAD_ELIDABLE_REVERSE_FORW
    clad::ValueAndAdjoint<decltype(*(T{}))&, decltype(*(T{}))&>
    operator_star_reverse_forw(
        const ::std::enable_if_t<helpers::is_std_smart_ptr<T>::value ||
                                     helpers::is_iterator<T>::value,
                                 T>* u,
        const T* d_u);

// iterator custom derivatives
template <
    typename It,
    typename ::clad::custom_derivatives::helpers::is_iterator<It>::type = 1>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<It, It>
constructor_reverse_forw(clad::Tag<It>, const It& it, const It& d_it);

template <
    typename It,
    typename ::clad::custom_derivatives::helpers::is_iterator<It>::type = 1>
clad::ValueAndAdjoint<It, It> operator_plus_plus_reverse_forw(It* it,
                                                              It* d_it) {
  return {++*it, ++*d_it};
}

template <
    typename It,
    typename ::clad::custom_derivatives::helpers::is_iterator<It>::type = 1>
void operator_plus_plus_pullback(It* it, It pullback, It* d_it) {
  --*it;
  --*d_it;
}

template <
    typename It,
    typename ::clad::custom_derivatives::helpers::is_iterator<It>::type = 1>
clad::ValueAndAdjoint<It, It> operator_plus_plus_reverse_forw(It* it, int,
                                                              It* d_it, int) {
  return {++*it, ++*d_it};
}

template <
    typename It,
    typename ::clad::custom_derivatives::helpers::is_iterator<It>::type = 1>
void operator_plus_plus_pullback(It* it, int, It pullback, It* d_it, int*) {
  --*it;
  --*d_it;
}

// std::shared_ptr<T> custom derivatives...
template <typename T>
CLAD_ELIDABLE_REVERSE_FORW
    clad::ValueAndAdjoint<::std::shared_ptr<T>, ::std::shared_ptr<T>>
    constructor_reverse_forw(clad::Tag<::std::shared_ptr<T>>,
                             const ::std::shared_ptr<T>& p,
                             const ::std::shared_ptr<T>& d_p);

template <typename T>
CLAD_NOOP_DERIVATIVE void
constructor_pullback(::std::shared_ptr<T>&& p, ::std::shared_ptr<T>* dthis,
                     ::std::shared_ptr<T>* dp) noexcept;

template <typename T>
CLAD_NOOP_DERIVATIVE void
constructor_pullback(const ::std::shared_ptr<T>& p, ::std::shared_ptr<T>* dthis,
                     ::std::shared_ptr<T>* dp) noexcept;

template <typename T, typename U>
CLAD_NOOP_DERIVATIVE void constructor_pullback(const ::std::shared_ptr<T>& p,
                                               U*, ::std::weak_ptr<T>* dthis,
                                               ::std::shared_ptr<T>* dp,
                                               U*) noexcept;

// std::weak_ptr<T> custom derivatives...
template <typename T, typename U>
CLAD_ELIDABLE_REVERSE_FORW
    clad::ValueAndAdjoint<::std::weak_ptr<T>, ::std::weak_ptr<T>>
    constructor_reverse_forw(clad::Tag<::std::weak_ptr<T>>, U p, U d_p);
template <typename T, typename U>
CLAD_NOOP_DERIVATIVE void constructor_pullback(U&& p, ::std::weak_ptr<T>* dthis,
                                               U* dp) noexcept;

template <typename T, typename U>
CLAD_NOOP_DERIVATIVE void
constructor_pullback(const U& p, ::std::weak_ptr<T>* dthis, U* dp) noexcept;

template <typename T>
CLAD_ELIDABLE_REVERSE_FORW
    clad::ValueAndAdjoint<::std::shared_ptr<T>, ::std::shared_ptr<T>>
    lock_reverse_forw(const ::std::weak_ptr<T>* p,
                      const ::std::weak_ptr<T>* dp) noexcept;

template <typename T>
CLAD_NOOP_DERIVATIVE void lock_pullback(const ::std::weak_ptr<T>* p,
                                        ::std::shared_ptr<T> dthis,
                                        ::std::weak_ptr<T>* dp) noexcept;

// std::reference_wrapper custom derivatives
template <typename T, typename U>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<::std::reference_wrapper<T>,
                                                 ::std::reference_wrapper<T>>
constructor_reverse_forw(
    clad::ConstructorReverseForwTag<::std::reference_wrapper<T>>, U&& arg,
    U&& d_arg);

template <typename T, typename U>
CLAD_NOOP_DERIVATIVE void
constructor_pullback(U& /*arg*/, ::std::reference_wrapper<T>* /*dthis*/,
                     U* /*d_arg*/);

template <typename T>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<T&, T&>
conversion_operator_reverse_forw(clad::Tag<T&>,
                                 const ::std::reference_wrapper<T>* ref,
                                 const ::std::reference_wrapper<T>* d_ref);

// Not elidable: replaying the conversion on the adjoint gives const T&, which
// cannot be written.
template <typename T>
inline clad::ValueAndAdjoint<const T&, T&> conversion_operator_reverse_forw(
    clad::Tag<const T&>, const ::std::reference_wrapper<const T>* ref,
    ::std::reference_wrapper<const T>* d_ref) noexcept {
  return {ref->get(), const_cast<T&>(d_ref->get())};
}

// Avoid autodiff of libc++ `return *__f_` (const T*).
template <typename T>
CLAD_NOOP_DERIVATIVE void conversion_operator_pullback(
    const ::std::reference_wrapper<const T>* /*ref*/, T /*d_y*/,
    ::std::reference_wrapper<const T>* /*d_ref*/) noexcept;

template <class T>
inline clad::ValueAndPushforward<const T&, const T&>
get_pushforward(const ::std::reference_wrapper<const T>* ref,
                const ::std::reference_wrapper<const T>* d_ref) noexcept {
  return {ref->get(), d_ref->get()};
}

template <class T>
inline clad::ValueAndAdjoint<const T&, T&>
get_reverse_forw(const ::std::reference_wrapper<const T>* ref,
                 ::std::reference_wrapper<const T>* d_ref) noexcept {
  // The adjoint is mutable storage even where the primal wrapper is const.
  return {ref->get(), const_cast<T&>(d_ref->get())};
}

template <class T>
CLAD_NOOP_DERIVATIVE void
get_pullback(const ::std::reference_wrapper<const T>* /*ref*/, T /*d_y*/,
             ::std::reference_wrapper<const T>* /*d_ref*/) noexcept;

template <class T>
inline clad::ValueAndPushforward<T&, T&>
get_pushforward(const ::std::reference_wrapper<T>* ref,
                const ::std::reference_wrapper<T>* d_ref) noexcept {
  return {ref->get(), d_ref->get()};
}

template <class T>
inline clad::ValueAndAdjoint<T&, T&>
get_reverse_forw(const ::std::reference_wrapper<T>* ref,
                 const ::std::reference_wrapper<T>* d_ref) noexcept {
  return {ref->get(), d_ref->get()};
}

// T& return: no _d_y. Defined: the reverse_forw is not elidable, so clad still
// calls it.
template <class T>
inline void get_pullback(const ::std::reference_wrapper<T>* /*ref*/,
                         ::std::reference_wrapper<T>* /*d_ref*/) noexcept {}

// std::thread custom derivatives
namespace thread_detail {
template <class V, class... Args> inline V build(Args&&... args) {
  return {::std::thread(::std::forward<Args>(args)...), ::std::thread()};
}
} // namespace thread_detail

inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>) noexcept {
  return {::std::thread(), ::std::thread()};
}

inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, void (* /*f*/)(),
                        void (*pf)()) {
  return thread_detail::build<
      clad::ValueAndPushforward<::std::thread, ::std::thread>>(pf);
}

// Moving a thread launches no worker.
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, ::std::thread t,
                        ::std::thread d_t) noexcept {
  return {::std::move(t), ::std::move(d_t)};
}

// Separate DF/DA*/Arg* so T& workers can take std::ref without deduction
// conflict.

template <class F, class DF>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, F&& f, DF&& d_f) {
  if constexpr (::std::is_class<::std::decay_t<F>>::value) {
    return thread_detail::build<
        clad::ValueAndPushforward<::std::thread, ::std::thread>>(
        [f = ::std::forward<F>(f), d_f = ::std::forward<DF>(d_f)]() mutable {
          operator_call_pushforward(&f, &d_f);
        });
  } else {
    (void)d_f;
    return thread_detail::build<
        clad::ValueAndPushforward<::std::thread, ::std::thread>>(
        ::std::forward<F>(f));
  }
}

template <class A0, class Arg0, class DArg0>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, void (* /*f*/)(A0), Arg0&& a0,
                        void (*pf)(A0, A0), DArg0&& d_a0) {
  return thread_detail::build<
      clad::ValueAndPushforward<::std::thread, ::std::thread>>(
      pf, ::std::forward<Arg0>(a0), ::std::forward<DArg0>(d_a0));
}

template <class F, class A0, class DF, class DA0>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, F&& f, A0&& a0, DF&& d_f,
                        DA0&& d_a0) {
  if constexpr (::std::is_class<::std::decay_t<F>>::value) {
    return thread_detail::build<
        clad::ValueAndPushforward<::std::thread, ::std::thread>>(
        [f = ::std::forward<F>(f), d_f = ::std::forward<DF>(d_f),
         a0 = ::std::forward<A0>(a0),
         d_a0 = ::std::forward<DA0>(d_a0)]() mutable {
          operator_call_pushforward(&f, a0, &d_f, d_a0);
        });
  } else {
    (void)d_f;
    (void)d_a0;
    return thread_detail::build<
        clad::ValueAndPushforward<::std::thread, ::std::thread>>(
        ::std::forward<F>(f), ::std::forward<A0>(a0));
  }
}

template <class F, class A0, class DA0>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, F&& f, A0&& a0,
                        ::std::nullptr_t, DA0&& /*d_a0*/) {
  return thread_detail::build<
      clad::ValueAndPushforward<::std::thread, ::std::thread>>(
      ::std::forward<F>(f), ::std::forward<A0>(a0));
}

template <class A0, class Arg0, class DA0>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, void (*f)(A0), Arg0&& a0,
                        ::std::nullptr_t, DA0&& /*d_a0*/) {
  return thread_detail::build<
      clad::ValueAndPushforward<::std::thread, ::std::thread>>(
      f, ::std::forward<Arg0>(a0));
}

template <class A0, class A1, class Arg0, class Arg1, class DArg0, class DArg1>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, void (* /*f*/)(A0, A1),
                        Arg0&& a0, Arg1&& a1, void (*pf)(A0, A1, A0, A1),
                        DArg0&& d_a0, DArg1&& d_a1) {
  return thread_detail::build<
      clad::ValueAndPushforward<::std::thread, ::std::thread>>(
      pf, ::std::forward<Arg0>(a0), ::std::forward<Arg1>(a1),
      ::std::forward<DArg0>(d_a0), ::std::forward<DArg1>(d_a1));
}

template <class F, class A0, class A1, class DF, class DA0, class DA1>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, F&& f, A0&& a0, A1&& a1,
                        DF&& d_f, DA0&& d_a0, DA1&& d_a1) {
  if constexpr (::std::is_class<::std::decay_t<F>>::value) {
    return thread_detail::build<
        clad::ValueAndPushforward<::std::thread, ::std::thread>>(
        [f = ::std::forward<F>(f), d_f = ::std::forward<DF>(d_f),
         a0 = ::std::forward<A0>(a0), a1 = ::std::forward<A1>(a1),
         d_a0 = ::std::forward<DA0>(d_a0),
         d_a1 = ::std::forward<DA1>(d_a1)]() mutable {
          operator_call_pushforward(&f, a0, a1, &d_f, d_a0, d_a1);
        });
  } else {
    (void)d_f;
    (void)d_a0;
    (void)d_a1;
    return thread_detail::build<
        clad::ValueAndPushforward<::std::thread, ::std::thread>>(
        ::std::forward<F>(f), ::std::forward<A0>(a0), ::std::forward<A1>(a1));
  }
}

template <class F, class A0, class A1, class DA0, class DA1>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, F&& f, A0&& a0, A1&& a1,
                        ::std::nullptr_t, DA0&& /*d_a0*/, DA1&& /*d_a1*/) {
  return thread_detail::build<
      clad::ValueAndPushforward<::std::thread, ::std::thread>>(
      ::std::forward<F>(f), ::std::forward<A0>(a0), ::std::forward<A1>(a1));
}

template <class A0, class A1, class Arg0, class Arg1, class DA0, class DA1>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, void (*f)(A0, A1), Arg0&& a0,
                        Arg1&& a1, ::std::nullptr_t, DA0&& /*d_a0*/,
                        DA1&& /*d_a1*/) {
  return thread_detail::build<
      clad::ValueAndPushforward<::std::thread, ::std::thread>>(
      f, ::std::forward<Arg0>(a0), ::std::forward<Arg1>(a1));
}

template <class A0, class A1, class A2, class Arg0, class Arg1, class Arg2,
          class DArg0, class DArg1, class DArg2>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, void (* /*f*/)(A0, A1, A2),
                        Arg0&& a0, Arg1&& a1, Arg2&& a2,
                        void (*pf)(A0, A1, A2, A0, A1, A2), DArg0&& d_a0,
                        DArg1&& d_a1, DArg2&& d_a2) {
  return thread_detail::build<
      clad::ValueAndPushforward<::std::thread, ::std::thread>>(
      pf, ::std::forward<Arg0>(a0), ::std::forward<Arg1>(a1),
      ::std::forward<Arg2>(a2), ::std::forward<DArg0>(d_a0),
      ::std::forward<DArg1>(d_a1), ::std::forward<DArg2>(d_a2));
}

template <class F, class A0, class A1, class A2, class DF, class DA0, class DA1,
          class DA2>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, F&& f, A0&& a0, A1&& a1,
                        A2&& a2, DF&& d_f, DA0&& d_a0, DA1&& d_a1, DA2&& d_a2) {
  if constexpr (::std::is_class<::std::decay_t<F>>::value) {
    return thread_detail::build<
        clad::ValueAndPushforward<::std::thread, ::std::thread>>(
        [f = ::std::forward<F>(f), d_f = ::std::forward<DF>(d_f),
         a0 = ::std::forward<A0>(a0), a1 = ::std::forward<A1>(a1),
         a2 = ::std::forward<A2>(a2), d_a0 = ::std::forward<DA0>(d_a0),
         d_a1 = ::std::forward<DA1>(d_a1),
         d_a2 = ::std::forward<DA2>(d_a2)]() mutable {
          operator_call_pushforward(&f, a0, a1, a2, &d_f, d_a0, d_a1, d_a2);
        });
  } else {
    (void)d_f;
    (void)d_a0;
    (void)d_a1;
    (void)d_a2;
    return thread_detail::build<
        clad::ValueAndPushforward<::std::thread, ::std::thread>>(
        ::std::forward<F>(f), ::std::forward<A0>(a0), ::std::forward<A1>(a1),
        ::std::forward<A2>(a2));
  }
}

template <class F, class A0, class A1, class A2, class DA0, class DA1,
          class DA2>
inline clad::ValueAndPushforward<::std::thread, ::std::thread>
constructor_pushforward(clad::Tag<::std::thread>, F&& f, A0&& a0, A1&& a1,
                        A2&& a2, ::std::nullptr_t, DA0&& /*d_a0*/,
                        DA1&& /*d_a1*/, DA2&& /*d_a2*/) {
  return thread_detail::build<
      clad::ValueAndPushforward<::std::thread, ::std::thread>>(
      ::std::forward<F>(f), ::std::forward<A0>(a0), ::std::forward<A1>(a1),
      ::std::forward<A2>(a2));
}

inline void join_pushforward(::std::thread* t, ::std::thread* /*d_t*/) {
  t->join();
}

inline void detach_pushforward(::std::thread* t, ::std::thread* /*d_t*/) {
  t->detach();
}

inline clad::ValueAndPushforward<bool, bool>
joinable_pushforward(const ::std::thread* t,
                     const ::std::thread* /*d_t*/) noexcept {
  return {t->joinable(), false};
}

// Reverse mode: primal on a real thread; pullback runs on the main thread after
// join. Clad passes nullptr as the callable's adjoint, which reverse_forw does
// not use; the nullptr_t overloads take it.
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, void (*f)(),
                         void (* /*d_f*/)()) {
  return {::std::thread(f), ::std::thread()};
}

inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, void (*f)(),
                         ::std::nullptr_t) {
  return {::std::thread(f), ::std::thread()};
}

template <class F, class DF>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, F&& f, DF&& /*d_f*/) {
  return {::std::thread(::std::forward<F>(f)), ::std::thread()};
}

template <class A0, class DA0>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, void (*f)(A0), A0 a0,
                         void (* /*d_f*/)(A0), DA0&& /*d_a0*/) {
  return {::std::thread(f, a0), ::std::thread()};
}

template <class F, class A0, class DF, class DA0>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, F&& f, A0&& a0, DF&& /*d_f*/,
                         DA0&& /*d_a0*/) {
  return {::std::thread(::std::forward<F>(f), ::std::forward<A0>(a0)),
          ::std::thread()};
}

template <class A0, class DA0>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, void (*f)(A0), A0&& a0,
                         ::std::nullptr_t, DA0&& /*d_a0*/) {
  return {::std::thread(f, ::std::forward<A0>(a0)), ::std::thread()};
}

template <class A0, class A1, class DA0, class DA1>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, void (*f)(A0, A1), A0 a0,
                         A1 a1, void (* /*d_f*/)(A0, A1), DA0&& /*d_a0*/,
                         DA1&& /*d_a1*/) {
  return {::std::thread(f, a0, a1), ::std::thread()};
}

template <class F, class A0, class A1, class DF, class DA0, class DA1>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, F&& f, A0&& a0, A1&& a1,
                         DF&& /*d_f*/, DA0&& /*d_a0*/, DA1&& /*d_a1*/) {
  return {::std::thread(::std::forward<F>(f), ::std::forward<A0>(a0),
                        ::std::forward<A1>(a1)),
          ::std::thread()};
}

template <class A0, class A1, class DA0, class DA1>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, void (*f)(A0, A1), A0&& a0,
                         A1&& a1, ::std::nullptr_t, DA0&& /*d_a0*/,
                         DA1&& /*d_a1*/) {
  return {::std::thread(f, ::std::forward<A0>(a0), ::std::forward<A1>(a1)),
          ::std::thread()};
}

template <class F, class A0, class A1, class DA0, class DA1>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, F&& f, A0&& a0, A1&& a1,
                         ::std::nullptr_t, DA0&& /*d_a0*/, DA1&& /*d_a1*/) {
  return {::std::thread(::std::forward<F>(f), ::std::forward<A0>(a0),
                        ::std::forward<A1>(a1)),
          ::std::thread()};
}

template <class A0, class A1, class A2, class DA0, class DA1, class DA2>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, void (*f)(A0, A1, A2), A0 a0,
                         A1 a1, A2 a2, void (* /*d_f*/)(A0, A1, A2),
                         DA0&& /*d_a0*/, DA1&& /*d_a1*/, DA2&& /*d_a2*/) {
  return {::std::thread(f, a0, a1, a2), ::std::thread()};
}

template <class F, class A0, class A1, class A2, class DF, class DA0, class DA1,
          class DA2>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, F&& f, A0&& a0, A1&& a1,
                         A2&& a2, DF&& /*d_f*/, DA0&& /*d_a0*/, DA1&& /*d_a1*/,
                         DA2&& /*d_a2*/) {
  return {::std::thread(::std::forward<F>(f), ::std::forward<A0>(a0),
                        ::std::forward<A1>(a1), ::std::forward<A2>(a2)),
          ::std::thread()};
}

template <class A0, class A1, class A2, class DA0, class DA1, class DA2>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, void (*f)(A0, A1, A2),
                         A0&& a0, A1&& a1, A2&& a2, ::std::nullptr_t,
                         DA0&& /*d_a0*/, DA1&& /*d_a1*/, DA2&& /*d_a2*/) {
  return {::std::thread(f, ::std::forward<A0>(a0), ::std::forward<A1>(a1),
                        ::std::forward<A2>(a2)),
          ::std::thread()};
}

template <class F, class A0, class A1, class A2, class DA0, class DA1,
          class DA2>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
constructor_reverse_forw(clad::Tag<::std::thread>, F&& f, A0&& a0, A1&& a1,
                         A2&& a2, ::std::nullptr_t, DA0&& /*d_a0*/,
                         DA1&& /*d_a1*/, DA2&& /*d_a2*/) {
  return {::std::thread(::std::forward<F>(f), ::std::forward<A0>(a0),
                        ::std::forward<A1>(a1), ::std::forward<A2>(a2)),
          ::std::thread()};
}

inline void constructor_pullback(void (* /*f*/)(), ::std::thread* /*dthis*/,
                                 void (** /*d_f*/)()) noexcept {}

template <class F, class DF>
inline void constructor_pullback(F&& /*f*/, ::std::thread* /*dthis*/,
                                 DF* /*d_f*/) noexcept {}

template <class A0, class DA0>
inline void
constructor_pullback(void (* /*f*/)(A0), A0 /*a0*/, ::std::thread* /*dthis*/,
                     void (** /*d_f*/)(A0), DA0* /*d_a0*/) noexcept {}

template <class F, class A0, class DF, class DA0>
inline void constructor_pullback(F&& /*f*/, A0&& /*a0*/,
                                 ::std::thread* /*dthis*/, DF* /*d_f*/,
                                 DA0* /*d_a0*/) noexcept {}

template <class A0, class A1, class DA0, class DA1>
inline void constructor_pullback(void (* /*f*/)(A0, A1), A0 /*a0*/, A1 /*a1*/,
                                 ::std::thread* /*dthis*/,
                                 void (** /*d_f*/)(A0, A1), DA0* /*d_a0*/,
                                 DA1* /*d_a1*/) noexcept {}

template <class F, class A0, class A1, class DF, class DA0, class DA1>
inline void constructor_pullback(F&& /*f*/, A0&& /*a0*/, A1&& /*a1*/,
                                 ::std::thread* /*dthis*/, DF* /*d_f*/,
                                 DA0* /*d_a0*/, DA1* /*d_a1*/) noexcept {}

template <class A0, class A1, class A2, class DA0, class DA1, class DA2>
inline void constructor_pullback(void (* /*f*/)(A0, A1, A2), A0 /*a0*/,
                                 A1 /*a1*/, A2 /*a2*/, ::std::thread* /*dthis*/,
                                 void (** /*d_f*/)(A0, A1, A2), DA0* /*d_a0*/,
                                 DA1* /*d_a1*/, DA2* /*d_a2*/) noexcept {}

template <class F, class A0, class A1, class A2, class DF, class DA0, class DA1,
          class DA2>
inline void constructor_pullback(F&& /*f*/, A0&& /*a0*/, A1&& /*a1*/,
                                 A2&& /*a2*/, ::std::thread* /*dthis*/,
                                 DF* /*d_f*/, DA0* /*d_a0*/, DA1* /*d_a1*/,
                                 DA2* /*d_a2*/) noexcept {}

namespace thread_detail {
/// Hands an argument to std::thread so that the parameter P of the function
/// it runs gets it as from a direct call: by std::ref for a reference
/// parameter, which std::thread would otherwise copy.
template <class P> struct pass {
  template <class A> static A&& arg(A&& a) { return ::std::forward<A>(a); }
};
template <class P> struct pass<P&> {
  template <class A> static ::std::reference_wrapper<A> arg(A& a) {
    return ::std::ref(a);
  }
};
} // namespace thread_detail

// Run the reverse_forw of a worker on the thread, with the arguments a direct
// call of it would take. Its restore_tracker records what the worker writes,
// so the pullback can start from the state before it.
template <class R, class... P, class... A>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
thread_worker_reverse_forw(R (*rf)(P...), A&&... a) {
  return {
      ::std::thread(rf, thread_detail::pass<P>::arg(::std::forward<A>(a))...),
      ::std::thread()};
}

// As above, for a functor: the thread runs on its own copy, as std::thread
// does. The call operator is const, so the copy is never written.
template <class R, class F, class... P, class... A>
inline clad::ValueAndAdjoint<::std::thread, ::std::thread>
thread_functor_reverse_forw(R (*rf)(const F*, P...), F f, A&&... a) {
  return {::std::thread([rf](F self, auto... b) { rf(&self, b...); },
                        ::std::move(f),
                        thread_detail::pass<P>::arg(::std::forward<A>(a))...),
          ::std::thread()};
}

inline void join_reverse_forw(::std::thread* t, ::std::thread* /*d_t*/) {
  t->join();
}

CLAD_NOOP_DERIVATIVE void join_pullback(::std::thread* /*t*/,
                                        ::std::thread* /*d_t*/) noexcept;

inline void detach_reverse_forw(::std::thread* t, ::std::thread* /*d_t*/) {
  // Prefer join under AD: ReverseModeVisitor diagnoses detach. Kept for
  // completeness if a custom path is selected manually.
  t->detach();
}

CLAD_NOOP_DERIVATIVE void detach_pullback(::std::thread* /*t*/,
                                          ::std::thread* /*d_t*/) noexcept;

inline clad::ValueAndAdjoint<bool, bool>
joinable_reverse_forw(const ::std::thread* t,
                      const ::std::thread* /*d_t*/) noexcept {
  return {t->joinable(), false};
}

CLAD_NOOP_DERIVATIVE void joinable_pullback(const ::std::thread* /*t*/,
                                            bool /*_d_y*/,
                                            ::std::thread* /*d_t*/) noexcept;

} // namespace class_functions

namespace std {

// std::ref and std::cref

template <class T>
inline clad::ValueAndPushforward<::std::reference_wrapper<T>,
                                 ::std::reference_wrapper<T>>
ref_pushforward(T& val, T& d_val) noexcept {
  return {::std::ref(val), ::std::ref(d_val)};
}

template <class T>
inline clad::ValueAndPushforward<::std::reference_wrapper<const T>,
                                 ::std::reference_wrapper<const T>>
cref_pushforward(const T& val, const T& d_val) noexcept {
  return {::std::cref(val), ::std::cref(d_val)};
}

template <class T>
inline clad::ValueAndAdjoint<::std::reference_wrapper<T>,
                             ::std::reference_wrapper<T>>
ref_reverse_forw(T& val, T& d_val) noexcept {
  return {::std::ref(val), ::std::ref(d_val)};
}

template <class T>
inline clad::ValueAndAdjoint<::std::reference_wrapper<const T>,
                             ::std::reference_wrapper<const T>>
cref_reverse_forw(const T& val, const T& d_val) noexcept {
  return {::std::cref(val), ::std::cref(d_val)};
}

// Wrappers only alias storage; adjoints accumulate through get() / conversion.
template <class T>
CLAD_NOOP_DERIVATIVE void ref_pullback(T& /*val*/,
                                       ::std::reference_wrapper<T> /*d_y*/,
                                       T* /*d_val*/) noexcept;

template <class T>
CLAD_NOOP_DERIVATIVE void
cref_pullback(const T& /*val*/, ::std::reference_wrapper<const T> /*d_y*/,
              T* /*d_val*/) noexcept;

// tie and maketuple forward mode

// Helper functions for selecting subtuples
template <::std::size_t shift_amount, ::std::size_t... Is>
constexpr auto shift_sequence(IndexSequence<Is...>) {
  return IndexSequence<shift_amount + Is...>{};
}

template <typename Tuple, ::std::size_t... Indices>
auto select_tuple_elements(const Tuple& tpl, IndexSequence<Indices...>) {
  return ::std::make_tuple(::std::get<Indices>(tpl)...);
}

template <typename Tuple> auto first_half_tuple(const Tuple& tpl) {
  // static_assert(::std::tuple_size<Tuple>::value % 2 == 0);
  constexpr ::std::size_t half = ::std::tuple_size<Tuple>::value / 2;

  constexpr MakeIndexSequence<half> first_half;
  return select_tuple_elements(tpl, first_half);
}

template <typename Tuple> auto second_half_tuple(const Tuple& tpl) {
  // static_assert(::std::tuple_size<Tuple>::value % 2 == 0);
  constexpr ::std::size_t half = ::std::tuple_size<Tuple>::value / 2;

  constexpr MakeIndexSequence<half> first_half;
  constexpr auto second_half = shift_sequence<half>(first_half);
  return select_tuple_elements(tpl, second_half);
}

template <typename Tuple, ::std::size_t... Indices>
auto select_tuple_elements_tie(const Tuple& tpl, IndexSequence<Indices...>) {
  return ::std::tie(::std::get<Indices>(tpl)...);
}

template <typename Tuple> auto first_half_tuple_tie(const Tuple& tpl) {
  // static_assert(::std::tuple_size<Tuple>::value % 2 == 0);
  constexpr ::std::size_t half = ::std::tuple_size<Tuple>::value / 2;

  constexpr MakeIndexSequence<half> first_half;
  return select_tuple_elements_tie(tpl, first_half);
}

template <typename Tuple> auto second_half_tuple_tie(const Tuple& tpl) {
  // static_assert(::std::tuple_size<Tuple>::value % 2 == 0);
  constexpr ::std::size_t half = ::std::tuple_size<Tuple>::value / 2;

  constexpr MakeIndexSequence<half> first_half;
  constexpr auto second_half = shift_sequence<half>(first_half);
  return select_tuple_elements_tie(tpl, second_half);
}

template <typename... Args> auto tie_pushforward(Args&&... args) noexcept {
  ::std::tuple<Args&...> t = ::std::tie(args...);
  return clad::make_value_and_pushforward(first_half_tuple_tie(t),
                                          second_half_tuple_tie(t));
}

template <typename... Args> auto make_tuple_pushforward(Args... args) noexcept {
  ::std::tuple<Args...> t = ::std::make_tuple(args...);
  return clad::make_value_and_pushforward(first_half_tuple(t),
                                          second_half_tuple(t));
}

// std::forward custom derivatives
template <class T>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<T&&, T&&>
forward_reverse_forw(T&& t, T&& dt);

template <class T>
CLAD_ELIDABLE_REVERSE_FORW clad::ValueAndAdjoint<T&, T&>
forward_reverse_forw(T& t, T& dt);

template <class T>
constexpr void forward_pullback(T&& t, T dy, T* dt) noexcept {
  *dt += dy;
}

// std::make_shared<T> custom derivatives. T is not deduced from the call: it
// comes as a tag.
template <typename T>
CLAD_ELIDABLE_REVERSE_FORW
    clad::ValueAndAdjoint<::std::shared_ptr<T>, ::std::shared_ptr<T>>
    make_shared_reverse_forw(clad::Tag<T>, T& x, T& dx) {
  return {::std::make_shared<T>(x), ::std::make_shared<T>(dx)};
}

template <typename T>
void make_shared_pullback(clad::Tag<T>, T& x, ::std::shared_ptr<T> dthis,
                          T* dx) {
  *dx += *dthis;
}

} // namespace std

} // namespace custom_derivatives
} // namespace clad

#endif // CLAD_STL_BUILTINS_H
