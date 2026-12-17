// set.hpp
//
// A minimal set container backed by a sorted std::vector.
//
// Design summary
// --------------
//  * Elements are stored contiguously in a std::vector, always kept in
//    sorted order (according to the Compare functor).
//  * Because the vector is sorted, searching uses binary search: O(log n).
//  * Inserting uses binary search to find the position (O(log n)), then
//    shifts the following elements to make room (O(n)). This is the price
//    of keeping the data contiguous and sorted.
//  * No duplicates: inserting a value that is already present does nothing.
//  * Only the operations that were asked for are provided:
//      - insert
//      - search
//      - contains
//      - clear
//    plus a few tiny read-only helpers (size, empty, begin, end) that are
//    needed to make `search` useful, since it returns an iterator.
//
// When is this a good choice?
//  * Many more lookups than insertions.
//  * Small to medium element counts.
//  * You value cache-friendly, contiguous memory.

#ifndef EQUINOX_SET_HPP
#define EQUINOX_SET_HPP

#include <algorithm>   // std::lower_bound
#include <cstddef>     // std::size_t
#include <functional>  // std::less
#include <utility>     // std::move
#include <vector>      // std::vector

// Everything in this header lives in the equinox namespace, so it is used
// as equinox::set<int>. This also avoids clashing with std::set.
namespace equinox {

// T       : the element type stored in the set.
// Compare : a strict weak ordering used to sort and compare elements.
//           Defaults to std::less<T>, i.e. ascending order using operator<.
template <typename T, typename Compare = std::less<T>>
class set {
public:
    // ---------------------------------------------------------------
    // Type aliases
    // ---------------------------------------------------------------

    using value_type     = T;
    using size_type      = std::size_t;
    // Only const iterators are exposed. Handing out mutable iterators
    // would let the caller change an element and silently break the
    // sorted-order invariant that every operation relies on.
    using const_iterator = typename std::vector<T>::const_iterator;

    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    // Default constructor / reserve constructor.
    //
    // `reserve_capacity` is how many elements the underlying vector should
    // allocate space for up front. Reserving avoids repeated reallocations
    // while the set grows, which is useful when you roughly know how many
    // elements you will insert. It does NOT add any elements: the set is
    // still empty afterwards, and it can still grow beyond this capacity.
    //
    // `explicit` stops accidental implicit conversions such as
    // `set<int> s = 100;`.
    explicit set(size_type reserve_capacity = 0) {
        data_.reserve(reserve_capacity);
    }

    // Copy constructor.
    //
    // Makes an independent copy of `other`. Since `other.data_` is already
    // sorted and duplicate-free, copying the vector preserves the
    // invariants with no extra work. The comparator is copied as well.
    set(const set& other)
        : data_(other.data_), comp_(other.comp_) {}

    // Copy assignment is provided for completeness: a type that is copy
    // constructible is normally expected to be copy assignable too.
    set& operator=(const set& other) {
        // Self-assignment check: `a = a;` must be harmless.
        if (this != &other) {
            data_ = other.data_;
            comp_ = other.comp_;
        }
        return *this;
    }

    // ---------------------------------------------------------------
    // Modifiers
    // ---------------------------------------------------------------

    // Insert a copy of `value`.
    //
    // Returns true  if the value was inserted,
    //         false if an equivalent value was already present
    //               (the set is left unchanged).
    bool insert(const T& value) {
        // lower_bound returns the first position whose element is NOT
        // less than `value`. That is exactly where `value` belongs if it
        // is not already in the set.
        auto pos = lower_bound_(value);

        // If that position holds an element equivalent to `value`,
        // the value is already present, so do nothing.
        if (pos != data_.end() && !comp_(value, *pos)) {
            return false;
        }

        // Otherwise insert at `pos`, which keeps the vector sorted.
        // Elements after `pos` are shifted right by one (O(n)).
        data_.insert(pos, value);
        return true;
    }

    // Same as above but accepts temporaries and moves them into the set,
    // avoiding an unnecessary copy for expensive-to-copy types.
    bool insert(T&& value) {
        auto pos = lower_bound_(value);
        if (pos != data_.end() && !comp_(value, *pos)) {
            return false;
        }
        data_.insert(pos, std::move(value));
        return true;
    }

    // Remove every element.
    //
    // The size becomes 0. The vector's capacity is deliberately kept
    // (std::vector::clear does not release memory), so the set can be
    // refilled without reallocating. This also means a reserve made in the
    // constructor is not lost when you clear.
    void clear() {
        data_.clear();
    }

    // ---------------------------------------------------------------
    // Lookup
    // ---------------------------------------------------------------

    // Search for `value`.
    //
    // Returns an iterator to the matching element, or end() if it is not
    // in the set. Uses binary search, so it is O(log n).
    const_iterator search(const T& value) const {
        // First element that is not less than `value`.
        auto pos = lower_bound_(value);

        // `pos` is only a match if it is in range AND `value` is not
        // less than it. (We already know *pos is not less than `value`,
        // so together this means the two are equivalent.)
        if (pos != data_.end() && !comp_(value, *pos)) {
            return pos;
        }
        return data_.end();
    }

    // Returns true if `value` exists in the set, false otherwise.
    // Implemented on top of search() so the logic lives in one place.
    bool contains(const T& value) const {
        return search(value) != end();
    }

    // ---------------------------------------------------------------
    // Small read-only helpers
    // ---------------------------------------------------------------

    // Number of elements currently stored.
    size_type size() const { return data_.size(); }

    // True if the set holds no elements.
    bool empty() const { return data_.empty(); }

    // Iterators over the elements in sorted order. Needed so the result
    // of search() can be compared against end(), and handy for looping:
    //     for (const auto& x : my_set) { ... }
    const_iterator begin() const { return data_.begin(); }
    const_iterator end()   const { return data_.end(); }

private:
    // Binary search helper shared by insert() and search().
    // Returns the first element that is not ordered before `value`.
    // Declared const and returns a const_iterator so it works from both
    // const and non-const member functions; for the non-const insert(),
    // `std::vector::insert` accepts a const_iterator position.
    const_iterator lower_bound_(const T& value) const {
        return std::lower_bound(data_.begin(), data_.end(), value, comp_);
    }

    // The sorted storage. INVARIANT: always sorted by comp_ and free of
    // duplicates. Every public member preserves this.
    std::vector<T> data_;

    // The ordering functor. Stored as a member (rather than constructed on
    // each use) so stateful comparators work too.
    Compare comp_{};
};

} // namespace equinox

#endif // EQUINOX_SET_HPP