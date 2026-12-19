// =========================================================================
// set.hpp
// =========================================================================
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
//      - lower_bound / upper_bound (range lookups, see below)
//    plus a few tiny read-only helpers (size, empty, begin, end) that are
//    needed to make `search` useful, since it returns an iterator.
//  * Construction from many values at once (bulk constructor) costs
//    O(n log n) instead of the O(n^2) that n separate inserts would cost.
//  * The set is movable (cheap, no element copies), not just copyable.
//
// When is this a good choice?
//  * Many more lookups than insertions.
//  * Small to medium element counts.
//  * You value cache-friendly, contiguous memory.
// =========================================================================

#ifndef EQUINOX_SET_HPP
#define EQUINOX_SET_HPP

#include <algorithm>   // std::lower_bound, upper_bound, stable_sort, unique
#include <cstddef>     // std::size_t
#include <functional>  // std::less
#include <type_traits> // std::is_nothrow_move_constructible, ...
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

    // Bulk constructor: builds a set from ANY collection of values, given in
    // any order and possibly containing duplicates.
    //
    // Doing n separate insert() calls costs O(n^2) in total, because every
    // insert shifts the elements after its position. Here the values are
    // instead sorted once (O(n log n)) and then de-duplicated in one pass
    // (O(n)), which is much faster for large inputs.
    //
    // The parameter is taken BY VALUE on purpose: pass an lvalue and it is
    // copied, pass an rvalue (e.g. std::move(v)) and it is moved in, so the
    // caller decides whether the original vector is kept.
    //
    // Duplicates: of several equivalent values the FIRST one in the input is
    // kept, which matches insert() (an existing element wins). std::
    // stable_sort is used so that "first" really is well defined.
    explicit set(std::vector<T> values) {
        // Sort according to Compare, keeping equivalent values in their
        // original relative order.
        std::stable_sort(values.begin(), values.end(), comp_);

        // After sorting, two neighbours a, b (a before b) are equivalent
        // exactly when !comp_(a, b) (we already know !comp_(b, a)).
        // std::unique moves the duplicates to the end and returns where the
        // unique range stops; erase() then cuts the duplicates off.
        values.erase(
            std::unique(values.begin(), values.end(),
                        [this](const T& a, const T& b) {
                            return !comp_(a, b);
                        }),
            values.end());

        // Take over the finished, sorted, duplicate-free vector.
        data_ = std::move(values);
    }

    // Move constructor: steals the other set's storage instead of copying
    // every element. This is what lets a std::vector<set<...>> grow without
    // copying all its sets, and lets sets be returned/moved cheaply.
    //
    // It is noexcept when moving the comparator cannot throw (it never does
    // for std::less); std::vector only uses the cheap move during
    // reallocation if the move is noexcept.
    set(set&& other) noexcept(
        std::is_nothrow_move_constructible<Compare>::value)
        : data_(std::move(other.data_)), comp_(std::move(other.comp_)) {
        // A moved-from vector is "valid but unspecified". Clearing it makes
        // the moved-from set a well-defined EMPTY set, so its invariants
        // (sorted, no duplicates) trivially still hold.
        other.data_.clear();
    }

    // Move assignment: same idea as the move constructor.
    set& operator=(set&& other) noexcept(
        std::is_nothrow_move_assignable<Compare>::value) {
        // Self-move check: `a = std::move(a);` must be harmless.
        if (this != &other) {
            data_ = std::move(other.data_);
            comp_ = std::move(other.comp_);
            other.data_.clear();  // leave the source as a valid empty set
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

    // Returns an iterator to the first element that is NOT ordered before
    // `value` (i.e. the first element >= value), or end() if there is none.
    // O(log n). Together with upper_bound() it gives the range of all
    // elements equivalent to a probe value:
    //     auto first = s.lower_bound(probe);
    //     auto last  = s.upper_bound(probe);   // elements in [first, last)
    // This is mainly useful when the Compare functor only looks at PART of
    // the element, so several different elements can compare equal to the
    // probe.
    const_iterator lower_bound(const T& value) const {
        return lower_bound_(value);
    }

    // Returns an iterator to the first element that is ordered AFTER
    // `value` (i.e. the first element > value), or end() if there is none.
    // O(log n).
    const_iterator upper_bound(const T& value) const {
        return std::upper_bound(data_.begin(), data_.end(), value, comp_);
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