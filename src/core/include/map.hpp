// =========================================================================
// map.hpp
// =========================================================================
//
// A minimal key/value map container backed by a sorted std::vector.
// This is the map counterpart of equinox::set (see set.hpp).
//
// Design summary
// --------------
//  * Entries are stored contiguously in a std::vector of key/value pairs,
//    always kept sorted by KEY (according to the Compare functor).
//  * Because the vector is sorted by key, searching uses binary search:
//    O(log n).
//  * Inserting uses binary search to find the position (O(log n)), then
//    shifts the following entries to make room (O(n)). This is the price
//    of keeping the data contiguous and sorted.
//  * Keys are unique: inserting a key that is already present overwrites
//    the value stored under that key (no second entry is created).
//  * The map is movable (cheap, no entry copies), not just copyable.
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
//  * Small to medium entry counts.
//  * You value cache-friendly, contiguous memory.
// =========================================================================

#ifndef EQUINOX_MAP_HPP
#define EQUINOX_MAP_HPP

#include <algorithm>   // std::lower_bound
#include <cstddef>     // std::size_t
#include <functional>  // std::less
#include <type_traits> // std::is_nothrow_move_constructible, ...
#include <utility>     // std::pair, std::move
#include <vector>      // std::vector

// Everything in this header lives in the equinox namespace, so it is used
// as equinox::map<int, std::string>. This also avoids clashing with
// std::map.
namespace equinox {

// Key     : the key type. Entries are ordered and looked up by this.
// Value   : the type of the data associated with each key.
// Compare : a strict weak ordering on KEYS. Defaults to std::less<Key>,
//           i.e. ascending key order using operator<.
template <typename Key, typename Value, typename Compare = std::less<Key>>
class map {
public:
    // ---------------------------------------------------------------
    // Type aliases
    // ---------------------------------------------------------------

    using key_type    = Key;
    using mapped_type = Value;

    // Each entry is a (key, value) pair. Note this is std::pair<Key, Value>
    // and NOT std::pair<const Key, Value> like std::map uses. A vector must
    // be able to move/assign its elements around when shifting them during
    // insertion, and a const key would forbid that.
    using value_type = std::pair<Key, Value>;

    using size_type = std::size_t;

    // Only const iterators are exposed. Handing out mutable iterators
    // would let the caller change a key and silently break the
    // sorted-order invariant that every operation relies on.
    // Dereferencing gives a const value_type&, so use it->first for the
    // key and it->second for the value.
    using const_iterator = typename std::vector<value_type>::const_iterator;

    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    // Default constructor / reserve constructor.
    //
    // `reserve_capacity` is how many entries the underlying vector should
    // allocate space for up front. Reserving avoids repeated reallocations
    // while the map grows, which is useful when you roughly know how many
    // entries you will insert. It does NOT add any entries: the map is
    // still empty afterwards, and it can still grow beyond this capacity.
    //
    // `explicit` stops accidental implicit conversions such as
    // `map<int, int> m = 100;`.
    explicit map(size_type reserve_capacity = 0) {
        data_.reserve(reserve_capacity);
    }

    // Copy constructor.
    //
    // Makes an independent copy of `other`. Since `other.data_` is already
    // sorted by key and free of duplicate keys, copying the vector
    // preserves the invariants with no extra work. The comparator is
    // copied as well.
    map(const map& other)
        : data_(other.data_), comp_(other.comp_) {}

    // Copy assignment is provided for completeness: a type that is copy
    // constructible is normally expected to be copy assignable too.
    map& operator=(const map& other) {
        // Self-assignment check: `a = a;` must be harmless.
        if (this != &other) {
            data_ = other.data_;
            comp_ = other.comp_;
        }
        return *this;
    }

    // Move constructor: steals the other map's storage instead of copying
    // every entry. Moving a map (or an object that contains one, such as a
    // state or a schema) is therefore cheap. noexcept as long as moving the
    // comparator cannot throw (it never does for std::less); std::vector
    // only moves elements during reallocation when the move is noexcept.
    map(map&& other) noexcept(
        std::is_nothrow_move_constructible<Compare>::value)
        : data_(std::move(other.data_)), comp_(std::move(other.comp_)) {
        // A moved-from vector is "valid but unspecified"; clearing it makes
        // the moved-from map a well-defined EMPTY map.
        other.data_.clear();
    }

    // Move assignment: same idea as the move constructor.
    map& operator=(map&& other) noexcept(
        std::is_nothrow_move_assignable<Compare>::value) {
        // Self-move check: `a = std::move(a);` must be harmless.
        if (this != &other) {
            data_ = std::move(other.data_);
            comp_ = std::move(other.comp_);
            other.data_.clear();  // leave the source as a valid empty map
        }
        return *this;
    }

    // ---------------------------------------------------------------
    // Modifiers
    // ---------------------------------------------------------------

    // Insert a (key, value) entry, copying both. If the key is already
    // present, its value is OVERWRITTEN with `value`.
    //
    // Returns true  if a new entry was added,
    //         false if the key already existed and its value was
    //               overwritten (the map's size is unchanged).
    bool insert(const Key& key, const Value& value) {
        // lower_bound returns the first position whose key is NOT less
        // than `key`. That is exactly where the new entry belongs if the
        // key is not already in the map.
        auto pos = lower_bound_(key);

        // If that position holds an entry with an equivalent key,
        // the key is already present, so overwrite its value in place.
        // Only the value changes; the key (and so the sorted order) is
        // untouched.
        if (pos != data_.end() && !comp_(key, pos->first)) {
            // `pos` is a const_iterator, so convert it to an index to
            // get mutable access to the stored value.
            data_[static_cast<size_type>(pos - data_.cbegin())].second = value;
            return false;
        }

        // Otherwise insert at `pos`, which keeps the vector sorted by key.
        // Entries after `pos` are shifted right by one (O(n)).
        data_.insert(pos, value_type(key, value));
        return true;
    }

    // Same as above (including overwriting an existing key's value) but
    // accepts temporaries and moves them into the map, avoiding
    // unnecessary copies for expensive-to-copy types.
    bool insert(Key&& key, Value&& value) {
        auto pos = lower_bound_(key);
        if (pos != data_.end() && !comp_(key, pos->first)) {
            // Key exists: move the new value over the old one.
            data_[static_cast<size_type>(pos - data_.cbegin())].second =
                std::move(value);
            return false;
        }
        data_.insert(pos, value_type(std::move(key), std::move(value)));
        return true;
    }

    // Remove every entry.
    //
    // The size becomes 0. The vector's capacity is deliberately kept
    // (std::vector::clear does not release memory), so the map can be
    // refilled without reallocating. This also means a reserve made in the
    // constructor is not lost when you clear.
    void clear() {
        data_.clear();
    }

    // ---------------------------------------------------------------
    // Lookup
    // ---------------------------------------------------------------

    // Search for `key`.
    //
    // Returns an iterator to the matching (key, value) entry, or end() if
    // the key is not in the map. Uses binary search, so it is O(log n).
    //
    // Usage:
    //     auto it = m.search(42);
    //     if (it != m.end()) { use(it->second); }
    const_iterator search(const Key& key) const {
        // First entry whose key is not less than `key`.
        auto pos = lower_bound_(key);

        // `pos` is only a match if it is in range AND `key` is not less
        // than its key. (We already know pos->first is not less than
        // `key`, so together this means the two keys are equivalent.)
        if (pos != data_.end() && !comp_(key, pos->first)) {
            return pos;
        }
        return data_.end();
    }

    // Returns true if `key` exists in the map, false otherwise.
    // Implemented on top of search() so the logic lives in one place.
    bool contains(const Key& key) const {
        return search(key) != end();
    }

    // ---------------------------------------------------------------
    // Small read-only helpers
    // ---------------------------------------------------------------

    // Number of entries currently stored.
    size_type size() const { return data_.size(); }

    // True if the map holds no entries.
    bool empty() const { return data_.empty(); }

    // Iterators over the entries in ascending key order. Needed so the
    // result of search() can be compared against end(), and handy for
    // looping:
    //     for (const auto& entry : my_map) { entry.first; entry.second; }
    const_iterator begin() const { return data_.begin(); }
    const_iterator end()   const { return data_.end(); }

private:
    // Binary search helper shared by insert() and search().
    // Returns the first entry whose key is not ordered before `key`.
    // Declared const and returns a const_iterator so it works from both
    // const and non-const member functions; for the non-const insert(),
    // `std::vector::insert` accepts a const_iterator position.
    const_iterator lower_bound_(const Key& key) const {
        // The vector holds (key, value) pairs but we search by key alone,
        // so we give lower_bound a comparator that looks only at the
        // pair's key and compares it with the key being searched for.
        return std::lower_bound(
            data_.begin(), data_.end(), key,
            [this](const value_type& entry, const Key& k) {
                return comp_(entry.first, k);
            });
    }

    // The sorted storage. INVARIANT: always sorted by key using comp_ and
    // free of duplicate keys. Every public member preserves this.
    std::vector<value_type> data_;

    // The ordering functor, applied to keys only. Stored as a member
    // (rather than constructed on each use) so stateful comparators work.
    Compare comp_{};
};

} // namespace equinox

#endif // EQUINOX_MAP_HPP