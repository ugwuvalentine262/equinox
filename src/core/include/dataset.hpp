// ============================================================================
//  dataset.hpp
// ============================================================================
//
//  Defines the static and dynamic halves of a dataset in one public API:
//
//    Dataset::schema  - feature groups, label groups, target arguments, and
//                       the goal identifier.
//    Dataset::samples - validated records interpreted using a schema.
//
//  The two types are independent halves of one input:
//
//    - a `schema` describes WHAT can appear: the label keys ("y"), how labels
//      are grouped into target arguments ("args"), and the goal;
//    - `samples` holds the concrete training records. Their labels are
//      checked against the schema's "y" keys. Their attribute indices
//      (`sample::x`) live in the SAME index space as the index lists stored
//      in `schema::x` and `schema::y`: the learner intersects them with each
//      other, so an index means the same attribute everywhere. The loader
//      does not verify this; keeping the three consistent is the
//      responsibility of whoever produces the schema and the samples.
//
//  Everything is declared here and implemented in dataset.cpp. There is no
//  separate schema.cpp or samples.cpp.
//
//  Behavioural note: the validation and indexing rules are those of the
//  former, separate configuration and dataset implementations, with one
//  deliberate change: every inner list of `schema::args` is now stored sorted
//  ascending (see `schema::args_space`). That does not change what the
//  program does with the lists.
// ============================================================================

#ifndef DATASET_HPP
#define DATASET_HPP

#include <cstddef>
#include <cstdint>
#include <istream>
#include <optional>
#include <string>
#include <vector>

#include "indexes.hpp"

namespace PhantomX::Dataset {

// ----------------------------------------------------------------------------
// schema
//
// Holds the feature grouping of "x" (features) and "y" (labels) attributes,
// plus the `args` table that maps each logical target group to a sequence of
// "y" keys.
// ----------------------------------------------------------------------------
struct schema {

    // ------------------------------------------------------------------------
    // group
    //
    // One entry of "x" or "y": the sorted integers of the array and the
    // 64-bit FNV-1a hash of the corresponding key (the key string itself is
    // not kept, to save space and because only the hash and indices are
    // needed downstream).
    //
    // Portability note: the hash is a standard 64-bit FNV-1a (offset basis
    // 14695981039346656037, prime 1099511628211, bytes read as unsigned
    // char), implemented privately in dataset.cpp. It is fully
    // specified and uses a fixed width, so the same key always produces the
    // same hash on every platform and in every run.
    // Group order, and therefore the IDs returned by `id()`, depends only on
    // the set of keys. IDs are still NOT stable across schemas that
    // have different key sets.
    // ------------------------------------------------------------------------
    struct group {

        // The attribute/label indices that make up this group.
        // Sorted ascending, contains no repeats.
        indexes indexes;

        // 64-bit FNV-1a hash of the group's key (see above). Used for
        // ordering and for equality/lookup; the key string itself is
        // discarded.
        std::uint64_t hash;

    public:

        // Orders groups by hash. This is the ordering used to keep
        // `schema::x` / `schema::y` sorted, which in turn is
        // what makes `id()` a binary search.
        bool operator<(const group& g) const {
            return hash < g.hash;
        }
    };

    // ------------------------------------------------------------------------
    // Public type aliases
    // ------------------------------------------------------------------------

    // The sorted collection of feature groups.
    using groups = std::vector<group>;

    // The `args` table: for each logical target group, the list of indices
    // into the sorted "y" vector that derive that target.
    //
    // Each inner list is stored sorted ascending, whatever order its keys
    // were written in inside the JSON. It also never contains a repeat (the
    // loader rejects a key that appears twice in one inner array), so every
    // inner list obeys the same "sorted, no repeats" invariant as any other
    // `indexes`. Sorting does not change the program's behaviour.
    //
    // The OUTER order is the order in which the inner arrays were written
    // in the JSON ("args"[0] first).
    using args_space = std::vector<indexes>;

    // ------------------------------------------------------------------------
    // Limits
    // ------------------------------------------------------------------------

    // Maximum number of keys (groups) allowed in "y". The last uint16 value,
    // 0xffff (65535), is reserved by samples::sample::y as the "no target"
    // sentinel, so real label IDs may only occupy positions 0 .. 65534.
    static constexpr std::size_t max_y_groups = 65535;

    // Maximum number of inner arrays allowed in "args".
    static constexpr std::size_t max_args = 8;

    // ------------------------------------------------------------------------
    // State
    // ------------------------------------------------------------------------

    // Grouping of "x" and "y" attributes/labels into logical features.
    // Both are sorted by hash. Both are empty if loading failed.
    groups x, y;

    // Indices into the sorted `y`. Empty if loading failed.
    args_space args;

    // Identifier of the target goal described by this schema. The
    // learner reads it from the schema; it is not duplicated in the
    // serialized boost model.
    std::uint64_t goal_id = 0;

public:

    // ------------------------------------------------------------------------
    // Lookup
    // ------------------------------------------------------------------------

    // Gets the 16-bit ID of the key `_key` in `y`, or std::nullopt if `y`
    // has no such key.
    //
    // The key is hashed with the same 64-bit FNV-1a hash that is stored in
    // `group::hash` (an implementation detail of dataset.cpp) and
    // looked up by binary search in the
    // hash-sorted `y` vector. Since the key strings are not retained, a
    // key is identified by its hash alone; collisions within "y" are
    // rejected at load time, so the match is unambiguous within a given
    // schema. Callers are expected to pass only keys that are known
    // to belong to "y" (the nullopt result is a safety net, not a way to
    // test membership of arbitrary strings).
    //
    // The ID is the group's position in the hash-sorted `y` vector. It is
    // stable for a given schema but NOT across schemas
    // (inserting a key can renumber existing keys). Because `y` is limited
    // to `max_y_groups` entries at load time, the position always fits in
    // 16 bits.
    //
    // Returns std::nullopt if the key is not present (which includes the
    // case of an invalid, empty schema). Never throws.
    std::optional<std::uint16_t> id(const std::string& _key) const noexcept;

    // ------------------------------------------------------------------------
    // Validity
    // ------------------------------------------------------------------------

    // Explicit boolean conversion. Returns true iff `x`, `y` and `args` are
    // ALL non-empty; returns false if any of them is empty.
    //
    // Since a successful load always produces three non-empty members, and a
    // failed load clears all three, this is equivalent to "the constructor
    // succeeded". Being `explicit`, it works in conditions (`if (cfg)`,
    // `!cfg`) and with static_cast<bool>, but does not silently convert to
    // bool/int in other contexts.
    //
    // Never throws.
    explicit operator bool() const noexcept;

    // ------------------------------------------------------------------------
    // Construction
    // ------------------------------------------------------------------------

    // Constructor.
    //
    // Loads the features schema from the specified istream object.
    // Reads a JSON document from the istream, parses it with nlohmann/json,
    // and validates it against the following structure:
    //
    //   {
    //     "x":    { "<key>": [non-negative integers, at least one], ... },
    //     "y":    { "<key>": [non-negative integers, at least one], ... },
    //     "args": [ ["<key in y>", ...], ... ],
    //     "goal_id": <unsigned 64-bit integer>
    //   }
    //
    // Extra root-level keys are allowed and ignored.
    //
    // Validation rules:
    //
    //   - The root is a JSON object containing "x", "y", "args", and
    //     "goal_id".
    //   - "x" and "y" are non-empty JSON objects. Each value is a non-empty
    //     array of integers.
    //   - Integers must lie in [0, INT_MAX] and must not repeat within one
    //     array. Booleans, null, strings and floating-point numbers are
    //     rejected.
    //   - "x" and "y" are stored as `groups` sorted by key hash; the key
    //     string itself is discarded and each group's integers are sorted
    //     ascending.
    //   - "y" has at most `max_y_groups` (65535) keys, leaving ID 0xffff
    //     reserved for samples::sample::y's absent-target sentinel.
    //   - Hash collisions (equal 64-bit FNV-1a hashes) between keys of the
    //     same object are rejected.
    //   - "x" and "y" share no keys (they are mutually exclusive).
    //   - "args" is a non-empty array with at most `max_args` (8) elements.
    //     Each element is a non-empty array of strings; every string must be
    //     a key of "y" (a key of "x" is reported with a specific message),
    //     and a string must not repeat within one inner array (repeats
    //     across different inner arrays are allowed).
    //   - "goal_id" is a non-negative integer representable by uint64_t.
    //   - "args" is stored as `args_space` holding indices into the sorted
    //     "y" vector. The inner arrays keep the order in which they were
    //     written, but the indices inside each inner array are stored sorted
    //     ascending (they never repeat, see above). (Its stored data is not
    //     used further by this class.)
    //
    // Not detected: a key repeated within one JSON object. The JSON parser
    // keeps only the last occurrence, so the earlier ones are silently
    // dropped before validation sees them.
    //
    // Error handling:
    //
    //   - This constructor never throws. All failures are caught inside it:
    //     I/O errors, malformed JSON, validation failures (ValidationError),
    //     any other nlohmann::json or std::exception, and any non-standard
    //     exception.
    //   - A stream that is ALREADY in a failed state when the constructor
    //     starts (failbit or badbit set, e.g. a file that could not be
    //     opened) is rejected up front with a clear message instead of being
    //     parsed. Only that entry state is checked: the stream flags are not
    //     a reliable error signal after the JSON parser has run (see
    //     dataset.cpp), so a failure that happens WHILE reading surfaces as a
    //     JSON parse error or as an exception from the stream buffer.
    //   - Exactly one JSON document is read from the stream. Any bytes after
    //     it are left unread (a serialized model may follow the schema in
    //     the same stream).
    //   - Each failure writes one diagnostic line to `std::cerr`.
    //   - On failure, `x`, `y` and `args` are all cleared, so
    //     `operator bool()` returns false.
    schema(std::istream& _is);

    // Default construction is deleted: a schema must always be
    // constructed from a JSON document. (Note that a schema built
    // from an invalid document still exists, but is empty and tests false;
    // check `operator bool()` after construction.)
    schema() = delete;
};

// ----------------------------------------------------------------------------
// samples
//
// The in-memory collection of training samples plus their uncertainties and
// targets. Loading is delegated to the constructor; everything afterwards is
// read-only access.
// ----------------------------------------------------------------------------
struct samples {

    // ------------------------------------------------------------------------
    // sample
    //
    // A single training example: its certainty, the attribute indices that
    // describe it, and its (up to eight) packed target codes.
    // ------------------------------------------------------------------------
    struct sample {

        // The certainty of this sample, in the half-open interval (0, 1].
        //
        // The loader guarantees the range for every sample it produces.
        // The default of 1.0 (maximum certainty) only matters for a
        // `sample` constructed by hand.
        double certainty = 1.0;

        // The attribute indices describing this sample: sorted ascending,
        // no repeats, each in [0, INT_MAX] (the loader sorts them and rejects
        // repeats and out-of-range values).
        //
        // These indices share one index space with the index lists held in
        // `schema::x` and `schema::y` (an index denotes the same attribute
        // in all three); the learner intersects them with those lists. The
        // loader neither checks nor maps them against the schema, so the
        // producer of the data must keep them consistent. The list MAY be
        // empty: a sample with no attributes is valid.
        indexes x;

        // The target codes, one per goal. A slot left at the sentinel
        // value `0xffff` means "no target for this goal".
        //
        // The array is fixed at eight slots, so at most eight goals are
        // supported per sample (the schema is responsible for
        // keeping its goal count within that limit). Each code is a
        // `schema::id()` result, a 16-bit index into the schema's
        // sorted "y", with `0xffff` reserved as the "absent" sentinel.
        // Slots beyond the schema's goal count therefore keep the
        // sentinel value.
        std::uint16_t y[8] = {
            0xffff, 0xffff, 0xffff, 0xffff,
            0xffff, 0xffff, 0xffff, 0xffff
        };
    };

    // ------------------------------------------------------------------------
    // State
    // ------------------------------------------------------------------------

    // The loaded samples, in input order. Empty if (and only if) loading
    // failed (see `operator bool`).
    std::vector<sample> instances;

public:

    // ------------------------------------------------------------------------
    // Validity
    // ------------------------------------------------------------------------

    // Explicit boolean conversion. Returns true iff `instances` is not
    // empty. Because the constructor empties `instances` whenever loading
    // fails, this is equivalent to "the samples were loaded successfully".
    //
    // `explicit`, like `schema::operator bool`: it works in conditions
    // (`if (s)`, `!s`, `s && ...`) and with static_cast<bool>, but it can no
    // longer convert silently to bool/int elsewhere (`int n = s;` or
    // `s == 1` do not compile any more).
    explicit operator bool() const;

    // ------------------------------------------------------------------------
    // Access
    // ------------------------------------------------------------------------

    // Index operator. Returns a reference to the sample at the specified
    // index. The index is bounds-checked: an out-of-range index throws
    // `std::out_of_range`.
    const sample& operator[](std::size_t _index) const;

    // Gets the number of samples in the samples.
    std::size_t size() const;

    // ------------------------------------------------------------------------
    // Construction
    // ------------------------------------------------------------------------

    // Constructor.
    //
    // Loads the samples from the specified input-stream object, with
    // respect to the specified schema. The schema supplies the number of
    // labels every entry must carry (`schema::args.size()`) and the mapping
    // from raw label keys to `sample::y` target codes (`schema::id()`).
    //
    // Input format: a non-empty JSON array of entries, each entry being
    //
    //     [ certainty, [ "label key", ... ], [ attribute index, ... ] ]
    //
    //   - certainty: any JSON number in (0, 1] (`1` and `1.0` are both fine);
    //   - labels: exactly `schema::args.size()` strings, each one a key of
    //     the schema's "y";
    //   - attributes: non-negative integers in [0, INT_MAX], without
    //     repeats, in any order (they are sorted on load). The array MAY be
    //     empty. They must use the same index space as `schema::x` and
    //     `schema::y`, but the loader does not check this against `schema::x`.
    //
    // A stream that is already in a failed state (failbit or badbit set)
    // when the constructor starts is rejected up front, before anything is
    // read from it.
    //
    // The stream is taken by reference, so the caller's stream position
    // reflects what was consumed (the whole stream is read).
    //
    // ValidationError is thrown internally for invalid input, caught by the
    // constructor, and reported on `std::cerr`. If loading fails, whether at
    // the very start or halfway through, `instances` is left empty, so
    // `operator bool()` returns false. No exception escapes the constructor:
    // standard exceptions and non-standard ones are all caught and reported.
    samples(std::istream& _is, const schema& _schema);

    // Default construction is deleted: a samples must always come from a
    // stream, so an unloaded instance is never a legal state to have.
    samples() = delete;
};

} // namespace PhantomX::Dataset

#endif // DATASET_HPP
