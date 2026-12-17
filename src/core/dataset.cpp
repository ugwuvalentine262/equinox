// ============================================================================
//  dataset.cpp
// ============================================================================
//
//  Implements Dataset::schema and Dataset::samples (both declared in
//  dataset.hpp; there is no separate schema.cpp or samples.cpp).
//
//  Layout of this file:
//    1. file-local helpers (hashing, integer validation, "x"/"y"/"args"
//       validation) in an anonymous namespace;
//    2. the `schema` member functions and constructor;
//    3. two more file-local helpers (certainty and attribute-index parsing);
//    4. the `samples` member functions and constructor.
//
//  History: the former configuration implementation supplied the schema
//  validation and the former dataset implementation supplied the sample
//  loading. The rules are unchanged except that every inner list of
//  `schema::args` is now stored sorted ascending (this does not change what
//  the program does with it).
//
//  Error-reporting convention: every message that is thrown as a
//  ValidationError (or std::runtime_error) is written WITHOUT an "Error:"
//  prefix. The catch handlers at the end of each constructor add that prefix
//  exactly once when they print the message to std::cerr.
// ============================================================================

#include <dataset.hpp>

// <dataset.hpp> no longer includes nlohmann/json.hpp (its declarations do not
// use any JSON type), so this file includes it directly. Any other file that
// used JSON only through <dataset.hpp> must now include it itself.
#include <nlohmann/json.hpp>
// Every standard header this file uses is included explicitly. Relying on
// what <dataset.hpp>, <indexes.hpp> or nlohmann/json.hpp happen to include
// internally is fragile: it can break when a library is upgraded or when the
// code is built with a different compiler / standard library.
#include <algorithm>    // std::sort, std::adjacent_find, std::lower_bound
#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint16_t, std::uint64_t, std::int64_t
#include <exception>    // std::exception
#include <iostream>     // std::cerr
#include <iterator>     // std::istreambuf_iterator
#include <limits>       // std::numeric_limits
#include <map>          // std::map (hash -> key bookkeeping)
#include <optional>     // std::optional, std::nullopt
#include <set>          // std::set (duplicate keys inside one "args" array)
#include <stdexcept>    // std::runtime_error, std::out_of_range
#include <string>       // std::string, std::to_string
#include <string_view>  // std::string_view
#include <utility>      // std::move
#include <vector>       // std::vector

// Short alias so the code below reads `json` instead of `nlohmann::json`.
using json = nlohmann::json;

namespace PhantomX::Dataset {

namespace {

// ----------------------------------------------------------------------------
// ValidationError
//
// Exception type used for all semantic (structural/value) validation
// failures during schema and samples loading. Derives from std::runtime_error so
// callers that already catch std::runtime_error do not need to change.
//
// Note: it is thrown and caught INSIDE the `schema` and `samples`
// constructors; it never propagates out of either of them. It is exposed so
// that the validation helpers in dataset.cpp (and any tests of them) can
// share one type.
// ----------------------------------------------------------------------------
class ValidationError : public std::runtime_error {
public:

    // Constructs a ValidationError carrying the specified human-readable
    // message.
    explicit ValidationError(const std::string& message)
        : std::runtime_error(message) {}
};

// ----------------------------------------------------------------------------
// Hashing
// ----------------------------------------------------------------------------

// Computes the 64-bit FNV-1a hash of `key`.
//
// Starts from the offset basis, then for every byte of the key XORs the byte
// into the hash and multiplies by the FNV prime (modulo 2^64, which unsigned
// arithmetic gives for free). Bytes are read as `unsigned char` so the result
// does not depend on whether `char` is signed on the platform.
//
// This is the hash stored in `schema::group::hash` and used by
// `schema::id()`. It is deterministic across platforms and runs.
// Distinct keys can in principle collide; the constructor rejects such
// collisions within "x" or "y". Never throws and does not allocate.
std::uint64_t fnv1a(std::string_view key) noexcept {
    // The two constants below are the official 64-bit FNV parameters.
    // Changing either one changes every hash (and therefore every ID), so
    // they must never be edited casually.
    constexpr std::uint64_t offset_basis = 14695981039346656037ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;

    // Running hash value, seeded with the offset basis. An empty key
    // therefore hashes to the offset basis itself.
    std::uint64_t h = offset_basis;

    for (const char c : key) {
        // Step 1 of FNV-1a: XOR the byte into the low bits of the hash.
        // The double cast is deliberate: first to `unsigned char` so that a
        // negative `char` (bytes >= 0x80 where char is signed) becomes
        // 0..255 instead of sign-extending, then to 64 bits for the XOR.
        h ^= static_cast<std::uint64_t>(static_cast<unsigned char>(c));

        // Step 2 of FNV-1a: multiply by the prime. Unsigned overflow is
        // well-defined (wraps modulo 2^64), which is exactly what the
        // algorithm requires.
        h *= prime;
    }
    return h;
}

// ----------------------------------------------------------------------------
// Integer validation
// ----------------------------------------------------------------------------

// Validates that `value` is a JSON integer in the range [0, INT_MAX].
//
// Explicitly rejects booleans, null, strings, floating-point values (even
// whole-valued floats like `3.0`), negative integers, and values exceeding
// `INT_MAX`. `where` provides human-readable location context in error
// messages, and `int_max` caches `std::numeric_limits<int>::max()` as a
// 64-bit unsigned value for clean range comparisons.
int validate_int_value(const json& value, const std::string& where) {
    // INT_MAX widened to 64-bit unsigned. Comparing in this wider type avoids
    // signed/unsigned comparison warnings and any overflow when the JSON
    // number does not fit in an `int`.
    constexpr auto int_max = static_cast<std::uint64_t>(std::numeric_limits<int>::max());

    // ---- Step 1: reject every non-numeric type with a specific message ----
    //
    // nlohmann::json distinguishes booleans from numbers, but checking
    // explicitly makes the rejection intent self-documenting.
    if (value.is_boolean()) {
        throw ValidationError(where + " must be a non-negative integer, got a boolean.");
    }
    if (value.is_null()) {
        throw ValidationError(where + " must be a non-negative integer, got null.");
    }
    if (value.is_string()) {
        throw ValidationError(where + " must be a non-negative integer, got a string.");
    }

    // ---- Step 2: reject floating-point numbers ----
    //
    // Even a whole-valued float such as 3.0 is refused: the schema asks for
    // integers, and accepting "3.0" would hide typos in generated files.
    if (value.is_number_float()) {
        // Integers too large for 64 bits are also parsed as floating point by
        // nlohmann::json, so the message mentions both cases.
        throw ValidationError(
            where + " must be a non-negative integer, got a floating-point number"
            " (or an integer too large for 64 bits).");
    }

    // ---- Step 3: integers that nlohmann stored as unsigned ----
    //
    // nlohmann stores non-negative integers parsed from text as unsigned
    // 64-bit values, so this is the path every VALID input normally takes.
    // Only the upper bound needs checking here; it can't be negative.
    if (value.is_number_unsigned()) {
        const std::uint64_t v = value.get<std::uint64_t>();
        if (v > int_max) {
            throw ValidationError(
                where + " exceeds the maximum value of int (" + std::to_string(int_max) + ").");
        }
        return static_cast<int>(v);
    }

    // ---- Step 4: integers that nlohmann stored as signed ----
    //
    // Negative integers arrive here (and, depending on how the document was
    // built, possibly small positive ones too), so both bounds are checked.
    if (value.is_number_integer()) {
        // Signed JSON integers may be negative; reject anything below 0 or
        // above `INT_MAX`.
        const std::int64_t v = value.get<std::int64_t>();
        if (v < 0) {
            throw ValidationError(
                where + " must be non-negative, got " + std::to_string(v) + ".");
        }
        // `v` is now known to be >= 0, so converting to unsigned is safe and
        // lets us compare against `int_max` without a sign mismatch.
        if (static_cast<std::uint64_t>(v) > int_max) {
            throw ValidationError(
                where + " exceeds the maximum value of int (" + std::to_string(int_max) + ").");
        }
        return static_cast<int>(v);
    }

    // ---- Step 5: defensive fallback ----
    //
    // Reached only for JSON types that were not handled above (arrays,
    // objects, binary, ...). `type_name()` gives a readable name such as
    // "array" or "object" for the message.
    throw ValidationError(
        where + " must be a non-negative integer, got " + std::string(value.type_name()) + ".");
}

// ----------------------------------------------------------------------------
// Root validation
// ----------------------------------------------------------------------------

// Verifies that `root` is a JSON object containing the required top-level keys
// `"x"`, `"y"`, `"args"`, and `"goal_id"`. Extra root-level keys are permitted and ignored
// later.
void validate_root(const json& root) {
    // The document must be `{ ... }`, not an array, string, number, etc.
    if (!root.is_object()) {
        throw ValidationError(
            std::string("Root must be a JSON object, got ") + root.type_name() + ".");
    }

    // Only presence is checked here. The type and contents of each section
    // are validated later by the section-specific validators, which can give
    // far more precise messages.
    for (const char* key : {"x", "y", "args", "goal_id"}) {
        if (!root.contains(key)) {
            throw ValidationError(
                std::string("Root object is missing required key \"") + key + "\".");
        }
    }
}

// Reads the unsigned 64-bit goal identifier from JSON. Explicit type checks
// reject floats, booleans, strings, null, negative values, and other JSON
// types instead of allowing an implicit narrowing conversion.
std::uint64_t validate_goal_id(const json& value) {
    if (value.is_number_unsigned()) return value.get<std::uint64_t>();
    if (value.is_number_integer()) {
        const auto signed_value = value.get<std::int64_t>();
        if (signed_value >= 0) return static_cast<std::uint64_t>(signed_value);
    }
    throw ValidationError(
        "\"goal_id\" must be a non-negative integer representable by uint64_t.");
}

// ----------------------------------------------------------------------------
// "x" / "y" validation
// ----------------------------------------------------------------------------

// Validates a feature-grouping section (`"x"` or `"y"`) and converts it into a
// hash-sorted `schema::groups` vector.
//
// Enforces:
//   - `obj` is a non-empty JSON object.
//   - `obj` has at most `max_groups` keys (checked before any other work on
//     the entries; the default means "no limit").
//   - Each key maps to a non-empty JSON array of valid `[0, INT_MAX]` ints.
//   - No duplicate integers appear within a single group's array.
//   - No FNV-1a hash collisions (see `fnv1a()`) occur among keys in
//     `obj`.
//
// Key strings are hashed and immediately discarded; each group's index list
// is sorted ascending, and the resulting groups are sorted by `hash`.
//
// Parameters:
//   obj         the JSON value of the section ("x" or "y").
//   name        the section's name, used only to build error messages.
//   max_groups  upper bound on the number of keys. The default (the largest
//               size_t) effectively means "unlimited"; the constructor passes
//               `max_y_groups` for "y" and nothing for "x".
schema::groups validate_integer_map(
    const json& obj,
    const std::string& name,
    std::size_t max_groups = std::numeric_limits<std::size_t>::max()) {
    // The result, built up one group per JSON key.
    schema::groups groups;

    // ---- Section-level checks (cheap, so done before touching entries) ----
    if (!obj.is_object()) {
        throw ValidationError(
            "\"" + name + "\" must be a JSON object, got " + obj.type_name() + ".");
    }
    if (obj.empty()) {
        throw ValidationError(
            "\"" + name + "\" must contain at least one key-value pair.");
    }
    // Size limit. Doing this before the loop means an oversized section is
    // rejected immediately, without hashing or sorting tens of thousands of
    // entries first.
    if (obj.size() > max_groups) {
        throw ValidationError(
            "\"" + name + "\" must contain at most " + std::to_string(max_groups) +
            " keys, got " + std::to_string(obj.size()) + ".");
    }

    // We know exactly how many groups we will produce, so allocate once.
    groups.reserve(obj.size());

    // Tracks hash -> original key solely to report meaningful collision errors
    // before key strings are discarded.
    std::map<std::uint64_t, std::string> hash_owner;

    // ---- Per-entry checks ----
    // `obj.items()` yields key/value pairs. nlohmann's default object type is
    // a std::map, so keys arrive in lexicographic order; the final order of
    // `groups` does NOT depend on this because it is re-sorted by hash below.
    for (const auto& item : obj.items()) {
        const std::string& key = item.key();
        const json& arr = item.value();

        // Human-readable location, e.g.  "x"["age"]  , reused in messages.
        const std::string path = "\"" + name + "\"[\"" + key + "\"]";

        // The value for every key must be a non-empty array.
        if (!arr.is_array()) {
            throw ValidationError(
                "Value of " + path + " must be an array, got " + arr.type_name() + ".");
        }
        if (arr.empty()) {
            throw ValidationError(
                "Array " + path + " must contain at least one element.");
        }

        // Validate each element and collect the results. `validate_int_value`
        // throws on the first bad element, with its exact position in `where`.
        std::vector<int> values;
        values.reserve(arr.size());
        for (std::size_t i = 0; i < arr.size(); ++i) {
            values.push_back(validate_int_value(
                arr[i], "Element " + path + "[" + std::to_string(i) + "]"));
        }

        // Sorting ascending places any duplicate values next to each other so
        // `std::adjacent_find` can detect repeats in O(n log n) time.
        // The sort also establishes the documented invariant that a group's
        // indices are ascending.
        std::sort(values.begin(), values.end());
        const auto dup = std::adjacent_find(values.begin(), values.end());
        if (dup != values.end()) {
            throw ValidationError(
                "Array " + path + " contains the value " + std::to_string(*dup) +
                " more than once; integers must not repeat within an array.");
        }

        // Hash the key, then try to register the hash. `emplace` fails (second
        // == false) if another key already produced the same hash, in which
        // case `first->second` is the key that got there first, so both names
        // can be reported.
        const std::uint64_t hash = fnv1a(key);
        const auto inserted = hash_owner.emplace(hash, key);
        if (!inserted.second) {
            throw ValidationError(
                "Hash collision in \"" + name + "\": keys \"" + inserted.first->second +
                "\" and \"" + key + "\" have the same FNV-1a hash.");
        }

        // Keep only the hash and the sorted indices. `values` is moved (not
        // copied) into the group, and the key string is dropped here.
        groups.push_back(schema::group{std::move(values), hash});
    }

    // Sort groups by hash so `schema::id()` can perform binary search.
    // This uses `group::operator<`, which compares by hash only.
    std::sort(groups.begin(), groups.end());
    return groups;
}

// ----------------------------------------------------------------------------
// Key separation
// ----------------------------------------------------------------------------

// Ensures `"x"` and `"y"` do not share any keys. Assumes both `x` and `y` have
// already been verified to be JSON objects.
void validate_key_separation(const json& x, const json& y) {
    // It is enough to walk one side and look each key up in the other: if any
    // key is common to both, this loop finds it.
    for (const auto& item : x.items()) {
        if (y.contains(item.key())) {
            throw ValidationError(
                "Key \"" + item.key() +
                "\" appears in both \"x\" and \"y\"; keys must be mutually exclusive.");
        }
    }
}

// ----------------------------------------------------------------------------
// "args" validation
// ----------------------------------------------------------------------------

// Finds the index of `key` inside `sorted_y` (which is sorted by `group::hash`).
// Assumes `key` exists in `"y"` and hashes in `sorted_y` are unique.
//
// Because the key strings are not stored, the lookup is done on the key's
// hash. `std::lower_bound` returns the first group whose hash is NOT less than
// the target; given the assumptions above, that is exactly the matching group,
// so its distance from `begin()` is the key's position (its ID).
int find_group_index(const schema::groups& sorted_y, const std::string& key) {
    const std::uint64_t hash = fnv1a(key);
    const auto it = std::lower_bound(
        sorted_y.begin(), sorted_y.end(), hash,
        // Comparator: "is this group's hash smaller than the target hash?"
        // lower_bound requires the element on the left, value on the right.
        [](const schema::group& g, std::uint64_t h) { return g.hash < h; });
    // The position fits in an int: `sorted_y` has at most 65535 entries.
    return static_cast<int>(it - sorted_y.begin());
}

// Validates `"args"` and translates each inner array of `"y"` key strings into
// indices into the already-sorted `y_groups` vector.
//
// Enforces:
//   - `args` is a non-empty JSON array with at most `schema::max_args` (8)
//     elements; this is checked first, before any element is examined.
//   - Each element of `args` is a non-empty JSON array of strings.
//   - Every string is a valid key in `"y"` (giving a specific diagnostic if it
//     belongs to `"x"` instead).
//   - No duplicate key strings appear within the same inner array (duplicates
//     across *different* inner arrays are allowed).
//
// In the result, the inner arrays keep their written order, but the indices
// inside each inner array are sorted ascending. Because repeats within one
// inner array are rejected, each sorted list also has no repeats, so it
// satisfies the "sorted, no repeats" invariant of `indexes`.
//
// Parameters:
//   args      the JSON value of the "args" section.
//   x, y      the raw JSON objects of "x" and "y". Only their KEYS are
//             consulted here, to test membership and to tell "wrong section"
//             apart from "unknown key" in error messages.
//   y_groups  the already-built, hash-sorted groups of "y"; used to translate
//             key strings into positions.
schema::args_space validate_args(
    const json& args,
    const json& x,
    const json& y,
    const schema::groups& y_groups) {
    // The result: one `indexes` (vector<int>) per inner array, in the same
    // order as the inner arrays are written in the JSON. The indices INSIDE
    // each inner array are sorted ascending before being stored (see the end
    // of the per-array loop); the order in which the keys were written is not
    // kept. That does not change the program's behaviour, and it makes every
    // stored `indexes` obey the "sorted, no repeats" invariant.
    schema::args_space result;

    // ---- Section-level checks ----
    if (!args.is_array()) {
        throw ValidationError(
            std::string("\"args\" must be a JSON array, got ") + args.type_name() + ".");
    }
    if (args.empty()) {
        throw ValidationError("\"args\" must contain at least one inner array.");
    }
    // Upper bound. Checked up front so a document with, say, thousands of
    // inner arrays is refused without examining any of them.
    if (args.size() > schema::max_args) {
        throw ValidationError(
            "\"args\" must contain at most " + std::to_string(schema::max_args) +
            " inner arrays, got " + std::to_string(args.size()) + ".");
    }

    result.reserve(args.size());

    // ---- Per inner array ----
    for (std::size_t i = 0; i < args.size(); ++i) {
        const json& inner = args[i];

        // Location used in messages, e.g.  "args"[2]  .
        const std::string inner_path = "\"args\"[" + std::to_string(i) + "]";

        if (!inner.is_array()) {
            throw ValidationError(
                "Element " + inner_path + " must be an array, got " + inner.type_name() + ".");
        }
        if (inner.empty()) {
            throw ValidationError(
                "Array " + inner_path + " must contain at least one element.");
        }

        // Duplicate checks are scoped strictly to the current inner array.
        // `seen` is created fresh for every inner array, which is exactly why
        // the same key MAY appear in different inner arrays.
        std::set<std::string> seen;
        std::vector<int> indices;
        indices.reserve(inner.size());

        // ---- Per key string ----
        for (std::size_t j = 0; j < inner.size(); ++j) {
            const json& elem = inner[j];

            // Location used in messages, e.g.  "args"[2][0]  .
            const std::string elem_path = inner_path + "[" + std::to_string(j) + "]";

            if (!elem.is_string()) {
                throw ValidationError(
                    "Element " + elem_path + " must be a string, got " + elem.type_name() + ".");
            }

            // Borrow the string stored inside the JSON value (no copy).
            // Safe because `elem` is known to be a string just above.
            const std::string& s = elem.get_ref<const std::string&>();

            // The key must belong to "y". If it doesn't, check "x" so the
            // user is told the more helpful "wrong section" message instead
            // of a generic "unknown key".
            if (!y.contains(s)) {
                if (x.contains(s)) {
                    throw ValidationError(
                        "Element " + elem_path + " (\"" + s +
                        "\") is a key of \"x\", but only keys of \"y\" are allowed.");
                }
                throw ValidationError(
                    "Element " + elem_path + " (\"" + s +
                    "\") does not match any key in \"y\".");
            }

            // `insert(...).second` is false if the string was already in the
            // set, i.e. it appeared earlier in THIS inner array.
            if (!seen.insert(s).second) {
                throw ValidationError(
                    "Element " + elem_path + " (\"" + s +
                    "\") is a duplicate within " + inner_path + ".");
            }

            // Translate the key into its position in the hash-sorted `y`.
            // Safe: membership in "y" was verified just above, and hash
            // uniqueness within "y" was verified when `y_groups` was built.
            indices.push_back(find_group_index(y_groups, s));
        }

        // Sort this inner array's indices ascending. They were collected in
        // the order the keys were written, which carries no meaning for the
        // program, and a sorted list satisfies the `indexes` invariant.
        // There are no repeats to worry about: two different keys of "y" have
        // different hashes, hence different positions, and a key repeated in
        // this inner array was already rejected by the `seen` check above.
        std::sort(indices.begin(), indices.end());

        // Move (not copy) the finished inner array into the result.
        result.push_back(std::move(indices));
    }

    return result;
}

} // namespace

// ----------------------------------------------------------------------------
// schema member functions
// ----------------------------------------------------------------------------

// Gets the 16-bit ID of the key `_key` in `y`, or std::nullopt if `y` has no
// such key.
//
// `_key` is hashed with `fnv1a()`; the resulting hash (`_y_key` below) is then
// looked up by binary search in the hash-sorted `y` vector.
//
// The ID is the group's position in the hash-sorted `y` vector. It is
// stable for a given schema but NOT across schemas
// (inserting a key can renumber existing keys). Because the constructor
// limits `y` to `max_y_groups` (65535) entries, the position always fits in
// 16 bits without using the reserved 0xffff sentinel, and the cast below
// never truncates.
//
// Returns std::nullopt if the key is not present (which includes the case of
// an invalid, empty schema). Never throws: hashing and searching do
// not allocate.
std::optional<std::uint16_t> schema::id(const std::string& _key) const noexcept {
    // Hash of the string. This is the value compared against `group::hash`.
    const std::uint64_t _y_key = fnv1a(_key);

    // Classic binary search over the half-open range [lo, hi). It relies on
    // `y` being sorted ascending by hash, which the constructor guarantees.
    // On an empty `y` (invalid schema) the loop body never runs and
    // the function returns std::nullopt.
    std::size_t lo = 0;
    std::size_t hi = y.size();

    while (lo < hi) {
        // `lo + (hi - lo) / 2` instead of `(lo + hi) / 2` avoids any
        // possibility of overflow in the addition.
        const std::size_t mid = lo + (hi - lo) / 2;

        if (y[mid].hash == _y_key) {
        // Found: the position IS the ID. At most 65534 here, so the
        // narrowing to 16 bits is lossless and cannot produce the reserved
        // 0xffff sentinel (see the limit above).
            return static_cast<std::uint16_t>(mid);
        }
        if (y[mid].hash < _y_key) {
            // Target is larger: discard the lower half, including `mid`.
            lo = mid + 1;
        } else {
            // Target is smaller: discard the upper half, including `mid`.
            hi = mid;
        }
    }

    // Range exhausted without a match.
    return std::nullopt;
}

// Returns `true` iff `x`, `y` and `args` are all non-empty, and `false` if any
// of them is empty.
//
// A successful load always produces three non-empty members and a failed load
// clears all three, so this is equivalent to "the constructor succeeded".
// Never throws.
schema::operator bool() const noexcept {
    return !x.empty() && !y.empty() && !args.empty();
}

// Reads and validates a JSON schema from `_is`.
//
// Expected schema:
//
//   {
//     "x":    { "<key>": [non-negative integers, at least one], ... },
//     "y":    { "<key>": [non-negative integers, at least one], ... },
//     "args": [ ["<key in y>", ...], ... ],
//     "goal_id": <unsigned 64-bit integer>
//   }
//
// Limits: "y" may hold at most `max_y_groups` keys and "args" at most
// `max_args` inner arrays (see dataset.hpp).
//
// Error handling: this constructor never throws. On any I/O, parse, or
// validation error, or on any other exception (including non-standard ones),
// a diagnostic line is written to `std::cerr`, and then `x`, `y` and `args`
// are all cleared so that `operator bool()` returns false.
schema::schema(std::istream& _is) {
    // Holds the parsed document. Declared outside the `try` only so that it
    // lives for the whole constructor; it is not used after the `try` block.
    json root;

    try {
        // ---- Step 1: parse exactly one JSON document ----------------------
        //
        // Stream extraction deliberately parses only the next JSON value and
        // leaves following bytes unread. This is important for the thinker:
        // its model message contains a JSON schema immediately followed
        // by a serialized boost model in the same istringstream. The old
        // whole-stream read would consume the boost bytes before validation.
        // First reject a stream that is ALREADY unusable (failbit or badbit
        // set: a file that failed to open, an earlier read that went wrong,
        // ...). nlohmann reads straight from the stream buffer and does not
        // consult the stream's flags, so without this test such a stream
        // could still be parsed, or would fail later with a confusing
        // "unexpected end of input" message. `!_is` is true exactly when
        // failbit or badbit is set; eofbit alone is not an error here (an
        // exhausted stream simply ends up as a JSON parse error below).
        if (!_is) {
            throw std::runtime_error(
                "input stream is not readable (failbit or badbit is set).");
        }

        // Parse the next JSON value. Any failure is reported by nlohmann as
        // an exception (json::parse_error for bad or missing JSON, or
        // whatever the stream buffer throws), and the handlers at the end of
        // this constructor print it.
        //
        // There is deliberately NO `_is.fail()` / `_is.bad()` test after
        // this line. nlohmann's stream adapter works on the stream buffer
        // and resets failbit/badbit when it is done, so those flags say
        // nothing reliable about the parse. A check placed here would never
        // fire (dead code) while looking like real protection.
        _is >> root;

        // ---- Step 2: check the root object and required keys ----
        validate_root(root);

        // `at()` is safe here because `validate_root` proved the keys exist.
        // References are used so no JSON data is copied.
        const json& x_json = root.at("x");
        const json& y_json = root.at("y");
        const json& args_json = root.at("args");

        // The goal belongs to the schema that defines the target
        // groups. It remains valid even when its numeric value is zero.
        goal_id = validate_goal_id(root.at("goal_id"));

        // ---- Step 3: build and validate "x" and "y" ----
        //
        // Validate and populate `x` and `y` before `validate_args` maps `"y"`
        // keys into indices into the hash-sorted `y` vector. "x" has no size
        // limit; "y" is limited so IDs fit in 16 bits.
        x = validate_integer_map(x_json, "x");
        y = validate_integer_map(y_json, "y", max_y_groups);

        // ---- Step 4: "x" and "y" must not share keys ----
        validate_key_separation(x_json, y_json);

        // ---- Step 5: build and validate "args" ----
        // Needs the finished `y` (not `y_json`) to translate keys to indices.
        // Each inner list of indices comes back sorted ascending.
        args = validate_args(args_json, x_json, y_json, y);

        // Reached only if every entry was accepted. There is no separate
        // success flag: `x`, `y` and `args` are now all non-empty, which is
        // what `operator bool()` reports.
        //
        // The early `return` skips the cleanup code after the handlers, which
        // must run ONLY on failure. (A failure always lands in a handler;
        // success returns here.)
        return;

    // ------------------------------------------------------------------------
    // Error reporting
    //
    // Handlers are ordered from the most specific exception type to the most
    // general one, because the first matching handler wins:
    //
    //   json::parse_error  -> the text is not valid JSON
    //   ValidationError    -> valid JSON, but not the expected structure
    //   json::exception    -> any other nlohmann::json failure
    //   std::exception     -> anything else (e.g. the I/O error above)
    //   ...                -> any non-standard exception
    //
    // Every handler only logs. The members are cleared once, after the
    // handlers, so that no partially-filled state survives a failure.
    // ------------------------------------------------------------------------
    } catch (const json::parse_error& e) {
        std::cerr << "Error: malformed JSON: " << e.what() << '\n';
    } catch (const ValidationError& e) {
        std::cerr << "Error: invalid input: " << e.what() << '\n';
    } catch (const json::exception& e) {
        std::cerr << "Error: JSON processing failure: " << e.what() << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
    } catch (...) {
        // Last resort: something that does not derive from std::exception.
        // Catching it is what lets the constructor honour "never throws".
        std::cerr << "Error: unknown non-standard exception.\n";
    }

    // Failure path (the success path returned above): discard anything that
    // was filled in before the error, e.g. `x` and `y` when "args" was bad.
    // After this all three members are empty, so `operator bool()` is false.
    x.clear();
    y.clear();
    args.clear();
    goal_id = 0;
}

// ----------------------------------------------------------------------------
// read_certainty  (file-local helper)
//
// Validates that a JSON value is a number in the half-open interval (0, 1]
// and, if so, stores it in `out`.
//
// The checks run from the most specific rejection to the most general one so
// that the error message is as helpful as possible:
//
//   1. Booleans are rejected. (nlohmann::json keeps booleans as their own
//      type, but being explicit gives a clearer message than the generic
//      "not a number" one.)
//   2. Anything else that is not a number is rejected.
//   3. Numbers outside (0, 1] are rejected.
//
// Integer and floating-point JSON numbers are both accepted, so `1` is as
// valid as `1.0`. `value.get<double>()` converts either representation.
//
// Parameters:
//   value - the JSON value to inspect.
//   out   - receives the converted number on success. It is left untouched
//           on failure.
//
// Returns:
//   An empty string on success, otherwise a short human-readable description
//   of the problem. The caller is responsible for prefixing it with the
//   location (entry / element) of the offending value.
//
// Linkage:
//   `static`, so the helper is private to this translation unit.
// ----------------------------------------------------------------------------
static std::string read_certainty(const json& value, double& out) {

    // --- Step 1: reject anything that is not a number ----------------------

    if (value.is_boolean()) {
        return "boolean is not a number";
    }
    if (!value.is_number()) {
        return "value is not a number";
    }

    // --- Step 2: check the range (0, 1] ------------------------------------
    //
    // The condition is written as the NEGATION of the accepted range on
    // purpose: every comparison with NaN is false, so a NaN would be
    // rejected as well. (Plain JSON cannot spell NaN or infinity, but an
    // out-of-range literal such as 1e999 may still overflow to infinity;
    // that is rejected here too.)

    const double candidate = value.get<double>();

    if (!(candidate > 0.0 && candidate <= 1.0)) {
        return "certainty must be greater than 0 and at most 1";
    }

    out = candidate;
    return std::string();
}

// ----------------------------------------------------------------------------
// read_non_negative_int  (file-local helper)
//
// Validates that a JSON value is a non-negative integer that fits in an `int`
// and, if so, stores it in `out`.
//
// The checks are deliberately strict, and are performed from the most
// specific rejection to the most general one so that the error message is as
// helpful as possible:
//
//   1. Booleans are rejected. (nlohmann::json keeps booleans as their own
//      type, but being explicit gives a clearer message than the generic
//      "not an integer" one.)
//   2. Floating-point numbers are rejected, even when they hold a whole
//      value such as `3.0`.
//   3. Anything else that is not an integer is rejected.
//   4. Negative integers are rejected.
//   5. Integers larger than `INT_MAX` are rejected.
//
// Parameters:
//   value - the JSON value to inspect.
//   out   - receives the converted integer on success. It is left untouched
//           on failure.
//
// Returns:
//   An empty string on success, otherwise a short human-readable description
//   of the problem. The caller is responsible for prefixing it with the
//   location (entry / index) of the offending value.
//
// Linkage:
//   `static`, so the helper is private to this translation unit.
// ----------------------------------------------------------------------------
static std::string read_non_negative_int(const json& value, int& out) {

    // --- Step 1: reject anything that is not a plain integer --------------

    if (value.is_boolean()) {
        return "boolean is not an integer";
    }
    if (value.is_number_float()) {
        return "floating-point number is not allowed";
    }
    // `is_number_integer()` is true for BOTH signed and unsigned JSON
    // integers, so it is the right catch-all for "some kind of integer".
    if (!value.is_number_integer()) {
        return "value is not an integer";
    }

    // --- Step 2: extract the magnitude as an unsigned 64-bit value ---------
    //
    // nlohmann::json stores an integer as either int64_t or uint64_t,
    // depending on how the literal was parsed (anything above INT64_MAX is
    // unsigned). Widening everything to uint64_t lets the single range check
    // below handle both representations, while the sign is checked first.

    std::uint64_t magnitude = 0;

    if (value.is_number_unsigned()) {
        // An unsigned value can never be negative; take it as is.
        magnitude = value.get<std::uint64_t>();
    } else {
        // A signed value must be checked for a negative sign before it is
        // converted, because casting a negative int64_t to uint64_t would
        // silently wrap around to a huge positive number.
        const std::int64_t signed_value = value.get<std::int64_t>();
        if (signed_value < 0) {
            return "negative integers are not allowed";
        }
        magnitude = static_cast<std::uint64_t>(signed_value);
    }

    // --- Step 3: make sure the value fits in an `int` ----------------------

    if (magnitude >
        static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        return "integer is outside the supported int range";
    }

    out = static_cast<int>(magnitude);
    return std::string();
}

// ----------------------------------------------------------------------------
// samples::operator bool
//
// Boolean type-cast operator. Returns true iff the samples is not empty.
//
// There is no separate "loaded" flag (the constructor returns early on
// success instead of setting one): the constructor rejects an empty input
// and empties `instances` whenever loading fails, so a non-empty samples is
// exactly a successfully loaded one.
// ----------------------------------------------------------------------------
samples::operator bool() const {
    return !samples::instances.empty();
}

// ----------------------------------------------------------------------------
// samples::operator[]
//
// Index operator. Returns a reference to the sample at the specified index.
//
// The access is bounds-checked: this uses `std::vector::at()`, so an
// out-of-range index throws `std::out_of_range`.
// ----------------------------------------------------------------------------
const samples::sample& samples::operator[](std::size_t _index) const {
    return samples::instances.at(_index);
}

// ----------------------------------------------------------------------------
// samples::size
//
// Gets the number of instances in the samples.
// ----------------------------------------------------------------------------
std::size_t samples::size() const {
    return samples::instances.size();
}

// ----------------------------------------------------------------------------
// samples::samples  (constructor)
//
// Loads the samples from the specified input-stream object, with respect to
// the specified schema.
//
// Overview of the algorithm:
//
//   1. Check that the stream is usable (failbit / badbit not set), then
//      read the whole stream into a string.
//   2. Check that the schema is valid.
//   3. Parse the string as JSON.
//   4. Validate the document's overall shape (non-empty array).
//   5. For every entry, validate its shape, convert the certainty ("c"),
//      convert the labels ("y") into target codes, convert the attribute
//      indices ("x"; the list may be empty; it shares its index space with
//      `schema::x` and `schema::y` but is not checked against them), and
//      append the resulting `sample`.
//   6. Only when every entry was accepted, return from the constructor
//      right away. That early `return` is the one and only success path.
//   7. Any failure, for whatever reason and at whatever point, lands in one
//      of the catch handlers instead, falls through to the cleanup code
//      after them, and empties the samples again.
//
// All failures are reported on `std::cerr`; the constructor never throws
// (standard and non-standard exceptions are all caught, see the handlers at
// the end of the constructor).
// Because a failure at any point leaves `instances` empty, a samples that
// tests false never exposes a partially loaded state.
//
// Parameters:
//   _is     - the stream to read the JSON document from. It is taken by
//             reference, so the caller's stream position reflects what was
//             consumed.
//   _schema - the schema that supplies `args` (the number of labels
//             every entry must carry) and `id()` (the label-to-code map).
// ----------------------------------------------------------------------------
samples::samples(std::istream& _is, const schema& _schema) {

    // The number of labels ("y" strings) every entry must contain.
    //
    // The schema is responsible for keeping this within the capacity of
    // `sample::y` (eight slots; `schema::max_args` enforces that limit when
    // the schema is loaded), so the label loop below does not check it again.
    const std::size_t k = _schema.args.size();

    // The parsed document. Declared outside the `try` for readability only.
    json root;

    try {
        // --------------------------------------------------------------------
        // Pre-flight checks
        // --------------------------------------------------------------------

        // Reject a stream that is ALREADY unusable (failbit or badbit set,
        // e.g. a file that failed to open) before touching it. Without this
        // the caller would get a misleading "malformed JSON" error for what
        // is really an unreadable stream. `!_is` is true exactly when
        // failbit or badbit is set; eofbit alone is not an error here (an
        // exhausted stream ends up as an empty string, which the JSON parser
        // rejects with its own message).
        if (!_is) {
            throw std::runtime_error(
                "input stream is not readable (failbit or badbit is set).");
        }

        // Slurp the entire stream into memory. nlohmann::json parses from a
        // complete string/iterator range, so the stream is read in one go
        // (character by character through the stream buffer, which is fast).
        //
        // There is deliberately NO stream-flag test after this read. An
        // `std::istreambuf_iterator` works directly on the stream buffer and
        // never updates the stream's own flags, so `_is.bad()` / `_is.fail()`
        // would still report "fine" whatever happened while reading. (The old
        // `_is.bad()` check here could therefore never fire.) The whole
        // stream is consumed, as documented in dataset.hpp.
        //
        // `content` is deliberately NOT const: it is released right after
        // parsing (see below) so the raw text does not stay in memory next to
        // the parsed tree and `instances`.
        std::string content((std::istreambuf_iterator<char>(_is)),
                             std::istreambuf_iterator<char>());

        // An invalid schema cannot map labels to codes, so there is no point
        // in going any further. (This check comes after the read on purpose:
        // the caller's stream is consumed either way.)
        if (!_schema) {
            throw ValidationError(
                "the schema is not valid (it failed to load, or it is empty).");
        }

        // Parse the text. Throws `json::parse_error` on malformed JSON,
        // which is handled by the catch blocks at the bottom.
        root = json::parse(content);

        // The raw text is no longer needed: everything from here on works on
        // the parsed tree. Give its memory back now. (`clear()` alone would
        // keep the capacity, so swap with an empty string instead.) For a
        // large dataset this avoids holding three copies of the data at
        // once: the text, the JSON tree and `instances`.
        std::string().swap(content);

        // --------------------------------------------------------------------
        // Root validation: a non-empty array of entries
        // --------------------------------------------------------------------

        if (!root.is_array()) {
            throw ValidationError("root JSON value must be an array.");
        }
        if (root.empty()) {
            throw ValidationError("root array must not be empty.");
        }

        // One sample is produced per entry, so the final size is known and
        // the vector can be allocated up front (avoids repeated growth).
        instances.reserve(root.size());

        // --------------------------------------------------------------------
        // Entry validation and conversion
        // --------------------------------------------------------------------

        for (std::size_t i = 0; i < root.size(); ++i) {

            const json& entry = root[i];

            // Prefix used by every error message about this entry, so that
            // the user can find the offending spot in the input file.
            const std::string where = "entry " + std::to_string(i);

            // --- Shape of the entry: [ c, [labels...], [attributes...] ] ----

            if (!entry.is_array()) {
                throw ValidationError(where + ": entry must be an array.");
            }
            if (entry.size() != 3) {
                throw ValidationError(
                    where + ": entry must contain exactly 3 elements, found " +
                    std::to_string(entry.size()) + ".");
            }
            if (!entry[1].is_array()) {
                throw ValidationError(
                    where + ", element 1: must be an array of strings.");
            }
            if (!entry[2].is_array()) {
                throw ValidationError(
                    where + ", element 2: must be an array of integers.");
            }

            // Short names matching the notation used by `sample`:
            //   c - the certainty,
            //   y - the label keys (targets),
            //   x - the attribute indices (features).
            const json& c = entry[0];
            const json& y = entry[1];
            const json& x = entry[2];

            // --- Certainty: a number in (0, 1] ----------------------------

            double certainty = 0.0;

            // Strict range validation; see read_certainty().
            const std::string c_problem = read_certainty(c, certainty);
            if (!c_problem.empty()) {
                throw ValidationError(
                    where + ", element 0: " + c_problem + ".");
            }

            // --- Shape of the label array ----------------------------------

            // Every entry must carry exactly one label per configured goal.
            //
            // This single test also rejects an EMPTY label array: `k` is
            // `schema::args.size()`, and the schema was verified valid above,
            // so `k` is at least 1 and an empty array can never match it.
            // (A separate "must not be empty" test would be redundant.)
            if (y.size() != k) {
                throw ValidationError(
                    where + ", element 1: string array must contain exactly " +
                    std::to_string(k) + " strings, found " +
                    std::to_string(y.size()) + ".");
            }

            // The sample being built. It is called `record` (not `sample`)
            // so that it does not shadow the type name `samples::sample`,
            // which would be legal but easy to trip over.
            //
            // `sample::y` starts out filled with the 0xffff "no target"
            // sentinel (see dataset.hpp), so any slot not assigned below
            // keeps that meaning.
            sample record;

            record.certainty = certainty;

            // --- Labels: strings -> 16-bit target codes --------------------
            //
            // Each label key must exist in the schema's `y` groups. The
            // optional returned by `schema::id()` is checked explicitly so an
            // unknown key produces a useful validation message instead of a
            // generic `bad_optional_access` error.

            for (std::size_t j = 0; j < y.size(); ++j) {
                if (!y[j].is_string()) {
                    throw ValidationError(
                        where + ", string index " + std::to_string(j) +
                        ": element must be a string.");
                }
                const std::string key = y[j].get<std::string>();
                const auto id = _schema.id(key);
                if (!id) {
                    throw ValidationError(
                        where + ", element 1, string index " +
                        std::to_string(j) + ": label key '" + key +
                        "' is not defined in schema.y.");
                }
                record.y[j] = *id;
            }

            // --- Attributes: JSON integers -> sorted `indexes` -------------
            //
            // These are the sample's own attribute indices. They share one
            // index space with the index lists in `schema::x` and
            // `schema::y` (the learner intersects them), but nothing here
            // looks anything up in (or checks anything against) the schema.
            //
            // An EMPTY array is valid: a sample may have no attributes. All
            // of the code below copes with that without special cases
            // (`reserve(0)` and sorting an empty range do nothing, and the
            // duplicate loop starts at 1 so it never runs).

            record.x.reserve(x.size());

            for (std::size_t j = 0; j < x.size(); ++j) {
                int value = 0;

                // Strict integer validation; see read_non_negative_int().
                const std::string problem = read_non_negative_int(x[j], value);
                if (!problem.empty()) {
                    throw ValidationError(
                        where + ", integer index " + std::to_string(j) + ": " +
                        problem + ".");
                }
                record.x.push_back(value);
            }

            // `indexes` is required to be sorted (and non-repeating), so
            // sort now regardless of the order used in the input file.
            std::sort(record.x.begin(), record.x.end());

            // After sorting, equal values are adjacent, so one linear pass
            // comparing neighbours is enough to detect duplicates.
            // (`x.size()` equals `record.x.size()` here.)
            for (std::size_t j = 1; j < x.size(); ++j) {
                if (record.x[j - 1] == record.x[j]) {
                    throw ValidationError(where + ", duplicate feature indexes.");
                }
            }

            // The sample is fully validated; move it into the samples
            // instead of copying its vector.
            instances.push_back(std::move(record));
        }

        // Reached only if every entry was accepted. There is no separate
        // success flag: the early `return` skips the cleanup code after the
        // handlers, which must run ONLY on failure (the same technique
        // `schema::schema` uses). A failure always ends in a handler below,
        // and execution then falls through to that cleanup; success returns
        // here, leaving `instances` filled.
        return;

    // ------------------------------------------------------------------------
    // Error reporting
    //
    // Handlers are ordered from the most specific exception type to the most
    // general one, because the first matching handler wins:
    //
    //   json::parse_error  -> the text is not valid JSON
    //   ValidationError    -> valid JSON, but not the expected structure
    //   json::exception    -> any other nlohmann::json failure
    //   std::exception     -> anything else (e.g. the unreadable-stream
    //                         error above, or std::bad_alloc)
    //   ...                -> any non-standard exception
    //
    // The handlers only report; discarding the partially loaded values is
    // done once, below, for every failure alike. (That code is reached only
    // through a handler, because the success path returned above.)
    // ------------------------------------------------------------------------
    } catch (const json::parse_error& e) {
        std::cerr << "Error: malformed JSON: " << e.what() << '\n';
    } catch (const ValidationError& e) {
        std::cerr << "Error: invalid input: " << e.what() << '\n';
    } catch (const json::exception& e) {
        std::cerr << "Error: JSON processing failure: " << e.what() << '\n';
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
    } catch (...) {
        // Last resort: something that does not derive from std::exception.
        // Catching it is what lets this constructor honour "no exception
        // escapes" (the same guarantee `schema::schema` gives). The cleanup
        // below then empties `instances`, exactly as for any other failure.
        std::cerr << "Error: unknown non-standard exception.\n";
    }

    // --------------------------------------------------------------------
    // Cleanup after a failed load
    //
    // Reached ONLY on failure: success returned earlier, so no flag test is
    // needed here.
    //
    // A failure may have happened halfway through the entries, leaving some
    // instances already appended. Empty the samples so that a failed load
    // never exposes a partial result: `operator bool()` reports "empty" as
    // "not valid". `shrink_to_fit()` also releases the storage reserved up
    // front.
    // --------------------------------------------------------------------
    instances.clear();
    instances.shrink_to_fit();
}

} // namespace PhantomX::Dataset
