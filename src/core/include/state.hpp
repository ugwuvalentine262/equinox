// =========================================================================
// state.hpp
// =========================================================================
//
// A "state" is a conjunction of first-order-logic atoms (facts), for example
//
//     father(1, 2)  AND  father(3, 4)  AND  tall(1)
//
// where every predicate (father, tall, ...) is applied to a NON-EMPTY list of
// constants. In the JSON, constants are written as positive integers, so the
// textbook fact father(john, mary) is written as something like father(1, 2).
//
// Constant flag
// -------------
// Inside the state, every argument carries a TAG in its two highest bits
// (see constant_flag / variable_flag below):
//     bit 31 (0x80000000)  = "this argument is a variable"
//     bit 30 (0x40000000)  = "this argument is a constant"
//     bits 0..29           = the value (1 ... 0x3fffffff)
// Facts in a state are ground (they contain no variables), so every argument
// stored in a state has bit 30 SET and bit 31 CLEAR. The JSON values are
// therefore limited to the 30-bit range (0, 0x3fffffff]: a bigger value would
// overlap the tag bits. The tag is added when the value is stored (in the args
// vector AND in the position index) and is NOT part of the JSON.
//
// This header only DECLARES things. Everything is implemented in state.cpp.
//
// There is no separate schema: the number of arguments of a predicate (its
// "arity") is not declared anywhere, it is taken from the FIRST tuple of that
// predicate in the JSON, and every other tuple of the same predicate must
// then have exactly the same number of arguments.
//
// Overview of what lives here
// ---------------------------
//  * equinox::state                    - the immutable, validated state.
//  * equinox::state::validation_error  - the exception that is raised (and
//                                        caught again inside the constructors,
//                                        see below) for every rule violation.
//  * equinox::state::predicate_data    - what the state stores per predicate:
//                                        the facts themselves plus a
//                                        per-argument-position index that
//                                        makes unification with variables
//                                        cheap.
//
// JSON format
// -----------
// A JSON object mapping predicate name -> list of argument tuples. Every
// tuple of a predicate must be a non-empty array of integers in the range
// (0, 0x3fffffff] (that is 1 ... 1073741823; they fit in 30 bits, because the
// two highest bits of the 32-bit storage are reserved for the constant/
// variable tags), and all tuples of one predicate must have the same length.
//
//     { "father": [[1, 2], [3, 4]], "tall": [[1]] }
//
// A predicate that maps to an empty list ("tall": []) simply has no
// occurrences and is ignored; since it has no tuple, no arity is known for it.
//
// If the same tuple appears more than once under a predicate, only the first
// copy is kept. Each predicate that had such duplicates produces ONE summary
// line on std::clog (how many were dropped, plus one example with the list
// positions of the repeat and of the kept copy), no matter how many
// duplicates there were.
//
// What this design gives up compared with a declared schema: a misspelled
// predicate name is not detected (it is just another predicate), and two
// different states may use the same predicate with different arities.
//
// Error handling policy
// ---------------------
// Every constructor catches EVERYTHING that can be thrown while it works
// (validation_error, nlohmann::json exceptions, std::exception, ...). When
// something goes wrong the constructor
//   1. clears all members, so the object is left "null"/empty,
//   2. writes the reason to std::clog.
// Nothing propagates out of the constructors. Use the boolean conversion
// (`if (my_state)`) to find out whether construction produced a usable
// object. There is deliberately no error accessor.
// =========================================================================

#ifndef EQUINOX_STATE_HPP
#define EQUINOX_STATE_HPP

// ---- standard library ------------------------------------------------
#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint32_t, std::uint64_t
#include <istream>      // std::istream (a constructor parameter type)
#include <stdexcept>    // std::runtime_error (base of validation_error)
#include <string>       // std::string
#include <vector>       // std::vector

// ---- third party -----------------------------------------------------
#include <nlohmann/json.hpp>   // nlohmann::json

// ---- equinox containers (live in the same include folder) --------------
#include <map.hpp>      // equinox::map : sorted-vector key/value map
#include <set.hpp>      // equinox::set : sorted-vector set

namespace equinox {

class state {
public:
    // ---------------------------------------------------------------
    // Basic type aliases
    // ---------------------------------------------------------------

    // Type of the 64-bit FNV-1a hash of a predicate name. The state uses it
    // as the key of its internal map, so the predicate strings themselves
    // are never stored.
    using hash_type = std::uint64_t;

    // Type of one argument of a predicate occurrence, AS STORED in the state:
    // a 30-bit value (1 ... max_arg) plus the tag bits described below. For
    // arguments stored in a state bit 30 (constant_flag) is always set and
    // bit 31 (variable_flag) is always clear.
    using arg_type = std::uint32_t;

    // ---------------------------------------------------------------
    // Argument tag bits
    // ---------------------------------------------------------------
    //
    //   bit : 31 30 29 ........................ 0
    //          V  C  <------ 30-bit value ------>
    //
    // Largest value that can be written in the JSON: all 30 value bits set.
    // Valid JSON arguments are 1 ... max_arg (0 is not allowed).
    static constexpr arg_type max_arg = 0x3fffffffu;

    // Bit 30: set on every argument that is a CONSTANT. The state sets it on
    // every value it stores, so father(1, 2) is stored as the two values
    // (constant_flag | 1) and (constant_flag | 2).
    static constexpr arg_type constant_flag = 0x40000000u;

    // Bit 31: marks an argument as a VARIABLE. Variables never occur in a
    // state (its facts are ground), so this bit must NOT be set on anything
    // stored here; it is declared for the code that handles patterns with
    // variables (for example clauses) so both sides use the same encoding.
    static constexpr arg_type variable_flag = 0x80000000u;

    // The two flags and the value bits do not overlap, and together cover
    // all 32 bits.
    static_assert((max_arg & constant_flag) == 0 &&
                  (max_arg & variable_flag) == 0 &&
                  (constant_flag & variable_flag) == 0 &&
                  (max_arg | constant_flag | variable_flag) == 0xffffffffu,
                  "value bits and tag bits must be disjoint");

    // Helpers to read a stored argument back. They are constexpr and
    // noexcept, so they cost nothing at run time.
    // True when bit 30 is set (the argument is a constant).
    static constexpr bool is_constant(arg_type a) noexcept {
        return (a & constant_flag) != 0;
    }
    // True when bit 31 is set (the argument is a variable).
    static constexpr bool is_variable(arg_type a) noexcept {
        return (a & variable_flag) != 0;
    }
    // The 30-bit value without the tag bits (1 ... max_arg for a stored
    // constant).
    static constexpr arg_type value_of(arg_type a) noexcept {
        return a & max_arg;
    }
    // Turns a plain value (1 ... max_arg) into its stored constant form by
    // setting bit 30. The caller must have checked the range.
    static constexpr arg_type make_constant(arg_type value) noexcept {
        return value | constant_flag;
    }

    // Type of an index into predicate_data::args (see indexed_arg). 32 bits
    // keep every index entry at 8 bytes instead of 16, at the price of a
    // limit: one predicate can hold at most 2^32 argument slots
    // (occurrences * arity). A bigger predicate is rejected with a
    // validation error (and so a null state) instead of overflowing.
    using index_type = std::uint32_t;

    // ---------------------------------------------------------------
    // validation_error
    // ---------------------------------------------------------------

    // Raised internally whenever the state breaks one of the rules (wrong
    // shape, inconsistent tuple length, value out of range, duplicate JSON
    // key, hash collision, ...). what() holds a human-readable message that
    // names the offending predicate/position.
    //
    // NOTE: the constructors of state catch this exception themselves and
    // report it through std::clog, so callers normally never see it. It is
    // public so the type is documented, nameable and testable.
    struct validation_error : public std::runtime_error {
        // `explicit` prevents accidental implicit conversion from a
        // std::string to a validation_error.
        explicit validation_error(const std::string& message)
            : std::runtime_error(message) {}
    };

    // ---------------------------------------------------------------
    // Hashing
    // ---------------------------------------------------------------

    // 64-bit FNV-1a hash of a string (byte by byte: xor the byte in, then
    // multiply by the FNV prime). Public and static so users can hash a
    // predicate name once and then use the hash for every lookup
    // (state::find(hash)) without re-hashing.
    static hash_type fnv1a(const std::string& text) noexcept;

    // ===============================================================
    // Per-predicate storage inside a state
    // ===============================================================

    // One entry of the per-position index (see predicate_data below): "the
    // value `arg` sits at index `index` of the flat args vector".
    //
    // `arg` is the STORED argument, i.e. with constant_flag (bit 30) set, so
    // to look a plain value v up, probe with make_constant(v), not with v.
    //
    // `index` is the position of the argument ITSELF inside predicate_data::
    // args (as an index_type, i.e. 32 bits), i.e. k * arity + position for
    // the k-th occurrence and the
    // argument position `position` (0-based). From it you can get back to
    // the whole occurrence:
    //     occurrence number k = index / arity
    //     argument position   = index % arity
    //     occurrence start    = k * arity        (= index - position)
    struct indexed_arg {
        arg_type   arg;    // the argument stored at that place, tag included
                           // (bit 30 set, bit 31 clear)
        index_type index;  // where it is in predicate_data::args

        // Strict weak ordering used by equinox::set (through the default
        // std::less): by value first, then by index. Consequently all the
        // entries with the SAME value are adjacent, ordered by index, which
        // is what makes range lookups by value possible.
        bool operator<(const indexed_arg& other) const noexcept {
            if (arg != other.arg) {
                return arg < other.arg;
            }
            return index < other.index;
        }
    };

    // Everything the state remembers about ONE predicate.
    //
    // `arity` is the number of arguments of the predicate, as fixed by its
    // first tuple in the JSON (always >= 1 for a stored predicate).
    //
    // 1) `args` : the facts. A flat vector holding all occurrences back to
    //    back, each one taking exactly `arity` consecutive slots. Every
    //    stored value has constant_flag (bit 30) set. Below, C stands for
    //    constant_flag (0x40000000) and C|n for "the value n with the flag
    //    set". Example with arity == 2 and three occurrences father(1,2),
    //    father(3,4), father(1,5):
    //
    //        index :  0    1      2    3      4    5
    //        args  = {C|1, C|2,  C|3, C|4,  C|1, C|5}
    //                 ^^^^^^^^^  ^^^^^^^^^  ^^^^^^^^^
    //                  occ. 0     occ. 1     occ. 2
    //
    //    Occurrence k occupies args[k*arity] ... args[k*arity + arity - 1].
    //    The order of the occurrences carries no meaning.
    //
    // 2) `position_index` : an inverted index with exactly `arity` sets.
    //    position_index[p] contains one indexed_arg for EVERY occurrence,
    //    describing the argument at position p of that occurrence, sorted by
    //    (arg, index). (Built with equinox::set's bulk constructor, so the
    //    cost is O(n log n) in the number of occurrences.) For the example
    //    above:
    //
    //        position_index[0] = { (C|1,0), (C|1,4), (C|3,2) }  // first args
    //        position_index[1] = { (C|2,1), (C|4,3), (C|5,5) }  // second args
    //
    //    The entries hold the TAGGED values (arg includes constant_flag),
    //    exactly like `args`; the order is the same as for plain values,
    //    because every value has the same tag bits.
    //
    //    Purpose: unification with variables. For a pattern such as
    //    father(1, X) you look in position_index[0] for the entries whose
    //    arg == C|1 (a contiguous range, found by binary search with the
    //    set's lower_bound()/upper_bound()) and obtain the candidate
    //    occurrences directly, without scanning every tuple. With the probe
    //    value v = make_constant(1):
    //        first = set.lower_bound(indexed_arg{v, 0});
    //        last  = set.upper_bound(indexed_arg{v, UINT32_MAX});
    //    every entry in [first, last) has arg == v.
    struct predicate_data {
        std::size_t arity = 0;
        std::vector<arg_type> args;
        std::vector<equinox::set<indexed_arg>> position_index;

        // How many occurrences of the predicate are stored.
        std::size_t occurrences() const noexcept {
            return arity == 0 ? 0 : args.size() / arity;
        }
    };

    // hash(predicate name) -> predicate_data. Only predicates with at least
    // one occurrence get an entry.
    using map_type       = equinox::map<hash_type, predicate_data>;
    using const_iterator = map_type::const_iterator;

    // ---------------------------------------------------------------
    // state: construction
    // ---------------------------------------------------------------

    // Creates a null state (no predicates, operator bool == false).
    state() = default;

    // Reads the whole stream, parses it as JSON (rejecting duplicate keys)
    // and validates/loads it. The stream is consumed up to EOF. A stream
    // that is already in a failed state (failbit/badbit set) makes the
    // construction fail, as does empty or malformed input.
    explicit state(std::istream& in);

    // Validates/loads an already-parsed JSON value. Duplicate keys cannot be
    // detected here (nlohmann::json silently keeps the last one, so they are
    // gone once the value is parsed).
    explicit state(const nlohmann::json& json);

    // Parses `text` (JSON text, NOT a file name), then validates/loads it.
    explicit state(const std::string& text);

    // Same as the std::string overload. It exists so a string literal picks
    // this constructor instead of being ambiguous between the std::string
    // and nlohmann::json constructors (a literal converts implicitly to
    // both).
    explicit state(const char* text);

    // ---------------------------------------------------------------
    // state: read-only interface (the state is immutable after construction)
    // ---------------------------------------------------------------

    // True when the state holds at least one occurrence of some predicate.
    // A state built from "{}" (or from only empty lists) constructs fine but
    // is empty, so this returns false for it, as it does for a state whose
    // construction failed.
    // `explicit` means it works in `if (st)` but does not silently turn a
    // state into an integer in arithmetic.
    explicit operator bool() const noexcept { return !predicates_.empty(); }

    // Number of distinct predicates that have at least one occurrence.
    std::size_t size() const noexcept { return predicates_.size(); }

    // Looks a predicate up by the hash of its name (see fnv1a()). Returns
    // nullptr when the predicate has no occurrence in this state. The
    // pointer stays valid as long as the state object lives (the state is
    // never modified after construction).
    const predicate_data* find(hash_type predicate_hash) const;

    // Iteration over (hash, predicate_data) pairs in ascending hash order.
    const_iterator begin() const { return predicates_.begin(); }
    const_iterator end()   const { return predicates_.end(); }

private:
    // Validates `json` and fills predicates_. May throw; the public
    // constructors catch everything.
    void load_(const nlohmann::json& json);

    // Drops everything (used when construction fails).
    void clear_() noexcept { predicates_.clear(); }

    // hash(predicate name) -> that predicate's facts and index.
    map_type predicates_;
};

} // namespace equinox

#endif // EQUINOX_STATE_HPP
