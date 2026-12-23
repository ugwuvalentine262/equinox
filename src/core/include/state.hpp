// =========================================================================
// state.hpp
// =========================================================================
//
// A "state" is a conjunction of facts about CONSTANTS. There are NO
// variables anywhere: every argument of every fact is a constant.
//
// A "state" holds facts only. Generalisation is not its job; it is handled
// by a separate mechanism. There are two kinds
// of facts, written in description-logic style:
//
//   * a CONCEPT fact has ONE argument:   P(c)      "constant c has property P"
//                                        e.g.  tall(1)
//   * a ROLE fact has TWO arguments:     R(a, b)   "a and b are related by R"
//                                        e.g.  father(1, 2)
//
// Predicates are plain 32-bit numbers (there are no predicate names any
// more, so nothing is hashed), and constants are numbers as well.
//
// This header only DECLARES things. Everything is implemented in state.cpp.
//
// JSON format
// -----------
// A JSON object with two required keys:
//
//     {
//       "concepts": [ [10, 1], [10, 2], [20, 1], [20, 3] ],
//       "roles":    [ [30, 1, 2], [30, 3, 1] ]
//     }
//
//   "concepts"  an array with AT LEAST ONE entry. Every entry is an array of
//               EXACTLY 2 integers: [predicate, constant].
//   "roles"     an array that may be EMPTY ("roles": []). Every entry is an
//               array of EXACTLY 3 integers: [predicate, constant, constant].
//
// Number ranges:
//   * predicate : any 32-bit unsigned integer, 0 ... 0xffffffff (4294967295).
//                 It is stored exactly as written.
//   * constant  : any 32-bit unsigned integer, 0 ... 0xffffffff. Zero and
//                 0xffffffff are both ordinary constants. No value is
//                 reserved and no bit has a special meaning.
//
// Rules checked on load (a violation makes the construction fail):
//   1. The top level is a JSON object that has the keys "concepts" and
//      "roles"; both are arrays. Missing either key is an error. Any OTHER
//      top-level key is silently ignored.
//   2. "concepts" is not empty; concept entries have exactly 2 numbers and
//      role entries exactly 3.
//   3. A predicate used in "concepts" must NOT also be used in "roles".
//   4. Every constant that appears in "roles" must appear at least once in
//      "concepts" (under ANY concept predicate).
//
// Duplicate KEYS are NOT checked by the state
// -------------------------------------------
// The state receives an already-parsed nlohmann::json. By then a repeated
// key such as a second "concepts" has been merged away (only the LAST value
// survives), so it cannot be detected here. Rejecting repeated keys is the
// job of the CALLER, while it parses the text, if it cares. Otherwise
// nlohmann's default applies and the earlier values are simply dropped.
//
// Duplicate ENTRIES are a different thing and are not errors: if the same concept entry [P, c] (or the same
// role entry [R, a, b]) is listed more than once, only one copy is kept.
// For each predicate that had duplicates ONE summary line is written to
// std::clog (how many were dropped, plus one example with the list
// positions of the repeat and of the kept copy).
//
// Constants
// ---------
// A constant is stored EXACTLY as it is written in the JSON: the number 5 is
// stored as 5. No bits are added, removed or interpreted, so there is nothing
// to encode or decode when constants are compared, searched or printed.
//
// What a state stores
// -------------------
//   concepts_  std::map  predicate -> arg_vector (std::vector<arg_type>)
//              The vector holds every constant the predicate holds for
//              (exactly as written, SORTED ascending, NO duplicates).
//   roles_     std::map  predicate -> role_data
//              role_data holds the facts of that role predicate as a flat
//              vector (2 constants per fact) plus an inverted index made of
//              two sorted vectors, one for the subjects and one for the
//              objects of the facts.
//
// Error handling policy
// ---------------------
// The JSON constructor catches EVERYTHING that can be thrown while it works
// (validation_error, nlohmann::json exceptions, std::exception, ...). When
// something goes wrong it
//   1. clears all members, so the object is left "null"/empty,
//   2. writes the reason to std::clog.
// Nothing propagates out of the constructor. Use the boolean conversion
// (`if (my_state)`) to find out whether construction produced a usable
// object. There is deliberately no error accessor.
// =========================================================================

#ifndef EQUINOX_STATE_HPP
#define EQUINOX_STATE_HPP

// ---- standard library ------------------------------------------------
#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint32_t
#include <map>          // std::map (the two predicate tables)
#include <stdexcept>    // std::runtime_error (base of validation_error)
#include <string>       // std::string
#include <vector>       // std::vector

// ---- third party -----------------------------------------------------
#include <nlohmann/json.hpp>   // nlohmann::json

namespace equinox {

class state {
public:
    // ---------------------------------------------------------------
    // Basic type aliases
    // ---------------------------------------------------------------

    // Type of a predicate: any 32-bit number. Stored as written, with no
    // tag bits. It is the key of both tables below.
    using predicate_type = std::uint32_t;

    // Type of one constant: a plain 32-bit unsigned number, stored exactly
    // as written in the JSON. The whole range 0 ... 0xffffffff is usable.
    using arg_type = std::uint32_t;

    // A vector of stored constants: the sorted constant list of a concept
    // predicate and the flat fact storage of a role predicate.
    using arg_vector = std::vector<arg_type>;

    // Type of a slot number inside role_data::args (see indexed_arg). 32
    // bits are enough for 2^32 slots; larger inputs are rejected on load.
    using index_type = std::uint32_t;

    // ---------------------------------------------------------------
    // The exception used for every rule violation
    // ---------------------------------------------------------------

    // Thrown INSIDE the JSON constructor for every rule violation (bad JSON
    // shape, out-of-range number, constant missing from the concepts, ...)
    // and caught again there: the constructor then clears the state and logs
    // what() to std::clog. It is public so the type can be named, but code
    // using the state will normally never see one.
    struct validation_error : public std::runtime_error {
        // Inherit the constructors of std::runtime_error, so
        // validation_error("message") works with a string or a C string.
        using std::runtime_error::runtime_error;
    };

    // ===============================================================
    // Per-predicate storage inside a state
    // ===============================================================

    // ---------------------------------------------------------------
    // Concepts
    // ---------------------------------------------------------------
    //
    // concept_map maps a concept predicate to ALL the constants it holds
    // for. Each vector holds the constants exactly as written, sorted
    // ascending (plain unsigned order) and free of duplicates, so
    //   * "does P hold for constant c?" is
    //         std::binary_search(v.begin(), v.end(), c),
    //   * two predicates' constant sets can be intersected with a linear
    //     merge (std::set_intersection) without any extra sorting.
    //
    // Example: "concepts": [[10, 1], [10, 2], [20, 1], [20, 3]] gives
    //     10 -> { 1, 2 }
    //     20 -> { 1, 3 }
    using concept_map = std::map<predicate_type, arg_vector>;

    // ---------------------------------------------------------------
    // Roles
    // ---------------------------------------------------------------

    // One entry of an index vector (see role_data below): "the value
    // `arg` sits at slot `index` of the flat args vector".
    //
    // `arg` is the constant itself, as written in the JSON, so to look the
    // value v up, probe with v directly.
    //
    // `index` is the position of the argument ITSELF inside role_data::args,
    // i.e. k * 2 for the subject and k * 2 + 1 for the object of the k-th
    // fact. From it you get back to the whole fact:
    //     fact number k     = index / 2
    //     argument position = index % 2   (0 = subject, 1 = object)
    //     fact start        = k * 2       (= index - position)
    struct indexed_arg {
        arg_type   arg;    // the constant stored at that place
        index_type index;  // where it is in role_data::args

        // Strict weak ordering used by the sorted index vectors (and by
        // std::lower_bound / std::upper_bound on them): by value first, then
        // by index. Consequently all the entries with the SAME value are
        // adjacent, ordered by index, which is what makes range lookups by
        // value possible.
        bool operator<(const indexed_arg& other) const noexcept {
            if (arg != other.arg) {
                return arg < other.arg;
            }
            return index < other.index;
        }
    };

    // Everything the state remembers about ONE role predicate.
    //
    // A role fact looks like father(John, Mary): the FIRST constant (John)
    // is called the SUBJECT and the SECOND constant (Mary) the OBJECT.
    // Every role fact has exactly these two constants, so no arity is
    // stored.
    //
    // 1) `args` : the facts. A flat vector holding all facts back to back,
    //    each one taking exactly 2 consecutive slots (subject, then object).
    //    Values are stored exactly as written. Example with the role facts
    //    father(1, 2), father(3, 1):
    //
    //        index :  0  1    2  3
    //        args  = {1, 2,   3, 1}
    //                 ^^^^    ^^^^
    //                fact 0  fact 1
    //
    //    Fact k occupies args[2k] (subject) and args[2k + 1] (object). The
    //    order of the facts carries no meaning.
    //
    // 2) `subject_index` and `object_index` : an inverted index made of two
    //    sorted vectors. Each contains one indexed_arg for EVERY fact:
    //    subject_index describes the subject of each fact and object_index
    //    its object, both sorted by (arg, index). (Built with one std::sort
    //    per vector, so the cost is O(n log n) in the number of facts.) For
    //    the example above:
    //
    //        subject_index = { (1,0), (3,2) }   // first arguments
    //        object_index  = { (1,3), (2,1) }   // second arguments
    //
    //    Purpose: finding the facts that have a given constant on one side
    //    without scanning them all. For "which facts have 1 as their
    //    subject?" you look in subject_index for the entries whose arg == 1
    //    (for "which have 2 as their object?" use object_index). They form a
    //    contiguous range, found by binary search:
    //        const auto& v = data.subject_index;
    //        const arg_type probe = 1;
    //        auto first = std::lower_bound(v.begin(), v.end(),
    //                                      indexed_arg{probe, 0});
    //        auto last  = std::upper_bound(v.begin(), v.end(),
    //                                      indexed_arg{probe, UINT32_MAX});
    //    Every entry in [first, last) has arg == probe, and its `index`
    //    leads straight to the fact (the other argument of the fact is
    //    args[index ^ 1]).
    struct role_data {
        arg_vector args;                        // flat facts, 2 slots each
        std::vector<indexed_arg> subject_index; // sorted, first constants
        std::vector<indexed_arg> object_index;  // sorted, second constants

        // How many facts of the role are stored (2 slots per fact).
        std::size_t occurrences() const noexcept {
            return args.size() / 2;
        }

        // False if and only if the role_data is empty, i.e. holds no fact.
        // (The indexes always have one entry per fact, so `args` alone
        // decides.) A role stored in a state is never empty, but the
        // role_data inside a role_intersection is empty when nothing matched.
        // `explicit` means it works in `if (data)` but does not silently
        // turn a role_data into an integer in arithmetic.
        explicit operator bool() const noexcept { return !args.empty(); }
    };

    // ---------------------------------------------------------------
    // Result types of intersect(role_data, arg_vector, ...)
    // ---------------------------------------------------------------

    // The outcome of matching a constant list against ONE side (subject or
    // object) of a role. Which side is chosen by the `by_subject` argument
    // of intersect().
    //
    //   constants : the constants that are in BOTH the input list and that
    //               side's index (sorted ascending, no duplicates:
    //               a plain intersection of two sets of constants).
    //   facts     : a new, self-contained role_data holding EVERY fact of the
    //               role whose subject (respectively object) is one of
    //               `constants`. A constant that is the subject of several
    //               facts selects ALL of them (this is the "maximum
    //               multiplicative" intersection: a value occurring m times
    //               in the index and once in the list yields m facts, not
    //               one). A selected fact is copied WHOLE, i.e. both its
    //               subject and its object, so the other side of `facts` can
    //               hold constants that are not in `constants`.
    //               `facts` is a valid role_data in its own right: its slot
    //               numbers start again at 0 and its subject_index and
    //               object_index are both sorted by (arg, index).
    //
    // Example. Role father with the facts father(1, 2), father(3, 1),
    // father(1, 5) and the constant list { 1 }:
    //     by_subject == true  : constants = { 1 },
    //                           facts = father(1, 2), father(1, 5)
    //     by_subject == false : constants = { 1 }, facts = father(3, 1)
    struct role_intersection {
        arg_vector constants;
        role_data  facts;

        // True when nothing matched. A matched constant always selects at
        // least one fact, so `constants` alone decides.
        bool empty() const noexcept { return constants.empty(); }
    };

    // role predicate -> its facts and index.
    using role_map = std::map<predicate_type, role_data>;

    // ---------------------------------------------------------------
    // state: construction
    // ---------------------------------------------------------------

    // Creates a null state (no predicates, operator bool == false).
    state() = default;

    // Validates and loads an already-parsed JSON value. This is the only
    // way to build a non-null state.
    //
    // WARNING: DUPLICATE KEYS ARE NOT DETECTED. nlohmann::json keeps only
    // the LAST of two equal keys while parsing, so by the time the value
    // arrives the earlier one is gone. For example
    //     {"concepts": [[1, 1]], "roles": [], "concepts": [[2, 2]]}
    // is silently loaded with only [2, 2]. The CALLER must reject repeated
    // keys WHILE parsing, if it cares. (equinox::dataset does not: it is
    // built from a parsed value too.)
    explicit state(const nlohmann::json& json);

    // DELETED: there is no constructor that takes JSON text. Parse the text
    // first and pass the result to
    // the constructor above.
    //
    // These two lines must STAY, as deletions. Without them state("...") or
    // state(some_string) would still compile: the text would silently become
    // a JSON *string value* for the constructor above, and the load would
    // only fail at run time. Nothing to implement in state.cpp.
    state(const std::string&) = delete;
    state(const char*) = delete;

    // ---------------------------------------------------------------
    // state: read-only interface (the state is immutable after construction)
    // ---------------------------------------------------------------

    // True when the state was built successfully. A successfully built state
    // always has at least one concept fact ("concepts" may not be empty), so
    // this is false only for a default-constructed state or one whose
    // construction failed. `explicit` means it works in `if (st)` but does
    // not silently turn a state into an integer in arithmetic.
    explicit operator bool() const noexcept { return !concepts_.empty(); }

    // All concept predicates with their sorted, duplicate-free constants, in
    // ascending predicate order.
    const concept_map& concepts() const noexcept { return concepts_; }

    // All role predicates with their facts and index, in ascending
    // predicate order. May be empty.
    const role_map& roles() const noexcept { return roles_; }

    // Looks a concept predicate up. Returns nullptr when the state has no
    // such concept predicate. The pointer stays valid as long as the state
    // object lives (the state is never modified after construction).
    const arg_vector* find_concept(predicate_type predicate) const;

    // Looks a role predicate up. Returns nullptr when the state has no such
    // role predicate. Same lifetime guarantee as find_concept().
    const role_data* find_role(predicate_type predicate) const;

    // ---------------------------------------------------------------
    // state: intersections
    // ---------------------------------------------------------------

    // Intersection of two constant lists, such as the lists stored in
    // concepts(): `result` receives the constants that are in both.
    //
    // Preconditions: `first` and `second` are constants, sorted
    // ascending and free of duplicates (the vectors held by a state are).
    // Nothing is checked; unsorted input gives a wrong result. `result` is
    // overwritten (its old content is dropped, its capacity is reused) and
    // is sorted and duplicate-free afterwards. It may be the same object as
    // `first` or `second`.
    // Returns `result`, so calls can be chained or the result used directly.
    // Cost: O(first.size() + second.size()).
    static const arg_vector& intersect(const arg_vector& first,
                                       const arg_vector& second,
                                       arg_vector& result);

    // Matches a constant list against ONE side of a role: the subject index
    // when `by_subject` is true, otherwise the object index (see
    // role_intersection for exactly what ends up in `result`). Use it, for
    // example, to find the facts of a role that involve the constants of a
    // concept: pass that concept's vector.
    //
    // Preconditions: `role` is a role_data built by a state (flat args, both
    // indexes sorted); `constants` is a list of constants, sorted
    // ascending and free of duplicates (e.g. a concept vector, or the result
    // of the first intersect()). Nothing is checked. `result` is overwritten
    // (capacity is reused) and must not be `role` or part of it, nor be (part
    // of) `constants`.
    // Returns `result`.
    // Cost: O(constants.size() + index size + number of selected facts),
    // plus one sort of the result's other index.
    static const role_intersection& intersect(const role_data& role,
                                              const arg_vector& constants,
                                              bool by_subject,
                                              role_intersection& result);

private:
    // Validates `json` and fills concepts_ and roles_. May throw; the public
    // JSON constructor catches everything.
    void load_(const nlohmann::json& json);

    // Drops everything (used when construction fails).
    void clear_() noexcept {
        concepts_.clear();
        roles_.clear();
    }

    // concept predicate -> sorted, duplicate-free constants.
    concept_map concepts_;

    // role predicate -> flat facts + subject/object index.
    role_map roles_;
};

} // namespace equinox

#endif // EQUINOX_STATE_HPP
