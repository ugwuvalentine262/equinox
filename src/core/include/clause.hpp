// =========================================================================
// clause.hpp
// =========================================================================
//
// The declaration of equinox::clause: a first-order-logic CLAUSE, i.e. a
// conjunction of atoms such as
//
//     father(X, Y) AND mother(Z, W) AND ...
//
// together with a set of INEQUALITY constraints (X != Y) that the variables
// must respect when the clause is later used.
//
// Scope of this file
// ------------------
//  * This header contains DECLARATIONS ONLY: the class layout, the nested
//    types, the data members and the signatures of the member functions.
//    No function bodies are written here. They belong to clause.cpp, which
//    is a later piece of work. Every comment below that describes
//    "what the constructor does" is therefore the SPECIFICATION that
//    clause.cpp must implement.
//  * The two classes that actually USE a clause, `clause::learner`
//    (training) and `clause::thinker` (inference), are only forward
//    declared here. Their definitions live elsewhere.
//
// Vocabulary
// ----------
//  * predicate : a name (stored as a 64-bit FNV-1a hash of that name)
//                plus an ordered list of arguments. The number of
//                arguments is the ARITY of the predicate.
//  * atom      : one predicate applied to its arguments, e.g. father(1, 2).
//                In this file "predicate" (the nested struct) means exactly
//                this: the hash AND the arguments.
//  * argument  : a 32-bit unsigned integer that is split into TWO flag
//                bits and a 30-bit identity:
//                    bit 31 set   -> the argument is a VARIABLE
//                    bit 30 set   -> the argument is a CONSTANT
//                    bits 0..29   -> the identity (only these 30 bits are
//                                    actually used as the number)
//                Exactly one of the two flags is set for a defined
//                argument. If NEITHER is set, the argument is UNDEFINED
//                (and is invalid). Setting BOTH is also invalid.
//  * variable  : an argument with bit 31 SET and bit 30 CLEAR. Its identity
//                (bits 0..29) must not be zero (variables are strictly
//                positive).
//                Example: the variable "1" is stored as 0x80000001.
//  * Predicates in a clause contain ONLY variables. Constants (bit 30) are
//    reserved for other parts of the system (e.g. states) and are
//    therefore REJECTED inside a clause.
//  * quality   : a `double` (called `quality`, or `q` for short) that
//                is attached to the whole clause. It must be a POSITIVE REAL
//                NUMBER: finite and strictly greater than zero. Zero,
//                negative values, NaN and +/- infinity are REJECTED. The
//                clause does not interpret the number; it validates it,
//                stores it, and serializes it together with the rest of the
//                data.
//
// Lifecycle of the constraints
// ----------------------------
//  * Inequality constraints (x != y) are KEPT in the clause.
//  * Equality constraints (x = y) are CONSUMED by the constructor: every
//    variable that is forced to be equal to another is replaced (in the
//    atoms and in the inequalities) by one common representative variable,
//    and then the equality constraints are thrown away. After construction
//    the clause has no memory of them.
//
// Access
// ------
//  * Every data member is PRIVATE. The only code allowed to touch them is
//    the code of the nested classes clause::learner and clause::thinker.
//    (A nested class is a member of the enclosing class, so since C++11 it
//    has the same access rights as any member function of clause. No
//    `friend` declaration is needed, and nothing outside clause can reach
//    the data.)
// =========================================================================

#ifndef EQUINOX_CLAUSE_HPP
#define EQUINOX_CLAUSE_HPP

#include <cstdint>    // std::uint32_t, std::uint64_t
#include <iosfwd>     // std::istream, std::ostream (declarations only)
#include <map>        // std::map   (constructor input: atoms + their age)
#include <set>        // std::set   (constructor input: constraint pairs)
#include <stdexcept>  // std::runtime_error (base of validation_error)
#include <string>     // std::string (error messages)
#include <vector>     // std::vector

#include <map.hpp>    // equinox::map  (sorted-vector map, see map.hpp)
#include <set.hpp>    // equinox::set  (sorted-vector set, see set.hpp)

namespace equinox {

class clause {
public:
    // ===================================================================
    // Nested types that appear in the public interface
    // ===================================================================

    // -------------------------------------------------------------------
    // predicate
    //
    // One ATOM of the clause: a predicate identity plus its arguments.
    // Example: father(1, 2)  ->  { hash("father"), { var(1), var(2) } }
    //
    // It is a plain aggregate (public data members, no constructor), so it
    // can be built with brace initialization:
    //     clause::predicate p{ fnv1a_of_father, { 0x80000001, 0x80000002 } };
    //
    // The size of `vars` is the ARITY of the predicate. An arity of 0 is
    // not allowed inside a clause (the constructor rejects it).
    //
    // operator< and operator== exist so that a predicate can be used as the
    // KEY of the std::map that is passed to the clause constructor.
    // -------------------------------------------------------------------
    struct predicate {
        // The identity of the predicate: the 64-bit FNV-1a hash of its
        // name. Two atoms with the same `type` are occurrences of the same
        // predicate and therefore must have the same arity.
        std::uint64_t type;

        // The arguments, in order. Each one must be a VARIABLE: bit 31
        // set, bit 30 clear (bit 30 marks constants, which are not allowed
        // here) and the identity bits 0..29 not all zero. An argument with
        // neither flag set is undefined and is rejected. The number of
        // elements is the arity.
        std::vector<std::uint32_t> vars;

        // Strict weak ordering required by std::map: compares `type`
        // first, then `vars` lexicographically.
        bool operator<(const predicate& other) const noexcept;

        // Two predicates are equal when `type` and `vars` are both equal.
        bool operator==(const predicate& other) const noexcept;
    };

    // -------------------------------------------------------------------
    // variable_pair
    //
    // A pair of variables used to express a binary constraint between them.
    // The same struct is used for both constraint kinds; WHICH constraint a
    // pair expresses depends on which constructor argument it was passed in:
    //     inequality set : var1 != var2  (must bind to DIFFERENT constants)
    //     equality set   : var1 =  var2  (must bind to the SAME constant)
    //
    // Both fields must be variables (bit 31 set, bit 30 clear, identity
    // bits 0..29 not all zero) and both must occur in at least one atom of the clause.
    //
    // Pairs are UNORDERED: (x, y) and (y, x) express the same constraint.
    // operator< and operator== are written to match: they compare the
    // pair as (smaller field, larger field). Consequently a std::set (or
    // equinox::set) of variable_pair can never hold both (x, y) and
    // (y, x): the second one is seen as a duplicate of the first.
    // -------------------------------------------------------------------
    struct variable_pair {
        std::uint32_t var1;
        std::uint32_t var2;

        // Strict weak ordering needed by std::set / equinox::set. Compares
        // (min(var1, var2), max(var1, var2)) lexicographically, so the
        // order of the two fields does not matter.
        bool operator<(const variable_pair& other) const noexcept;

        // Equal when both pairs hold the same two variables, in either
        // order.
        bool operator==(const variable_pair& other) const noexcept;
    };

    // -------------------------------------------------------------------
    // validation_error
    //
    // The exception used INSIDE the constructor's validation steps to
    // report a broken rule. what() returns the human-readable message that
    // says which rule was broken.
    //
    // The constructor catches it itself: it logs the message to std::clog
    // and leaves the clause empty (see the constructor). It therefore never
    // reaches the caller of the constructor; the caller detects failure
    // with `if (!c)`.
    //
    // Deriving from std::runtime_error means it can also be caught as a
    // std::exception, and the message storage is handled for us.
    // -------------------------------------------------------------------
    struct validation_error : public std::runtime_error {
        // `message` describes the broken rule.
        explicit validation_error(const std::string& message);
    };

    // ===================================================================
    // Forward declarations of the two classes that read the clause
    // ===================================================================
    //
    // These are the ONLY places that may read the private data of a
    // clause. They are declared here (public, so other code can name
    // clause::learner / clause::thinker) and defined elsewhere:
    //     learner : training side (builds / extends clauses).
    //     thinker : inference side (matches clauses against states).
    class learner;
    class thinker;

    // ===================================================================
    // Construction
    // ===================================================================

    // Default constructor: builds an EMPTY clause. An empty clause is
    // INVALID: `static_cast<bool>(c)` is false for it. Useful as a
    // placeholder that is assigned to later.
    clause() = default;

    // Main constructor. Builds a clause from its atoms, its constraints, the
    // hash of its GOAL predicate and its QUALITY, and VALIDATES everything.
    //
    // Parameters
    // ----------
    //  predicates   : the atoms of the clause. The std::map is supplied by
    //                 the learning algorithm. Its KEY is the atom. Its
    //                 VALUE (std::uint32_t) is the age / iteration in
    //                 which that atom was inserted into the clause during
    //                 learning. THE CONSTRUCTOR DOES NOT USE THE VALUE; it
    //                 only reads the keys. (Because it is a map, the same
    //                 atom cannot appear twice.)
    //  inequalities : pairs {x, y} that express x != y. They are KEPT.
    //  equalities   : pairs {x, y} that express x = y. They are used to
    //                 substitute variables and are then DISCARDED.
    //  goal_hash    : the FNV-1a hash (`predicate::type`) of the GOAL
    //                 predicate, i.e. the predicate this clause is a rule
    //                 for. Exactly one atom of the clause must carry it.
    //  quality      : the quality `q` of the clause. It must be a positive
    //                 real number (finite and strictly greater than zero,
    //                 see step 3). It is stored as given and is never
    //                 changed by the clause itself.
    //
    // What the constructor does, in this order
    // ----------------------------------------
    //  1. Atoms: the map must not be empty. Every atom must have arity >= 1
    //     and every argument must be a variable (bit 31 set, bit 30
    //     clear, identity bits 0..29 not all zero). An argument with
    //     neither flag set is undefined; one with the constant flag
    //     (bit 30) is a constant; both are rejected. All atoms with the
    //     same `type` must have the same arity.
    //  2. Goal: exactly ONE atom in the whole clause has `type ==
    //     goal_hash`. Zero or more than one is an error (even if the
    //     several atoms have different variables).
    //  3. Quality: `quality` must be a positive real number, i.e. finite
    //     (not NaN, not +/- infinity) and strictly greater than zero. Zero
    //     and negative values are errors.
    //  4. Constraint variables: every variable of every pair, in BOTH
    //     constraint sets, must be a valid variable (rule of step 1) and
    //     must occur at least once in some atom.
    //  5. Contradictions: the equality pairs are merged into equivalence
    //     classes of variables (x = y and y = z puts x, y and z in one
    //     class: equality is transitive). Then every inequality pair is
    //     checked: if its two variables are in the SAME class, the clause
    //     demands "x != y" and "x = y" at once, which is a contradiction.
    //     This catches
    //         - the direct case:      x != y  together with  x = y
    //         - the transitive case:  x = y, y = z  together with  x != z
    //         - the degenerate case:  x != x   (a variable differs from
    //                                           itself)
    //     Redundant but consistent input is accepted silently:
    //         x = x, or a repeated pair. ((x, y) and (y, x) are the same
    //         pair, see variable_pair, so a set holds only one of them.)
    //  6. Substitution: each equivalence class gets one REPRESENTATIVE
    //     (the smallest variable value of the class). Every occurrence of
    //     a variable in the atoms, and in the inequality pairs, is replaced
    //     by its class representative. The equality constraints are then
    //     dropped. Atoms that become identical after substitution are NOT
    //     merged; each stays in the clause.
    //  7. Inequalities are stored in canonical form: after substitution each
    //     pair is ordered so that var1 < var2, and duplicates collapse
    //     (the storage is a set).
    //  8. Atoms are flattened into the `args_` vector, one after the other,
    //     in the iteration order of the std::map (ascending by predicate
    //     operator<), and the two index maps (`predicates_`, `variables_`)
    //     are built.
    //
    // Only when ALL steps have succeeded are `goal_hash_` and `quality_`
    // recorded.
    //
    // On ANY violation (or any other failure, e.g. std::bad_alloc) the
    // constructor DOES NOT THROW: it clears every member (the quality
    // included), writes the reason to std::clog ("clause: construction
    // failed: <message>") and returns normally. The result is the empty /
    // invalid clause, so the caller checks the outcome with
    //     clause c(atoms, inequalities, equalities, goal, quality);
    //     if (!c) { /* construction failed, reason is on std::clog */ }
    //
    // About hash collisions: the clause only ever sees predicate HASHES,
    // never names, so it cannot tell two different names with the same
    // hash apart (a collision shows up at most as an arity mismatch).
    // Detecting collisions is the job of the code that knows the names
    // (state does it).
    clause(const std::map<predicate, std::uint32_t>& predicates,
           const std::set<variable_pair>& inequalities,
           const std::set<variable_pair>& equalities,
           std::uint64_t goal_hash,
           double quality);

    // Copy and move: member-wise, which is correct because every member is
    // a value type (vectors, equinox maps/sets, integers, a double).
    // equinox::map and equinox::set already provide copy and move
    // operations; a moved-from clause is left with empty containers, i.e.
    // INVALID (its `quality_`, being a plain number, is merely copied and
    // is meaningless once the clause is invalid).
    clause(const clause&) = default;
    clause& operator=(const clause&) = default;
    clause(clause&&) = default;
    clause& operator=(clause&&) = default;

    // ===================================================================
    // Validity test
    // ===================================================================

    // Boolean conversion. Returns false if and only if the clause is empty
    // (its members are empty), which means it is INVALID (default
    // constructed, moved from, or cleared after a failure). Returns true
    // for a successfully constructed clause.
    //
    // `explicit` means it works in `if (c)`, `!c`, `c && ...` but does not
    // silently convert to bool in arithmetic or overload resolution.
    explicit operator bool() const noexcept;

    // ===================================================================
    // Goal
    // ===================================================================

    // The FNV-1a hash of the GOAL predicate: the predicate this clause is
    // a rule for, exactly the `goal_hash` that was given to the constructor
    // (or read back from a serialized record). It is what lets code that
    // handles many clauses (an ensemble, a thinker) tell which goal a clause
    // belongs to without running it.
    //
    // For an INVALID clause (default constructed, failed construction, moved
    // from) it returns 0. Do NOT use `goal_hash() == 0` as a validity test:
    // 0 is also a legal hash value. Test validity with `operator bool`.
    std::uint64_t goal_hash() const noexcept;

    // ===================================================================
    // Serialization
    // ===================================================================
    //
    //  --------------------------------------------------------------------
    //  Binary format, version 2
    //  --------------------------------------------------------------------
    //
    //  The complete record is laid out as:
    //
    //      magic bytes              "EQUINOX-CLAUSE"   (14 bytes, no NUL)
    //      uint8                    writer endianness (endianness enum
    //                               value, see serialization.hpp)
    //      uint32                   format version (2)
    //      uint64                   payload size, in bytes
    //      byte[payload size]       serialized clause payload
    //      byte[32]                 SHA-256 digest of the payload
    //
    //  Every multi-byte field after the endianness byte is written in the
    //  NATIVE byte order of the writer. The endianness byte is checked
    //  BEFORE any of them is interpreted.
    //
    //  The payload holds every data member, in this order (all counts are
    //  uint64, every other integer is as shown):
    //
    //      uint64   goal_hash_
    //      float64  quality_   (the 8 bytes of the IEEE 754 binary64
    //                           value, in native byte order)
    //      uint64   N = args_.size()
    //      uint32   args_[0 .. N-1]
    //      uint64   P = predicates_.size()
    //      P times: uint64 predicate hash
    //               uint32 arity
    //               uint64 K = number of occurrences
    //               uint32 starts[0 .. K-1]
    //      uint64   V = variables_.size()
    //      V times: uint32 variable
    //               uint64 K = number of occurrences
    //               K times: uint64 predicate hash, uint32 index into args_
    //      uint64   Q = inequalities_.size()
    //      Q times: uint32 var1, uint32 var2   (var1 < var2)
    //
    //  Version 2 differs from version 1 only by the `quality_` field. A
    //  version 1 record carries no quality, so it cannot describe a valid
    //  clause any more and is rejected by read() (version mismatch).
    //
    //  The SHA-256 digest detects accidental corruption (truncation, bit
    //  flips). It is NOT a defence against a deliberate attacker, who can
    //  recompute it, so read() ALSO re-validates the decoded data (see
    //  read()).

    // Writes the data members of the clause to the specified output
    // stream, as one record in the format above.
    //
    // Returns true iff the whole record was handed to the stream and the
    // stream is still good afterwards.
    //
    // BINARY STREAMS: the record is raw bytes, so the stream MUST be
    // opened in binary mode (std::ios::binary for std::ofstream /
    // std::fstream). In text mode some platforms (notably Windows)
    // translate '\n' bytes into "\r\n" while writing, which silently
    // corrupts the record. std::ostringstream and std::cout-like streams
    // on POSIX systems are unaffected, but binary mode is still the rule.
    //
    // An EMPTY (invalid) clause is not written: it could never be read
    // back as a valid clause, so write() returns false and writes nothing.
    // The record is first assembled in memory and then sent with a single
    // write call, so a failure while building it never leaves half a
    // record in the stream.
    bool write(std::ostream&) const;

    // Reads the data members from the specified input stream, replacing
    // the current contents of this clause.
    //
    // Returns true iff the operation completed successfully. It fails
    // (returns false) when:
    //   - the stream ends early or the magic bytes differ;
    //   - the record was written with a different byte order than this
    //     machine's (such records are rejected, not byte-swapped);
    //   - the format version is not 2;
    //   - the SHA-256 digest does not match the payload;
    //   - the payload is truncated, has trailing bytes, or any count in it
    //     is impossible;
    //   - the decoded data breaks a clause invariant: a quality that is
    //     not a positive real number (NaN, infinite, zero or negative), an
    //     invalid variable,
    //     atoms that do not tile `args_` exactly, an index that does not
    //     point at its variable, a goal that does not occur exactly once,
    //     an inequality that is not canonical, and so on.
    //
    // On failure this clause is left EMPTY (invalid) and the reason is
    // reported on std::clog. On success the previous contents are
    // replaced. The function never throws: allocation failures and other
    // exceptions are caught and reported as failure.
    //
    // BINARY STREAMS: the stream MUST be opened in binary mode
    // (std::ios::binary for std::ifstream / std::fstream), for the same
    // reason as in write(): text mode can translate line endings and alter
    // the bytes. A record altered that way is rejected by the digest check,
    // but it cannot be recovered.
    //
    // Only the bytes of ONE record are consumed, so several records can
    // follow each other in the same stream. After a FAILED read the
    // position of the stream is unspecified, so a later record in the same
    // stream cannot be located again.
    bool read(std::istream&);

private:
    // ===================================================================
    // Private helper types (used only by the private members below)
    // ===================================================================

    // For one predicate (one `type` hash) present in the clause: how
    // many arguments it has and where each of its occurrences starts.
    struct predicate_info {
        // Number of arguments of the predicate (its arity).
        std::uint32_t arity;

        // For every occurrence (atom) of this predicate: the index in
        // `args_` of that atom's 0th (first) argument. The atom's arguments
        // are args_[start], ..., args_[start + arity - 1].
        std::vector<std::uint32_t> starts;
    };

    // One place where a variable is used: which predicate, and which cell
    // of `args_` holds the variable there.
    struct occurrence {
        // `type` hash of the predicate that contains the variable.
        std::uint64_t predicate_hash;

        // Absolute index into `args_` where the variable appears. (From the
        // index and the predicate's `starts`/`arity` one can recover which
        // atom and which argument position it is.)
        std::uint32_t index;
    };

    // ===================================================================
    // Private helper functions (implementation steps of the constructor)
    // ===================================================================
    //
    // Declared here only so that clause.cpp has a clear structure. Each one
    // throws validation_error on failure. The constructor is the only
    // caller: it catches everything, calls clear_(), logs the message to
    // std::clog and returns (see the constructor description).

    // Step 1: validates the atoms (non-empty, arity >= 1, variables only,
    // consistent arity per `type`).
    void check_predicates_(
        const std::map<predicate, std::uint32_t>& predicates) const;

    // Step 2: checks that exactly one atom has type == goal_hash.
    void check_goal_(const std::map<predicate, std::uint32_t>& predicates,
                     std::uint64_t goal_hash) const;

    // Step 3: checks that `quality` is a positive real number (finite and
    // strictly greater than zero).
    void check_quality_(double quality) const;

    // Step 4: checks that all variables of both constraint sets are valid
    // and occur in at least one atom.
    void check_constraint_variables_(
        const std::map<predicate, std::uint32_t>& predicates,
        const std::set<variable_pair>& inequalities,
        const std::set<variable_pair>& equalities) const;

    // Steps 5-7: finds the equality classes (union-find), rejects
    // contradictions, substitutes representatives and fills `inequalities_`.
    // Returns the atoms with their variables already substituted, in the
    // order they must be flattened.
    std::vector<predicate> resolve_constraints_(
        const std::map<predicate, std::uint32_t>& predicates,
        const std::set<variable_pair>& inequalities,
        const std::set<variable_pair>& equalities);

    // Step 8: flattens the (already substituted) atoms into `args_` and
    // builds `predicates_` and `variables_`.
    void build_indexes_(const std::vector<predicate>& atoms);

    // Classifies one argument. Returns nullptr when `arg` is a valid
    // VARIABLE (bit 31 set, bit 30 clear, identity bits 0..29 not all
    // zero); otherwise returns a short static text saying what is wrong
    // (undefined / constant / both flags / zero identity), ready to be put
    // into a validation_error message.
    static const char* argument_problem_(std::uint32_t arg) noexcept;

    // Classifies a quality value. Returns nullptr when `quality` is a
    // positive real number (finite and strictly greater than zero);
    // otherwise returns a short static text saying what is wrong (NaN /
    // infinite / not positive), ready to be put into a validation_error
    // message or into the reason of a failed read(). Used by both the
    // constructor (check_quality_) and the validation of decoded data.
    static const char* quality_problem_(double quality) noexcept;

    // Serialization helpers (see write() / read() above).
    //
    // encode_ appends the payload bytes (everything between the payload
    // size and the digest) to `payload`.
    void encode_(std::vector<unsigned char>& payload) const;

    // load_ reads and checks one complete record from `in` into *this,
    // which must be empty. On failure it stores the reason in `reason`
    // and returns false; *this may then be half filled (read() discards
    // it).
    bool load_(std::istream& in, std::string& reason);

    // decode_ parses the payload into *this and then validates every
    // clause invariant on the result. Same failure convention as load_.
    bool decode_(const std::vector<unsigned char>& payload,
                 std::string& reason);

    // Resets EVERY member to its empty state (the invalid clause).
    void clear_() noexcept;

    // ===================================================================
    // Constant
    // ===================================================================

    // The "this number is a variable" flag: only bit 31 set
    // (0x80000000). A valid variable has this bit set.
    static constexpr std::uint32_t variable_flag_ = std::uint32_t{1} << 31;

    // The "this number is a constant" flag: only bit 30 set
    // (0x40000000). Constants are not allowed in a clause, so a valid
    // variable must have this bit CLEAR. It is named so the validation
    // code can reject constants (and the "both flags" case) explicitly.
    static constexpr std::uint32_t constant_flag_ = std::uint32_t{1} << 30;

    // Mask of the bits that hold the identity of an argument: bits 0..29
    // (0x3FFFFFFF). A valid variable has a non-zero value here:
    //     (arg & identity_mask_) != 0
    static constexpr std::uint32_t identity_mask_ =
        (std::uint32_t{1} << 30) - 1;

    // ===================================================================
    // Data members (all private; only clause::learner / clause::thinker
    // may read them)
    // ===================================================================

    // The hash (`predicate::type`) of the goal predicate this clause is
    // for. Exactly one atom in `args_` carries it.
    std::uint64_t goal_hash_ = 0;

    // The quality `q` of the clause: a positive real number (finite and
    // strictly greater than zero), supplied to the constructor and never
    // modified afterwards. It is 0.0 in an empty (invalid) clause, which is
    // the one state in which it is NOT positive; a valid clause always
    // holds a positive value here. It is written and read as part of the
    // serialized record, right after `goal_hash_`.
    double quality_ = 0.0;

    // The arguments of ALL atoms, concatenated in atom order. Example:
    //     father(1, 2), mother(8, 4)   ->   args_ = { 1, 2, 8, 4 }
    // (each value actually has bit 31 set and bit 30 clear; shown without
    // the flag for clarity).
    // After construction, equal variables have been replaced by their
    // class representative. An empty `args_` means the clause is invalid.
    std::vector<std::uint32_t> args_;

    // For each predicate hash: its arity and the index in `args_` of the
    // first argument of every occurrence.
    //     father(1, 2), mother(8, 4), father(5, 6):
    //       hash(father) -> { arity 2, starts {0, 4} }
    //       hash(mother) -> { arity 2, starts {2} }
    equinox::map<std::uint64_t, predicate_info> predicates_;

    // For each variable (with its bit 31 set): every place it is used.
    // Each place is (predicate hash, index into `args_`). Lets code find
    // quickly where a variable occurs, e.g. to check that the variable
    // binds to one constant everywhere. Keys are the representatives that
    // remain after equality substitution.
    equinox::map<std::uint32_t, std::vector<occurrence>> variables_;

    // The inequality constraints that were KEPT (x != y), after
    // substitution. Each pair is canonical (var1 < var2) and unique.
    // The equality constraints are NOT stored anywhere: they were consumed
    // by the substitution.
    equinox::set<variable_pair> inequalities_;
};

} // namespace equinox

#endif // EQUINOX_CLAUSE_HPP
