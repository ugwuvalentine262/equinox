// =========================================================================
// clause.cpp
// =========================================================================
//
// Definitions for everything declared in clause.hpp. Read the comments of
// clause.hpp first: they are the specification, this file is the
// implementation of that specification.
//
// Layout of this file
// -------------------
//   1. Small private tools (hex formatting, union-find, variable list).
//   2. Definitions of the small nested types (predicate, variable_pair,
//      validation_error).
//   3. The constructor, which only strings the steps together.
//   4. One function per constructor step (check_*, resolve_*, build_*).
//   5. clear_, operator bool, goal_hash() and argument_problem_.
// =========================================================================

#include <clause.hpp>

#include <picosha2.h>       // picosha2::hash256 (SHA-256)
#include <serialization.hpp>  // equinox::endianness, native_endianness()

#include <algorithm>  // std::sort, std::unique, std::lower_bound,
                      // std::binary_search, std::min, std::max
#include <cmath>      // std::isnan, std::isinf
#include <cstddef>    // std::size_t
#include <cstring>    // std::memcpy, std::memcmp
#include <iomanip>    // std::setw, std::setfill
#include <iostream>   // std::clog
#include <istream>    // std::istream
#include <limits>     // std::numeric_limits
#include <map>        // std::map (scratch containers)
#include <ostream>    // std::ostream
#include <sstream>    // std::ostringstream (building hex text)
#include <string>     // std::string
#include <utility>    // std::move
#include <vector>     // std::vector

namespace equinox {

// =======================================================================
// 1. Private tools (visible only inside this file)
// =======================================================================
namespace {

// Formats a 32-bit value as 0xXXXXXXXX so that error messages can show the
// offending argument exactly as it is stored (flag bits included).
std::string hex32(std::uint32_t value) {
    std::ostringstream out;
    out << "0x" << std::hex << std::uppercase << std::setw(8)
        << std::setfill('0') << value;
    return out.str();
}

// Same for a 64-bit predicate hash.
std::string hex64(std::uint64_t value) {
    std::ostringstream out;
    out << "0x" << std::hex << std::uppercase << std::setw(16)
        << std::setfill('0') << value;
    return out.str();
}

// Formats a double with enough digits (max_digits10) that the printed text
// identifies the exact value. Used in error messages about the quality.
std::string double_text(double value) {
    std::ostringstream out;
    out << std::setprecision(std::numeric_limits<double>::max_digits10)
        << value;
    return out.str();
}

// Returns every distinct argument that occurs in any atom of `predicates`,
// sorted ascending. This is "the set of variables of the clause". A sorted
// vector is used (instead of a set) so membership can be tested with
// binary search and so a variable's position in the vector can serve as
// its index in the union-find structure below.
//
// It assumes the arguments were already validated; it does not look at the
// flag bits.
std::vector<std::uint32_t> collect_variables(
    const std::map<clause::predicate, std::uint32_t>& predicates) {
    std::vector<std::uint32_t> variables;
    for (const auto& entry : predicates) {
        // entry.first is the atom (the map KEY); entry.second is the age
        // and is deliberately ignored.
        variables.insert(variables.end(), entry.first.vars.begin(),
                         entry.first.vars.end());
    }
    std::sort(variables.begin(), variables.end());
    variables.erase(std::unique(variables.begin(), variables.end()),
                    variables.end());
    return variables;
}

// A minimal union-find ("disjoint sets") over the indices 0..n-1.
//
// It answers "are a and b in the same equivalence class?" after a series of
// "a and b are equal" statements, and it handles transitivity for free:
// unite(x, y) then unite(y, z) puts x, y and z in one class.
//
// The root of a class is ALWAYS the smallest index in that class. The
// variables are indexed in ascending numeric order, so the root's variable
// is the smallest variable value of the class. That is exactly the
// representative the specification asks for.
class disjoint_sets {
public:
    explicit disjoint_sets(std::size_t count) : parent_(count) {
        // At the start every element is alone in its own class and is its
        // own root.
        for (std::size_t i = 0; i < count; ++i) {
            parent_[i] = i;
        }
    }

    // Returns the root (smallest index) of the class containing `x`.
    // Uses path compression: every element visited on the way to the root
    // is re-pointed directly at the root, so later calls are faster.
    std::size_t find(std::size_t x) {
        std::size_t root = x;
        while (parent_[root] != root) {
            root = parent_[root];
        }
        while (parent_[x] != root) {
            const std::size_t next = parent_[x];
            parent_[x] = root;
            x = next;
        }
        return root;
    }

    // Merges the classes of `a` and `b`. The root with the SMALLER index
    // becomes the root of the merged class, which keeps the "root is the
    // smallest index" property.
    void unite(std::size_t a, std::size_t b) {
        const std::size_t root_a = find(a);
        const std::size_t root_b = find(b);
        if (root_a == root_b) {
            return;  // already in the same class (e.g. the pair x = x)
        }
        if (root_a < root_b) {
            parent_[root_b] = root_a;
        } else {
            parent_[root_a] = root_b;
        }
    }

private:
    // parent_[i] is the element i points to; a root points to itself.
    std::vector<std::size_t> parent_;
};

// ----- Serialization tools ---------------------------------------------

// The 14 magic bytes that start every record. sizeof() of the string
// literal counts the terminating NUL, which is NOT part of the record,
// hence the "- 1".
constexpr char magic[] = "EQUINOX-CLAUSE";
constexpr std::size_t magic_size = sizeof(magic) - 1;

// The format version written by write() and required by read(). Version 2
// added the `quality_` field to the payload (version 1 had none).
constexpr std::uint32_t format_version = 2;

// The quality is stored as the 8 bytes of an IEEE 754 binary64 value (in
// native byte order, like every other multi-byte field). That is what
// `double` is on every platform this code targets; refuse to compile
// anywhere else instead of writing records that cannot be read back.
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "clause serialization requires an IEEE 754 binary64 double");

// The payload size comes from the file, so it cannot be trusted: a
// corrupt or hostile file could claim 2^60 bytes. Instead of allocating
// that much up front, the payload is read in chunks of at most this many
// bytes, so memory only grows as fast as real data arrives.
constexpr std::size_t max_read_chunk = std::size_t{1} << 20;

// Appends native-endian integers to a byte vector.
class byte_writer {
public:
    explicit byte_writer(std::vector<unsigned char>& out) : out_(out) {}

    void u32(std::uint32_t value) { raw(&value, sizeof value); }
    void u64(std::uint64_t value) { raw(&value, sizeof value); }
    void f64(double value) { raw(&value, sizeof value); }

private:
    // Copies the object representation of an integer (native byte order)
    // to the end of the vector.
    void raw(const void* source, std::size_t count) {
        const unsigned char* bytes =
            static_cast<const unsigned char*>(source);
        out_.insert(out_.end(), bytes, bytes + count);
    }

    std::vector<unsigned char>& out_;
};

// Reads native-endian integers from a byte range, never going past its
// end. Every read returns false (and consumes nothing) if not enough
// bytes are left, so truncated data can never cause an out-of-bounds read.
class byte_reader {
public:
    byte_reader(const unsigned char* data, std::size_t size)
        : data_(data), size_(size), position_(0) {}

    // Number of bytes not yet consumed. Used to reject impossible counts
    // BEFORE allocating memory for them.
    std::size_t remaining() const { return size_ - position_; }

    bool u32(std::uint32_t& value) { return raw(&value, sizeof value); }
    bool u64(std::uint64_t& value) { return raw(&value, sizeof value); }
    bool f64(double& value) { return raw(&value, sizeof value); }

private:
    bool raw(void* destination, std::size_t count) {
        if (remaining() < count) {
            return false;
        }
        std::memcpy(destination, data_ + position_, count);
        position_ += count;
        return true;
    }

    const unsigned char* data_;
    std::size_t size_;
    std::size_t position_;
};

// Reads exactly `count` bytes from the stream. False if the stream ends
// (or fails) first.
bool read_exact(std::istream& in, void* destination, std::size_t count) {
    in.read(static_cast<char*>(destination),
            static_cast<std::streamsize>(count));
    return static_cast<std::size_t>(in.gcount()) == count;
}

}  // namespace

// =======================================================================
// 2. The small nested types
// =======================================================================

// ----- clause::predicate ------------------------------------------------

// Ordering for std::map: by `type` first, then by `vars`. std::vector's
// operator< already compares lexicographically (element by element, and a
// shorter vector that is a prefix of a longer one is smaller), which is
// precisely what is needed.
bool clause::predicate::operator<(const predicate& other) const noexcept {
    if (type != other.type) {
        return type < other.type;
    }
    return vars < other.vars;
}

// Same predicate hash and the same argument list.
bool clause::predicate::operator==(const predicate& other) const noexcept {
    return type == other.type && vars == other.vars;
}

// ----- clause::variable_pair --------------------------------------------

// The pair is unordered, so both pairs are first reduced to the canonical
// (smaller, larger) form and THEN compared lexicographically. That makes
// {x, y} and {y, x} equivalent, and the ordering is still a valid strict
// weak ordering because it is lexicographic order on a derived key.
bool clause::variable_pair::operator<(
    const variable_pair& other) const noexcept {
    const std::uint32_t lo = std::min(var1, var2);
    const std::uint32_t hi = std::max(var1, var2);
    const std::uint32_t other_lo = std::min(other.var1, other.var2);
    const std::uint32_t other_hi = std::max(other.var1, other.var2);
    if (lo != other_lo) {
        return lo < other_lo;
    }
    return hi < other_hi;
}

// Equal when both canonical forms are equal, i.e. the same two variables in
// either order.
bool clause::variable_pair::operator==(
    const variable_pair& other) const noexcept {
    return std::min(var1, var2) == std::min(other.var1, other.var2) &&
           std::max(var1, var2) == std::max(other.var1, other.var2);
}

// ----- clause::validation_error -----------------------------------------

// The base class stores the message and returns it from what().
clause::validation_error::validation_error(const std::string& message)
    : std::runtime_error(message) {}

// =======================================================================
// 3. The constructor
// =======================================================================

// The constructor only runs the steps documented in clause.hpp, in the
// documented order (atoms, goal, quality, constraint variables, equalities
// and contradictions, substitution, inequalities, indexes). Each step throws
// validation_error when a rule is broken. The constructor catches
// EVERYTHING that is thrown (a rule violation, or even std::bad_alloc while
// building the indexes): it clears every member so no half-built state can
// ever be observed, writes the reason to std::clog, and returns normally.
// The result is the empty (invalid) clause, which the caller detects with
// `if (!c)`. No exception ever leaves the constructor.
clause::clause(const std::map<predicate, std::uint32_t>& predicates,
               const std::set<variable_pair>& inequalities,
               const std::set<variable_pair>& equalities,
               std::uint64_t goal_hash,
               double quality) {
    try {
        // Step 1: atoms are well formed.
        check_predicates_(predicates);

        // Step 2: exactly one atom carries the goal hash.
        check_goal_(predicates, goal_hash);

        // Step 3: the quality is a positive real number.
        check_quality_(quality);

        // Step 4: constraint variables are valid and occur in the atoms.
        check_constraint_variables_(predicates, inequalities, equalities);

        // Steps 5-7: find equality classes, reject contradictions,
        // substitute representatives, store the inequalities. The result
        // is the list of atoms after substitution.
        const std::vector<predicate> atoms =
            resolve_constraints_(predicates, inequalities, equalities);

        // Step 8: flatten the atoms and build the two index maps.
        build_indexes_(atoms);

        // Only now that everything succeeded are the goal and the quality
        // recorded.
        goal_hash_ = goal_hash;
        quality_ = quality;
    } catch (const std::exception& error) {
        // validation_error (a std::runtime_error) and std::bad_alloc etc.
        clear_();
        std::clog << "clause: construction failed: " << error.what() << '\n';
    } catch (...) {
        clear_();
        std::clog << "clause: construction failed: unknown error\n";
    }
}

// =======================================================================
// 4. The constructor steps
// =======================================================================

// ----- Step 1: atoms ----------------------------------------------------
void clause::check_predicates_(
    const std::map<predicate, std::uint32_t>& predicates) const {
    // A clause with no atoms would also have an empty `args_`, which is the
    // marker for "invalid", so it cannot be allowed.
    if (predicates.empty()) {
        throw validation_error("clause has no predicates");
    }

    // For every predicate hash seen so far, the arity of the first atom
    // that used it. Used to enforce "same hash => same arity".
    std::map<std::uint64_t, std::size_t> arity_of;

    for (const auto& entry : predicates) {
        const predicate& atom = entry.first;  // the age (entry.second) is
                                              // not used

        // Arity 0 (no arguments) is not a valid atom here.
        if (atom.vars.empty()) {
            throw validation_error("predicate " + hex64(atom.type) +
                                   " has no arguments (arity 0)");
        }

        // Every argument must be a valid variable.
        for (std::size_t position = 0; position < atom.vars.size();
             ++position) {
            const char* problem = argument_problem_(atom.vars[position]);
            if (problem != nullptr) {
                throw validation_error(
                    "predicate " + hex64(atom.type) + ", argument " +
                    std::to_string(position) + " (" +
                    hex32(atom.vars[position]) + "): " + problem);
            }
        }

        // All atoms that share a hash are the same predicate, so they must
        // share an arity. insert() on a std::map does nothing and reports
        // "false" if the key is already there; in that case compare with
        // the stored arity.
        const auto inserted =
            arity_of.insert(std::make_pair(atom.type, atom.vars.size()));
        if (!inserted.second && inserted.first->second != atom.vars.size()) {
            throw validation_error(
                "predicate " + hex64(atom.type) +
                " is used with different arities (" +
                std::to_string(inserted.first->second) + " and " +
                std::to_string(atom.vars.size()) + ")");
        }
    }
}

// ----- Step 2: goal -----------------------------------------------------
void clause::check_goal_(const std::map<predicate, std::uint32_t>& predicates,
                         std::uint64_t goal_hash) const {
    // Count the atoms whose hash equals the goal hash. Atoms with the same
    // hash but different variables are DIFFERENT map keys, so they are
    // counted separately, which is what the rule wants.
    std::size_t count = 0;
    for (const auto& entry : predicates) {
        if (entry.first.type == goal_hash) {
            ++count;
        }
    }
    if (count != 1) {
        throw validation_error(
            "goal predicate " + hex64(goal_hash) +
            " must occur exactly once in the clause, but it occurs " +
            std::to_string(count) + " time(s)");
    }
}

// ----- Step 3: quality --------------------------------------------------
void clause::check_quality_(double quality) const {
    // The quality must be a positive real number. quality_problem_ decides
    // (NaN, infinity, zero and negative values are all rejected); here the
    // text it returns is only wrapped into the exception.
    const char* problem = quality_problem_(quality);
    if (problem != nullptr) {
        throw validation_error("quality " + double_text(quality) + ": " +
                               problem);
    }
}

// ----- Step 4: variables used in constraints ----------------------------
void clause::check_constraint_variables_(
    const std::map<predicate, std::uint32_t>& predicates,
    const std::set<variable_pair>& inequalities,
    const std::set<variable_pair>& equalities) const {
    // Every variable of the clause, sorted, for binary search.
    const std::vector<std::uint32_t> variables = collect_variables(predicates);

    // Checks ONE variable of ONE constraint pair: it must be a valid
    // variable, and it must occur in some atom. `kind` names the
    // constraint set ("inequality" / "equality") for the message.
    const auto check = [&variables](std::uint32_t variable,
                                    const char* kind) {
        const char* problem = argument_problem_(variable);
        if (problem != nullptr) {
            throw validation_error(std::string(kind) + " constraint, " +
                                   hex32(variable) + ": " + problem);
        }
        if (!std::binary_search(variables.begin(), variables.end(),
                                variable)) {
            throw validation_error(std::string(kind) +
                                   " constraint uses variable " +
                                   hex32(variable) +
                                   " which does not occur in any predicate");
        }
    };

    for (const variable_pair& pair : inequalities) {
        check(pair.var1, "inequality");
        check(pair.var2, "inequality");
    }
    for (const variable_pair& pair : equalities) {
        check(pair.var1, "equality");
        check(pair.var2, "equality");
    }
}

// ----- Steps 5-7: equalities, contradictions, substitution --------------
std::vector<clause::predicate> clause::resolve_constraints_(
    const std::map<predicate, std::uint32_t>& predicates,
    const std::set<variable_pair>& inequalities,
    const std::set<variable_pair>& equalities) {
    // All variables, sorted. The position of a variable in this vector is
    // its index in the union-find structure, so the root of a class (the
    // smallest index) is the class's smallest variable value.
    const std::vector<std::uint32_t> variables = collect_variables(predicates);

    // Position of a variable in `variables`. Step 4 guaranteed that every
    // constraint variable is in there, so lower_bound lands exactly on it.
    const auto index_of = [&variables](std::uint32_t variable) {
        return static_cast<std::size_t>(
            std::lower_bound(variables.begin(), variables.end(), variable) -
            variables.begin());
    };

    // ---- Step 5a: merge the equality classes --------------------------
    disjoint_sets classes(variables.size());
    for (const variable_pair& pair : equalities) {
        classes.unite(index_of(pair.var1), index_of(pair.var2));
    }

    // ---- Step 5b: reject contradictions -------------------------------
    // Two variables in the same class are forced to be equal. An
    // inequality between them therefore contradicts the equalities, whether
    // the equality is direct (x = y, x != y), reached through a chain
    // (x = y, y = z, x != z), or trivial (x != x: a variable is always in
    // the same class as itself).
    for (const variable_pair& pair : inequalities) {
        const std::size_t a = classes.find(index_of(pair.var1));
        const std::size_t b = classes.find(index_of(pair.var2));
        if (a == b) {
            if (pair.var1 == pair.var2) {
                throw validation_error("inequality constraint " +
                                       hex32(pair.var1) + " != " +
                                       hex32(pair.var2) +
                                       " is a contradiction: a variable "
                                       "cannot differ from itself");
            }
            throw validation_error(
                "inequality constraint " + hex32(pair.var1) + " != " +
                hex32(pair.var2) +
                " contradicts the equality constraints (the two variables "
                "are forced to be equal, directly or through a chain of "
                "equalities)");
        }
    }

    // The representative of a variable: the smallest variable of its
    // class (the root's variable).
    const auto representative = [&](std::uint32_t variable) {
        return variables[classes.find(index_of(variable))];
    };

    // ---- Step 6: substitute representatives in the atoms ---------------
    // Atoms come out in the map's iteration order, which is the order in
    // which build_indexes_ will lay them into `args_`. The substitution is
    // done on copies: the caller's map is const and stays untouched.
    std::vector<predicate> atoms;
    atoms.reserve(predicates.size());
    for (const auto& entry : predicates) {
        predicate atom = entry.first;
        for (std::uint32_t& variable : atom.vars) {
            variable = representative(variable);
        }
        atoms.push_back(std::move(atom));
    }

    // ---- Step 7: store the inequalities --------------------------------
    // Replace both variables of every pair by their representatives, put
    // the smaller one first, and hand the list to the bulk constructor of
    // equinox::set, which sorts and removes duplicates in one go. (Two
    // different input pairs can become the same pair after substitution.)
    // Step 5b guarantees the two representatives differ, so var1 < var2
    // holds strictly.
    std::vector<variable_pair> kept;
    kept.reserve(inequalities.size());
    for (const variable_pair& pair : inequalities) {
        const std::uint32_t a = representative(pair.var1);
        const std::uint32_t b = representative(pair.var2);
        kept.push_back(variable_pair{std::min(a, b), std::max(a, b)});
    }
    inequalities_ = equinox::set<variable_pair>(std::move(kept));

    // The equality constraints are not stored anywhere: their only effect
    // was the substitution above.
    return atoms;
}

// ----- Step 8: flatten and index ----------------------------------------
void clause::build_indexes_(const std::vector<predicate>& atoms) {
    // Start from a clean slate (inequalities_ was already filled by the
    // previous step and is left alone).
    args_.clear();
    predicates_.clear();
    variables_.clear();

    // Total number of arguments, so `args_` is allocated once. Also used
    // to make sure every index fits in the 32-bit fields of the index
    // structures.
    std::size_t total = 0;
    for (const predicate& atom : atoms) {
        total += atom.vars.size();
    }
    if (total > std::numeric_limits<std::uint32_t>::max()) {
        throw validation_error(
            "clause is too large: its arguments cannot be indexed with "
            "32-bit positions");
    }
    args_.reserve(total);

    // equinox::map has no way to modify a value in place (it hands out
    // const iterators only), so the two indexes are first built in
    // std::map scratch containers, where "append to the entry for this
    // key" is easy, and then copied into the equinox maps.
    std::map<std::uint64_t, predicate_info> by_predicate;
    std::map<std::uint32_t, std::vector<occurrence>> by_variable;

    for (const predicate& atom : atoms) {
        // Index in `args_` where this atom's 0th argument will land.
        const std::uint32_t start = static_cast<std::uint32_t>(args_.size());
        const std::uint32_t arity =
            static_cast<std::uint32_t>(atom.vars.size());

        // Record the occurrence for the predicate. `operator[]` creates a
        // default entry (arity 0, no starts) the first time a hash is seen.
        predicate_info& info = by_predicate[atom.type];
        info.arity = arity;  // identical for every occurrence (checked in
                             // step 1, and substitution does not change
                             // the argument count)
        info.starts.push_back(start);

        // Append the arguments and record where each variable is used.
        for (std::uint32_t position = 0; position < arity; ++position) {
            const std::uint32_t variable = atom.vars[position];
            const std::uint32_t index = start + position;  // into args_
            args_.push_back(variable);
            by_variable[variable].push_back(
                occurrence{atom.type, index});
        }
    }

    // Copy the scratch maps into the equinox maps. std::map iterates in
    // ascending key order, so every insert goes to the END of the sorted
    // vector (no shifting).
    for (const auto& entry : by_predicate) {
        predicates_.insert(entry.first, entry.second);
    }
    for (const auto& entry : by_variable) {
        variables_.insert(entry.first, entry.second);
    }
}

// =======================================================================
// 5. Housekeeping and the validity test
// =======================================================================

// Resets every member to its empty / initial value. After this the clause
// is the invalid (empty) clause. clear() on the containers keeps their
// capacity, which is fine.
void clause::clear_() noexcept {
    goal_hash_ = 0;
    quality_ = 0.0;
    args_.clear();
    predicates_.clear();
    variables_.clear();
    inequalities_.clear();
}

// A successfully built clause always has at least one atom with at least
// one argument, so a non-empty `args_` is exactly "valid".
clause::operator bool() const noexcept {
    return !args_.empty();
}

// Plain getter. `goal_hash_` is only ever set after every construction step
// succeeded (or by a successful read()), and clear_() resets it to 0, so an
// invalid clause reports 0 without any special case here.
std::uint64_t clause::goal_hash() const noexcept {
    return goal_hash_;
}

// Decides whether `arg` is a valid VARIABLE. The layout of an argument is:
//     bit 31 : variable flag      bit 30 : constant flag
//     bits 0..29 : identity
// The checks are ordered from the most specific problem to the least.
const char* clause::argument_problem_(std::uint32_t arg) noexcept {
    const bool is_variable = (arg & variable_flag_) != 0;
    const bool is_constant = (arg & constant_flag_) != 0;

    if (is_variable && is_constant) {
        return "both the variable flag (bit 31) and the constant flag "
               "(bit 30) are set";
    }
    if (is_constant) {
        return "it is a constant (bit 30 set); a clause may only contain "
               "variables";
    }
    if (!is_variable) {
        return "it is undefined (neither the variable flag, bit 31, nor "
               "the constant flag, bit 30, is set)";
    }
    // From here on it is a variable; its identity must not be zero
    // (variables are strictly positive).
    if ((arg & identity_mask_) == 0) {
        return "the variable's identity (bits 0..29) is zero; variables "
               "must be strictly positive";
    }
    return nullptr;  // valid
}

// Decides whether `quality` is a positive real number. The checks are
// ordered so each message names the real problem. NaN must be tested
// first: every comparison with NaN is false, so it would slip through a
// plain `quality <= 0.0` test and be accepted as "positive".
const char* clause::quality_problem_(double quality) noexcept {
    if (std::isnan(quality)) {
        return "it is NaN (not a number); quality must be a positive real "
               "number";
    }
    if (std::isinf(quality)) {
        return "it is infinite; quality must be a finite, positive real "
               "number";
    }
    if (quality <= 0.0) {
        return "it is not positive; quality must be strictly greater than "
               "zero";
    }
    return nullptr;  // valid
}

// =======================================================================
// 6. Serialization
// =======================================================================

// ----- write ------------------------------------------------------------
bool clause::write(std::ostream& out) const {
    // An empty clause is invalid and cannot be read back, so refuse.
    if (!*this) {
        std::clog << "clause::write failed: the clause is empty (invalid)\n";
        return false;
    }

    try {
        // 1. The payload: every data member.
        std::vector<unsigned char> payload;
        encode_(payload);

        // 2. Its SHA-256 digest (32 bytes).
        std::vector<unsigned char> digest(picosha2::k_digest_size);
        picosha2::hash256(payload.begin(), payload.end(), digest.begin(),
                          digest.end());

        // 3. The whole record, assembled in memory so it can be written
        //    with ONE call.
        std::vector<unsigned char> record;
        record.reserve(magic_size + 1 + sizeof(std::uint32_t) +
                       sizeof(std::uint64_t) + payload.size() +
                       digest.size());
        record.insert(record.end(), magic, magic + magic_size);
        record.push_back(static_cast<unsigned char>(native_endianness()));
        byte_writer header(record);
        header.u32(format_version);
        header.u64(static_cast<std::uint64_t>(payload.size()));
        record.insert(record.end(), payload.begin(), payload.end());
        record.insert(record.end(), digest.begin(), digest.end());

        out.write(reinterpret_cast<const char*>(record.data()),
                  static_cast<std::streamsize>(record.size()));
        return out.good();
    } catch (const std::exception& error) {
        std::clog << "clause::write failed: " << error.what() << '\n';
        return false;
    } catch (...) {
        std::clog << "clause::write failed: unknown error\n";
        return false;
    }
}

// ----- read -------------------------------------------------------------
bool clause::read(std::istream& in) {
    // The record is decoded into a separate clause so that *this is only
    // touched when everything succeeded.
    clause loaded;
    std::string reason;
    bool ok = false;

    try {
        ok = loaded.load_(in, reason);
    } catch (const std::exception& error) {
        reason = error.what();  // e.g. std::bad_alloc
        ok = false;
    } catch (...) {
        reason = "unknown error";
        ok = false;
    }

    if (!ok) {
        clear_();
        std::clog << "clause::read failed: " << reason << '\n';
        return false;
    }

    // Defaulted move assignment: cannot throw, so no half-assigned state.
    *this = std::move(loaded);
    return true;
}

// ----- encode_ ----------------------------------------------------------
// Writes the payload described in clause.hpp, member by member. All counts
// are 64-bit; indexes and variables are 32-bit; the quality is the 64-bit
// IEEE 754 value of a double.
void clause::encode_(std::vector<unsigned char>& payload) const {
    byte_writer out(payload);

    out.u64(goal_hash_);
    out.f64(quality_);

    out.u64(args_.size());
    for (const std::uint32_t argument : args_) {
        out.u32(argument);
    }

    out.u64(predicates_.size());
    for (const auto& entry : predicates_) {
        out.u64(entry.first);               // predicate hash
        out.u32(entry.second.arity);        // arity
        out.u64(entry.second.starts.size());
        for (const std::uint32_t start : entry.second.starts) {
            out.u32(start);
        }
    }

    out.u64(variables_.size());
    for (const auto& entry : variables_) {
        out.u32(entry.first);               // the variable
        out.u64(entry.second.size());
        for (const occurrence& where : entry.second) {
            out.u64(where.predicate_hash);
            out.u32(where.index);
        }
    }

    out.u64(inequalities_.size());
    for (const variable_pair& pair : inequalities_) {
        out.u32(pair.var1);
        out.u32(pair.var2);
    }
}

// ----- load_ ------------------------------------------------------------
// Reads and checks the record envelope (magic, endianness, version, size,
// digest) and hands the payload to decode_.
bool clause::load_(std::istream& in, std::string& reason) {
    // ---- Magic ---------------------------------------------------------
    char magic_read[magic_size];
    if (!read_exact(in, magic_read, magic_size)) {
        reason = "stream ended before the magic bytes were read";
        return false;
    }
    if (std::memcmp(magic_read, magic, magic_size) != 0) {
        reason = "magic bytes do not match (not a clause record)";
        return false;
    }

    // ---- Endianness ----------------------------------------------------
    // One byte, so it is safe to read before knowing the byte order. It
    // MUST be checked before the version and size fields are interpreted,
    // because those are multi-byte native-endian values.
    unsigned char marker = 0;
    if (!read_exact(in, &marker, 1)) {
        reason = "stream ended before the endianness marker";
        return false;
    }
    if (marker != static_cast<unsigned char>(native_endianness())) {
        if (marker == static_cast<unsigned char>(endianness::little) ||
            marker == static_cast<unsigned char>(endianness::big)) {
            reason =
                "record was written with a different byte order than this "
                "machine's";
        } else {
            reason = "unknown endianness marker";
        }
        return false;
    }

    // ---- Version and payload size -------------------------------------
    std::uint32_t version = 0;
    if (!read_exact(in, &version, sizeof version)) {
        reason = "stream ended before the format version";
        return false;
    }
    if (version != format_version) {
        reason = "unsupported format version " + std::to_string(version) +
                 " (expected " + std::to_string(format_version) + ")";
        return false;
    }

    std::uint64_t payload_size = 0;
    if (!read_exact(in, &payload_size, sizeof payload_size)) {
        reason = "stream ended before the payload size";
        return false;
    }

    // ---- Payload (chunked, see max_read_chunk) ---------------------------
    std::vector<unsigned char> payload;
    std::uint64_t left = payload_size;
    while (left > 0) {
        const std::size_t chunk =
            left < max_read_chunk ? static_cast<std::size_t>(left)
                                  : max_read_chunk;
        const std::size_t old_size = payload.size();
        payload.resize(old_size + chunk);
        if (!read_exact(in, payload.data() + old_size, chunk)) {
            reason = "stream ended inside the payload";
            return false;
        }
        left -= chunk;
    }

    // ---- Digest --------------------------------------------------------
    std::vector<unsigned char> stored(picosha2::k_digest_size);
    if (!read_exact(in, stored.data(), stored.size())) {
        reason = "stream ended before the SHA-256 digest";
        return false;
    }
    std::vector<unsigned char> computed(picosha2::k_digest_size);
    picosha2::hash256(payload.begin(), payload.end(), computed.begin(),
                      computed.end());
    if (stored != computed) {
        reason = "SHA-256 digest mismatch (the payload is corrupt)";
        return false;
    }

    // ---- Payload contents ----------------------------------------------
    return decode_(payload, reason);
}

// ----- decode_ ----------------------------------------------------------
bool clause::decode_(const std::vector<unsigned char>& payload,
                     std::string& reason) {
    byte_reader in(payload.data(), payload.size());

    // One message for every "ran out of bytes / count too big" situation.
    const auto truncated = [&reason]() {
        reason = "payload is truncated or contains an impossible count";
        return false;
    };

    // ===== Part 1: parse ================================================
    // Every count is compared with the bytes that are LEFT before any
    // memory is reserved, so a lying count can never trigger a huge
    // allocation.

    if (!in.u64(goal_hash_) || !in.f64(quality_)) {
        return truncated();
    }

    // ---- args_ ----------------------------------------------------------
    std::uint64_t count = 0;
    if (!in.u64(count) || count > in.remaining() / sizeof(std::uint32_t)) {
        return truncated();
    }
    args_.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        std::uint32_t argument = 0;
        if (!in.u32(argument)) {
            return truncated();
        }
        args_.push_back(argument);
    }

    // ---- predicates_ ------------------------------------------------------
    // Smallest possible entry: hash (8) + arity (4) + count (8).
    constexpr std::size_t predicate_min_bytes = 8 + 4 + 8;
    if (!in.u64(count) || count > in.remaining() / predicate_min_bytes) {
        return truncated();
    }
    for (std::uint64_t i = 0; i < count; ++i) {
        std::uint64_t hash = 0;
        std::uint64_t starts_count = 0;
        predicate_info info{};
        if (!in.u64(hash) || !in.u32(info.arity) || !in.u64(starts_count) ||
            starts_count > in.remaining() / sizeof(std::uint32_t)) {
            return truncated();
        }
        info.starts.reserve(static_cast<std::size_t>(starts_count));
        for (std::uint64_t j = 0; j < starts_count; ++j) {
            std::uint32_t start = 0;
            if (!in.u32(start)) {
                return truncated();
            }
            info.starts.push_back(start);
        }
        // insert() returns false when the key already exists.
        if (!predicates_.insert(hash, info)) {
            reason = "payload lists the same predicate hash twice";
            return false;
        }
    }

    // ---- variables_ -------------------------------------------------------
    // Smallest possible entry: variable (4) + count (8).
    constexpr std::size_t variable_min_bytes = 4 + 8;
    constexpr std::size_t occurrence_bytes = 8 + 4;
    if (!in.u64(count) || count > in.remaining() / variable_min_bytes) {
        return truncated();
    }
    for (std::uint64_t i = 0; i < count; ++i) {
        std::uint32_t variable = 0;
        std::uint64_t occurrence_count = 0;
        if (!in.u32(variable) || !in.u64(occurrence_count) ||
            occurrence_count > in.remaining() / occurrence_bytes) {
            return truncated();
        }
        std::vector<occurrence> occurrences;
        occurrences.reserve(static_cast<std::size_t>(occurrence_count));
        for (std::uint64_t j = 0; j < occurrence_count; ++j) {
            occurrence where{0, 0};
            if (!in.u64(where.predicate_hash) || !in.u32(where.index)) {
                return truncated();
            }
            occurrences.push_back(where);
        }
        if (!variables_.insert(variable, occurrences)) {
            reason = "payload lists the same variable twice";
            return false;
        }
    }

    // ---- inequalities_ ----------------------------------------------------
    // Each pair is 8 bytes.
    constexpr std::size_t pair_bytes = 4 + 4;
    if (!in.u64(count) || count > in.remaining() / pair_bytes) {
        return truncated();
    }
    std::vector<variable_pair> pairs;
    pairs.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) {
        variable_pair pair{0, 0};
        if (!in.u32(pair.var1) || !in.u32(pair.var2)) {
            return truncated();
        }
        pairs.push_back(pair);
    }

    // Nothing may follow the last field.
    if (in.remaining() != 0) {
        reason = "payload has unexpected trailing bytes";
        return false;
    }

    // ===== Part 2: validate the invariants ==================================
    // The digest only proves the bytes are the ones that were written; a
    // hand-made file can carry a correct digest and still describe an
    // impossible clause. These checks re-establish everything the
    // constructor guarantees.

    // ---- quality_: a positive real number --------------------------------
    // The digest does not protect against a hand-made record, which could
    // carry NaN, infinity, zero or a negative number with a correct digest.
    const char* quality_problem = quality_problem_(quality_);
    if (quality_problem != nullptr) {
        reason = "quality " + double_text(quality_) + ": " + quality_problem;
        return false;
    }

    // ---- args_: non-empty, every entry a valid variable -----------------
    if (args_.empty()) {
        reason = "clause has no arguments";
        return false;
    }
    for (const std::uint32_t argument : args_) {
        const char* problem = argument_problem_(argument);
        if (problem != nullptr) {
            reason = "args_ contains " + hex32(argument) + ": " + problem;
            return false;
        }
    }

    // ---- predicates_: the atoms tile args_ exactly -----------------------
    // `owner[i]` records which predicate hash covers args_[i]; `covered[i]`
    // says whether some atom already covers it. An atom with `arity`
    // arguments starting at `start` covers args_[start .. start+arity-1].
    // Overlap, a range past the end, or an uncovered cell are all errors.
    if (predicates_.empty()) {
        reason = "clause has no predicates";
        return false;
    }
    std::vector<std::uint64_t> owner(args_.size(), 0);
    std::vector<unsigned char> covered(args_.size(), 0);
    for (const auto& entry : predicates_) {
        const std::uint64_t arity = entry.second.arity;
        if (arity == 0 || entry.second.starts.empty()) {
            reason = "predicate " + hex64(entry.first) +
                     " has arity 0 or no occurrences";
            return false;
        }
        for (const std::uint32_t start : entry.second.starts) {
            if (static_cast<std::uint64_t>(start) + arity > args_.size()) {
                reason = "an occurrence of predicate " + hex64(entry.first) +
                         " extends past the end of args_";
                return false;
            }
            for (std::uint64_t k = 0; k < arity; ++k) {
                const std::size_t cell = static_cast<std::size_t>(start + k);
                if (covered[cell] != 0) {
                    reason = "two atoms overlap in args_";
                    return false;
                }
                covered[cell] = 1;
                owner[cell] = entry.first;
            }
        }
    }
    for (const unsigned char flag : covered) {
        if (flag == 0) {
            reason = "some arguments in args_ belong to no atom";
            return false;
        }
    }

    // ---- goal: exactly one atom ------------------------------------------
    const auto goal = predicates_.search(goal_hash_);
    if (goal == predicates_.end() || goal->second.starts.size() != 1) {
        reason = "goal predicate " + hex64(goal_hash_) +
                 " does not occur exactly once";
        return false;
    }

    // ---- variables_: a perfect index of args_ ---------------------------
    // Every cell of args_ must be listed exactly once, under the variable
    // it holds, with the right predicate hash.
    if (variables_.empty()) {
        reason = "clause has no variables";
        return false;
    }
    std::vector<unsigned char> listed(args_.size(), 0);
    std::size_t total = 0;
    for (const auto& entry : variables_) {
        const char* problem = argument_problem_(entry.first);
        if (problem != nullptr) {
            reason = "variable index key " + hex32(entry.first) + ": " +
                     problem;
            return false;
        }
        if (entry.second.empty()) {
            reason = "variable " + hex32(entry.first) + " has no occurrences";
            return false;
        }
        for (const occurrence& where : entry.second) {
            if (where.index >= args_.size() ||
                args_[where.index] != entry.first ||
                owner[where.index] != where.predicate_hash ||
                listed[where.index] != 0) {
                reason = "variable " + hex32(entry.first) +
                         " has an occurrence that does not match args_";
                return false;
            }
            listed[where.index] = 1;
            ++total;
        }
    }
    if (total != args_.size()) {
        reason = "the variable index does not cover every argument";
        return false;
    }

    // ---- inequalities_: canonical, unique, over known variables ---------
    for (const variable_pair& pair : pairs) {
        if (argument_problem_(pair.var1) != nullptr ||
            argument_problem_(pair.var2) != nullptr) {
            reason = "an inequality contains an invalid variable";
            return false;
        }
        if (!(pair.var1 < pair.var2)) {
            reason = "an inequality is not canonical (var1 < var2 required)";
            return false;
        }
        if (!variables_.contains(pair.var1) ||
            !variables_.contains(pair.var2)) {
            reason = "an inequality uses a variable that is not in any atom";
            return false;
        }
    }
    for (std::size_t i = 1; i < pairs.size(); ++i) {
        if (!(pairs[i - 1] < pairs[i])) {
            reason = "inequalities are duplicated or not sorted";
            return false;
        }
    }
    inequalities_ = equinox::set<variable_pair>(std::move(pairs));

    return true;
}

}  // namespace equinox
