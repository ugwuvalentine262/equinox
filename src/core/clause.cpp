// clause.cpp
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
//   5. clear_, operator bool and argument_problem_.

#include <clause.hpp>

#include <algorithm>  // std::sort, std::unique, std::lower_bound,
                      // std::binary_search, std::min, std::max
#include <cstddef>    // std::size_t
#include <iomanip>    // std::setw, std::setfill
#include <limits>     // std::numeric_limits
#include <map>        // std::map (scratch containers)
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
// documented order. Each step throws validation_error when a rule is
// broken. If ANYTHING throws (a rule violation, or even std::bad_alloc
// while building the indexes), every member is cleared first so that no
// half-built state can ever be observed, then the exception continues on
// its way to the caller.
clause::clause(const std::map<predicate, std::uint32_t>& predicates,
               const std::set<variable_pair>& inequalities,
               const std::set<variable_pair>& equalities,
               std::uint64_t goal_hash) {
    try {
        // Step 1: atoms are well formed.
        check_predicates_(predicates);

        // Step 2: exactly one atom carries the goal hash.
        check_goal_(predicates, goal_hash);

        // Step 3: constraint variables are valid and occur in the atoms.
        check_constraint_variables_(predicates, inequalities, equalities);

        // Steps 4-6: find equality classes, reject contradictions,
        // substitute representatives, store the inequalities. The result
        // is the list of atoms after substitution.
        const std::vector<predicate> atoms =
            resolve_constraints_(predicates, inequalities, equalities);

        // Step 7: flatten the atoms and build the two index maps.
        build_indexes_(atoms);

        // Only now that everything succeeded is the goal recorded.
        goal_hash_ = goal_hash;
    } catch (...) {
        clear_();
        throw;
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

// ----- Step 3: variables used in constraints ----------------------------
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

// ----- Steps 4-6: equalities, contradictions, substitution --------------
std::vector<clause::predicate> clause::resolve_constraints_(
    const std::map<predicate, std::uint32_t>& predicates,
    const std::set<variable_pair>& inequalities,
    const std::set<variable_pair>& equalities) {
    // All variables, sorted. The position of a variable in this vector is
    // its index in the union-find structure, so the root of a class (the
    // smallest index) is the class's smallest variable value.
    const std::vector<std::uint32_t> variables = collect_variables(predicates);

    // Position of a variable in `variables`. Step 3 guaranteed that every
    // constraint variable is in there, so lower_bound lands exactly on it.
    const auto index_of = [&variables](std::uint32_t variable) {
        return static_cast<std::size_t>(
            std::lower_bound(variables.begin(), variables.end(), variable) -
            variables.begin());
    };

    // ---- Step 4a: merge the equality classes --------------------------
    disjoint_sets classes(variables.size());
    for (const variable_pair& pair : equalities) {
        classes.unite(index_of(pair.var1), index_of(pair.var2));
    }

    // ---- Step 4b: reject contradictions -------------------------------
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

    // ---- Step 5: substitute representatives in the atoms ---------------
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

    // ---- Step 6: store the inequalities --------------------------------
    // Replace both variables of every pair by their representatives, put
    // the smaller one first, and hand the list to the bulk constructor of
    // equinox::set, which sorts and removes duplicates in one go. (Two
    // different input pairs can become the same pair after substitution.)
    // Step 4b guarantees the two representatives differ, so var1 < var2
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

// ----- Step 7: flatten and index ----------------------------------------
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

}  // namespace equinox