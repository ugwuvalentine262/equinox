// =========================================================================
//  thinker/clause.cpp
// =========================================================================
//
//  The DEFINITIONS of equinox::clause::thinker (declared in
//  <thinker/clause.hpp>): the prediction side of a clause.
//
//  What is in this file
//  --------------------
//   1. The small comparison operators (binding, substitution, tuple).
//   2. equinox::clause::thinker::result  (the output table).
//   3. equinox::clause::thinker          (constructor and the two think()).
//   4. In an anonymous namespace, the SEARCH ENGINE used by think():
//      a plain backtracking join of the body atoms against the state.
//
//  How think() is organised
//  ------------------------
//  The clause's private data may only be read by clause::thinker. So
//  think() does the one job that NEEDS that access: it copies what the
//  search needs out of the clause into a plain struct (`problem`: the
//  ordered body atoms, the inequality adjacency, the compiled constraint
//  alternatives, the goal slots, the quality). The search engine
//  (`searcher`) then works on that struct alone and needs no special
//  access. Its output is the set of DISTINCT goal tuples; think() puts
//  them into the result.
//
//  Equalities
//  ----------
//  The thinker never sees equality constraints (x = y). The clause
//  constructor already consumed them: the equal variables were replaced by
//  one representative in the atoms and in the inequalities. So only the
//  INEQUALITIES (clause::inequalities_) and the caller's `constraints`
//  (substitutions) are handled here.
//
//  Complexity (summary; each function repeats its own part below)
//  ----------------------------------------------------------------
//  Notation: A = number of BODY atoms of the clause, k = largest arity,
//  V = number of variables of the clause, P = number of predicates of the
//  clause, n = number of facts of one predicate in the state, N = total
//  number of facts in the state, M = max_prediction, g = arity of the goal
//  atom, I = number of inequality pairs, B = total number of bindings in
//  the `constraints` argument, Q = number of predictions in a result.
//
//   * Setup of one think() call (split atoms, look-ups, constraint
//     compilation, atom ordering):  O(A^2 * k + (A*k + I + B) * log V)
//     time, O(A*k + V + I + B) memory. Negligible next to the search.
//   * Search, WORST CASE: O(N^A) time. It is a conjunctive-query join, which
//     is NP-hard in the size of the query; for a fixed clause it is
//     polynomial in the state, but the exponent is A. IMPORTANT: M bounds
//     the OUTPUT (the number of distinct tuples), NOT the work: a clause
//     that matches a lot but never yields a valid tuple is searched in full.
//   * Search, per node: O(k * log n) to choose the candidate facts (one
//     binary search per bound position, then a walk over the shortest
//     posting list) plus O(k + inequality neighbours + constraint bindings
//     of the variables) to assign and to undo.
//   * Search, TYPICAL case: a nested index join, roughly proportional to the
//     number of partial matches; close to linear in the number of matches
//     for a selective, connected body.
//   * Existential cut: the atoms after `goal_ready` cost one satisfiability
//     check per NEW distinct tuple (and nothing for a tuple already found)
//     instead of a multiplication by their number of solutions.
//   * Search, BEST case: the first M tuples are found early,
//     about O(M * A * k * log n).
//   * Filling the result: O(M * g * log M).
//   * Memory of the whole call: O(V + A*k) for the plan, O(M * g) for the
//     tuples found; the recursion depth is A.
//
//  Encoding reminder (same as everywhere in Equinox)
//  -------------------------------------------------
//      bit 31 set : VARIABLE      (inside a clause)
//      bit 30 set : CONSTANT      (inside a state, a substitution, a tuple)
//      bits 0..29 : the identity / value
//  A tagged constant is never 0, so 0 is used below as "no value yet".
// =========================================================================

#include <thinker/clause.hpp>

#include <algorithm>    // std::partial_sort, std::lexicographical_compare, std::min
#include <charconv>     // std::to_chars (shortest round-trip double text)
#include <cmath>        // std::isfinite
#include <cstddef>      // std::size_t
#include <cstdint>      // std::uint32_t, std::uint64_t
#include <iterator>     // std::distance
#include <limits>       // std::numeric_limits
#include <set>          // std::set      (scratch: distinct tuples found)
#include <stdexcept>    // std::invalid_argument
#include <string>       // std::string, std::to_string
#include <utility>      // std::pair, std::move
#include <vector>       // std::vector

#include <set.hpp>      // equinox::set  (type of state's position_index)

namespace equinox {

// =========================================================================
//  1. Small comparison operators
// =========================================================================

// Complexity of the three operators below: binding O(1); substitution
// O(b) for b bindings; tuple O(g) for g values.
//
// binding: ordered by the VARIABLE only (see the header): a std::set of
// bindings therefore holds at most one constant per variable.
bool clause::thinker::binding::operator<(const binding& other) const noexcept {
    return variable < other.variable;
}

// substitution: lexicographic comparison of the two binding sequences,
// each binding compared by (variable, constant). Deliberately NOT
// binding::operator<, otherwise {x:1} and {x:2} would be "equal" and a
// std::set<substitution> would silently drop one of them.
bool clause::thinker::substitution::operator<(
    const substitution& other) const noexcept {
    return std::lexicographical_compare(
        bindings.begin(), bindings.end(),
        other.bindings.begin(), other.bindings.end(),
        [](const binding& a, const binding& b) {
            if (a.variable != b.variable) {
                return a.variable < b.variable;
            }
            return a.constant < b.constant;
        });
}

// tuple: lexicographic order of the values (needed by std::map/std::set).
bool clause::thinker::result::tuple::operator<(
    const tuple& other) const noexcept {
    return values < other.values;   // std::vector::operator< is lexicographic
}

bool clause::thinker::result::tuple::operator==(
    const tuple& other) const noexcept {
    return values == other.values;
}

// =========================================================================
//  2. result
// =========================================================================

// Complexity of the simple result members: constructor, goal_hash(),
// max_prediction(), avg_prediction_count(), top_count() and
// prediction_count() are O(1); clear() is O(Q * g) (it frees the
// predictions); is_top() is O(g * log T) for T tops.
//
// An empty result for one goal. Nothing is checked here (see the header):
// the rule "max_prediction > 0" is enforced by think().
clause::thinker::result::result(std::uint64_t goal_hash,
                                std::size_t max_prediction) noexcept
    : goal_hash_(goal_hash), max_prediction_(max_prediction) {}

std::uint64_t clause::thinker::result::goal_hash() const noexcept {
    return goal_hash_;
}

std::size_t clause::thinker::result::max_prediction() const noexcept {
    return max_prediction_;
}

// Integer division, rounded down; 0 when there are no sources.
std::size_t clause::thinker::result::avg_prediction_count() const noexcept {
    if (source_count_ == 0) {
        return 0;
    }
    return source_prediction_total_ / source_count_;
}

// Forget predictions, tops and sources. Goal hash and max prediction stay.
void clause::thinker::result::clear() noexcept {
    predictions_.clear();
    tops_.clear();
    top_quality_ = 0.0;
    source_count_ = 0;
    source_prediction_total_ = 0;
}

// Complexity: O(g * log Q) for a result holding Q predictions (one map
// look-up/insert and, at most, one insert into the tops set; the tops are
// replaced in O(T) when the best quality grows, amortised against the
// inserts that created them).
//
// The ONE place that implements the top-tracking rule.
//
// Qualities are always positive, so the quality of a tuple can only GROW
// and the best quality can never decrease. That is why the tops can be
// maintained incrementally, without ever rescanning the map:
//     total >  best : the tops become { this tuple }, best = total
//     total == best : this tuple joins the tops (exact tie, compared by ==)
//     total <  best : nothing changes
void clause::thinker::result::add_(const tuple& key, double quality) {
    double total = quality;

    auto it = predictions_.find(key);
    if (it == predictions_.end()) {
        predictions_.emplace(key, quality);          // new prediction
    } else {
        it->second += quality;                       // known: qualities add
        total = it->second;
    }

    if (total > top_quality_) {
        tops_.clear();
        tops_.insert(key);
        top_quality_ = total;
    } else if (total == top_quality_) {
        tops_.insert(key);                           // no-op if already there
    }
}

// Complexity: O(R * g * log (Q + R)) for `other` holding R predictions and
// this result holding Q (one add_ per prediction of `other`); the self-merge
// adds one copy, O(Q * g). Memory: O(R) extra only for the self-merge copy.
//
// Merge another result into this one (see the header for the rules).
clause::thinker::result& clause::thinker::result::operator+=(
    const result& other) {
    // Different goals cannot be combined: silently do nothing.
    if (other.goal_hash_ != goal_hash_) {
        return *this;
    }

    // Self-merge: iterating `other` while add_() modifies the very same map
    // would be undefined behaviour, so merge a COPY of ourselves instead.
    if (&other == this) {
        const result snapshot(other);
        return *this += snapshot;                    // different object now
    }

    for (const auto& entry : other.predictions_) {
        add_(entry.first, entry.second);
    }

    // Bookkeeping of the average prediction count.
    source_count_ += other.source_count_;
    source_prediction_total_ += other.source_prediction_total_;
    return *this;
}

// A tuple is a top iff it is in the tops set. (tops_ only ever holds tuples
// whose quality equals the current best, so membership IS the definition.)
bool clause::thinker::result::is_top(const tuple& data) const {
    return tops_.find(data) != tops_.end();
}

std::size_t clause::thinker::result::top_count() const noexcept {
    return tops_.size();
}

std::size_t clause::thinker::result::prediction_count() const noexcept {
    return predictions_.size();
}

// Complexity: with Q predictions, m = min(max_count, Q) written and g values
// per tuple: O(Q + m * log Q * g) to select and order the best m
// (std::partial_sort), O(m * g) to validate and write. Memory: O(Q)
// pointers plus the output text.
//
// JSON export: best `max_count` predictions, descending quality, ties in
// ascending tuple order. Returns false (and leaves `out` empty) when the
// selected data cannot be written as the documented JSON.
bool clause::thinker::result::to_json(std::string& out,
                                      std::size_t max_count) const {
    out.clear();

    // ---- 1. select the best predictions ---------------------------------
    using entry = std::pair<const tuple, double>;
    std::vector<const entry*> chosen;
    chosen.reserve(predictions_.size());
    for (const entry& e : predictions_) {
        chosen.push_back(&e);
    }
    const std::size_t n = std::min(max_count, chosen.size());
    std::partial_sort(
        chosen.begin(), chosen.begin() + static_cast<std::ptrdiff_t>(n),
        chosen.end(), [](const entry* a, const entry* b) {
            if (a->second != b->second) {
                return a->second > b->second;       // higher quality first
            }
            return a->first < b->first;             // tie: ascending tuple
        });
    chosen.resize(n);

    // ---- 2. validate what will be written -------------------------------
    for (const entry* e : chosen) {
        const std::vector<std::uint32_t>& v = e->first.values;
        if (v.empty() || v.size() != chosen.front()->first.values.size()) {
            return false;                            // arity inconsistent
        }
        for (std::uint32_t value : v) {
            // must be a tagged constant: bit 30 set, bit 31 clear
            if ((value & state::constant_flag) == 0 ||
                (value & state::variable_flag) != 0) {
                return false;
            }
        }
        if (!std::isfinite(e->second) || !(e->second > 0.0)) {
            return false;                            // not a positive real
        }
    }

    // ---- 3. write the text ----------------------------------------------
    std::string text;
    text += "{\n    \"goal_fnv1a\": ";
    text += std::to_string(goal_hash_);
    text += ",\n    \"predictions\": [";
    if (n == 0) {
        text += "]\n}";
    } else {
        text += "\n";
        for (std::size_t i = 0; i < n; ++i) {
            text += "        {\"score\": ";
            char buffer[64];
            const auto conv =
                std::to_chars(buffer, buffer + sizeof(buffer), chosen[i]->second);
            if (conv.ec != std::errc()) {
                return false;                        // cannot happen (64 bytes)
            }
            text.append(buffer, conv.ptr);
            text += ", \"tuple\": [";
            const auto& values = chosen[i]->first.values;
            for (std::size_t k = 0; k < values.size(); ++k) {
                if (k != 0) {
                    text += ", ";
                }
                text += std::to_string(values[k] & state::max_arg);  // strip flag
            }
            text += "]}";
            if (i + 1 < n) {
                text += ",";
            }
            text += "\n";
        }
        text += "    ]\n}";
    }
    out = std::move(text);
    return true;
}

// =========================================================================
//  4. The search engine (anonymous namespace: private to this file)
// =========================================================================
namespace {

using tuple    = clause::thinker::result::tuple;
using arg_type = std::uint32_t;

// One BODY atom, ready for the search: where its facts are in the state and
// which clause variable sits at each argument position.
struct plan_atom {
    // The facts of this predicate in the state (arity, flat args, and the
    // per-position index sorted by (constant, index)).
    const state::predicate_data* data = nullptr;
    // Local variable id of every argument position (size == data->arity).
    std::vector<std::uint32_t> vars;
};

// Everything the search needs, copied out of the clause. "Local variable
// id" = the position of the variable in clause::variables_ (0..var_count-1);
// it makes per-variable tables plain vectors.
struct problem {
    // Body atoms in the order in which they will be matched.
    std::vector<plan_atom> plan;

    // After the first `goal_ready` atoms of the plan every GOAL variable has
    // a value. The remaining atoms then only have to be PROVEN satisfiable
    // (existential check); we never enumerate their solutions.
    std::size_t goal_ready = 0;

    // Local variable id of each argument of the goal atom, in order.
    std::vector<std::uint32_t> goal_slots;

    std::size_t var_count = 0;

    // ineq_adj[v] : the variables u with the inequality v != u.
    std::vector<std::vector<std::uint32_t>> ineq_adj;

    // Constraint ALTERNATIVES (logical OR); the bindings inside one are
    // ANDed. alt_bind[v] lists (alternative id, required tagged constant)
    // for every alternative that binds variable v. alt_count == 0 means
    // "no restriction at all".
    std::size_t alt_count = 0;
    std::vector<std::vector<std::pair<std::uint32_t, arg_type>>> alt_bind;

    // Max number of DISTINCT goal tuples (> 0).
    std::size_t max_prediction = 1;
};

// The backtracking join.
//
// Complexity: see the summary at the top of the file. In short, WORST CASE
// O(N^A) time (the exponent is the number of body atoms and max_prediction
// does not bound it); per search node O(k * log n) to find the candidates and
// O(k + neighbours + bindings) to assign/undo; O(V + A*k) memory besides the
// tuples found; recursion depth at most A.
//
// State of the search:
//   val_   : current value (tagged constant) of every variable, 0 = none.
//   trail_ : variables assigned so far, in order; used to undo on backtrack.
//   dead_  : per alternative, how many of its bindings are contradicted by
//            the current partial assignment (0 = still alive).
//   alive_ : number of alternatives with dead_ == 0.
class searcher {
public:
    explicit searcher(const problem& p)
        : p_(p),
          val_(p.var_count, 0),
          dead_(p.alt_count, 0),
          alive_(p.alt_count) {
        trail_.reserve(p.var_count);
    }

    // Runs the whole search and returns the distinct goal tuples found (at
    // most max_prediction of them).
    std::set<tuple> run() {
        enumerate_(0);
        return std::move(found_);
    }

private:
    // ---------------------------------------------------------------
    //  Assigning and un-assigning one variable
    // ---------------------------------------------------------------

    // Complexity: O(d_v + b_v), where d_v is the number of inequality
    // neighbours of v and b_v the number of constraint bindings on v.
    //
    // Gives variable v the constant c and checks everything that can be
    // checked now. Returns false when the assignment is impossible.
    // NOTE: when it returns false AFTER having modified the state, the
    // variable is on the trail, so the caller's undo_() restores it.
    bool assign_(std::uint32_t v, arg_type c) {
        // Already has a value: the new one must be the same constant (this
        // is how a variable occurring twice is forced to one value).
        if (val_[v] != 0) {
            return val_[v] == c;
        }
        // Inequalities (x != y): a neighbour that already holds c forbids c.
        for (std::uint32_t u : p_.ineq_adj[v]) {
            if (val_[u] == c) {
                return false;
            }
        }
        // Constraint alternatives: kill every alternative that wants a
        // different constant for v.
        for (const auto& b : p_.alt_bind[v]) {
            if (b.second != c && dead_[b.first]++ == 0) {
                --alive_;
            }
        }
        val_[v] = c;
        trail_.push_back(v);
        // With alternatives present, at least one must survive.
        return p_.alt_count == 0 || alive_ > 0;
    }

    // Complexity: O(b_v), the constraint bindings on v.
    //
    // Reverts the last assignment (exact inverse of assign_'s effects).
    void unassign_(std::uint32_t v) {
        const arg_type c = val_[v];
        for (const auto& b : p_.alt_bind[v]) {
            if (b.second != c && --dead_[b.first] == 0) {
                ++alive_;
            }
        }
        val_[v] = 0;
    }

    // Undoes assignments until the trail has `mark` entries again.
    void undo_(std::size_t mark) {
        while (trail_.size() > mark) {
            const std::uint32_t v = trail_.back();
            trail_.pop_back();
            unassign_(v);
        }
    }

    // ---------------------------------------------------------------
    //  Matching ONE atom
    // ---------------------------------------------------------------

    // Tries the occurrence number `occ` of `atom` (a row of data.args):
    // assigns its constants to the atom's variables, calls `visit` when all
    // went well, then restores the state. Returns true to mean "STOP".
    template <class Visit>
    bool try_row_(const plan_atom& atom, std::size_t occ, Visit& visit) {
        const state::predicate_data& data = *atom.data;
        const arg_type* row = data.args.data() + occ * data.arity;
        const std::size_t mark = trail_.size();

        bool ok = true;
        for (std::size_t p = 0; p < data.arity && ok; ++p) {
            ok = assign_(atom.vars[p], row[p]);
        }
        const bool stop = ok && visit();
        undo_(mark);
        return stop;
    }

    // Complexity (excluding the work done inside `visit`): O(k * log n) to
    // choose the best bound position, then O(c * (k + assign cost)) for the
    // c candidate facts it walks; c is the length of the shortest posting
    // list, or n when no position is bound yet.
    //
    // Calls `visit()` once for every way of matching the d-th plan atom
    // that is consistent with the current assignment. `visit` returns true
    // to stop the whole iteration; so does this function.
    template <class Visit>
    bool for_each_match_(std::size_t d, Visit&& visit) {
        const plan_atom& atom = p_.plan[d];
        const state::predicate_data& data = *atom.data;
        const std::size_t arity = data.arity;

        // Among the argument positions whose variable already has a value,
        // find the one whose posting list (the facts having that constant
        // at that position) is SHORTEST. Those facts are the only
        // candidates; the other positions are verified by assign_().
        using iter = equinox::set<state::indexed_arg>::const_iterator;
        bool have = false;
        iter best_first{}, best_last{};
        std::ptrdiff_t best_size = 0;
        for (std::size_t p = 0; p < arity; ++p) {
            const arg_type c = val_[atom.vars[p]];
            if (c == 0) {
                continue;                            // not bound yet
            }
            const auto& index = data.position_index[p];
            const iter lo = index.lower_bound(state::indexed_arg{c, 0});
            const iter hi = index.upper_bound(
                state::indexed_arg{c, std::numeric_limits<std::uint32_t>::max()});
            const std::ptrdiff_t size = hi - lo;
            if (!have || size < best_size) {
                have = true;
                best_first = lo;
                best_last = hi;
                best_size = size;
            }
        }

        if (have) {
            // The posting list is sorted by (constant, index): occurrences
            // come in ascending order, so the search is deterministic.
            for (iter it = best_first; it != best_last; ++it) {
                // index = occurrence * arity + position
                if (try_row_(atom, it->index / arity, visit)) {
                    return true;
                }
            }
            return false;
        }

        // Nothing bound yet: every fact of the predicate is a candidate.
        const std::size_t occurrences = data.occurrences();
        for (std::size_t occ = 0; occ < occurrences; ++occ) {
            if (try_row_(atom, occ, visit)) {
                return true;
            }
        }
        return false;
    }

    // ---------------------------------------------------------------
    //  The two search phases
    // ---------------------------------------------------------------

    // Complexity: worst case (the atoms d..end have no solution) the full
    // join of those atoms; as soon as one solution exists it stops, so the
    // cost does not grow with the NUMBER of solutions.
    //
    // Phase 2 (existential): is there AT LEAST ONE way of matching the plan
    // atoms d, d+1, ...? Stops at the first success (returns true).
    bool exists_(std::size_t d) {
        if (d == p_.plan.size()) {
            return true;
        }
        return for_each_match_(d, [&]() { return exists_(d + 1); });
    }

    // Complexity: the full join of the first `goal_ready` atoms, plus, for
    // each NEW distinct goal tuple, one exists_() call and O(g * log M) to
    // look the tuple up and store it. Stops after M distinct tuples.
    //
    // Phase 1 (enumeration): matches the first `goal_ready` atoms in every
    // possible way. Returns true when max_prediction was reached (STOP).
    bool enumerate_(std::size_t d) {
        if (d == p_.goal_ready) {
            // All goal variables have values: the prediction is fixed.
            tuple t;
            t.values.reserve(p_.goal_slots.size());
            for (std::uint32_t s : p_.goal_slots) {
                t.values.push_back(val_[s]);
            }
            // Already predicted: the rest of this subtree cannot add a NEW
            // distinct tuple, so skip it.
            if (found_.find(t) != found_.end()) {
                return false;
            }
            // Keep the tuple only if the remaining atoms can be satisfied.
            if (!exists_(d)) {
                return false;
            }
            found_.insert(std::move(t));
            return found_.size() >= p_.max_prediction;
        }
        return for_each_match_(d, [&]() { return enumerate_(d + 1); });
    }

    const problem& p_;
    std::vector<arg_type> val_;
    std::vector<std::uint32_t> trail_;
    std::vector<std::uint32_t> dead_;
    std::size_t alive_;
    std::set<tuple> found_;
};

}  // namespace

// =========================================================================
//  3. thinker
// =========================================================================

// Complexity: O(1).
//
// Keeps a reference to the clause (it must outlive the thinker) and copies
// its goal hash (0 for an invalid clause). clause_ is declared before
// goal_hash_, so it is initialised first.
clause::thinker::thinker(const clause& c) noexcept
    : clause_(c), goal_hash_(c.goal_hash_) {}

// No constraints: forward to the full version with an empty set.
clause::thinker::output clause::thinker::think(
    const input& state, std::size_t max_prediction) const {
    return think(state, std::set<substitution>{}, max_prediction);
}

// Complexity of the full think() (A, k, V, n, N, M, g, I, B as defined at the
// top of this file):
//   time   : setup O(A^2 * k + (A*k + I + B) * log V), then the search,
//            worst case O(N^A) (NP-hard in the clause size, polynomial in
//            the state for a fixed clause; max_prediction bounds the OUTPUT,
//            not the work), typically close to the number of partial matches
//            thanks to the position index, then O(M * g * log M) to fill the
//            result.
//   memory : O(V + A*k) for the plan + O(M * g) for the tuples found.
//   The call is const and keeps no state, so it can run on several threads.
clause::thinker::output clause::thinker::think(
    const input& state, const std::set<substitution>& constraints,
    std::size_t max_prediction) const {
    // ---- 0. argument check, before anything else ------------------------
    if (max_prediction == 0) {
        throw std::invalid_argument(
            "clause::thinker::think: max_prediction must be greater than 0");
    }

    output r(goal_hash_, max_prediction);

    // Every return goes through here: the result is ONE source whose
    // prediction count is what it holds (also when it is empty).
    auto record_source = [&r]() {
        r.source_count_ = 1;
        r.source_prediction_total_ = r.predictions_.size();
    };

    // ---- 1. early exits --------------------------------------------------
    if (!clause_) {                       // invalid clause
        record_source();
        return r;
    }

    const std::size_t var_count = clause_.variables_.size();

    // Split the atoms: the goal atom (exactly one, guaranteed by the clause)
    // and the body atoms (every other one).
    struct raw_atom {
        std::uint64_t type;
        std::uint32_t start;
        std::uint32_t arity;
    };
    std::vector<raw_atom> body;
    std::uint32_t goal_start = 0;
    std::uint32_t goal_arity = 0;
    for (const auto& entry : clause_.predicates_) {
        const clause::predicate_info& info = entry.second;
        if (entry.first == goal_hash_) {
            goal_start = info.starts.front();
            goal_arity = info.arity;
            continue;
        }
        for (std::uint32_t start : info.starts) {
            body.push_back({entry.first, start, info.arity});
        }
    }

    // Local id of a (tagged) clause variable = its position in variables_.
    auto local_id = [this](std::uint32_t variable) {
        return static_cast<std::uint32_t>(std::distance(
            clause_.variables_.begin(), clause_.variables_.search(variable)));
    };

    // The body must exist in the state with the right arity, otherwise no
    // match is possible. Also remember which variables the body contains.
    std::vector<char> in_body(var_count, 0);
    problem pb;
    pb.var_count = var_count;
    pb.max_prediction = max_prediction;
    pb.plan.reserve(body.size());
    // `atoms` keeps the plan atoms in clause order; they are re-ordered next.
    std::vector<plan_atom> atoms;
    atoms.reserve(body.size());
    for (const raw_atom& a : body) {
        const state::predicate_data* data = state.find(a.type);
        if (data == nullptr || data->arity != a.arity ||
            data->occurrences() == 0) {
            record_source();              // a body fact can never be found
            return r;
        }
        plan_atom pa;
        pa.data = data;
        pa.vars.reserve(a.arity);
        for (std::uint32_t k = 0; k < a.arity; ++k) {
            const std::uint32_t id = local_id(clause_.args_[a.start + k]);
            pa.vars.push_back(id);
            in_body[id] = 1;
        }
        atoms.push_back(std::move(pa));
    }

    // Goal variables: each must be given a value by the body. (This also
    // covers a clause without body atoms.)
    pb.goal_slots.reserve(goal_arity);
    std::vector<char> is_goal_var(var_count, 0);
    for (std::uint32_t k = 0; k < goal_arity; ++k) {
        const std::uint32_t id = local_id(clause_.args_[goal_start + k]);
        if (!in_body[id]) {
            record_source();
            return r;
        }
        pb.goal_slots.push_back(id);
        is_goal_var[id] = 1;
    }
    if (atoms.empty()) {                  // no body: nothing can be grounded
        record_source();
        return r;
    }

    // ---- 2. inequalities -> adjacency lists ------------------------------
    pb.ineq_adj.assign(var_count, {});
    for (const variable_pair& pair : clause_.inequalities_) {
        const std::uint32_t a = local_id(pair.var1);
        const std::uint32_t b = local_id(pair.var2);
        pb.ineq_adj[a].push_back(b);
        pb.ineq_adj[b].push_back(a);
    }

    // ---- 3. constraints -> alternatives ----------------------------------
    // Bindings of variables that are not in the clause are ignored. A
    // substitution that keeps no binding accepts every match, which makes
    // the whole constraint set void.
    pb.alt_bind.assign(var_count, {});
    bool accept_all = false;
    std::size_t alt_count = 0;
    for (const substitution& s : constraints) {
        std::vector<std::pair<std::uint32_t, arg_type>> relevant;
        for (const binding& b : s.bindings) {
            if (clause_.variables_.contains(b.variable)) {
                relevant.emplace_back(local_id(b.variable), b.constant);
            }
        }
        if (relevant.empty()) {
            accept_all = true;
            break;
        }
        for (const auto& rb : relevant) {
            pb.alt_bind[rb.first].emplace_back(
                static_cast<std::uint32_t>(alt_count), rb.second);
        }
        ++alt_count;
    }
    if (accept_all) {
        for (auto& list : pb.alt_bind) {
            list.clear();
        }
        alt_count = 0;
    }
    pb.alt_count = alt_count;

    // ---- 4. order the body atoms (greedy, computed once) -----------------
    // Complexity: A rounds, each scanning the unplaced atoms and their
    // arguments: O(A^2 * k) time, O(V) scratch memory.
    // Next atom = the one that (1) shares the most variables with the
    // already bound ones (stay connected), then (2) has the fewest facts in
    // the state (selective), then (3) binds the most still-unbound goal
    // variables (so the existential phase starts early). Ties: clause order.
    std::vector<char> bound(var_count, 0);
    std::vector<char> placed(atoms.size(), 0);
    std::vector<char> seen(var_count, 0);        // scratch: distinct vars
    std::size_t goal_unbound = 0;
    for (std::size_t g = 0; g < var_count; ++g) {
        goal_unbound += is_goal_var[g] ? 1 : 0;
    }
    pb.goal_ready = 0;
    for (std::size_t round = 0; round < atoms.size(); ++round) {
        std::size_t best = atoms.size();
        std::size_t best_shared = 0, best_occ = 0, best_gain = 0;
        for (std::size_t i = 0; i < atoms.size(); ++i) {
            if (placed[i]) {
                continue;
            }
            std::size_t shared = 0, gain = 0;
            std::vector<std::uint32_t> touched;
            for (std::uint32_t v : atoms[i].vars) {
                if (seen[v]) {
                    continue;                    // count each variable once
                }
                seen[v] = 1;
                touched.push_back(v);
                if (bound[v]) {
                    ++shared;
                } else if (is_goal_var[v]) {
                    ++gain;
                }
            }
            for (std::uint32_t v : touched) {
                seen[v] = 0;
            }
            const std::size_t occ = atoms[i].data->occurrences();
            const bool better =
                best == atoms.size() || shared > best_shared ||
                (shared == best_shared &&
                 (occ < best_occ || (occ == best_occ && gain > best_gain)));
            if (better) {
                best = i;
                best_shared = shared;
                best_occ = occ;
                best_gain = gain;
            }
        }
        placed[best] = 1;
        for (std::uint32_t v : atoms[best].vars) {
            if (!bound[v]) {
                bound[v] = 1;
                if (is_goal_var[v]) {
                    --goal_unbound;
                }
            }
        }
        pb.plan.push_back(std::move(atoms[best]));
        if (goal_unbound == 0 && pb.goal_ready == 0) {
            pb.goal_ready = round + 1;           // all goal variables bound
        }
    }

    // ---- 5. search, then fill the result ---------------------------------
    searcher engine(pb);
    const std::set<tuple> found = engine.run();
    for (const tuple& t : found) {
        r.add_(t, clause_.quality_);             // each distinct tuple once
    }
    record_source();
    return r;
}

}  // namespace equinox
