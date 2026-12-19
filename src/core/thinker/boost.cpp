// =========================================================================
//  thinker/boost.cpp
// =========================================================================
//
//  Implementation of equinox::boost::thinker. The specification (what each
//  function promises, and why) is the comments in thinker/boost.hpp; the
//  comments here explain HOW the code keeps those promises.
//
//  The whole class is small, because it has one job: run the clause thinker
//  on every clause of the model and add the results together. All the real
//  work (matching a clause against a state, building predictions, keeping
//  the tops, computing the average prediction count) lives in
//  clause::thinker and clause::thinker::result.
//
//  Layout of this file
//  -------------------
//      1. includes
//      2. the constructor
//      3. think() without constraints
//      4. think() with constraints (the real work)
// =========================================================================

#include <thinker/boost.hpp>

#include <cstdint>    // std::uint64_t
#include <set>        // std::set
#include <stdexcept>  // std::invalid_argument

namespace equinox {

// =========================================================================
//  2. The constructor
// =========================================================================

// Stores the reference and the goal hash, nothing else. `noexcept` because
// binding a reference and copying a number cannot fail. The model must
// outlive the thinker (see the header); there is nothing to check here, a
// reference is never null, and every 64-bit number is a possible hash.
boost::thinker::thinker(const boost& model, std::uint64_t goal_hash) noexcept
    : model_(model), goal_hash_(goal_hash) {}

// =========================================================================
//  3. think() without constraints
// =========================================================================

// "No constraints" is exactly "an empty set of constraints" (an empty set
// imposes nothing, see clause::thinker::think()), so this function only
// forwards to the full version. Keeping a single implementation guarantees
// that the two functions can never behave differently.
//
// `max_prediction` is passed on untouched; its validation (it must be
// greater than 0) is done once, by the full version.
boost::thinker::output boost::thinker::think(
    const input& state,
    std::size_t max_prediction) const {
    return think(state, std::set<substitution>{}, max_prediction);
}

// =========================================================================
//  4. think() with constraints
// =========================================================================

boost::thinker::output boost::thinker::think(
    const input& state,
    const std::set<substitution>& constraints,
    std::size_t max_prediction) const {

    // ---- Step 1: check the argument --------------------------------------
    //
    // The max prediction is the number of predictions a clause may
    // generate; it has to be at least 1. It is checked BEFORE the clauses
    // are looked at, so that the outcome never depends on what the model
    // contains: an empty model must reject 0 exactly like a full one,
    // instead of quietly returning an empty result for a mistaken call.
    //
    // (clause::thinker::think() has the same rule, but it would never run
    // for an empty model, which is why the check is repeated here.)
    if (max_prediction == 0) {
        throw std::invalid_argument(
            "boost::thinker::think: max_prediction must be greater than 0");
    }

    // ---- Step 2: the accumulated result -----------------------------------
    //
    // `merged` starts as an EMPTY result for the thinker's goal (the hash
    // given to the constructor) and the requested max prediction, with no
    // predictions and no sources. This is also the answer when no clause
    // contributes (empty model, only invalid clauses, or no clause with this
    // goal): "nothing predicted" for the right goal, and an average
    // prediction count of 0.
    //
    // Because the result has the thinker's goal hash from the start, every
    // clause result is simply ADDED. Nothing has to be seeded or replaced.
    output merged(goal_hash_, max_prediction);

    // ---- Steps 3 to 5: let every valid clause think, sum the results ------
    //
    // `ensemble_` is private to boost, but this class is nested in boost,
    // so it can read it. The clauses are visited in the model's order, which
    // fixes the order of the additions and therefore makes the result
    // reproducible down to the last bit of floating-point rounding.
    for (const clause& c : model_.ensemble_) {
        // An invalid clause (failed construction, empty) can predict
        // nothing. Its goal hash is 0, which would be mistaken for a goal;
        // skipping it keeps it out of the sum and out of the average.
        if (!c) {
            continue;
        }

        // A clause that is a rule for ANOTHER predicate than this thinker's
        // goal can never contribute: its predictions would be about a
        // different goal, and the sum would ignore them anyway. Comparing
        // the two hashes is cheap, whereas evaluating the clause means
        // matching its body against the whole state, so such a clause is
        // skipped BEFORE it is evaluated. It is therefore not counted in
        // the average prediction count either.
        if (c.goal_hash() != goal_hash_) {
            continue;
        }

        // A clause thinker is just a reference to the clause plus its goal
        // hash, so making one per clause is free. It is const because
        // thinking does not change it.
        const clause::thinker clause_thinker(c);

        // The clause does the actual work: match its body against the
        // state, apply the constraints and its own inequalities, and return
        // its predictions, each with the clause's quality, stopping at
        // `max_prediction` distinct predictions. The same constraints and
        // the same limit go to every clause.
        const output result =
            clause_thinker.think(state, constraints, max_prediction);

        // Add it. operator+= does everything needed:
        //   - a tuple already in `merged` gets the qualities ADDED;
        //   - a new tuple is inserted;
        //   - the set of tops is updated on the fly;
        //   - the source count and the prediction total grow, so the
        //     average prediction count stays correct;
        //   - a result about a DIFFERENT goal hash than the thinker's is
        //     ignored. This cannot happen after the check above; it is
        //     kept as a second line of defence, by the rule of
        //     operator+=, so a clause of another goal could never corrupt
        //     the answer (nor be counted in the average).
        merged += result;
    }

    // ---- Step 5: return the sum ------------------------------------------
    //
    // Returning a local by value: the compiler moves (or elides) it, no
    // copy of the prediction map is made.
    return merged;
}

} // namespace equinox
