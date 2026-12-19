// =========================================================================
//  thinker/boost.hpp
// =========================================================================
//
//  equinox::boost::thinker : the PREDICTION side of a boosted ensemble of
//  clauses.
//
//  The implementation is in thinker/boost.cpp. This header says WHAT the
//  class does and what every function promises; the .cpp says how.
//
// -------------------------------------------------------------------------
//  Where this file lives and why it is called "boost.hpp"
// -------------------------------------------------------------------------
//
//  <boost.hpp> (the model container, one level up in the include directory)
//  forward-declares a nested class
//
//          class boost { ...  class thinker;  ... };
//
//  and this file DEFINES it. The thinker is NESTED inside boost (and not an
//  independent class) because it has to read the private member
//  `boost::ensemble_`, the ordered vector of clauses. A nested class has
//  the same access rights as any member function of the enclosing class, so
//  no `friend` declaration is needed and the model does not have to expose
//  its clauses through a public accessor.
//
//  This file has the same NAME as <boost.hpp> but sits in the `thinker`
//  sub-folder of the include directory (exactly like thinker/clause.hpp
//  next to <clause.hpp>), so it is included as
//
//          #include <thinker/boost.hpp>
//
//  The two headers never clash: they have different include guards (this
//  one is EQUINOX_THINKER_BOOST_HPP) and this file includes <boost.hpp>
//  itself.
//
// -------------------------------------------------------------------------
//  What a boost thinker does, in one paragraph
// -------------------------------------------------------------------------
//
//  A boost is an ORDERED ENSEMBLE of clauses (rules), all of which are
//  meant to predict the same goal predicate. To think with it, the thinker
//  lets EVERY clause think on the same state, with the same constraints and
//  the same max prediction, using clause::thinker, and ADDS the results
//  together with result::operator+=. A goal tuple predicted by several
//  clauses therefore ends up with the SUM of their qualities: the more
//  clauses support a prediction, and the better those clauses are, the
//  higher the prediction's score. The sum is the result of the boost
//  thinker.
//
// -------------------------------------------------------------------------
//  Input, output and the reuse of the clause thinker's types
// -------------------------------------------------------------------------
//
//  The boost thinker has exactly the same interface as clause::thinker:
//
//      input  = equinox::state
//      output = clause::thinker::result      (THE SAME TYPE, not a new one)
//
//  and the same two think() functions, with the same arguments, including
//  the max prediction parameter (default 50). Because the output type is
//  the clause thinker's result, a boost result can be merged with a clause
//  result (or with another boost's result) using the same operator+=, can
//  be exported with the same to_json(), and so on. The `substitution` type
//  used for the constraints is also clause::thinker::substitution.
//
//  Dependencies
//  ------------
//      <boost.hpp>           : the class this file extends.
//      <thinker/clause.hpp>  : clause::thinker, its result and substitution.
//      <state.hpp>           : the input of think().
// =========================================================================
#ifndef EQUINOX_THINKER_BOOST_HPP
#define EQUINOX_THINKER_BOOST_HPP

#include <cstddef>  // std::size_t
#include <cstdint>  // std::uint64_t
#include <initializer_list>  // the deleted think() overload
#include <set>      // std::set : the constraints

#include <boost.hpp>           // equinox::boost (declares boost::thinker)
#include <state.hpp>           // equinox::state (the thinker's input)
#include <thinker/clause.hpp>  // equinox::clause::thinker, ::result, ...

namespace equinox {

// =========================================================================
//  class boost::thinker
// =========================================================================
class boost::thinker {
public:
    // ---------------------------------------------------------------------
    //  Type aliases
    // ---------------------------------------------------------------------
    //
    //  A thinker is a function from an INPUT to an OUTPUT; the aliases name
    //  them so generic code can write `typename T::input` and
    //  `typename T::output` without knowing the concrete thinker. They are
    //  identical to the ones of clause::thinker, on purpose: the two
    //  thinkers are interchangeable wherever only this interface is used.
    using input = equinox::state;
    using output = clause::thinker::result;

    // The type of the constraints taken by the second think(): a set of
    // alternative substitutions (variable -> constant bindings). It is the
    // clause thinker's type, because the constraints are handed to every
    // clause thinker unchanged. See clause::thinker::substitution for the
    // exact meaning.
    using substitution = clause::thinker::substitution;

    // The default MAX PREDICTION: 50. It is the clause thinker's constant,
    // so the two thinkers can never disagree about the default. It is
    // re-declared here only so it can be written boost::thinker::
    // default_max_prediction and so it is visible to the default arguments
    // of the think() functions below.
    static constexpr std::size_t default_max_prediction =
        clause::thinker::default_max_prediction;

    // ---------------------------------------------------------------------
    //  Construction
    // ---------------------------------------------------------------------

    // Makes a thinker for `model` that predicts the goal predicate whose
    // FNV-1a hash is `goal_hash` (the hash of the predicate NAME, see
    // clause::predicate::type).
    //
    // `goal_hash` is stored in the thinker (member `goal_hash_`) and
    // initializes every result think() returns. It is given by the caller
    // because a model does not record which goal it predicts: it is only a
    // list of clauses. The goal is what decides which clauses count:
    // clauses of the model whose goal differs are ignored (see think()).
    // Because the hash is known up front, the result is correct even when
    // there is nothing to predict (empty model, no matching clause): it is
    // an empty result for THIS goal, never for a placeholder goal.
    //
    // The thinker does NOT copy the model: it keeps a CONST REFERENCE to
    // it, so `model` must stay alive, and must not be modified (for
    // instance by read()), for as long as this thinker is used. A model is
    // not modified by thinking.
    //
    // `explicit` so a model is never silently converted to a thinker.
    explicit thinker(const boost& model, std::uint64_t goal_hash) noexcept;

    // A thinker built from a TEMPORARY model would keep a reference to an
    // object that is destroyed at the end of the statement, i.e. a dangling
    // reference. This overload accepts temporaries only to DELETE them, so
    // the mistake `thinker t(boost{}, hash);` does not compile.
    thinker(const boost&&, std::uint64_t) = delete;

    // Copying a thinker is fine (the copy refers to the same model).
    // Assigning one is not possible, because a reference member cannot be
    // re-seated; the compiler removes the assignment operators by itself.
    // The thinker holds no other state: the max prediction is a parameter
    // of think(), not a member.
    thinker(const thinker&) = default;

    // ---------------------------------------------------------------------
    //  Thinking
    // ---------------------------------------------------------------------

    // Predicts with NO constraints. Equivalent to
    //          think(state, std::set<substitution>{}, max_prediction);
    // (it simply calls the function below with an empty set).
    //
    // `max_prediction`: the MAX PREDICTION of this call, see the function
    // below. Default 50.
    //
    // About the second argument: write `think(s, 5)` for a limit, or pass a
    // typed set (`think(s, std::set<substitution>{})`) for constraints. The
    // call `think(s, {})` is ILLEGAL (it does not compile), see the deleted
    // overload right below.
    output think(const input& state,
                 std::size_t max_prediction = default_max_prediction) const;

    // DELETED ON PURPOSE: never called; it only turns `think(state, {})`
    // into a COMPILE ERROR. An empty `{}` would otherwise silently pick the
    // max_prediction overload with the value 0 instead of meaning "no
    // constraints". A braced list that can initialize a std::initializer_list
    // parameter is ranked better by C++, so `{}` selects this deleted
    // overload. The element type std::nullptr_t keeps unrelated calls such
    // as `think(s, {20})` working. `think(s, {}, 20)` (three arguments) is
    // unaffected. Same trick and same reasoning as in clause::thinker.
    output think(const input& state,
                 std::initializer_list<std::nullptr_t>) const = delete;

    // Predicts with CONSTRAINTS on the values of the variables.
    //
    // PARAMETERS
    //   state          : the facts to match the clauses against.
    //   constraints    : alternative substitutions restricting the values of
    //                    the variables. The SAME set is given to every
    //                    clause; each clause applies it to the variables it
    //                    has (see clause::thinker::think(), step 4). An empty
    //                    set imposes nothing.
    //   max_prediction : the MAX PREDICTION: the maximum number of DISTINCT
    //                    goal tuples that EACH CLAUSE may generate. Default
    //                    50. It must be GREATER THAN 0; with 0 the function
    //                    throws std::invalid_argument before doing anything.
    //
    //                    IMPORTANT: the limit is PER CLAUSE, not for the
    //                    whole result. The value is simply passed on to every
    //                    clause thinker. The merged result may hold up to
    //                    (number of clauses) x max_prediction distinct
    //                    predictions, because different clauses may predict
    //                    different tuples.
    //
    // THE ALGORITHM
    //
    //  1. CHECK THE ARGUMENT. max_prediction == 0 -> std::invalid_argument.
    //     (Checked first, so that the answer does not depend on the content
    //     of the model: an empty model rejects 0 as well.)
    //
    //  2. START FROM AN EMPTY RESULT for the thinker's goal:
    //          result(goal_hash_, max_prediction)
    //     with no predictions and no sources. This is the accumulator the
    //     clause results are added to, and it is the answer as it stands if
    //     no clause contributes.
    //
    //  3. VISIT THE CLAUSES IN ENSEMBLE ORDER (the order of the model). A
    //     clause is SKIPPED, without being evaluated, when
    //       - it is INVALID (it failed to construct, tested with
    //         `if (!clause)`): it can predict nothing; or
    //       - its goal hash (clause::goal_hash()) differs from the
    //         thinker's goal hash: it is a rule for another predicate, so
    //         its predictions could never belong to this answer.
    //
    //  4. LET EACH VALID CLAUSE THINK. For each one the function runs
    //          clause::thinker(c).think(state, constraints, max_prediction)
    //     which returns that clause's result (its predictions, each with the
    //     clause's quality, and the max prediction recorded).
    //
    //  5. SUM THE RESULTS. Every clause result is added to the accumulator
    //     with `+=`.
    //       - Clauses of another goal were already skipped in step 3. As a
    //         second line of defence, `+=` also ignores a result about a
    //         DIFFERENT goal than the thinker's (that is the rule of
    //         result::operator+=), so a clause that predicts another
    //         predicate can never pollute the answer; it is simply not
    //         counted.
    //       - Qualities of a tuple predicted by several clauses are ADDED;
    //         the tops (the highest-scoring tuples) are kept up to date by
    //         `+=`.
    //
    //  6. RETURN THE ACCUMULATED RESULT. Its bookkeeping reads as follows:
    //       - goal_hash()                : the thinker's goal hash;
    //       - max_prediction()           : the max_prediction argument;
    //       - avg_prediction_count()     : the average number of
    //                                      predictions per contributing
    //                                      clause, as a whole number
    //                                      (integer division, fraction
    //                                      dropped). Each clause counts as
    //                                      one source; a clause that
    //                                      predicted nothing counts as a
    //                                      source with 0 predictions;
    //                                      skipped clauses do not
    //                                      count. It is 0 when no clause
    //                                      contributed.
    //
    //     When the model is empty, or no valid clause has the thinker's
    //     goal, the result is an EMPTY result: the thinker's goal hash, the
    //     given max prediction, no predictions, no sources.
    //
    // DETERMINISM: the clauses are visited in a fixed order and the
    // additions are done in that order, so the same model, state,
    // constraints and max_prediction always give exactly the same result,
    // including the last bit of every sum (floating-point addition is not
    // associative, which is why the order is fixed rather than free).
    //
    // The thinker keeps no state between calls, so think() is const and may
    // be called repeatedly (and, as long as the model and the state are not
    // modified meanwhile, from several threads).
    //
    // May throw std::invalid_argument (max_prediction == 0) and
    // std::bad_alloc, like any operation that allocates. Nothing is
    // modified when it throws: the result is local to the call.
    output think(const input& state,
                 const std::set<substitution>& constraints,
                 std::size_t max_prediction = default_max_prediction) const;

private:
    // The model this thinker predicts with. A REFERENCE, not a copy (see
    // the constructor). Its private member `ensemble_` is readable from
    // this class because thinker is nested in boost.
    const boost& model_;

    // The FNV-1a hash of the goal predicate this thinker predicts, given to
    // the constructor. It is the first argument of the accumulator result
    // that think() creates, so results are initialized from the thinker,
    // not from a literal.
    std::uint64_t goal_hash_;
};

} // namespace equinox

#endif // EQUINOX_THINKER_BOOST_HPP
