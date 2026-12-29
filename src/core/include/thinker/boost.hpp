// =========================================================================
//  thinker/boost.hpp
// =========================================================================
//
//  equinox::thinker::boost : the PREDICTION side of a boosted ensemble of
//  trees.
//
//  The implementation is in thinker/boost.cpp. This header says WHAT the
//  class does and what every function promises; the .cpp says how.
//
// -------------------------------------------------------------------------
//  Where this file lives and why it is called "boost.hpp"
// -------------------------------------------------------------------------
//
//  <boost.hpp> declares the MODEL, equinox::boost. This file declares its
//  thinker, equinox::thinker::boost, a class in the namespace
//  equinox::thinker (next to equinox::thinker::tree).
//
//  The thinker has to read the private member `ensemble_` of the model, the
//  ordered vector of trees. So the model must name it as a FRIEND, in the
//  same way equinox::tree does for its thinker. <boost.hpp> needs:
//
//          namespace equinox {
//              namespace thinker { class boost; }   // declaration only
//              namespace learner { class boost; }   // declaration only
//              class boost {
//                  ...
//                  friend class thinker::boost;
//                  friend class learner::boost;
//              };
//          }
//
//  The model then does not have to expose its trees through a public
//  accessor.
//
//  This file has the same NAME as <boost.hpp> but sits in the `thinker`
//  sub-folder of the include directory (exactly like thinker/tree.hpp
//  next to <tree.hpp>), so it is included as
//
//          #include <thinker/boost.hpp>
//
//  The two headers never clash: they have different include guards (this
//  one is EQUINOX_THINKER_BOOST_HPP) and this file includes <boost.hpp>
//  itself.
//
// -------------------------------------------------------------------------
//  Two different classes are called "boost"
// -------------------------------------------------------------------------
//
//      equinox::boost            the MODEL (the ensemble of trees).
//      equinox::thinker::boost   the THINKER defined here.
//
//  Inside the thinker, the bare word `boost` means the THINKER ITSELF. The
//  model is therefore always written in full: equinox::boost. The same goes
//  for trees: inside namespace equinox::thinker, `tree` means the tree
//  thinker, and the model tree is equinox::tree.
//
// -------------------------------------------------------------------------
//  What a boost thinker does, in one paragraph
// -------------------------------------------------------------------------
//
//  A boost is an ORDERED ENSEMBLE of trees, all of which are meant to
//  predict the same goal. To think with it, the thinker lets EVERY tree of
//  its goal think on the same state, with the same settings (filters,
//  max tree prediction and goal id), using equinox::thinker::tree, and MERGES the results with
//  result::operator+=. The merged result is the result of the boost thinker.
//
// -------------------------------------------------------------------------
//  What the numbers mean
// -------------------------------------------------------------------------
//
//  A quality is a SCORE in the range 0 to 1. It is NOT a probability: it
//  says how good one prediction is rated compared with another, and nothing
//  about how often it is right. Scores of different tuples need not add up
//  to 1.
//
//  For every tuple a result keeps
//
//      votes       how many times the tuple was added,
//      score       the SUM of the scores of those additions,
//      TRUE SCORE  score / votes, the AVERAGE of the additions.
//
//  Ranking (the tops, the JSON export) uses the TRUE SCORE. An average of
//  numbers in 0..1 is again in 0..1, however many trees there are.
//
//  Note what follows from averaging: agreement between trees does not raise
//  a tuple's true score. One tree giving 0.9 ranks a tuple above another
//  tuple that many trees give 0.8. The number of additions is still
//  available as `votes`.
//
// -------------------------------------------------------------------------
//  Input, output and the reuse of the tree thinker's types
// -------------------------------------------------------------------------
//
//  The boost thinker has the same think() interface as the tree thinker:
//
//      input  = equinox::state
//      output = equinox::thinker::tree::result   (THE SAME TYPE, not a new one)
//
//  with one think() function that receives only the state. Its settings are
//  thinker::boost::hyperparams, given
//  to the constructor and held by const reference. Because the output type is the tree thinker's result,
//  a boost result can be merged with a tree result (or with another boost's
//  result) using the same operator+=, can be exported with the same
//  to_json(), and so on.
//
//  Dependencies
//  ------------
//      <boost.hpp>           : the model, equinox::boost.
//      <thinker/tree.hpp>    : the tree thinker, its result and hyperparams.
//      <state.hpp>           : the input of think().
// =========================================================================
#ifndef EQUINOX_THINKER_BOOST_HPP
#define EQUINOX_THINKER_BOOST_HPP

#include <cstddef>           // std::size_t
#include <cstdint>           // std::uint32_t
#include <stdexcept>         // std::runtime_error

#include <nlohmann/json.hpp> // nlohmann::json

#include <boost.hpp>         // equinox::boost (the model)
#include <state.hpp>         // equinox::state (the thinker's input)
#include <thinker/tree.hpp>  // equinox::thinker::tree and its nested types

namespace equinox::thinker {

// =========================================================================
//  class boost (the boost thinker)
// =========================================================================
class boost {
public:
    // ---------------------------------------------------------------------
    //  Type aliases
    // ---------------------------------------------------------------------
    //
    //  A thinker is a function from an INPUT to an OUTPUT; the aliases name
    //  them so generic code can write `typename T::input` and
    //  `typename T::output` without knowing the concrete thinker. They are
    //  identical to the tree thinker's, on purpose: the two thinkers are
    //  interchangeable wherever only this interface is used.
    using input = equinox::state;
    using output = equinox::thinker::tree::result;

    // The settings of a boost thinker, loadable from JSON.
    //
    // It INHERITS thinker::tree::hyperparams, so think() hands this very
    // object to every tree thinker (no copy is made). Inherited members:
    //   filters             : which predicted tuples are accepted.
    //                         Default {{}}, which accepts everything.
    //   max_tree_prediction : the limit of EACH TREE, not of the whole
    //                         result. 0 gives no predictions. load() refuses
    //                         more than limits::max_tree_prediction; code
    //                         that sets it directly is NOT checked.
    //   goal_id             : the goal to predict. A model does not record
    //                         it, so it decides which trees count.
    // Added here:
    //   max_total_prediction: the max_export_prediction of the result, i.e.
    //                         the most predictions to_json() writes.
    struct hyperparams : equinox::thinker::tree::hyperparams {
        // The tree hyperparams base has a protected default constructor.
        // Re-expose default construction publicly so callers can create
        // thinker::boost::hyperparams directly; inherited leaf settings and
        // this type's own members then take their declared defaults.
        hyperparams() = default;

        // The inherited defaults (max_tree_prediction and goal_id) plus the
        // default of the setting added here. The inherited numbers are
        // written only in thinker::tree::hyperparams::defaults and must not
        // be repeated.
        struct defaults : equinox::thinker::tree::hyperparams::defaults {
            // The most predictions of the whole boost result that are
            // written to JSON.
            static constexpr std::size_t max_total_prediction = 50;
        };

        // The largest values load() accepts, for members that have a limit
        // smaller than their type allows.
        struct limits {
            // The most predictions per tree: 10000 (itself allowed). This is
            // the ONE place the number is written. It is needed because a
            // result allocates a histogram of (max_tree_prediction + 1)
            // entries, so a huge value from a client would exhaust memory.
            static constexpr std::size_t max_tree_prediction = 10000;
        };

        // The most predictions of the whole boost result to export. think()
        // passes it to the result constructor as `max_export_prediction`. It only limits
        // to_json(): the result still holds every prediction and its
        // total_prediction_count counts them all. 0 is legal and writes an
        // empty "predictions" list.
        std::size_t max_total_prediction = defaults::max_total_prediction;

        // -----------------------------------------------------------------
        //  Loading from JSON
        // -----------------------------------------------------------------

        // A JSON document that breaks one of the rules of load(). what()
        // says which rule, where in the document (for example
        // "filters[1].bindings[0].index") and what was wrong with it.
        struct validation_error : std::runtime_error {
            using std::runtime_error::runtime_error;
        };

        // Loads these hyperparams from `document`. Returns true if and only
        // if the whole document was valid and has been loaded.
        //
        // THE FORMAT:
        //     {
        //         "filters": [
        //             {"bindings": [{"index": 0, "constant": 5}],
        //              "reject": false}
        //         ],
        //         "max_tree_prediction": 50,
        //         "max_total_prediction": 50,
        //         "goal_id": 7
        //     }
        //
        // VALIDATION. Implement each check by throwing validation_error:
        //   * The document is an object. Its only keys are "filters",
        //     "max_tree_prediction", "max_total_prediction" and "goal_id".
        //     Each is OPTIONAL: a missing one gets its default value, NOT
        //     the current value.
        //   * "filters" is an array of AT LEAST ONE pattern. A missing
        //     "filters" gives {{}}.
        //   * A pattern is an object with "bindings" (required, an array,
        //     may be empty) and "reject" (optional boolean, default false),
        //     and no other keys.
        //   * A binding is an object with exactly "index" and "constant",
        //     both required integers from 0 to 2^32 - 1.
        //   * No "index" appears twice in one pattern (std::set would
        //     silently drop the second binding).
        //   * "max_tree_prediction" is an integer from 0 to
        //     limits::max_tree_prediction (10000). A larger value is NOT
        //     clamped: it throws validation_error, for example:
        //         "max_tree_prediction" is 10001; it must be a whole number
        //         from 0 to 10000
        //     (written to std::clog as one line, and load() returns false).
        //     Compare the number as a std::uint64_t BEFORE converting it to
        //     std::size_t, so that no large value is truncated into range.
        //   * "max_total_prediction" and "goal_id" are integers from 0 to
        //     2^32 - 1.
        // Negative numbers, fractions, booleans and strings are not
        // integers here. Contradictions between patterns are NOT checked
        // (see filters). Repeated object keys cannot be seen in an already
        // parsed document, so the parser must check for them.
        //
        // ERRORS. load() catches its own validation_error, writes what()
        // as one line to std::clog and returns false. The error never
        // reaches the caller. What happens to these hyperparams on false
        // depends on where the error is:
        //   * READING THE FILTERS (anything wrong with the value of
        //     "filters", its patterns or their bindings, including an
        //     empty array): filters is set to its DEFAULT, {{}} (one empty
        //     pattern), which ACCEPTS EVERYTHING. None of the document's
        //     patterns is kept, reject patterns included.
        //     The other members are unchanged.
        //     An EMPTY "filters" array ("filters": []) gets its own message,
        //     so the user is told exactly what happened, for example:
        //         "filters" is empty; using the default, which accepts
        //         everything
        //     (written to std::clog as one line).
        //   * ANYWHERE ELSE: nothing is changed, filters included.
        // Implement by first checking that the document is an object,
        // then reading "filters" before any other key or check, so that bad
        // filters are always reset to the default even if something else
        // is wrong too.
        // Read into temporaries and assign them only when all is valid.
        // Other exceptions, such as std::bad_alloc, are not caught.
        bool load(const nlohmann::json& document);
    };

    // ---------------------------------------------------------------------
    //  Construction
    // ---------------------------------------------------------------------

    // Makes a thinker for `model` with the settings `settings`. The thinker
    // copies NEITHER of them: it keeps a CONST REFERENCE to each. So both
    // must stay alive for as long as this thinker is used, and neither may
    // be modified (for instance by read() or load()) while think() runs. A
    // change made to `settings` between two calls of think() IS seen by the
    // next call. Thinking never modifies the model or the settings.
    //
    // Nothing is checked, and nothing is allocated.
    //
    // There is NO constructor without settings: a reference cannot be bound
    // to defaults that nobody owns. For the defaults, write
    //     thinker::boost::hyperparams settings;   // must outlive thinker
    //     thinker::boost thinker(model, settings);
    // NOTE: the default goal_id is 0, so that predicts only goal 0.
    //
    // Implement by initialising model_ with `model` and hyperparams_ with
    // `settings`, in that order.
    boost(const equinox::boost& model, const hyperparams& settings);

    // A thinker built from a TEMPORARY model or TEMPORARY settings would
    // keep a dangling reference. These overloads accept temporaries only to
    // DELETE them, so `thinker::boost t(equinox::boost{}, settings);` does
    // not compile.
    boost(const equinox::boost&&, const hyperparams&) = delete;
    boost(const equinox::boost&, const hyperparams&&) = delete;

    // Copying a thinker is fine (the copy refers to the same model and the
    // same settings). Assignment is removed by the compiler because of the
    // references.
    boost(const boost&) = default;

    // ---------------------------------------------------------------------
    //  Thinking
    // ---------------------------------------------------------------------

    // Predicts the goal tuples for `state`, using the settings given to the
    // constructor. `limit` below is hyperparams_.max_tree_prediction.
    //
    // THE ALGORITHM
    //
    //  1. START FROM AN EMPTY RESULT for the thinker's goal:
    //          result(hyperparams_.goal_id, limit,
    //                 hyperparams_.max_total_prediction)
    //     Merging keeps this max_export_prediction, so to_json() on the returned result
    //     writes at most max_total_prediction predictions.
    //     This is the accumulator the tree results are merged into, and it is
    //     the answer as it stands if no tree contributes.
    //
    //  2. CHECK THE LIMIT. limit == 0 -> return that empty result without
    //     evaluating any tree. (The tree thinker would also return an empty
    //     result for 0; returning here just skips the work.)
    //
    //  3. VISIT THE TREES IN ENSEMBLE ORDER (the order of the model). A tree
    //     is SKIPPED, without being evaluated, when
    //       - it is INVALID (`if (!member)`): it can predict nothing; or
    //       - its goal id (tree::goal_id()) differs from
    //         hyperparams_.goal_id: it is a rule for another goal.
    //
    //  4. LET EACH REMAINING TREE THINK:
    //          equinox::thinker::tree(member, hyperparams_).think(state)
    //     hyperparams_ IS A tree::hyperparams (by inheritance), so it binds
    //     to the tree thinker's reference directly. Do NOT build a temporary
    //     tree::hyperparams: that constructor is deleted.
    //     The tree thinker applies the filters and the limit.
    //
    //  5. MERGE its result into the accumulator with `+=`:
    //       - a new tuple is inserted with its votes and score;
    //       - for a tuple already there, votes and scores are ADDED, so its
    //         true score becomes the AVERAGE over all the additions;
    //       - the tops are kept up to date by `+=`;
    //       - the prediction histograms are added.
    //
    //  6. RETURN THE ACCUMULATOR. Its bookkeeping reads as follows:
    //       - goal_id()          : hyperparams_.goal_id;
    //       - top_count()        : how many distinct tuples share the highest
    //                              true score (0 when empty);
    //       - top_score()        : that score, 0 to 1 (0.0 when empty);
    //       - prediction_count() : how many DISTINCT tuples are held. It may
    //                              be up to (number of trees) x limit,
    //                              because trees may predict different ones;
    //       - histogram          : one source per tree that was EVALUATED,
    //                              including trees that predicted nothing.
    //                              Skipped trees are not counted.
    //
    // DETERMINISM: the trees are visited in a fixed order and the additions
    // are done in that order, so the same model, state and hyperparams
    // always give exactly the same result, including the last bit of every
    // sum (floating-point addition is not associative, which is why the
    // order is fixed).
    //
    // The thinker keeps no state between calls, so think() is const and may
    // be called repeatedly (and, as long as the model and the state are not
    // modified meanwhile, from several threads).
    //
    // May throw std::bad_alloc, like any operation that allocates. Nothing
    // is modified when it throws: the result is local to the call.
    output think(const input& state) const;

private:
    // The model this thinker predicts with. A REFERENCE, not a copy (see the
    // constructor). Its private member `ensemble_` is readable from here
    // because equinox::boost declares this class a friend.
    const equinox::boost& model_;

    // The settings given to the constructor. NOT OWNED: a const reference,
    // so this thinker can never change them, and their owner must keep them
    // alive. Declared after model_, so initialise in that order.
    const hyperparams& hyperparams_;
};

} // namespace equinox::thinker

#endif // EQUINOX_THINKER_BOOST_HPP
