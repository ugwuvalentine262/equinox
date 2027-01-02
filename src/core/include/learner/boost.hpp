// ============================================================================
//  learner/boost.hpp
// ============================================================================
//
//  Declares `equinox::learner::boost`, the trainer for an ensemble of decision
//  trees using Equinox's CUSTOM boosting algorithm (this is NOT gradient
//  boosting, and NOT to be assumed to be AdaBoost either).
//
//  THE NAMES
//
//      equinox::boost            the MODEL (ensemble, serialization, ...)
//      equinox::learner::boost   the LEARNER declared here (a friend of the
//                                model, so it can access `ensemble_`)
//      equinox::tree             the model of one tree
//      equinox::learner::tree    the learner of one tree
//      equinox::thinker::tree    the thinker of one tree
//
//  Inside namespace equinox::learner the unqualified names `boost` and
//  `tree` mean the LEARNERS. So the models must be written in full:
//  equinox::boost and equinox::tree.
//
//  DESIGN
//
//    1. A `learner::boost` holds references to the dataset and to the
//       boosting hyper-parameters, and exposes a single `learn()`.
//
//    2. `learn(report)` returns a trained `equinox::boost`. It populates that
//       model's `ensemble_` one stage at a time, growing at most
//       `max_population` trees for the goal identified by the dataset.
//
//    3. Each tree is produced by an `equinox::learner::tree`, constructed with the
//       dataset, the sample weights of the current boosting round and the
//       tree-level hyper-parameters. Its `learn()` returns the
//       `equinox::tree` and fills a `equinox::learner::tree::report`.
//
//  EVALUATING THE ENSEMBLE
//
//    For one sample i:
//        equinox::thinker::tree::result combined(dataset_.goal_id());
//        for every tree t of the ensemble:
//            combined += equinox::thinker::tree(t).think(dataset_[i].state);
//
//    Merging adds votes and scores, so the score of a predicted tuple is its
//    average over all the predictions of it, which is between 0 and 1. Trees
//    that did not predict it do not lower that average.
//
//      classified:  combined.prediction_count() is not 0.
//      correct:     combined.is_top({dataset_[i].goal}). Ties for the top
//                   score count as correct.
//
//
// ============================================================================

#ifndef EQUINOX_LEARNER_BOOST_HPP
#define EQUINOX_LEARNER_BOOST_HPP

#include <cstddef>   // std::size_t
#include <cstdint>   // std::uint32_t
#include <map>       // std::map: generated-test complexity distribution
#include <stdexcept> // std::runtime_error (validation_error)
#include <string>    // std::string
#include <vector>    // std::vector

#include <nlohmann/json.hpp>   // nlohmann::json

#include <boost.hpp>           // equinox::boost (the model)
#include <learner/tree.hpp>    // equinox::learner::tree

// boost.cpp will also need (depending on the choices made):
//   <dataset.hpp>  to read the dataset (only forward declared here)
//   <iostream>   std::clog for load() errors
//   <cmath>      std::exp
//   <thinker/tree.hpp>  equinox::thinker::tree, to evaluate the ensemble
//   <limits>     std::numeric_limits<double>::max() and <std::uint32_t>::max()
//   <utility>    std::move

// Forward declaration: only references to a dataset are used here.
namespace equinox { class dataset; }

namespace equinox::learner {

// ----------------------------------------------------------------------------
// learner::boost
//
// The learner for the whole ensemble. It owns neither the dataset nor the
// hyperparameters.
// ----------------------------------------------------------------------------
class boost {

public:

    // ========================================================================
    //  hyperparams
    //
    //  Plain, mutable, default-constructible settings. It is derived from
    //  equinox::learner::tree::hyperparams, which provides goal-matching
    //  settings, test_budgets, min_samples_split, min_samples_leaf (see
    //  nodes.hpp), goal_concepts and max_tree_prediction (see tree.hpp and
    //  leafs.hpp), with their defaults and
    //  the types test_budget and test_budget_list. Changing members may make
    //  them invalid; validity is queried with `operator bool`.
    // ========================================================================
    struct hyperparams : equinox::learner::tree::hyperparams {

        // The inherited defaults plus those of the boosting settings. These
        // are the ONLY source of the defaults: load() must use them for
        // "default" and must not repeat the literal numbers.
        struct defaults : equinox::learner::tree::hyperparams::defaults {
            static constexpr double        learning_rate = 1.0;
            static constexpr double        min_accuracy = 0.5;
            static constexpr double        min_precision = 0.5;
            static constexpr std::uint32_t min_correct = 1;
            static constexpr std::uint32_t max_retries = 3;
            static constexpr double        max_similarity = 0.7;
            static constexpr std::uint32_t max_population = 20;
            // Inherited from learner::leafs::hyperparams::defaults. It is
            // repeated here as a visible alias for the complete boost config.
            static constexpr std::size_t max_tree_prediction =
                equinox::learner::leafs::hyperparams::defaults::max_tree_prediction;
        };

        // The maximum number of boosting stages, i.e. the upper bound on the
        // number of trees in the ensemble. Training stops earlier only if
        // BOTH min_accuracy and min_precision are met.
        //
        // Range: (0, UINT32_MAX]. Default: 20.
        std::uint32_t max_population = defaults::max_population;

        // The minimum number of samples a tree must classify correctly. This
        // is a hard limit: the ensemble learner rejects any tree whose
        // equinox::learner::tree::report::correct_count is less than it, as
        // well as any tree with no valid leaves. It is not passed to the tree
        // learner.
        //
        // Range: (0, UINT32_MAX]. Default: 1.
        //
        // NOTE: a value above the number of training samples is valid by this
        // range, but then every tree is rejected.
        std::uint32_t min_correct = defaults::min_correct;

        // How many times to retry after a tree is rejected (see min_correct
        // and max_similarity; both kinds of rejection share one counter),
        // counting consecutive rejections only: the counter is reset whenever
        // a tree is accepted. When a tree is rejected and no retries are
        // left, training stops. So at most max_retries + 1 trees in a row are
        // tried. 0 means no retry.
        //
        // Range: [0, UINT32_MAX]. Default: 3. Every value is valid.
        std::uint32_t max_retries = defaults::max_retries;

        // Maximum number of accepted goal tuples one tree contributes while
        // evaluating its reached leaf's Cartesian product. This is forwarded
        // to the leaf thinker; it does not cap ensemble output or training
        // test generation. Zero disables each tree's tuple output.
        // Range: [0, UINT32_MAX]. Default: 50.
        std::uint32_t max_tree_prediction =
            static_cast<std::uint32_t>(defaults::max_tree_prediction);

        // The limit on how similar two trees of the ensemble may be. A new
        // tree is rejected if its similarity to ANY tree already in the
        // ensemble is GREATER THAN this value; a similarity equal to it is
        // allowed. It is not passed to the tree learner.
        //
        // The similarity of two trees is measured on the dataset indexes
        // each standalone tree predicts correctly:
        //
        //     similarity = |A intersect B| / max(|A|, |B|)
        //
        // It is in [0, 1]. Boosting computes these sorted, duplicate-free
        // index lists directly from each tree's predictions; they are kept
        // internally and do not appear in the public tree report. Two empty
        // lists have similarity zero.
        //
        // Range: (0, 1]. NaN and infinity are invalid.
        // Default: 0.7. With 1.0, no tree is ever rejected for similarity.
        double max_similarity = defaults::max_similarity;

        // The learning rate, which controls the speed of learning. It is
        // NOT passed to the trees. It
        // scales the prediction scores (each between 0 and 1) in the weight
        // update (see learn()).
        //
        // Range: (0, DBL_MAX]. NaN and infinity are invalid.
        // Default: 1.0.
        double learning_rate = defaults::learning_rate;

        // The target weighted accuracy (see report::metric), measured on the
        // whole ensemble over the
        // training set after each stage. Before max_population is reached,
        // training stops as soon as BOTH accuracy >= min_accuracy AND
        // precision >= min_precision. Meeting only one does not stop it.
        //
        // Range: (0, 1]. NaN and infinity are invalid.
        // Default: 0.5.
        double min_accuracy = defaults::min_accuracy;

        // The target weighted precision (see report::metric), measured like
        // min_accuracy and used with it to stop training.
        //
        // Range: (0, 1]. NaN and infinity are invalid.
        // Default: 0.5.
        double min_precision = defaults::min_precision;

    public:
        // --------------------------------------------------------------------
        //  Constructor
        // --------------------------------------------------------------------
        // Declared so that this struct is NOT an aggregate in C++20. Without
        // it, `hyperparams{}` and `report{}` would initialize the base
        // directly, and its constructor is protected, so they would not
        // compile.
        hyperparams() = default;

    public:
        // --------------------------------------------------------------------
        //  operator bool
        // --------------------------------------------------------------------
        // Returns true iff EVERY member is within its valid range:
        //
        //   * test_budgets is not empty, and every entry has
        //     complexity > 0 and attempts > 0
        //   * goal_concepts is not empty
        //   * bound_table_max_exponent is in [0, 32]
        //   * time_limit_ms > 0
        //   * max_derived_concepts_for_matching is greater than the goal
        //     arity (goal_concepts.size())
        //   * max_population    > 0
        //   * max_tree_prediction is an unsigned 32-bit value (zero is valid)
        //   * min_correct       > 0
        //   * min_samples_leaf  > 0
        //   * min_samples_split >= 2
        //   * learning_rate > 0         and learning_rate <= double max
        //   * min_accuracy > 0  and min_accuracy <= 1
        //   * min_precision > 0 and min_precision <= 1
        //   * max_similarity > 0 and max_similarity <= 1
        //
        // Writing these checks in that positive form rejects NaN (every
        // comparison with NaN is false) and +infinity.
        //
        // No logging, no side effects, no cross-field checks (for example,
        // min_samples_leaf may be larger than min_samples_split).
        //
        // It is not `explicit`, so hyperparams converts to bool implicitly.
        operator bool() const;

        // --------------------------------------------------------------------
        //  JSON output
        // --------------------------------------------------------------------

        // Returns the current values as a JSON object. It does not validate
        // and does not modify *this (although it is not declared const).
        //
        // An empty goal_concepts is written as [].
        //
        // Use exactly the keys of the load() format below, with
        // actual values (never the string "default"), so that the result of a
        // valid hyperparams can be given back to load():
        //   {
        //     "learning_rate": ..., "min_accuracy": ..., "min_precision": ...,
        //     "min_samples_split": ..., "min_samples_leaf": ...,
        //     "max_population": ..., "min_correct": ...,
        //     "max_retries": ..., "max_similarity": ...,
        //     "test_budgets": [{"complexity": ..., "attempts": ...}, ...],
        //     "bound_table_max_exponent": ..., "time_limit_ms": ...,
        //     "max_derived_concepts_for_matching": ...,
        //     "max_tree_prediction": ...,
        //     "goal_concepts": [..., ...]
        //   }
        //
        // Note: inside this struct the name `json` means this function. Spell
        // the type nlohmann::json.
        nlohmann::json json();

        // --------------------------------------------------------------------
        //  validation_error
        // --------------------------------------------------------------------
        // The ONE kind of failure load() reports by returning false. The code
        // that checks the document throws it; load() catches it, writes
        // what() to std::clog and returns false. It never escapes load().
        //
        // The message should name the field and say what is wrong.
        // Nothing to implement: the constructors are inherited.
        class validation_error : public std::runtime_error {
        public:
            using std::runtime_error::runtime_error;
        };

        // --------------------------------------------------------------------
        //  LOADING
        // --------------------------------------------------------------------

        // Replaces the hyperparameters with those described by a JSON
        // document. Returns true on success.
        //
        // Returns false IF AND ONLY IF loading fails with a validation_error,
        // after logging its message to std::clog. So catch validation_error
        // only: no `catch (...)` and no `catch (const std::exception&)`.
        // Other failures, such as std::bad_alloc, propagate to the caller.
        //
        // Library exceptions caused by a bad document (for example from
        // nlohmann::json) must not escape: check types before reading
        // values, or turn the exception into a validation_error.
        //
        // All or nothing: parse into a local `hyperparams` and
        // assign it to *this only if every check passes. On failure *this is
        // left unchanged.
        //
        //  THE FORMAT. Each value is either a literal of the stated type or
        //  the string "default" (exact, case-sensitive), EXCEPT "goal_concepts",
        //  which has no "default" form and must always be an array.
        //  {
        //      "learning_rate":     <number | "default">,
        //      "min_accuracy":      <number | "default">,
        //      "min_precision":     <number | "default">,
        //      "min_samples_split": <integer | "default">,
        //      "min_samples_leaf":  <integer | "default">,
        //      "max_population":    <integer | "default">,
        //      "min_correct":       <integer | "default">,
        //      "max_retries":       <integer | "default">,
        //      "max_similarity":    <number | "default">,
        //      "test_budgets":      <array | "default">,
        //      "bound_table_max_exponent": <integer | "default">,
        //      "time_limit_ms":    <integer | "default">,
        //      "max_derived_concepts_for_matching": <integer | "default">,
        //      "goal_concepts":     <array>
        //  }
        //
        // Rules:
        //   * The root must be an object.
        //   * All fifteen fields are required. Any other field is an error.
        //   * Duplicate fields are NOT checked here. A json object cannot
        //     hold them, so a caller that parses text must check for them.
        //   * "test_budgets" as an array must be non-empty; each element is
        //     an object with exactly "complexity" and "attempts", both
        //     positive integers. "default" means {{1, 3}} as a whole; it is
        //     not accepted inside an element.
        //   * "bound_table_max_exponent" is an integer in [0, 32]. It sets
        //     the table-entry cap to 2^value. If the row-suffix table is too
        //     large, matching uses a looser all-rows maxima layer when it
        //     fits; otherwise it proceeds without bound pruning.
        //   * "time_limit_ms" is an integer in [1, UINT32_MAX]. A matching
        //     call that reaches its deadline returns its best complete
        //     assignment found so far, or no solution if it has none.
        //   * "max_derived_concepts_for_matching" is a positive integer
        //     strictly greater than the number of goal concepts.
        //   * "max_tree_prediction" is an integer in [0, UINT32_MAX]. It
        //     limits accepted goal tuples emitted by one tree's leaf thinker;
        //     zero means that no tree emits a tuple.
        //   * "goal_concepts" must be a non-empty array of integers in
        //     [0, UINT32_MAX], checked like the integer fields below. The
        //     string "default" is NOT accepted, neither for the whole field
        //     nor inside it.
        //   * Every value must satisfy the range listed on its member.
        //
        // Type checking:
        //   * Integer fields accept JSON integers only: reject booleans,
        //     strings other than "default", and floats such as 2.0.
        //   * Check sign and upper bound BEFORE narrowing to uint32_t, so
        //     that -1 or 4294967297 cannot wrap into a valid value. Positive
        //     numbers may be stored as signed or unsigned integers,
        //     depending on how the json was built; handle both.
        //   * learning_rate, min_accuracy, min_precision and max_similarity
        //     accept any JSON number. Read it as a double and check the
        //     member's range.
        //
        // Takes an already parsed document. Parsing text, including the
        // check for duplicate keys, is the job of the caller.
        //
        // WARNING: nlohmann::json converts implicitly from a string, so
        // load(text) still compiles. It does NOT parse the text: it fails
        // because the root is not an object.
        bool load(const nlohmann::json& document);
    };

    // ========================================================================
    //  report
    //
    //  Filled by learn(). Converting it to JSON is the job of another module.
    //
    //  Plain data. A default-constructed report is all zeros and empty,
    //  except `params`, which holds the default settings. `termination_reason`
    //  is set by learn() to "invalid_input", "max_retries", "max_population",
    //  "min_accuracy", or "min_precision". If both metric targets are met on
    //  the same stage, "min_accuracy" takes precedence.
    //
    //  After learn(), metrics.size() == tree_reports.size(): element i of
    //  each describes stage i. The number of trees in the ensemble is
    //  tree_reports.size(). Rejected trees appear in neither list; they are
    //  only counted in `rejections`.
    // ========================================================================
    struct report {

    public:
        // How the WHOLE ensemble did on the training set after one stage.
        struct metric {
            // Weighted by certainty: the certainties of the correct samples /
            // the certainties of all samples, or 0 if there are none.
            double accuracy = 0;

            // Weighted by certainty: the certainties of the correct samples /
            // the certainties of the classified samples, in [0, 1], or 0 if
            // no sample was classified. Unclassified samples do not lower it.
            double precision = 0;

            // Number of samples the ensemble classified correctly (NOT
            // weighted). Unclassified samples are not counted.
            std::size_t correct = 0;
        };

        // Total number of trees rejected during the run (see
        // hyperparams::min_correct and max_similarity). Unlike the retry counter in learn(), it
        // is never reset when a tree succeeds.
        std::size_t rejections = 0;

        // Why learn() stopped: "invalid_input", "max_retries",
        // "max_population", "min_accuracy", or "min_precision". If both
        // metric targets are met on the same stage, "min_accuracy" takes
        // precedence. Empty until learn() runs.
        std::string termination_reason;

        // Elapsed wall-clock time spent inside boost::learn(), in whole
        // milliseconds. JSON reporting splits this into nonzero calendar-like
        // units (weeks through milliseconds).
        std::uint64_t elapsed_milliseconds = 0;

        // Totals from every tree-learning attempt, including trees that were
        // rejected or failed. These are emitted at the boost-report level;
        // per-tree JSON entries keep only their existing tree metrics.
        std::size_t goal_matching_timeouts = 0;
        std::size_t goal_matching_buffer_limit_exceeded = 0;

        // Distinct candidate tests evaluated across all tree-learning
        // attempts, including trees that boosting later rejects.
        std::size_t total_test_count = 0;

        // Duplicate non-empty tests encountered across all tree-learning
        // attempts, including trees that boosting later rejects.
        std::size_t total_duplicate_test_count = 0;

        // Test-generation attempts that produced no usable test across all
        // tree-learning attempts, including trees later rejected by boosting.
        std::size_t total_failed_test_count = 0;

        // Distribution of successfully generated non-empty tests across all
        // tree-learning attempts. Keys are actual complexities; duplicates
        // are included because their generation succeeded.
        std::map<std::uint32_t, std::size_t> successful_test_complexities;

        // Number of training samples.
        std::size_t dataset_size = 0;

        // Copy of the hyperparameters used for the run.
        hyperparams params;

        // One entry per stage, in training order.
        std::vector<metric> metrics;

        // One entry per tree in the ensemble, in training order. Boosting
        // uses each accepted tree's correct-sample indexes for similarity,
        // then clears those indexes before storing the tree report here.
        std::vector<equinox::learner::tree::report> tree_reports;
    };

private:

    // -------- Input ------- //

    // Read-only reference to the training dataset. Never copied or modified.
    // The dataset must outlive the learner.
    //
    // Operations used, from <dataset.hpp>:
    //     !dataset_                true if the dataset is empty
    //     dataset_.size()          the number of samples
    //     dataset_[i].state        the state of sample i
    //     dataset_[i].goal         the goal tuple of sample i
    //     dataset_[i].certainty    its certainty, in (0, 1]
    //     dataset_.goal_id()       the goal id of the whole dataset
    const dataset& dataset_;

    // The hyperparameters. Not owned. Declared after dataset_, so list the
    // initializers in that order.
    const hyperparams& hyperparams_;

public:

    // ------------------------------------------------------------------------
    // Constructors
    // ------------------------------------------------------------------------

    // Binds `dataset` and `params`. Implement with a member initializer list
    // and an empty body. Nothing is copied, read, validated or logged. Both
    // must outlive the learner and must not change during learn().
    //
    // There is no constructor without params: a reference cannot be bound
    // to defaults that nobody owns.
    //
    // NOTE: a temporary dataset is not deleted as an argument, so passing
    // one compiles and leaves dataset_ dangling. Callers must not do that.
    boost(const equinox::dataset& dataset, const hyperparams& params);

    // DELETED: temporary hyperparams would leave hyperparams_ dangling.
    boost(const equinox::dataset& dataset, const hyperparams&& params) = delete;

    // ------------------------------------------------------------------------
    // Training
    // ------------------------------------------------------------------------

    // Trains the ensemble, returns the MODEL and describes the run in
    // `_report`. The model must be written `equinox::boost`, because inside
    // this class `boost` names the learner itself. Not const.
    //
    // Steps:
    //   1. Reset the report, so nothing from an earlier call survives:
    //          _report = report{};
    //      then set _report.params = hyperparams_ and _report.dataset_size
    //      to dataset_.size().
    //   2. If !hyperparams_ (invalid) or !dataset_ (empty), return
    //      an empty model. (This check matters: the tree learner performs no
    //      validation of its own.) An empty model is `equinox::boost{}`, and
    //      it converts to false.
    //   3. No separate tree settings are needed: hyperparams_ is a
    //      equinox::learner::tree::hyperparams (by inheritance).
    //   4. Make the initial weights, an equinox::learner::weights (see nodes.hpp) with one
    //      element per sample, using SAMPLE WEIGHTS below with every C[i] = 0. There is
    //      no ensemble yet, so no sample is classified correctly. This is
    //      the softmax of the certainties.
    //
    //      SAMPLE WEIGHTS (used here and in step 5g). With
    //      N = dataset_.size(), for every i < N:
    //          z[i] = dataset_[i].certainty
    //                 - hyperparams_.learning_rate * C[i]
    //          m    = max over j < N of z[j]
    //          w[i] = exp(z[i] - m) / sum over j < N of exp(z[j] - m)
    //
    //      certainty is in (0, 1].
    //      C[i] depends on whether the WHOLE ensemble classifies sample i
    //      correctly (see EVALUATING THE ENSEMBLE at the top):
    //          C[i] = combined.is_top({dataset_[i].goal})
    //                     ? combined.top_score()   // correct: averaged score
    //                     : 0.0;                   // not correct
    //      Never use top_score() without the is_top() check: for a sample
    //      that is not correct it is the score of some OTHER prediction.
    //      Scores are between 0 and 1. top_score() is an average of tree
    //      scores, so C[i] is between 0 and 1 too.
    //
    //      The weights sum to 1. A higher certainty raises a sample's weight,
    //      and a higher C[i] lowers it, so later trees focus less on samples
    //      the ensemble already handles with a high score.
    //
    //      Subtracting m is for numerical safety and does not change the
    //      mathematical result: the largest term is exp(0) = 1, so there is
    //      no overflow and the sum is never 0. With a very large
    //      learning_rate, some weights may still round down to 0.
    //   5. Set a local counter `retries` to 0. While the ensemble holds fewer
    //      than hyperparams_.max_population trees (rejected trees do not
    //      count towards it), do one stage:
    //        a. equinox::learner::tree::report tree_report;
    //           equinox::tree model =
    //               equinox::learner::tree(dataset_, weights, hyperparams_)
    //                   .learn(tree_report);
    //           `weights` must be a named variable; the tree learner rejects
    //           temporary arguments.
    //        b. If !model, tree_report.leaf_count == 0, or
    //           tree_report.correct_count < hyperparams_.min_correct, or
    //           the similarity (see hyperparams::max_similarity) between its
    //           correctly_predicted_samples and any accepted tree's saved
    //           correct-sample index set is
    //           > hyperparams_.max_similarity,
    //           reject the tree: add neither it nor its report, and
    //           increment _report.rejections. Then, if retries equals
    //           hyperparams_.max_retries, stop. Otherwise increment retries
    //           and go back to step a with the SAME weights.
    //           Otherwise the tree is accepted: set retries to 0.
    //        d. Move the candidate's correct-sample indexes to private
    //           similarity history, clear them from tree_report, then move
    //           the tree into the model's `ensemble_` and store tree_report.
    //        e. Evaluate the WHOLE ensemble on the training set and record
    //           the accuracy, precision and correct count for this stage (see
    //           EVALUATING THE ENSEMBLE).
    //        f. If accuracy >= hyperparams_.min_accuracy, stop and set
    //           termination_reason to "min_accuracy". Otherwise, if precision
    //           >= hyperparams_.min_precision, stop and set it to
    //           "min_precision". If both are met on this stage, accuracy takes
    //           precedence. The values are those recorded in step e.
    //        g. Recompute all the weights for the next stage with SAMPLE
    //           WEIGHTS (step 4), taking C from the ensemble evaluated in
    //           step e. The update starts from the certainties, not from the
    //           previous weights.
    //   6. Set report.termination_reason to "max_population" if the loop
    //      exhausts the accepted-tree limit, "max_retries" if rejection
    //      retries are exhausted, "min_accuracy" or "min_precision" when
    //      either metric target is met (accuracy takes precedence if both are
    //      met together). Invalid parameters or an empty
    //      dataset set it to "invalid_input" before returning.
    //      Return the ensemble.
    //
    // May throw std::bad_alloc; `_report` may then be only partly filled.
    equinox::boost learn(report& _report);
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_BOOST_HPP
