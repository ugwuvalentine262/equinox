// ============================================================================
//  learner/boost.cpp
// ============================================================================
//
//  Implements equinox::learner::boost, declared in <learner/boost.hpp>.
//
//  WHAT THIS FILE DOES
//
//  It trains an ensemble of decision trees with Equinox's custom boosting
//  algorithm. In outline:
//
//      1. give every training sample a weight;
//      2. train one tree on the weighted samples;
//      3. reject the tree if it gets too few samples right, or is too similar
//         to an earlier tree, else keep it;
//      4. measure the whole ensemble on the training set;
//      5. stop if the targets are met, else lower the weight of the samples
//         the ensemble already handles well, and go back to step 2.
//
//  LAYOUT OF THIS FILE
//
//      helpers (private to this file)
//          is_default, read_integer, read_real, required, read_test_budgets,
//          read_goal_concepts
//          similarity, too_similar
//          sample_weights
//      boost::hyperparams
//          operator bool, json, load
//      boost
//          the constructor, learn
//
//  NOT IN THIS FILE: read() and write() are members of the MODEL,
//  equinox::boost, and belong in the model's own boost.cpp.
//
// ============================================================================

#include <learner/boost.hpp> // the class being implemented

#include <algorithm>   // std::any_of, std::max, std::max_element
#include <chrono>      // std::chrono::steady_clock
#include <cmath>       // std::exp
#include <iostream>    // std::clog
#include <limits>      // std::numeric_limits
#include <map>         // std::map: aggregate generated-test complexity counts
#include <set>         // std::set
#include <utility>     // std::move

// The header only forward declares the dataset. Reading its samples needs the
// full definition.
#include <dataset.hpp>       // equinox::dataset

// The header only needs to know about trees being learned. Evaluating the
// ensemble also needs the inference side, so it is included here.
#include <thinker/tree.hpp>  // equinox::thinker::tree

// Inside this namespace the unqualified names `boost` and `tree` mean the
// LEARNERS. The models are always written equinox::boost and equinox::tree.
namespace equinox::learner {

// ----------------------------------------------------------------------------
// Helpers
//
// Everything in this unnamed namespace is visible to this file only.
// ----------------------------------------------------------------------------
namespace {

// Short names for two long types used throughout the helpers.
using json = nlohmann::json;
using validation_error = boost::hyperparams::validation_error;

// The largest finite double. A value above it can only be +infinity, so
// "x <= double_max" is a test for "x is not +infinity".
constexpr double double_max = std::numeric_limits<double>::max();

// ----------------------------------------------------------------------------
// is_default
//
// True for the exact, case-sensitive string "default". Any other string, and
// any non-string, gives false and is then type-checked by the caller.
// ----------------------------------------------------------------------------
bool is_default(const json& value) {
    // is_string() is tested first: get_ref would throw on a non-string.
    // get_ref looks at the stored string without copying it.
    return value.is_string() && value.get_ref<const std::string&>() == "default";
}

// ----------------------------------------------------------------------------
// read_integer
//
// Returns `value` as a std::uint32_t, provided it is a JSON integer in
// [minimum, UINT32_MAX]. Booleans, strings and floats (even 2.0) are
// rejected. `name` is the field name used in the error message.
// ----------------------------------------------------------------------------
std::uint32_t read_integer(const json& value, const std::string& name,
                           std::uint32_t minimum) {
    // nlohmann::json does not count booleans or floats as integers.
    if (!value.is_number_integer()) {
        throw validation_error(name + ": must be an integer");
    }

    // Collect the value in 64 bits first. Narrowing straight to 32 bits
    // could wrap a bad value (such as 4294967297) into a valid one.
    std::uint64_t number = 0;
    if (value.is_number_unsigned()) {
        // Stored as unsigned: it cannot be negative.
        number = value.get<std::uint64_t>();
    } else {
        // Stored as signed: it may be negative, so check before converting.
        const std::int64_t signed_number = value.get<std::int64_t>();
        if (signed_number < 0) {
            throw validation_error(name + ": must not be negative");
        }
        // Safe: the value is known to be zero or positive.
        number = static_cast<std::uint64_t>(signed_number);
    }

    // Both bounds are inclusive.
    if (number < minimum ||
        number > static_cast<std::uint64_t>(
                     std::numeric_limits<std::uint32_t>::max())) {
        throw validation_error(name + ": out of range");
    }

    // Now the narrowing cannot lose anything.
    return static_cast<std::uint32_t>(number);
}

// ----------------------------------------------------------------------------
// read_real
//
// Returns `value` as a double, provided it is a JSON number in (0, maximum].
// Integers are accepted too, so 1 means 1.0.
// ----------------------------------------------------------------------------
double read_real(const json& value, const std::string& name, double maximum) {
    // Booleans and strings are not numbers to nlohmann::json.
    if (!value.is_number()) {
        throw validation_error(name + ": must be a number");
    }

    const double number = value.get<double>();

    // Written as "NOT (inside the range)" on purpose: every comparison with
    // NaN is false, so NaN is rejected here as well.
    if (!(number > 0 && number <= maximum)) {
        throw validation_error(name + ": out of range");
    }
    return number;
}

// ----------------------------------------------------------------------------
// required
//
// Returns the member `name` of `object`. A missing member is an error,
// because the format has no optional fields. `object` must be a JSON object.
// ----------------------------------------------------------------------------
const json& required(const json& object, const char* name) {
    // find() does not insert anything, unlike a non-const operator[].
    const auto found = object.find(name);
    if (found == object.end()) {
        throw validation_error(std::string(name) + ": missing field");
    }

    // A reference into `object`: valid for as long as `object` is.
    return *found;
}

// ----------------------------------------------------------------------------
// read_test_budgets
//
// Converts the "test_budgets" array into the list the tree learner uses. The
// order of the entries is kept.
// ----------------------------------------------------------------------------
boost::hyperparams::test_budget_list read_test_budgets(const json& value) {
    // There must be at least one entry, or no test could ever be generated.
    if (!value.is_array() || value.empty()) {
        throw validation_error("test_budgets: must be a non-empty array");
    }

    boost::hyperparams::test_budget_list budgets;
    // One allocation up front, since the final size is known.
    budgets.reserve(value.size());

    for (const json& element : value) {
        // Size 2, together with the two required() calls below, means the
        // element has exactly these two fields and nothing else.
        if (!element.is_object() || element.size() != std::size_t{2}) {
            throw validation_error(
                "test_budgets: each element must be an object with exactly "
                "\"complexity\" and \"attempts\"");
        }

        // Both must be strictly positive. "default" is NOT accepted here: it
        // only stands for the array as a whole.
        const std::uint32_t complexity = read_integer(
            required(element, "complexity"), "test_budgets.complexity", 1);
        const std::uint32_t attempts = read_integer(
            required(element, "attempts"), "test_budgets.attempts", 1);

        // test_budget is an aggregate: { complexity, attempts }.
        budgets.push_back({complexity, attempts});
    }
    return budgets;
}

// ----------------------------------------------------------------------------
// read_goal_concepts
//
// Converts the "goal_concepts" array into the vector the tree learner uses:
// one concept predicate per goal tuple index, so the order is kept.
//
// There is NO "default" for this field: the string "default" is not an array
// and is rejected here like any other string.
// ----------------------------------------------------------------------------
equinox::goal_concept_vector read_goal_concepts(const json& value) {
    // The goal has at least one argument, so the array cannot be empty.
    if (!value.is_array() || value.empty()) {
        throw validation_error("goal_concepts: must be a non-empty array");
    }

    equinox::goal_concept_vector concepts;
    // One allocation up front, since the final size is known.
    concepts.reserve(value.size());

    // Every element is an integer in [0, UINT32_MAX]. Zero is a valid id,
    // and repeats are allowed: two arguments may share a concept.
    for (const json& element : value) {
        concepts.push_back(read_integer(element, "goal_concepts", 0));
    }
    return concepts;
}

// ----------------------------------------------------------------------------
// similarity
//
// The number of indexes that `a` and `b` share, as a fraction of the length of
// the longer one, in [0, 1]. Both must be sorted ascending with no duplicates.
// ----------------------------------------------------------------------------
double similarity(const equinox::learner::sample_indexes& a,
                  const equinox::learner::sample_indexes& b) {
    const std::size_t longer = std::max(a.size(), b.size());
    // Two empty lists: nothing to compare, and no division by zero.
    if (longer == 0) {
        return 0.0;
    }

    // Walk both lists together, always advancing past the smaller index. This
    // counts the intersection without building it.
    std::size_t shared = 0;
    auto left = a.begin();
    auto right = b.begin();
    while (left != a.end() && right != b.end()) {
        if (*left < *right) {
            ++left;
        } else if (*right < *left) {
            ++right;
        } else {
            ++shared;
            ++left;
            ++right;
        }
    }
    return static_cast<double>(shared) / static_cast<double>(longer);
}

// ----------------------------------------------------------------------------
// too_similar
//
// True if the candidate's correctly predicted sample indexes exceed `limit`
// in similarity with ANY accepted tree's corresponding index set.
// ----------------------------------------------------------------------------
bool too_similar(
    const equinox::learner::sample_indexes& candidate,
    const std::vector<equinox::learner::sample_indexes>& accepted,
    double limit) {
    return std::any_of(
        accepted.begin(), accepted.end(),
        [&](const equinox::learner::sample_indexes& other) {
            return similarity(candidate, other) > limit;
        });
}

// ----------------------------------------------------------------------------
// sample_weights
//
// SAMPLE WEIGHTS: the softmax of (certainty - learning_rate * C).
//
//     z[i] = certainty of sample i - learning_rate * C[i]
//     w[i] = exp(z[i] - m) / sum of exp(z[j] - m),     m = largest z
//
// C[i] (correct_scores[i]) is the ensemble's top score for sample i if it
// gets the sample right, and 0 otherwise. So a sample that is already handled
// well gets a SMALLER weight, and the next tree concentrates on the others.
//
// Preconditions: `data` is not empty, and correct_scores has one element per
// sample. The returned weights sum to 1, which the tree learner assumes.
// ----------------------------------------------------------------------------
equinox::learner::weights sample_weights(
    const equinox::dataset& data, double learning_rate,
    const std::vector<double>& correct_scores) {
    // One weight per sample. The vector first holds z, then is turned into
    // the weights in place, so no second buffer is needed.
    equinox::learner::weights weights(data.size());

    // Pass 1: compute every z[i].
    for (std::size_t i = 0; i < data.size(); ++i) {
        // The lower bound keeps z finite when a huge learning rate
        // overflows, which would otherwise turn the weights into NaN.
        weights[i] = std::max(
            data[i].certainty - learning_rate * correct_scores[i],
            -double_max);
    }

    // m, the largest z. Subtracting it does not change the mathematical
    // result, but makes the biggest term exp(0) = 1: nothing can overflow,
    // and the sum is at least 1, so the division below is safe.
    const double largest = *std::max_element(weights.begin(), weights.end());

    // Pass 2: exponentiate, and add up the terms on the way.
    double sum = 0;
    for (double& weight : weights) {
        weight = std::exp(weight - largest);
        sum += weight;
    }

    // Pass 3: divide by the sum, so that the weights add up to 1.
    for (double& weight : weights) {
        weight /= sum;
    }
    return weights;
}

} // namespace

// ----------------------------------------------------------------------------
// hyperparams
// ----------------------------------------------------------------------------

// Are ALL the settings inside their valid ranges? No logging, no side
// effects, and no checks that involve two settings at once.
boost::hyperparams::operator bool() const {
    // At least one test budget is needed...
    if (test_budgets.empty()) {
        return false;
    }
    // ...and every one of them must ask for something.
    for (const auto& budget : test_budgets) {
        if (budget.complexity == 0 || budget.attempts == 0) {
            return false;
        }
    }

    // The goal concepts are empty by default and must be filled in. Their
    // values are not restricted.
    if (goal_concepts.empty()) {
        return false;
    }
    if (static_cast<std::size_t>(max_derived_concepts_for_matching) <=
        goal_concepts.size()) {
        return false;
    }

    // Exponent zero is valid and permits a one-entry bound table. The
    // nested limits type is the single source of its maximum accepted value.
    if (bound_table_max_exponent >
            goal_matching::hyperparams::limits::bound_table_max_exponent ||
        time_limit_ms == 0) {
        return false;
    }

    // max_retries is not listed: every value of it is valid, including 0.
    // The "> 0" comparisons are false for NaN, so NaN is rejected too.
    return max_population > 0 && min_correct > 0 && min_samples_leaf > 0 &&
           min_samples_split >= 2 &&
           // The learning rate only has to be positive and finite.
           learning_rate > 0 && learning_rate <= double_max &&
           // Accuracy and precision are fractions, so their targets are
           // capped at 1.
           min_accuracy > 0 && min_accuracy <= 1 &&
           min_precision > 0 && min_precision <= 1 &&
           // Similarity is a fraction too.
           max_similarity > 0 && max_similarity <= 1;
}

// The current settings as a JSON object, using the same keys that load()
// reads, so the output of valid settings can be loaded again.
nlohmann::json boost::hyperparams::json() {
    // Inside this function the name `json` is the function itself, so the
    // type is spelled nlohmann::json.

    // Start with an empty array (not null), then add one object per budget,
    // in the order in which they are stored.
    nlohmann::json budgets = nlohmann::json::array();
    for (const auto& budget : test_budgets) {
        budgets.push_back({{"complexity", budget.complexity},
                           {"attempts", budget.attempts}});
    }

    // Real values are written, never the string "default". Nothing is
    // validated here: invalid settings are reported as they are.
    return {{"learning_rate", learning_rate},
            {"min_accuracy", min_accuracy},
            {"min_precision", min_precision},
            {"min_samples_split", min_samples_split},
            {"min_samples_leaf", min_samples_leaf},
            {"max_population", max_population},
            {"min_correct", min_correct},
            {"max_retries", max_retries},
            {"max_similarity", max_similarity},
            // Moved, not copied: `budgets` is not needed afterwards.
            {"test_budgets", std::move(budgets)},
            {"bound_table_max_exponent", bound_table_max_exponent},
            {"time_limit_ms", time_limit_ms},
            {"max_derived_concepts_for_matching",
             max_derived_concepts_for_matching},
            {"max_tree_prediction", max_tree_prediction},
            // A vector of integers converts straight to a JSON array. An
            // empty one is written as [].
            {"goal_concepts", goal_concepts}};
}

// Loads the settings from a parsed document. ALL OR NOTHING: *this changes
// only if every check passes.
bool boost::hyperparams::load(const nlohmann::json& document) {
    try {
        // An array, a number and so on cannot hold named settings.
        if (!document.is_object()) {
            throw validation_error("the root must be an object");
        }

        // Every name the format allows. `static`, so it is built only once.
        static const std::set<std::string> fields = {
            "learning_rate",    "min_accuracy",     "min_precision",
            "min_samples_split", "min_samples_leaf", "max_population",
            "min_correct",      "max_retries",      "max_similarity",
            "test_budgets",     "bound_table_max_exponent", "time_limit_ms",
            "max_derived_concepts_for_matching",
            "max_tree_prediction",
            "goal_concepts"};

        // Reject unknown names, which also catches spelling mistakes.
        for (const auto& item : document.items()) {
            if (fields.count(item.key()) == 0) {
                throw validation_error(item.key() + ": unknown field");
            }
        }

        // Work on a local copy. It starts with the defaults, so "default"
        // simply means "leave this member alone". goal_concepts is the
        // exception: it has no "default" form and is always read.
        hyperparams parsed;

        // Reads one real-valued field into `member`, range (0, maximum].
        const auto real = [&](const char* name, double& member,
                              double maximum) {
            // The field must be present even when it says "default".
            const auto& value = required(document, name);
            if (!is_default(value)) {
                member = read_real(value, name, maximum);
            }
        };

        // The same for an integer field, range [minimum, UINT32_MAX].
        const auto integer = [&](const char* name, std::uint32_t& member,
                                 std::uint32_t minimum) {
            const auto& value = required(document, name);
            if (!is_default(value)) {
                member = read_integer(value, name, minimum);
            }
        };

        // The four real-valued settings, each with its upper bound.
        real("learning_rate", parsed.learning_rate, double_max);
        real("min_accuracy", parsed.min_accuracy, 1);
        real("min_precision", parsed.min_precision, 1);
        real("max_similarity", parsed.max_similarity, 1);

        // The five integer settings, each with its lower bound.
        integer("min_samples_split", parsed.min_samples_split, 2);
        integer("min_samples_leaf", parsed.min_samples_leaf, 1);
        integer("max_population", parsed.max_population, 1);
        integer("min_correct", parsed.min_correct, 1);
        integer("max_retries", parsed.max_retries, 0);

        // This one integer also has an explicit upper bound stored beside
        // the matching hyperparameter itself. Zero means a one-entry cap.
        const auto& bound_exponent =
            required(document, "bound_table_max_exponent");
        if (!is_default(bound_exponent)) {
            parsed.bound_table_max_exponent = read_integer(
                bound_exponent, "bound_table_max_exponent", 0);
            if (parsed.bound_table_max_exponent >
                goal_matching::hyperparams::limits::bound_table_max_exponent) {
                throw validation_error(
                    "bound_table_max_exponent: out of range");
            }
        }
        integer("time_limit_ms", parsed.time_limit_ms, 1);
        integer("max_derived_concepts_for_matching",
                parsed.max_derived_concepts_for_matching, 1);

        // This cap belongs to each tree's leaf expansion. It deliberately
        // accepts zero, which makes a tree return no goal tuples, while the
        // shared integer reader still rejects negatives, floats, booleans,
        // and values wider than the model's 32-bit identifier range.
        integer("max_tree_prediction", parsed.max_tree_prediction, 0);

        // The list is handled on its own, because it has a nested format.
        const auto& budgets = required(document, "test_budgets");
        if (!is_default(budgets)) {
            parsed.test_budgets = read_test_budgets(budgets);
        }

        // Required, and always a real array: is_default() is deliberately
        // not asked here.
        parsed.goal_concepts =
            read_goal_concepts(required(document, "goal_concepts"));
        if (static_cast<std::size_t>(
                parsed.max_derived_concepts_for_matching) <=
            parsed.goal_concepts.size()) {
            throw validation_error(
                "max_derived_concepts_for_matching: must be greater than "
                "the goal arity");
        }

        // Every check passed: replace the current settings in one step.
        *this = std::move(parsed);
        return true;
    } catch (const validation_error& error) {
        // `parsed` is simply thrown away, so *this is unchanged.
        std::clog << error.what() << '\n';
        return false;
    }
}

// ----------------------------------------------------------------------------
// boost
// ----------------------------------------------------------------------------

// Binds the learner to the dataset and the settings. Nothing is copied, read
// or validated. Both are held by REFERENCE, so they must outlive the learner
// and must not change during learn(). The initializers follow the order in
// which the members are declared.
boost::boost(const equinox::dataset& dataset, const hyperparams& params)
    : dataset_(dataset), hyperparams_(params) {}

// ----------------------------------------------------------------------------
// learn
//
// Trains and returns the ensemble, and describes the run in `_report`.
// ----------------------------------------------------------------------------
equinox::boost boost::learn(report& _report) {
    const auto started = std::chrono::steady_clock::now();
    // ---- Step 1: a clean report ----
    // Nothing from an earlier call may survive.
    _report = report{};
    struct elapsed_timer {
        report& destination;
        std::chrono::steady_clock::time_point started;

        ~elapsed_timer() {
            const auto duration = std::chrono::duration_cast<
                std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - started);
            destination.elapsed_milliseconds =
                static_cast<std::uint64_t>(duration.count());
        }
    } timer{_report, started};
    // Record what this run was given.
    _report.params = hyperparams_;
    _report.dataset_size = dataset_.size();

    // ---- Step 2: refuse bad input ----
    // The tree learner validates nothing, so it is checked here. An empty
    // model converts to false, which tells the caller training failed.
    equinox::boost model;
    if (!hyperparams_ || !dataset_) {
        _report.termination_reason = "invalid_input";
        return model;
    }

    // ---- Step 3: the settings shared by every tree ----
    // Nothing to build: boost::hyperparams derives from
    // learner::tree::hyperparams, so hyperparams_ is handed to each tree
    // learner as it is (step 5a). The tree sees only the inherited members.

    // The number of samples; not zero, because of the check above.
    const std::size_t size = dataset_.size();

    // ---- Step 4: the first weights ----
    // C[i] of SAMPLE WEIGHTS. All zero while there is no ensemble, so the
    // first weights depend on the certainties alone.
    std::vector<double> correct_scores(size, 0.0);
    // A named variable: the tree learner rejects temporary weights, and it
    // keeps only a reference to them.
    equinox::learner::weights weights = sample_weights(
        dataset_, hyperparams_.learning_rate, correct_scores);

    // The merged result of the ensemble for every sample. Each accepted tree
    // is added once, so earlier trees do not have to think again. All start
    // empty, for the goal of this dataset.
    std::vector<equinox::thinker::tree::result> combined(
        size, equinox::thinker::tree::result(dataset_.goal_id()));

    // ---- Step 5: add trees one stage at a time ----
    // Rejections in a row, NOT in total.
    std::uint32_t retries = 0;

    // Use the leaf defaults for filters while setting the goal id to the
    // dataset being evaluated.
    equinox::thinker::tree::hyperparams prediction_settings;
    prediction_settings.goal_id = dataset_.goal_id();
    // Training-time ensemble evaluation must use the same per-tree tuple
    // bound requested for this run. The tree hyperparameter is the source;
    // the leaf thinker is the only component that applies it.
    prediction_settings.max_tree_prediction =
        hyperparams_.max_tree_prediction;

    // Similarity needs the indexes each standalone tree gets right. The tree
    // learner collects these directly from valid leaves; keep the accepted
    // sets here so each report stored in the boost report can release its
    // temporary index vector after the similarity check.
    std::vector<equinox::learner::sample_indexes> accepted_correct_samples;

    // Only accepted trees count towards max_population.
    while (model.ensemble_.size() <
           static_cast<std::size_t>(hyperparams_.max_population)) {
        // 5a. Train one tree on the current weights. learn() fills
        // tree_report and returns the tree.
        equinox::learner::tree::report tree_report;
        equinox::tree stage =
            equinox::learner::tree(dataset_, weights, hyperparams_)
                .learn(tree_report);

        // Count the tests reported by every tree-learning attempt, including
        // trees that boosting rejects later in this loop.
        _report.total_test_count += tree_report.test_count;
        _report.total_duplicate_test_count += tree_report.duplicate_test_count;
        _report.total_failed_test_count += tree_report.failed_test_count;
        for (const auto& [complexity, successes] :
             tree_report.successful_test_complexities) {
            _report.successful_test_complexities[complexity] += successes;
        }

        // Keep matching diagnostics for every attempted tree, even when the
        // tree learner failed or boosting later rejects the returned tree.
        _report.goal_matching_timeouts += tree_report.timeouts;
        _report.goal_matching_buffer_limit_exceeded +=
            tree_report.buffer_limit_exceeded;

        // The tree learner has already collected and sorted the indexes from
        // valid leaf matching sets. The same data drives the minimum-correct
        // count and duplicate-tree similarity checks; no separate inference
        // pass over every training sample is needed for this standalone tree.
        const equinox::learner::sample_indexes& stage_correct_samples =
            tree_report.correctly_predicted_samples;

        // 5b. A tree with no leaves, too few correct samples, or too much
        // overlap with an accepted tree is rejected and uses the retry budget.
        // An empty model is treated the same way: it cannot contribute a leaf
        // and must not terminate training before the retry policy is applied.
        if (!stage || tree_report.leaf_count == 0 ||
            tree_report.correct_count < hyperparams_.min_correct ||
            too_similar(stage_correct_samples, accepted_correct_samples,
                        hyperparams_.max_similarity)) {
            // The total for the report is never reset.
            ++_report.rejections;
            // No retries left: stop training.
            if (retries == hyperparams_.max_retries) {
                _report.termination_reason = "max_retries";
                break;
            }
            // Try again with the SAME weights.
            ++retries;
            continue;
        }
        // The tree is accepted, so the run of rejections is over.
        retries = 0;

        // 5d. Keep the tree and its report. Transfer the sample indexes into
        // the private similarity history first; they are no longer needed in
        // the public per-tree report, so release that report vector before
        // storing it. The boost report therefore retains counts but not a
        // second copy of each tree's sample-index set.
        accepted_correct_samples.push_back(
            std::move(tree_report.correctly_predicted_samples));
        equinox::learner::sample_indexes{}.swap(
            tree_report.correctly_predicted_samples);
        // The distribution has already been folded into the boost-level
        // totals above. Accepted per-tree reports do not need to retain a
        // second copy of it, so release its nodes before storing the report.
        std::map<std::uint32_t, std::size_t>{}.swap(
            tree_report.successful_test_complexities);
        model.ensemble_.push_back(std::move(stage));
        _report.tree_reports.push_back(std::move(tree_report));

        // 5e. Evaluate the whole ensemble.

        // A thinker for the new tree only. It refers to the tree inside the
        // ensemble, which is not modified while the thinker is in use.
        const equinox::thinker::tree thinker(model.ensemble_.back(),
                                             prediction_settings);

        // Sums of certainties, used to weight accuracy and precision: over
        // all samples, the classified ones (at least one prediction, right
        // or wrong) and the correct ones.
        double total_certainty = 0;
        double classified_certainty = 0;
        double correct_certainty = 0;
        // All zeros to begin with.
        report::metric metric;

        for (std::size_t i = 0; i < size; ++i) {
            // Merge what the new tree predicts into the earlier trees'
            // result. Merging adds both votes and scores.
            combined[i] += thinker.think(dataset_[i].state);

            // Right means the goal has the best score. A tie counts.
            // {goal} builds the tuple type that is_top() takes.
            const bool correct = combined[i].is_top({dataset_[i].goal});

            // How much this sample counts towards the two scores.
            const double certainty = dataset_[i].certainty;
            total_certainty += certainty;

            if (combined[i].prediction_count() != 0) {
                classified_certainty += certainty;
            }
            if (correct) {
                // The count itself is not weighted.
                ++metric.correct;
                correct_certainty += certainty;
            }

            // Remember C[i] for the next weights. For a wrong sample the top
            // score belongs to some OTHER prediction, so 0 is used instead.
            correct_scores[i] = correct ? combined[i].top_score() : 0.0;
        }

        // Weighted accuracy is over ALL samples. The total is above zero,
        // because there is a sample and every certainty is positive.
        metric.accuracy = correct_certainty / total_certainty;
        // Weighted precision is over CLASSIFIED samples only, and stays 0
        // if there are none, which also avoids dividing by zero.
        if (classified_certainty > 0) {
            metric.precision = correct_certainty / classified_certainty;
        }
        // One metric per accepted tree.
        _report.metrics.push_back(metric);

        // 5f. Stop early when EITHER target is met. If both are met on this
        // stage, report min_accuracy as the deterministic reason.
        if (metric.accuracy >= hyperparams_.min_accuracy) {
            _report.termination_reason = "min_accuracy";
            break;
        }
        if (metric.precision >= hyperparams_.min_precision) {
            _report.termination_reason = "min_precision";
            break;
        }

        // 5g. New weights for the next stage. They are computed from the
        // certainties again, not from the previous weights.
        weights = sample_weights(dataset_, hyperparams_.learning_rate,
                                 correct_scores);
    }

    if (_report.termination_reason.empty()) {
        _report.termination_reason = "max_population";
    }

    // ---- Step 6: the trained ensemble ----
    // Possibly empty, if no tree was ever accepted.
    return model;
}

} // namespace equinox::learner
