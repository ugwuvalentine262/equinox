// ============================================================================
//  boost.cpp
// ============================================================================
//
//  Implements `boost::learner`, declared in boost.hpp: the learner for our
//  custom boosting-based algorithm (this is NOT gradient boosting).
//
//  What is implemented here:
//
//    - the constructor,
//    - every hyper-parameter setter (with its validation rule),
//    - every hyper-parameter getter.
//
// ============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <utility>

#include <learner/decision_tree.hpp>
#include <learner/boost.hpp>

namespace PhantomX {

// ------------------------------------------------------------------------
// Constructor
// ------------------------------------------------------------------------

// Stores references to the dataset and feature configuration (neither is
// copied, so both must outlive the learner). The goal identifier is owned by
// the configuration and is not duplicated in the learner.
//
// Every other member keeps the default value given by its in-class
// initializer in boost.hpp:
//
//     max_features_      = -1    (no limit)
//     min_samples_leaf_  = -1    (constraint ignored)
//     min_samples_split_ = -1    (constraint ignored)
//     growth_            = 2.5
//     max_population_    = 20
//     min_accuracy_      = 0.5
//
// `ensemble_` starts out empty; it is filled in by `learn()`.
boost::learner::learner(const Dataset::samples& samples,
                        const Dataset::schema& _schema)
    : dataset_(samples),
      config_(_schema)
{
}

// ------------------------------------------------------------------------
// Hyper-parameter setters
//
// Each setter returns true iff the argument is accepted. A rejected
// argument leaves the stored value UNCHANGED.
// ------------------------------------------------------------------------

// Accepts any non-zero value. A negative value is accepted but means
// "no limit" (every feature is considered at every split). Only zero is
// rejected, since considering zero features per split is meaningless.
// The rule is inherited from `decision_tree::learner`.
bool boost::learner::set_max_features(int i)
{
    if (i == 0)
        return false;

    max_features_ = i;
    return true;
}

// Accepts any non-zero value. A negative value is accepted but disables
// the constraint. Only zero is rejected, since a leaf must hold at least
// one sample. The rule is inherited from `decision_tree::learner`.
bool boost::learner::set_min_samples_leaf(int i)
{
    if (i == 0)
        return false;

    min_samples_leaf_ = i;
    return true;
}

// Accepts any non-zero value. A negative value is accepted but disables
// the constraint. Only zero is rejected. The rule is inherited from
// `decision_tree::learner`.
bool boost::learner::set_min_samples_split(int i)
{
    if (i == 0)
        return false;

    min_samples_split_ = i;
    return true;
}

// Accepts only values strictly greater than 0 (the constant `k` in
// f(x) = e^(k * x) - 1 must be positive for f to be increasing on
// (0, 1]). Written as a positive comparison so that NaN is rejected too:
// every comparison involving NaN is false.
bool boost::learner::set_growth_rate(float v)
{
    if (!(v > 0.0f))
        return false;

    growth_ = v;
    return true;
}

// Accepts only values strictly greater than 0: an ensemble that may hold
// at most zero (or a negative number of) trees is meaningless.
bool boost::learner::set_max_population(int i)
{
    if (i <= 0)
        return false;

    max_population_ = i;
    return true;
}

// Accepts only values in the half-open range (0, 1]: strictly greater
// than 0 and less than or equal to 1. Written as a positive range check
// so that NaN is rejected too (every comparison involving NaN is false).
bool boost::learner::set_min_accuracy(float v)
{
    if (!(v > 0.0f && v <= 1.0f))
        return false;

    min_accuracy_ = v;
    return true;
}

// ------------------------------------------------------------------------
// Hyper-parameter getters
//
// Each getter simply returns the value currently stored in the matching
// member. They never modify the learner and never fail.
// ------------------------------------------------------------------------

// Returns `max_features_`. A negative value means "no limit".
int boost::learner::get_max_features() const
{
    return max_features_;
}

// Returns `min_samples_leaf_`. A negative value means the constraint is
// ignored.
int boost::learner::get_min_samples_leaf() const
{
    return min_samples_leaf_;
}

// Returns `min_samples_split_`. A negative value means the constraint is
// ignored.
int boost::learner::get_min_samples_split() const
{
    return min_samples_split_;
}

// Returns `growth_`. Always strictly greater than 0, because the setter
// rejects anything else and the default is 2.5.
float boost::learner::get_growth_rate() const
{
    return growth_;
}

// Returns `max_population_`. Always strictly greater than 0, because the
// setter rejects anything else and the default is 20.
int boost::learner::get_max_population() const
{
    return max_population_;
}

// Returns `min_accuracy_`. Always in the range (0, 1], because the setter
// rejects anything else and the default is 0.5.
float boost::learner::get_min_accuracy() const
{
    return min_accuracy_;
}

// ------------------------------------------------------------------------
// Public interface
// ------------------------------------------------------------------------

// Trains the boosting model: grows up to `max_population_` decision trees
// for the goal described by `config_`, pushes them into `ensemble_` one stage at a
// time, evaluates the growing ensemble, and returns the resulting model.
//
// The caller-provided JSON report is rebuilt for this training run. Each
// decision tree is trained using the current sample-weight distribution. Once
// that tree has been added, the complete ensemble is evaluated. Misclassified
// samples then receive new weights before the next tree is trained. The report
// contains exactly two top-level fields: `training` is populated here, while
// `testing` is populated by the command-line learner after training finishes.
boost boost::learner::learn(nlohmann::json& _report)
{
    // Always return the complete two-section report shape, including when
    // validation below rejects the dataset or configuration. The boost learner
    // owns the training section; the command-line orchestration layer later
    // fills the testing section without adding any third top-level field.
    _report = nlohmann::json::object();
    _report["training"] = nlohmann::json::object();
    _report["training"]["dataset_size"] = dataset_.size();
    _report["training"]["hyperparameter"] = {
        {"max_features", get_max_features()},
        {"min_samples_leaf", get_min_samples_leaf()},
        {"min_samples_split", get_min_samples_split()},
        {"growth_rate", get_growth_rate()},
        {"max_population", get_max_population()},
        {"min_accuracy", get_min_accuracy()}
    };
    _report["training"]["population"] = 0;
    // One metrics entry is appended after every boosting iteration. Keeping
    // accuracy and misclassification count together ensures that both values
    // describe the same growing ensemble, rather than relying on parallel
    // arrays that could drift out of alignment.
    _report["training"]["metrics"] = nlohmann::json::array();
    _report["training"]["decision_tree_reports"] = nlohmann::json::array();
    _report["testing"] = nullptr;

    // Invalid dataset or configuration?
    if (!static_cast<bool>(dataset_) ||
        !static_cast<bool>(config_)) {
        return {};
    }

    boost model;
    // Start with a uniform distribution. Every sample has the same influence
    // on the first tree; later iterations selectively replace the weights of
    // misclassified samples and then normalize the complete vector.
    decision_tree::learner::weights weights(
        dataset_.size(), 1.0 / dataset_.size());

    decision_tree::learner dtl(dataset_, config_, weights);

    // Set hyperparameters.
    dtl.set_growth_rate(get_growth_rate());
    dtl.set_min_samples_split(get_min_samples_split());
    dtl.set_min_samples_leaf(get_min_samples_leaf());
    dtl.set_max_features(get_max_features());

    float accuracy = 0.0f;
    int population = 0;

    // Stop when the ensemble reaches the requested accuracy or when the
    // maximum number of trees has been trained.
    while (accuracy < min_accuracy_ && population < max_population_) {
        // Train exactly one tree using the current weight distribution. The
        // decision-tree learner writes its own per-tree JSON report.
        nlohmann::json tree_report;
        decision_tree tree = dtl.learn(tree_report);
        model.ensemble_.push_back(std::move(tree));

        // Evaluate the entire ensemble, not only the newly trained tree. This
        // is the accuracy that controls the stopping condition and is also
        // recorded in the boosting report.
        const boost::eval evaluation = model.evaluate(dataset_, config_);
        accuracy = evaluation.accuracy;
        ++population;

        // Record the evaluation produced immediately after adding this tree.
        // `accuracy` is the ensemble's certainty-weighted accuracy, while
        // `misclassified` is the plain number of samples not in the evaluation
        // result's correct set. Both belong to one metrics object for this
        // boosting population.
        _report["training"]["metrics"].push_back({
            {"accuracy", evaluation.accuracy},
            {"misclassified", evaluation.misclassified.size()}
        });
        _report["training"]["decision_tree_reports"].push_back(std::move(tree_report));
        _report["training"]["population"] = population;

        // Reweight only samples returned by evaluate() as misclassified.
        // For each such sample, multiply its current weight by:
        //
        //     exp(sqrt(error_weight))
        //
        // Correctly classified samples retain their existing weights. The
        // complete vector is normalized afterward so it again forms a valid
        // distribution for the next decision tree.
        for (const auto& misclassified : evaluation.misclassified) {
            if (misclassified.sample >= weights.size()) continue;

            // A valid misclassification margin is non-negative. Clamping also
            // protects sqrt() if a manually constructed evaluation contains a
            // small negative floating-point value.
            const float error_weight =
                std::max(0.0f, misclassified.error_weight);
            weights[misclassified.sample] *=
                std::exp(std::sqrt(error_weight));
        }

        const double total_weight = std::accumulate(
            weights.begin(), weights.end(), 0.0);
        if (total_weight > 0.0) {
            for (double& weight : weights) {
                weight /= total_weight;
            }
        }
    }

    return model;
}

} // namespace PhantomX
