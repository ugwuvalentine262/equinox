// ============================================================================
//  boost.hpp
// ============================================================================
//
//  Declares `boost`, the top-level container for a gradient-boosted ensemble
//  of decision trees.
//
//  Role of this type:
//
//    - `boost` is a *model* type, not a trainer or predictor. It holds the
//      trained state (the goal id and the ensemble of decision trees) and
//      knows how to serialize itself.
//
//    - Training is delegated to the nested `boost::learner`, and inference is
//      delegated to the nested `boost::thinker`. Both are forward declared here
//      and defined in their respective implementation headers.
//
//    - Because `learner` and `thinker` are nested types of `boost`, they
//      have access to `boost`'s private ensemble member
//      and can populate / read them directly without extra accessors.
//
//  Serialized boost models record the writer's endianness before their native
//  binary fields. Loading rejects an opposite-endian model. The JSON
//  configuration used alongside a model is text and is not affected.
//
// ============================================================================

#ifndef BOOST_HPP
#define BOOST_HPP

#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <vector>

namespace PhantomX {

// Forward declarations
class decision_tree;
namespace Dataset {
class schema;
class samples;
}

// ----------------------------------------------------------------------------
// boost
//
// The model container for the gradient-boosting algorithm. Training and
// prediction are implemented by the nested learner and thinker types; this
// type owns the model state and serialization operations.
//
// Concretely, a `boost` instance represents a single trained gradient-boosted
// model for one configured goal: it owns the sequence of decision trees that,
// taken together, approximate the target function. The goal identifier itself
// is owned by the accompanying configuration.
// ----------------------------------------------------------------------------
struct boost {

    // ------------------------------------------------------------------------
    // eval
    // ------------------------------------------------------------------------
    //
    // The result of evaluating this ensemble against a dataset.
    struct eval {

        // One dataset sample that the ensemble did not classify as a top
        // prediction, together with the score assigned to the ensemble's
        // highest-scoring prediction for that sample.
        struct misclassified_sample {
            std::size_t sample;
            float error_weight;
        };

        // Certainty-weighted accuracy of the evaluated samples. This is the
        // sum of the certainty values of correctly classified samples divided
        // by the sum of the certainty values of all samples. A tie at the
        // highest score counts as correct.
        float accuracy = 0.0f;

        // Every sample that was not classified correctly. The `sample` field
        // is an index into Dataset::samples; `error_weight` is the difference
        // between the highest predicted score and the score of the sample's
        // actual label.
        std::vector<misclassified_sample> misclassified;
    };

    // ------------------------------------------------------------------------
    // Nested algorithm types (forward declarations)
    // ------------------------------------------------------------------------

    // The gradient boosting learning algorithm. Defined in its own header.
    // Fills in `ensemble_` when training.
    class learner;

    // The gradient boosting prediction algorithm. Defined in its own header.
    // Reads `ensemble_` when predicting.
    class thinker;

private:

    // ------------------------------------------------------------------------
    // State
    // ------------------------------------------------------------------------

    // The collection of decision-tree models that make up the gradient
    // boosting ensemble. One entry per boosting stage.
    // The decision-tree models that make up the boosting model,
    // ordered by boosting stage. Populated by `boost::learner` and consumed
    // by `boost::thinker`.
    std::vector<decision_tree> ensemble_;

public:

    // ------------------------------------------------------------------------
    // Evaluation
    // ------------------------------------------------------------------------

    // Evaluates the ensemble against every sample in `samples` using
    // `_schema` to interpret the sample's compact target IDs.
    //
    // For each sample, the ensemble's prediction result is checked with
    // `decision_tree::thinker::result::top()`. That method converts
    // sample.y IDs through config.y into the label hashes used by predictions
    // and accepts every label tied for the highest score.
    //
    // The returned accuracy is certainty-weighted: it is the sum of
        // `Dataset::samples::sample::certainty` for correctly classified samples divided by
    // the sum of certainty for every sample. For each incorrect sample,
    // `error_weight` is the highest prediction score (the misclassified
    // weight) minus the score of the actual label, or the highest score minus
    // zero when the actual label was not predicted.
    //
    // Invalid or empty inputs produce a default eval result with zero
    // accuracy and no misclassified samples.
    eval evaluate(const Dataset::samples& samples,
                  const Dataset::schema& _schema) const;

    // ------------------------------------------------------------------------
    // Serialization
    // ------------------------------------------------------------------------

    // Writes the nodes and leaf data of the gradient boosting model
    // to the specified output-stream. Returns true iff the
    // operation completed successfully.
    //
    // Every tree in the ensemble is serialized; each tree delegates to
    // `decision_tree::write()`. The goal identifier is part of configuration.
    bool write(std::ostream& _os) const;

    // Reads the nodes and leaf data of the gradient boosting model
    // from the specified input-stream. Returns true iff the
    // operation completed successfully.
    //
    // Reconstructs every tree in the ensemble from the stream; each tree
    // delegates to `decision_tree::read()`.
    bool read(std::istream& _is);
};

} // namespace PhantomX

#endif // BOOST_HPP
