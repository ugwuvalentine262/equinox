// =========================================================================
// learner/leafs.hpp
// =========================================================================
//
// The training side of the leafs (<leafs.hpp>). learner::leafs evaluates one
// terminal branch at a time and appends each valid learned leaf to a model
// owned by learner::tree. It does NOT keep the model: the caller supplies the
// destination to add_leaf().
//
// Names: inside namespace equinox::learner, `leafs` means the class
// declared HERE; the model must be written equinox::leafs.
//
// This header only DECLARES things. Implement in learner/leafs.cpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_LEAFS_HPP
#define EQUINOX_LEARNER_LEAFS_HPP

#include <cstddef>    // std::size_t
#include <cstdint>    // std::uint32_t
#include <optional>   // std::optional
#include <vector>     // std::vector

#include <leafs.hpp>  // equinox::leafs, equinox::goal_concept_vector
#include <learner/objective.hpp> // objective::result from split evaluation

// Forward declaration: only references to a dataset are used here.
// leafs.cpp must include <dataset.hpp> to read it.
namespace equinox { class dataset; }

namespace equinox::learner {

struct context;

// Indexes of samples in the dataset (i as in dataset[i], from 0). The
// caller guarantees that every index fits 32 bits.
using sample_indexes = std::vector<std::uint32_t>;

// Per-sample training weights. Entry i is the weight of dataset sample i.
// The tree learner supplies one value per sample; weights are non-negative
// and sum to 1.0. These are the scores stored in objective matrix records.
using weights = std::vector<double>;

class leafs {
public:
    // The settings for learning the leafs. A plain struct.
    //
    // PRECONDITION: the CALLER ensures that every setting is valid. Nothing
    // is validated, corrected or logged.
    struct hyperparams {
        // The concept predicate of each goal tuple index: entry j is the
        // concept for argument j of the goal. Its size is the arity.
        //
        // MUST NOT BE EMPTY.
        // Default: EMPTY, so it must be filled in before training.
        equinox::goal_concept_vector goal_concepts = {};

    protected:
        // Protected: only a derived struct can default-construct this one.
        // Callers make a boost::hyperparams, which derives from this.
        // Copying stays public.
        hyperparams() = default;
    };

    // Tree-level report fields accumulated as valid leaves are added.
    struct report {
        // Number of leafs of the tree.
        std::size_t leaf_count = 0;

        // Samples for which the tree gave at least one prediction.
        std::size_t classified_count = 0;

        // Samples whose goal is among the tops of the result.
        std::size_t correct_count = 0;

        // Indexes of the correct samples, sorted ascending, no duplicates.
        sample_indexes correct_samples;

        // Certainty of the correct samples / certainty of the classified
        // samples, in [0, 1]. 0 if classified_count is 0.
        double precision = 0;
    };

    // Running values accumulated across the valid leaves of one tree.
    // learner::tree creates one object before visiting terminal nodes and
    // passes the same object to every add_leaf() call. add_leaf() stages the
    // values for a candidate leaf locally; only after a valid leaf has been
    // appended does it merge them into this accumulator and copy the public
    // totals into the report reference owned by learner::leafs. Invalid leafs
    // leave both objects unchanged.
    struct accumulation {
        // Distinct branch samples for which at least one prediction is
        // produced by this leaf's complete binding. A sample is counted once
        // even if it matches several bound goals.
        std::size_t classified_count = 0;

        // Distinct classified samples whose complete goal is in the leaf's
        // common objective intersection.
        std::size_t correct_count = 0;

        // Dataset indexes of correct samples accumulated so far. Valid leaves
        // partition training samples, so there are no duplicates; sort once
        // after every leaf has been visited.
        sample_indexes correct_samples;

        // Certainty denominators/numerators used to compute tree-level
        // precision as correct_certainty / classified_certainty. The report
        // stores only the final ratio, so these totals are merged as each
        // valid leaf is appended.
        double classified_certainty = 0.0;
        double correct_certainty = 0.0;
    };

    // Binds the learner to its inputs. Nothing is copied, read or checked,
    // so all four arguments must outlive this object.
    //
    // The report must outlive this helper. add_leaf() updates it only after a
    // valid leaf has been fully computed and appended.
    //
    // Implement: initialize data_ with data, weights_ with sample_weights,
    // hyperparams_ with params, and report_ with tree_report, in that order.
    leafs(const equinox::dataset& data,
          const weights& sample_weights,
          const hyperparams& params,
          report& tree_report);

    // Deleted so that a temporary cannot leave a dangling reference.
    leafs(const equinox::dataset&&, const weights&, const hyperparams&, report&) = delete;
    leafs(const equinox::dataset&, const weights&&, const hyperparams&, report&) = delete;
    leafs(const equinox::dataset&, const weights&, const hyperparams&&, report&) = delete;

    // Consumes the objective result already computed for one terminal branch
    // and, if it has a valid complete binding, appends that leaf to
    // `destination`. It does not build a matrix or call objective::solve.
    //
    // `samples` contains the dataset indexes that reached this node.
    // `contexts[i]` is the path context for dataset sample i. Contexts for the
    // branch samples have aligned derived_concepts indexes: row i in the
    // objective matrix means derived_concepts[i] in every such context.
    // `destination` was constructed with hyperparams_.goal_concepts and is
    // owned by learner::tree, not by this helper.
    //
    // `matching` is the result solved for this branch by its parent while
    // evaluating a split. Its selected_cells are matrix row/column
    // coordinates. Convert them to bindings by setting bindings[column] to
    // the selected row. A binding is valid only when matching.k equals the
    // full data_.goal_arity() AND matching.common_elements is non-empty. A
    // partial selection or empty common set is invalid: return nullopt and do
    // not append anything. Otherwise append one leaf and return its zero-based
    // index in `destination`.
    //
    // `score` is the exact branch objective score computed with `matching`.
    // It is passed for context and consistency; it is NOT automatically the
    // model leaf's prediction score. The latter has a separate, still-open
    // formula below.
    //
    // IMPORTANT: the formula/utility that converts a valid binding and its
    // common samples into the model's stored leaf score has NOT BEEN DEFINED.
    // equinox::leafs::add_ requires a score in (0, 1]. Do not invent or
    // duplicate a formula here; that score rule must be specified before this
    // method can be implemented. Until then, binding validity is defined by
    // objective.hpp and objective_utils.hpp, but score production remains
    // open.
    //
    // `_accumulation` is the tree's running accumulator. After deriving the
    // complete binding and leaf score, compute this leaf's classified sample
    // set (samples that match at least one bound goal) and correct sample set
    // (the objective common_elements). Stage their counts and certainty sums
    // locally. If the leaf is invalid or cannot be appended, neither the
    // accumulator nor the tree report changes. Once append succeeds, merge
    // the staged values into `_accumulation`, increment leaf_count, and copy
    // cumulative counts, correct indexes and precision into report_.
    std::optional<std::uint32_t> add_leaf(
        equinox::leafs& destination,
        const sample_indexes& samples,
        const std::vector<context>& contexts,
        const objective::result& matching,
        double score,
        accumulation& _accumulation);

private:
    // The training samples. Not owned.
    const equinox::dataset& data_;

    // The training weights. Not owned; one per sample in data_.
    const weights& weights_;

    // The settings. Not owned.
    const hyperparams& hyperparams_;

    // The tree-level report being accumulated during leaf construction.
    // Not owned; it is supplied by and must outlive the owning tree learner.
    report& report_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_LEAFS_HPP
