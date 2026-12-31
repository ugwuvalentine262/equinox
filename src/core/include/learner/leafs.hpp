// =========================================================================
// learner/leafs.hpp
// =========================================================================
//
// The training side of the leafs (<leafs.hpp>). learner::leafs evaluates one
// terminal branch at a time and appends each valid learned leaf to the model
// destination owned by learner::tree. It does NOT own the model: it keeps a
// reference to the destination supplied at construction.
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
#include <learner/goal_matching.hpp> // goal_matching::result from split evaluation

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
// and sum to 1.0. These are the scores stored in goal-matching matrix records.
using weights = std::vector<double>;

class leafs {
public:
    // The settings for learning the leafs. A plain struct.
    //
    // PRECONDITION: the CALLER ensures that every setting is valid. Nothing
    // is validated, corrected or logged.
    struct hyperparams {
        // Defaults for settings owned by the leaf learner. A leaf prediction
        // is the set of goal tuples expanded from one reached tree leaf, so
        // this default is a per-tree tuple limit. The boosting hyperparams
        // inherit this nested type and expose the same value as
        // boost::hyperparams::defaults::max_tree_prediction.
        struct defaults {
            // Maximum number of accepted goal tuples one tree may return.
            // Zero is meaningful: it disables tuple output for each tree.
            static constexpr std::size_t max_tree_prediction = 50;
        };

        // Maximum accepted goal tuples emitted by one tree's leaf expansion.
        // This is applied while walking the Cartesian product, after filters
        // are checked, so rejected candidates do not consume the allowance.
        // It does not limit the number of trees or the ensemble-wide result.
        // Range: [0, UINT32_MAX]. Default: 50.
        std::uint32_t max_tree_prediction =
            static_cast<std::uint32_t>(defaults::max_tree_prediction);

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

    // Tree-level counts accumulated as valid leaves are added.
    struct report {
        // Number of valid leaves stored in the tree model.
        std::size_t leaf_count = 0;

        // Number of distinct training samples in the common sets of the
        // tree's valid leaves. A sample reaches exactly one terminal branch,
        // so the matching common sets from different leaves cannot overlap.
        std::size_t correct_count = 0;

        // Dataset indexes of those correctly predicted samples. Each valid
        // leaf appends its common sample indexes; the tree learner sorts this
        // vector after all terminal leaves have been processed.
        sample_indexes correctly_predicted_samples;
    };

    // Binds the learner to its inputs. Nothing is copied, read or checked,
    // so all four arguments must outlive this object.
    //
    // The report must outlive this helper. add_leaf() updates it only after a
    // valid leaf has been fully computed and appended.
    //
    // Implement: initialize data_ with data, hyperparams_ with params,
    // report_ with tree_report, and destination_ with destination, in that
    // order.
    leafs(const equinox::dataset& data,
          const hyperparams& params,
          report& tree_report,
          equinox::leafs& destination);

    // Deleted so that a temporary cannot leave a dangling reference.
    leafs(const equinox::dataset&&, const hyperparams&,
          report&, equinox::leafs&) = delete;
    leafs(const equinox::dataset&, const hyperparams&&,
          report&, equinox::leafs&) = delete;
    leafs(const equinox::dataset&, const hyperparams&,
          report&, equinox::leafs&&) = delete;

    // Consumes the goal-matching result already computed for one terminal branch
    // and, if it has a valid complete binding, appends that leaf to the
    // destination bound to this learner. It does not build a matrix or call
    // solve() on a goal_matching instance.
    //
    // `contexts[i]` is the path context for dataset sample i. Samples in the
    // matching's common set reached this leaf, and row i in the goal-matching
    // matrix means derived_concepts[i] in each of their contexts.
    // destination_ was constructed with hyperparams_.goal_concepts and is
    // owned by learner::tree. This helper keeps a reference to it so the node
    // learner can call add_leaf() directly through its learner reference.
    //
    // `matching` is the result solved for this branch by its parent while
    // evaluating a split. Each selected coordinate is {row, column}: the
    // column is a goal tuple position, and the row is a derived-concept
    // index. Therefore bindings[column] is set to row.
    //
    // A binding is valid only when matching.k equals the full goal arity and
    // matching.common_elements is non-empty. Otherwise return nullopt without
    // modifying the destination or report. For a valid binding, the stored
    // leaf score is the arithmetic mean of dataset certainties for the sample
    // indexes in matching.common_elements. The correct_count and
    // correctly_predicted_samples are updated with those distinct samples,
    // and leaf_count increases by one. These report changes happen only after
    // the model leaf is appended.
    std::optional<std::uint32_t> add_leaf(
        const std::vector<context>& contexts,
        const goal_matching::result& matching);

private:
    // nodes already owns a reference to this learner so it can delegate
    // terminal leaves directly. Friendship lets it read the goal-concept
    // configuration needed to build goal-matching matrices, avoiding a second
    // copy or parallel reference in the nodes learner.
    friend class nodes;

    // The training samples. Not owned.
    const equinox::dataset& data_;

    // The settings. Not owned.
    const hyperparams& hyperparams_;

    // The tree-level report being accumulated during leaf construction.
    // Not owned; it is supplied by and must outlive the owning tree learner.
    report& report_;

    // The model being assembled. Not owned; it is created before this helper
    // and moved into the completed tree after node learning has finished.
    equinox::leafs& destination_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_LEAFS_HPP
