// ============================================================================
// learner/leafs.cpp
// ============================================================================
//
// Training-side construction of the leaf records stored by equinox::leafs.
//
// The recursive node learner already evaluated each branch with the exact
// goal-matching solver. When a branch becomes terminal, it passes that result
// here instead of asking the leaf learner to rebuild or solve goal matching
// matrix. A complete result tells us which path-derived concept belongs to
// each position in the goal tuple, while its common sample set tells us which
// training examples support that binding.
//
// A model binding is indexed by goal position and stores a derived-concept
// index. Objective coordinates are written as {row, column}, where row is a
// derived-concept index and column is a goal position. The conversion is
// therefore bindings[column] = row.
//
// The model score for a leaf is the arithmetic mean of the dataset
// certainties of the samples in the matching's common set. Since valid
// datasets require every certainty to be in (0, 1], a nonempty common set
// produces a score in the interval required by equinox::leafs::add_().
// ============================================================================

#include <learner/leafs.hpp>

#include <algorithm>    // std::find
#include <cmath>       // std::isfinite
#include <cstddef>     // std::size_t
#include <cstdint>     // fixed-width indexes
#include <limits>      // std::numeric_limits
#include <vector>      // std::vector

#include <dataset.hpp> // Full dataset and sample definitions

#include "context.hpp" // Full learner context definition

namespace equinox::learner {

// Bind the leaf helper to the objects owned by the tree learner. These are
// references by design: constructing the helper copies no training data,
// weights, configuration, report state, or destination model.
leafs::leafs(const equinox::dataset& data,
             const hyperparams& params,
             report& tree_report,
             equinox::leafs& destination)
    : data_(data),
      hyperparams_(params),
      report_(tree_report),
      destination_(destination) {}

// Append one terminal branch as a model leaf when its inherited goal matching
// result gives a complete and supported binding. Every check and every value
// needed for the report is staged before the destination is changed. Once
// add_ succeeds, the remaining report updates are non-allocating scalar
// increments, so a failed or invalid candidate cannot leave a partial report.
std::optional<std::uint32_t> leafs::add_leaf(
    const std::vector<context>& contexts,
    const goal_matching::result& matching) {
    // The model's arity comes from its shared goal-concept vector. The
    // configured vector should match the dataset arity, but checking all
    // three here also protects this helper if it is called outside the tree
    // learner's normal validation path.
    const std::size_t arity = data_.goal_arity();
    if (arity == 0 || hyperparams_.goal_concepts.size() != arity ||
        destination_.goal_concepts_.size() != arity) {
        return std::nullopt;
    }

    // A full assignment has exactly one selected coordinate for every goal
    // position. Even a full-sized coordinate vector is not sufficient if the
    // matching's explicit matched count is partial, or if no training sample
    // survives all selected cells.
    if (matching.k != arity || matching.selected_cells.size() != arity ||
        matching.common_elements.empty()) {
        return std::nullopt;
    }

    // Leaf nodes store their indexes in 32 bits, so the model can hold at
    // most 2^32 leaves, with valid indexes from zero through UINT32_MAX.
    // report_.leaf_count is also the next append index because every accepted
    // leaf is appended exactly once and invalid candidates append nothing.
    constexpr std::uint64_t maximum_leaf_count = std::uint64_t{1} << 32;
    if (static_cast<std::uint64_t>(report_.leaf_count) >=
        maximum_leaf_count) {
        return std::nullopt;
    }
    const std::uint32_t leaf_index =
        static_cast<std::uint32_t>(report_.leaf_count);

    // Prepare a slot for every goal position. A sentinel lets us detect any
    // missing column after reading the selected coordinates. The chosen row
    // itself is the uint16_t model binding, so reject values that cannot be
    // represented by the serialized model format.
    constexpr std::size_t unassigned =
        std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> row_for_column(arity, unassigned);
    std::vector<std::size_t> selected_rows;
    selected_rows.reserve(arity);
    for (const goal_matching::coordinate& selected : matching.selected_cells) {
        if (selected.row > static_cast<std::size_t>(
                               std::numeric_limits<std::uint16_t>::max()) ||
            selected.column >= arity ||
            row_for_column[selected.column] != unassigned ||
            std::find(selected_rows.begin(), selected_rows.end(), selected.row) !=
                selected_rows.end()) {
            return std::nullopt;
        }
        row_for_column[selected.column] = selected.row;
        selected_rows.push_back(selected.row);
    }

    // Convert the validated coordinate mapping into the exact flat model
    // record layout: one derived-concept index for each goal position. Also
    // verify the referenced derived concept exists in every common sample's
    // path context. Objective construction guarantees this in normal tree
    // training; validating it here prevents a malformed result from creating
    // a model that the thinker cannot safely use.
    equinox::leafs::binding_vector bindings;
    bindings.reserve(arity);
    for (std::size_t column = 0; column < arity; ++column) {
        if (row_for_column[column] == unassigned) {
            return std::nullopt;
        }
        bindings.push_back(static_cast<std::uint16_t>(row_for_column[column]));
    }

    // Sum the certainty of each distinct common sample. goal_matching::set is
    // specified as sorted by sample with no duplicates; the loop uses those
    // dataset indexes directly, and validates their bounds before access.
    // The average deliberately uses certainty rather than the boosting
    // weight stored in goal_matching::element::score.
    double certainty_sum = 0.0;
    std::size_t previous_sample = 0;
    bool have_previous_sample = false;
    for (const goal_matching::element& common : matching.common_elements) {
        const std::size_t sample_index =
            static_cast<std::size_t>(common.sample);
        if (sample_index >= data_.size() || sample_index >= contexts.size() ||
            (have_previous_sample && sample_index <= previous_sample)) {
            return std::nullopt;
        }
        previous_sample = sample_index;
        have_previous_sample = true;

        // Every selected derived-concept row must exist in the context of
        // every sample claimed to be in the common intersection.
        const context& sample_context = contexts[sample_index];
        for (const std::uint16_t derived_index : bindings) {
            if (derived_index >= sample_context.derived_concepts.size()) {
                return std::nullopt;
            }
        }

        const double certainty = data_[sample_index].certainty;
        if (!std::isfinite(certainty) || certainty <= 0.0 || certainty > 1.0) {
            return std::nullopt;
        }
        certainty_sum += certainty;
    }

    // The common set was checked nonempty above. Consequently its mean is
    // positive, finite, and at most one for every valid dataset.
    const double leaf_score =
        certainty_sum / static_cast<double>(matching.common_elements.size());
    if (!std::isfinite(leaf_score) || leaf_score <= 0.0 || leaf_score > 1.0) {
        return std::nullopt;
    }

    // Keep the report count representable. This check is normally redundant
    // because a dataset cannot contain more than size_t samples and matching
    // common sets cannot contain more than the dataset, but it makes the
    // post-append update explicitly safe on every supported platform.
    if (matching.common_elements.size() >
        std::numeric_limits<std::size_t>::max() - report_.correct_count) {
        return std::nullopt;
    }
    if (matching.common_elements.size() >
        std::numeric_limits<std::size_t>::max() -
            report_.correctly_predicted_samples.size()) {
        return std::nullopt;
    }

    // Reserve the report's sample-index storage before mutating the model.
    // After this succeeds, appending the uint32 indexes below cannot allocate,
    // so a successfully appended model leaf and its report stay in sync.
    report_.correctly_predicted_samples.reserve(
        report_.correctly_predicted_samples.size() +
        matching.common_elements.size());

    // add_ is the only operation that mutates the model. It may allocate and
    // throw; in that case no report value has changed. Once it returns, the
    // corresponding leaf index, counters, and sample indexes are committed.
    destination_.add_(bindings, leaf_score);
    ++report_.leaf_count;
    report_.correct_count += matching.common_elements.size();
    for (const goal_matching::element& common : matching.common_elements) {
        report_.correctly_predicted_samples.push_back(common.sample);
    }
    return leaf_index;
}

} // namespace equinox::learner
