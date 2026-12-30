// ============================================================================
// goal_matching_utils.cpp
// ============================================================================
//
// Shared matrix construction for candidate-split scoring. Each matrix cell
// records only samples whose target value occurs in the overlap between that
// goal position's configured input concept and the cell's path-derived
// concept. Its score is the sample's training weight divided by the number of
// constants in that overlap. The node learner passes the matching produced
// here directly to the leaf learner, which does not rebuild it.
// ============================================================================

#include "goal_matching_utils.hpp"

#include <algorithm> // std::binary_search, std::sort
#include <cstddef>   // std::size_t
#include <cstdint>   // std::uint32_t
#include <cmath>     // std::isfinite
#include <limits>    // std::numeric_limits
#include <vector>    // std::vector

namespace equinox::learner {

goal_matching::matrix make_goal_matching_matrix(
    const equinox::dataset& data,
    const equinox::goal_concept_vector& goal_concepts,
    const weights& sample_weights,
    const sample_indexes& samples,
    const std::vector<std::size_t>& derived_concept_indexes,
    const std::vector<context>& contexts) {
    // There are no rows to score when the branch has no samples. In normal
    // tree growth such a branch is rejected before this helper is called, but
    // returning the natural empty shape keeps this utility well-defined.
    if (samples.empty()) {
        return {};
    }

    // Contexts in one branch have identical path shape. Use the first branch
    // sample to establish the row count, while excluding entries that cannot
    // be named by the uint16_t bindings in the serialized leaf model.
    const std::size_t first_sample = samples.front();
    const std::size_t bindable_row_count = std::min<std::size_t>(
        contexts.at(first_sample).derived_concepts.size(),
        static_cast<std::size_t>(std::numeric_limits<std::uint16_t>::max()) + 1);
    const std::size_t row_count = derived_concept_indexes.size();
    const std::size_t column_count = goal_concepts.size();

    // Allocate every row with the same number of goal-position columns.
    // This produces a rectangular matrix even when some cells remain empty.
    goal_matching::matrix cells(
        row_count, std::vector<goal_matching::set>(column_count));

    // Sort a local copy so every cell is emitted in the order required by the
    // goal-matching solver. The branch list itself is kept unchanged for the
    // recursive tree algorithm.
    sample_indexes ordered_samples = samples;
    std::sort(ordered_samples.begin(), ordered_samples.end());

    // For every sample, selected derived-concept row, and goal-position
    // column, form the overlap with the original entry named by
    // derived_concept_indexes[row].
    // The target must occur in that overlap, which ensures the target is both
    // available to the input-state goal concept and admitted by this path's
    // derived concept. Each sample appears at most once in each cell.
    for (const std::uint32_t sample_index : ordered_samples) {
        const std::size_t sample = sample_index;
        const equinox::dataset::sample& example = data[sample];
        const context& sample_context = contexts.at(sample);

        for (std::size_t row = 0; row < row_count; ++row) {
            const std::size_t derived_index = derived_concept_indexes[row];
            if (derived_index >= bindable_row_count) {
                continue;
            }
            const equinox::state::arg_vector& derived_constants =
                sample_context.derived_concepts[derived_index];

            for (std::size_t column = 0; column < column_count; ++column) {
                const equinox::state::arg_vector* goal_values =
                    example.state.find_concept(goal_concepts[column]);
                if (goal_values == nullptr) {
                    continue;
                }

                equinox::state::arg_vector overlap;
                equinox::state::intersect(*goal_values, derived_constants,
                                          overlap);
                if (overlap.empty() ||
                    !std::binary_search(overlap.begin(), overlap.end(),
                                        example.goal[column])) {
                    continue;
                }

                // A zero training weight carries no matching-score evidence and
                // is omitted. Dividing by overlap size makes a sample's
                // contribution smaller when that row/column binding permits
                // more candidate constants.
                const double cell_score =
                    sample_weights[sample] /
                    static_cast<double>(overlap.size());
                if (cell_score > 0.0 && std::isfinite(cell_score)) {
                    cells[row][column].push_back(
                        goal_matching::element{sample_index, cell_score});
                }
            }
        }
    }

    return cells;
}

} // namespace equinox::learner
