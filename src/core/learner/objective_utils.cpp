// ============================================================================
// objective_utils.cpp
// ============================================================================
//
// Shared matrix construction for candidate-split scoring. The terminal leaf
// callback receives the matching produced here and does not rebuild it.
// ============================================================================

#include "objective_utils.hpp"

#include <algorithm> // std::binary_search, std::sort
#include <cstddef>   // std::size_t
#include <cstdint>   // std::uint32_t
#include <limits>    // std::numeric_limits
#include <vector>    // std::vector

namespace equinox::learner {

objective::matrix make_objective_matrix(
    const equinox::dataset& data,
    const weights& sample_weights,
    const sample_indexes& samples,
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
    const std::size_t row_count = std::min<std::size_t>(
        contexts.at(first_sample).derived_concepts.size(),
        static_cast<std::size_t>(std::numeric_limits<std::uint16_t>::max()) + 1);
    const std::size_t column_count = data.goal_arity();

    // Allocate every row with the same number of goal-position columns.
    // This produces a rectangular matrix even when some cells remain empty.
    objective::matrix cells(row_count,
                            std::vector<objective::set>(column_count));

    // Sort a local copy so every cell is emitted in the order required by the
    // objective solver. The branch list itself is kept unchanged for the
    // recursive tree algorithm.
    sample_indexes ordered_samples = samples;
    std::sort(ordered_samples.begin(), ordered_samples.end());

    // For each sample and each bindable derived concept, record every goal
    // position whose value occurs in that concept's sorted constants.
    // A sample can appear at most once in a given cell because each sample
    // has exactly one goal value at each goal position.
    for (const std::uint32_t sample_index : ordered_samples) {
        const std::size_t sample = sample_index;
        const equinox::dataset::sample& example = data[sample];
        const context& sample_context = contexts.at(sample);

        for (std::size_t row = 0; row < row_count; ++row) {
            const equinox::state::arg_vector& constants =
                sample_context.derived_concepts[row];

            for (std::size_t column = 0; column < column_count; ++column) {
                if (std::binary_search(constants.begin(), constants.end(),
                                       example.goal[column])) {
                    cells[row][column].push_back(
                        objective::element{sample_index,
                                           sample_weights[sample]});
                }
            }
        }
    }

    return cells;
}

} // namespace equinox::learner
