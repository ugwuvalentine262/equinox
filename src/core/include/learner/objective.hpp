// =========================================================================
// learner/objective.hpp
// =========================================================================
//
// The exact weighted-set matching utility used to evaluate a branch of a
// candidate split and to choose a leaf's goal bindings.
//
// A matrix row names one bindable derived concept in the contexts at that
// branch. Since a model binding is uint16_t, only derived indexes 0 through
// 65535 can be rows. A matrix column names one position of the dataset goal
// tuple. Cell (i, j) contains branch samples for which the target at goal
// position j appears in the intersection of the configured goal concept for
// j and derived_concepts[i]. Each record's score is the sample's training
// weight divided by the size of that intersection. Zero-score records are
// omitted. Every cell is ordered by sample index and has no repeated sample.
//
// A selection chooses exactly k cells, with no two in the same row or column.
// Its common set is the intersection of the selected cells' sample indexes.
// For each sample that survives, its resulting score is the sum of its score
// in every selected cell. The best selection maximizes the sum of those
// accumulated scores. Ties may resolve either way. The selected cell in
// column j says which derived concept binds goal position j.
//
// For a leaf, k is the goal arity: every goal position must be bound to a
// different derived concept. A leaf is valid only when a full selection is
// returned AND its common set is non-empty. A full row/column assignment
// with an empty common set is not a valid leaf. For split evaluation, an
// empty common set has score zero.
//
// Exact solver outline for learner/objective.cpp:
//   1. Validate the rectangular shape, column cap, k, sorted unique cell
//      records, and finite non-negative scores. Invalid input returns {}.
//   2. Seed the incumbent with a greedy valid k-cell assignment. Repeatedly
//      choose the unused row/column cell with the heaviest intersection with
//      the current common set; the first chosen cell initializes that set.
//      A zero-weight/empty intersection is still a valid assignment seed.
//   3. Process rows in order with rolling DP layers. A state contains a mask
//      of used columns, the current common set with per-sample accumulated
//      scores, and the selected coordinates. From each state, either skip
//      this row or select one cell in an unused column. Prune transitions
//      that cannot still reach exactly k selections with the remaining rows.
//   4. For a nonempty selection, intersect the current common set with the
//      added cell using a linear two-pointer scan by sample index. For each
//      surviving sample, add the new cell's score to its accumulated score.
//   5. For states with the same used-column mask, discard a state only when
//      another state has a superset of its samples and an equal-or-greater
//      accumulated score for every sample in the smaller set. Future
//      intersections preserve this dominance relation and add the same
//      future cell scores to samples shared by both states.
//   6. Do not prune a partial state by its current total score: another cell
//      adds score to surviving samples, so a partial total may increase.
//      Complete k-cell states compete directly for the incumbent and are not
//      added to the DP layer. Return the best complete assignment, with its
//      coordinates sorted by row and k set to the number selected.
//
// The 20-column cap bounds the number of used-column-mask buckets, but not
// the number of nondominated states in each bucket. That state count can grow
// with the number of rows, so runtime and memory use may still grow
// substantially with larger matrices. This file declares only; implementation
// belongs in learner/objective.cpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_OBJECTIVE_HPP
#define EQUINOX_LEARNER_OBJECTIVE_HPP

#include <cstddef>  // std::size_t
#include <cstdint>  // std::uint32_t
#include <vector>   // std::vector

namespace equinox::learner::objective {

// One sample in a matrix cell. The sample index identifies the record and
// orders it. `score` is this cell's contribution; a selected-cell
// intersection adds the contributions for each surviving sample.
struct element {
    std::uint32_t sample;
    double score;
};

// Sorted by sample ascending, with at most one record per sample.
using set = std::vector<element>;

// Rectangular table, addressed as matrix[row][column]. It may have zero rows
// when the current contexts have no derived concepts. A non-empty matrix must
// have the same number of columns in every row.
using matrix = std::vector<std::vector<set>>;

struct coordinate {
    std::size_t row;
    std::size_t column;
};

struct result {
    // The sample intersection of the selected cells, with each surviving
    // sample's score equal to the sum of its selected-cell contributions.
    // Empty means no sample satisfies every selected binding. Such a result
    // is not a valid leaf, though it still has a defined zero score for split
    // comparison.
    set common_elements;

    // One selected cell per matched column, sorted by increasing row. No row
    // or column occurs twice. For a full leaf binding, column j maps to the
    // derived-concept index in the selected coordinate's row.
    std::vector<coordinate> selected_cells;

    // Number of cells selected. Zero is the no-solution sentinel. A caller
    // requesting k > 0 accepts a full assignment only when this equals k.
    std::size_t k = 0;

    // Sum of accumulated record scores in common_elements.
    static double weighted_sum(const set& elements) noexcept;
};

// Selects exactly k cells with distinct rows and columns, maximizing the
// weighted sum of their common sample intersection.
//
// The input must be rectangular, have at least one column, and have at most
// 20 columns. k must be positive and no greater than either dimension. If
// these conditions fail, or no row/column assignment of size k exists, return
// the default result. A valid assignment may have an empty common_elements;
// callers decide whether that is acceptable for their use.
//
// The number of used-column-mask buckets is bounded by 2^20, but each bucket
// can hold multiple nondominated states and that count can grow with the row
// count. Record scores must be finite and non-negative. Cell records must be
// sorted by sample and unique. A sample may have different scores in
// different cells; those scores are summed as selected cells are
// intersected.
result solve(const matrix& cells, std::size_t k);

} // namespace equinox::learner::objective

#endif // EQUINOX_LEARNER_OBJECTIVE_HPP
