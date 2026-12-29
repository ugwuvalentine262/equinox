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
// tuple. Cell (i, j)
// contains the branch samples whose goal[j] occurs in derived_concepts[i].
// Every cell is ordered by sample index and has no repeated sample. Its
// records carry weights[sample] as their score.
//
// A selection chooses exactly k cells, with no two in the same row or column.
// Its common set is the weighted intersection of the selected cells. The
// best selection maximizes the sum of scores in that common set. Ties may
// resolve either way. The selected cell in column j says which derived
// concept binds goal position j.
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
//      of used columns, the current common set, its cached weighted sum, and
//      the selected coordinates. From each state, either skip this row or
//      select one cell in an unused column. Prune transitions that cannot
//      still reach exactly k selections with the remaining rows.
//   4. For a nonempty selection, intersect the current common set with the
//      added cell using a linear two-pointer scan by sample index. Since a
//      sample has one fixed weight in every cell, copy its record from either
//      input set when it survives the intersection.
//   5. For states with the same used-column mask, maintain only the
//      inclusion-maximal common sets: discard a candidate contained in an
//      existing set; otherwise remove existing sets contained in it. Equal
//      sets keep one representative. This dominance rule is valid because
//      weights are non-negative and future intersections preserve inclusion.
//   6. A state whose current weight is no greater than the incumbent can be
//      pruned once it has selected at least one cell: later intersections
//      cannot increase its weight, and ties need not replace the incumbent.
//      Complete k-cell states compete directly for the incumbent and are not
//      added to the DP layer. Return the best complete assignment, with its
//      coordinates sorted by row and k set to the number selected.
//
// The column cap below keeps the DP table bounded. This file declares the
// contract only; implementation belongs in learner/objective.cpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_OBJECTIVE_HPP
#define EQUINOX_LEARNER_OBJECTIVE_HPP

#include <cstddef>  // std::size_t
#include <cstdint>  // std::uint32_t
#include <vector>   // std::vector

namespace equinox::learner::objective {

// One sample in a matrix cell. The sample index identifies the record and
// orders it; score is weights[sample], not dataset certainty.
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
    // The weighted intersection of the selected cells. Empty means no sample
    // satisfies every selected binding. Such a result is not a valid leaf,
    // though it still has a defined zero score for split comparison.
    set common_elements;

    // One selected cell per matched column, sorted by increasing row. No row
    // or column occurs twice. For a full leaf binding, column j maps to the
    // derived-concept index in the selected coordinate's row.
    std::vector<coordinate> selected_cells;

    // Number of cells selected. Zero is the no-solution sentinel. A caller
    // requesting k > 0 accepts a full assignment only when this equals k.
    std::size_t k = 0;

    // Sum of record scores in common_elements.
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
// The exact search is exponential in the number of columns, bounded here by
// 20. Record scores must be finite and non-negative. Cell records must be
// sorted by sample and unique; all records for a given sample must carry the
// same score in every cell.
result solve(const matrix& cells, std::size_t k);

} // namespace equinox::learner::objective

#endif // EQUINOX_LEARNER_OBJECTIVE_HPP
