// =========================================================================
// learner/goal_matching.hpp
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
// Exact solver outline for learner/goal_matching.cpp:
//   1. Validate the rectangular shape, column cap, k, sorted unique cell
//      records, and finite non-negative scores. Invalid input returns {}.
//   2. Seed the incumbent with a greedy valid k-cell assignment. At each
//      step choose the unused row/column cell that leaves the greatest score
//      in the current intersection. The seed is only an initial answer; it
//      does not constrain the exact search.
//   3. Build an optional upper-bound table. For every suffix of rows, sample,
//      and column, store that sample's largest cell score available in that
//      column. If the suffix table exceeds the configured 2^E entry cap, use
//      one all-rows maxima layer when it fits; otherwise disable pruning.
//   4. Search depth first. Selections use increasing row indexes, and each
//      row's available columns are visited in descending immediate score.
//      The path has at most k coordinates. Reusable per-depth/per-column
//      buffers hold child intersections while recursion is active.
//   5. For a nonempty selection, intersect the current common set with the
//      child cell using a linear two-pointer scan. Each surviving sample
//      receives the sum of its accumulated score and the child cell score.
//   6. Bound a partial path by adding, for every surviving sample, its
//      current score and the `needed` largest possible contributions from
//      distinct unused columns. The bound ignores distinct-row conflicts,
//      making it optimistic. Prune only when that upper bound cannot
//      strictly beat the incumbent. Return the best complete assignment,
//      with coordinates in increasing row order and k set to their count.
//
// At most k recursive levels are active. The optional bound table is capped
// by the configured exponent (default 2^20 double entries, 8 MiB). If the
// suffix table does not fit, one all-rows maxima layer may still be used. The
// reusable child-intersection buffers and input matrix require additional
// memory. Search stops at the configured time limit (default 500 ms), in
// which case solve() returns the best complete assignment found so far. This
// file declares only; implementation belongs in learner/goal_matching.cpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_GOAL_MATCHING_HPP
#define EQUINOX_LEARNER_GOAL_MATCHING_HPP

#include <cstddef>  // std::size_t
#include <cstdint>  // std::uint32_t
#include <vector>   // std::vector

namespace equinox::learner {

// Exact matcher for assigning distinct derived-concept rows to goal-position
// columns. Each instance holds a reference to caller-owned hyperparameters,
// so the settings must outlive the matcher. The data types used by the solver
// are nested here so its public types and solve() operation stay grouped under
// one named utility.
class goal_matching {
public:
    // Matching behavior is controlled by a reference to caller-owned
    // settings. Those settings must outlive this solver instance.
    struct hyperparams {
        // Counters collected over all matching calls made while learning one
        // tree. nodes::report inherits this type so goal matching can update
        // the tree's cumulative totals directly.
        struct cumulative_report {
            // Matching calls that reached their deadline.
            std::size_t timeouts = 0;

            // Calls whose full suffix table exceeded its 2^N entry cap.
            // Such calls may still use the smaller all-rows fallback table.
            std::size_t buffer_limit_exceeded = 0;
        };

        struct defaults {
            static constexpr std::uint32_t bound_table_max_exponent = 20;
            static constexpr std::uint32_t time_limit_ms = 500;
        };

        struct limits {
            static constexpr std::uint32_t bound_table_max_exponent = 32;
        };

        // The table may contain at most 2^this many double entries. If the
        // required table is larger, the exact search proceeds without bound
        // pruning. Zero permits a one-entry bound table.
        std::uint32_t bound_table_max_exponent =
            defaults::bound_table_max_exponent;

        // Maximum elapsed wall-clock time for validation, preprocessing, and
        // search, in milliseconds. If the deadline expires, the solver
        // returns its best complete assignment found so far; if none has been
        // found, it returns the no-solution result. A single non-interruptible
        // operation can finish just after the deadline before the next check.
        std::uint32_t time_limit_ms = defaults::time_limit_ms;
    };

    explicit goal_matching(const hyperparams& params) noexcept;

    // One sample in a matrix cell. The sample index identifies the record and
    // orders it. `score` is this cell's contribution; a selected-cell
    // intersection adds the contributions for each surviving sample.
    struct element {
        std::uint32_t sample;
        double score;
    };

    // Sorted by sample ascending, with at most one record per sample.
    using set = std::vector<element>;

    // Rectangular table, addressed as matrix[row][column]. It may have zero
    // rows when the current contexts have no derived concepts. A non-empty
    // matrix must have the same number of columns in every row.
    using matrix = std::vector<std::vector<set>>;

    struct coordinate {
        std::size_t row;
        std::size_t column;
    };

    struct result {
        // The sample intersection of the selected cells, with each surviving
        // sample's score equal to the sum of its selected-cell contributions.
        // Empty means no sample satisfies every selected binding. Such a
        // result is not a valid leaf, though it still has a defined zero score
        // for split comparison.
        set common_elements;

        // One selected cell per matched column, sorted by increasing row. No
        // row or column occurs twice. For a full leaf binding, column j maps
        // to the derived-concept index in the selected coordinate's row.
        std::vector<coordinate> selected_cells;

        // Number of cells selected. Zero is the no-solution sentinel. A
        // successful result selects min(matrix row count, column count)
        // cells.
        std::size_t k = 0;

        // Sum of accumulated record scores in common_elements.
        static double weighted_sum(const set& elements) noexcept;
    };

    // Select exactly min(row_count, column_count) cells with distinct rows
    // and columns, maximizing the weighted sum of their common sample
    // intersection.
    //
    // The input must be rectangular, have between one and 20 columns, and
    // have at least one row. If these conditions fail, return the default
    // result. Since the selected count is the smaller dimension, every row
    // or every column is used. A valid assignment may have an empty
    // common_elements; callers decide whether that is acceptable for their
    // use.
    //
    // The bound table is capped at 2^bound_table_max_exponent double entries;
    // if the suffix table is too large, the solver tries a single all-rows
    // maxima layer before falling back to no upper-bound pruning. Either
    // fallback keeps the search exact. The greedy seed is built before the
    // bound table; after that, a timeout returns the best complete assignment
    // found so far. A timeout before any complete assignment returns the
    // default result.
    // Search clock reads are batched across 512 work items; checks surround
    // long operations, but cannot interrupt one while it is running.
    // Record scores must be finite and non-negative. Cell records must be
    // sorted by sample and unique. A sample may have different scores in
    // different cells; those scores are summed as selected cells are
    // intersected.
    // Solve without collecting counters.
    result solve(const matrix& cells) const;

    // Solve and add timeout/table-limit events to the caller's cumulative
    // report. The report is not reset by this call.
    result solve(const matrix& cells,
                 hyperparams::cumulative_report& report) const;

private:
    result solve_impl(const matrix& cells,
                      hyperparams::cumulative_report* report) const;
    const hyperparams& hyperparams_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_GOAL_MATCHING_HPP
