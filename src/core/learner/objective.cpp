// ============================================================================
// objective.cpp
// ============================================================================
//
// Exact solver for the weighted set-intersection matching objective declared
// in <learner/objective.hpp>.
//
// Given a rectangular matrix of sample sets with per-cell scores, solve()
// chooses exactly k cells, with no repeated row or column. Its objective is
// the sum of the selected-cell scores for samples that survive the full
// intersection. The implementation uses a dynamic program whose state
// records the columns already used and each surviving sample's accumulated
// score so far.
//
// The dynamic program is exact. A score-aware dominance rule removes a state
// only when another state with the same used columns contains every one of
// its samples and has at least as much accumulated score for each shared
// sample. Partial total-score pruning is not valid: selecting another cell
// adds score to surviving samples, so a partial state's total can increase.
//
// This file deliberately implements only the objective utility. Tree
// recursion and the score stored in a model leaf belong to other learners.
// ============================================================================

#include <algorithm>   // std::erase_if, std::min
#include <bit>         // std::popcount
#include <cmath>       // std::isfinite
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint32_t
#include <utility>     // std::move
#include <vector>      // std::vector

#include <learner/objective.hpp>

namespace equinox::learner::objective {

// A partial or complete assignment explored by the exact search.
//
// The used-column mask is not stored here: states are held in a bucket whose
// index is exactly that mask. `common_elements` is the intersection of every
// selected cell, and each surviving record carries its accumulated
// per-selected-cell score. `selected_cells` records how that intersection
// arose. `total_score` is the score used when this state is a complete
// assignment (or while the greedy seed is being assembled).
struct search_state {
    set common_elements;
    std::vector<coordinate> selected_cells;
    double total_score = 0.0;
};

namespace {

// --------------------------------------------------------------------------
// Weighted sample-set operations
// --------------------------------------------------------------------------

// Returns true when `large` safely dominates `small`: every sample in small
// also occurs in large, and large's accumulated score for that sample is at
// least as high. Both sets are sorted and unique by sample index.
//
// This score comparison is essential with per-cell contributions. A plain
// sample-set superset is not enough: it might carry less score for a sample
// that survives in both states. The forward-only scan is linear in the two
// set lengths.
bool dominates(const set& small, const set& large) noexcept {
    if (small.size() > large.size()) {
        return false;
    }

    std::size_t small_index = 0;
    std::size_t large_index = 0;

    while (small_index < small.size()) {
        // Skip large-set samples that precede the next small-set sample.
        while (large_index < large.size() &&
               large[large_index].sample < small[small_index].sample) {
            ++large_index;
        }

        // If large ended, or its current sample differs, this member of
        // `small` is absent from `large`.
        if (large_index == large.size() ||
            large[large_index].sample != small[small_index].sample ||
            large[large_index].score < small[small_index].score) {
            return false;
        }

        ++small_index;
        ++large_index;
    }

    return true;
}

// Replaces `out` with the intersection of `left` and `right`, adding the two
// cell-accumulated scores for each sample that survives.
//
// The inputs are sorted and unique by sample. A two-pointer walk visits each
// input at most once, so the operation is linear in their combined lengths.
// Input scores are non-negative, so adding another selected cell cannot
// reduce the accumulated score of a surviving sample.
void intersect(const set& left, const set& right, set& out) {
    out.clear();
    out.reserve(std::min(left.size(), right.size()));

    std::size_t left_index = 0;
    std::size_t right_index = 0;

    while (left_index < left.size() && right_index < right.size()) {
        const std::uint32_t left_sample = left[left_index].sample;
        const std::uint32_t right_sample = right[right_index].sample;

        if (left_sample < right_sample) {
            ++left_index;
        } else if (right_sample < left_sample) {
            ++right_index;
        } else {
            // The sample survived both the previous selection and this new
            // cell. Its objective contribution is additive across selected
            // cells, so preserve the sample id and sum the two scores.
            out.push_back(element{left_sample,
                                  left[left_index].score +
                                      right[right_index].score});
            ++left_index;
            ++right_index;
        }
    }
}

// --------------------------------------------------------------------------
// State dominance
// --------------------------------------------------------------------------

// Inserts `candidate` into a bucket of states that all use the same columns.
//
// For the same used-column mask, candidate X can be discarded when existing
// Y has a superset of X's samples and at least as much accumulated score for
// every sample in X. Any future cell intersects both states with the same
// sample set and adds the same cell score to shared samples. Thus Y continues
// to dominate every possible completion of X. With equal sample sets, the
// element-wise greater score vector is the dominating state.
//
// Returns true if the candidate was inserted. When false, candidate remains
// owned by the caller and is discarded there.
bool insert_with_dominance(std::vector<search_state>& bucket,
                           search_state&& candidate) {
    // First check whether an existing state already covers the candidate.
    // This also handles equality without accidentally erasing both copies.
    for (const search_state& existing : bucket) {
        if (dominates(candidate.common_elements, existing.common_elements)) {
            return false;
        }
    }

    // The candidate is not dominated. Remove every old state it covers, then
    // keep the candidate as a score-aware maximal representative.
    std::erase_if(bucket, [&](const search_state& existing) {
        return dominates(existing.common_elements, candidate.common_elements);
    });

    bucket.push_back(std::move(candidate));
    return true;
}

// --------------------------------------------------------------------------
// Defensive input validation
// --------------------------------------------------------------------------

// Checks the documented input invariants before the search relies on them.
//
// Each cell may assign a different score to the same sample. The solver only
// requires every individual score to be finite and non-negative, because it
// adds scores when intersecting selected cells and uses that non-negativity
// in its dominance rule.
bool valid_input(const matrix& cells,
                 std::size_t k,
                 std::size_t& column_count) {
    if (cells.empty() || k == 0) {
        return false;
    }

    column_count = cells.front().size();
    if (column_count == 0 || column_count > 20 ||
        k > cells.size() || k > column_count) {
        return false;
    }

    for (const std::vector<set>& row : cells) {
        if (row.size() != column_count) {
            return false;
        }

        for (const set& cell : row) {
            bool have_previous = false;
            std::uint32_t previous_sample = 0;

            for (const element& item : cell) {
                // The objective relies on sorted unique sample ids for its
                // linear intersection and subset scans.
                if (have_previous && item.sample <= previous_sample) {
                    return false;
                }
                previous_sample = item.sample;
                have_previous = true;

                // Each cell contribution must be finite and non-negative.
                // Non-negativity ensures future cell scores cannot lower an
                // accumulated sample score and makes score-aware dominance
                // safe.
                if (!std::isfinite(item.score) || item.score < 0.0) {
                    return false;
                }
            }
        }
    }

    return true;
}

// --------------------------------------------------------------------------
// A greedy initial complete assignment
// --------------------------------------------------------------------------

// Builds a quick, valid k-cell assignment to seed the exact search.
//
// On each pass it scans unused rows and columns in ascending order, and picks
// the cell that leaves the greatest accumulated score in the current intersection.
// On the first pass, a cell itself initializes the common set. This procedure
// is greedy rather than optimal, but k <= rows and k <= columns guarantees
// that it can always choose k distinct cells. Empty intersections are still
// valid assignments for the solver; the leaf learner separately rejects them
// when deciding whether a terminal node is a valid leaf.
search_state greedy_seed(const matrix& cells, std::size_t k) {
    const std::size_t row_count = cells.size();
    const std::size_t column_count = cells.front().size();

    std::vector<bool> used_rows(row_count, false);
    std::vector<bool> used_columns(column_count, false);

    search_state incumbent;
    set trial_intersection;

    for (std::size_t picked = 0; picked < k; ++picked) {
        bool have_choice = false;
        std::size_t best_row = 0;
        std::size_t best_column = 0;
        set best_common;
        double best_score = -1.0;

        // Choosing the first available cell even when it is empty is
        // deliberate: it is still a valid coordinate assignment and the
        // selection must contain exactly k cells.
        for (std::size_t row = 0; row < row_count; ++row) {
            if (used_rows[row]) {
                continue;
            }

            for (std::size_t column = 0; column < column_count; ++column) {
                if (used_columns[column]) {
                    continue;
                }

                const set* common = nullptr;
                if (picked == 0) {
                    // There is no earlier selected cell to intersect with.
                    common = &cells[row][column];
                } else {
                    intersect(incumbent.common_elements,
                              cells[row][column], trial_intersection);
                    common = &trial_intersection;
                }

                const double score = result::weighted_sum(*common);
                if (!have_choice || score > best_score) {
                    have_choice = true;
                    best_row = row;
                    best_column = column;
                    best_score = score;
                    best_common = *common;
                }
            }
        }

        // The dimension checks make this unreachable, but keep the helper
        // total and avoid indexing an uninitialized choice if its contract is
        // changed in the future.
        if (!have_choice) {
            return {};
        }

        used_rows[best_row] = true;
        used_columns[best_column] = true;
        incumbent.common_elements = std::move(best_common);
        incumbent.total_score = best_score;
        incumbent.selected_cells.push_back({best_row, best_column});
    }

    // Rows were visited in increasing order, but greedy choices can select a
    // later row before an earlier one. Normalize the public result ordering.
    std::sort(incumbent.selected_cells.begin(),
              incumbent.selected_cells.end(),
              [](const coordinate& left, const coordinate& right) {
                  return left.row < right.row;
              });
    return incumbent;
}

} // namespace

// Returns the sum of the accumulated sample scores in `elements`.
//
// Callers of solve() provide finite non-negative contributions. This small public
// helper does not revalidate its input and, as declared, does not throw.
double result::weighted_sum(const set& elements) noexcept {
    double sum = 0.0;
    for (const element& item : elements) {
        sum += item.score;
    }
    return sum;
}

// --------------------------------------------------------------------------
// Exact bitmask dynamic program
// --------------------------------------------------------------------------

result solve(const matrix& cells, std::size_t k) {
    std::size_t column_count = 0;
    if (!valid_input(cells, k, column_count)) {
        return {};
    }

    const std::size_t row_count = cells.size();

    // A mask records which columns are already represented. The public cap of
    // 20 columns makes this shift safe and bounds the number of buckets at
    // 2^20.
    const std::uint32_t mask_count = std::uint32_t{1} << column_count;

    // `current[mask]` holds partial selections built from rows already
    // processed. `next[mask]` will hold selections after also considering the
    // current row. Separate layers ensure a row can contribute at most one
    // selected cell.
    std::vector<std::vector<search_state>> current(mask_count);
    std::vector<std::vector<search_state>> next(mask_count);

    // The empty selection has no common set yet. It is different from a
    // non-empty selection whose intersection happens to be empty, so picked
    // count (the mask popcount) controls how the first cell is handled.
    current[0].push_back(search_state{});

    // Cache the number of selected columns per mask; this is queried in the
    // inner loop many times.
    std::vector<std::size_t> picked_by_mask(mask_count, 0);
    for (std::uint32_t mask = 1; mask < mask_count; ++mask) {
        picked_by_mask[mask] = static_cast<std::size_t>(std::popcount(mask));
    }

    // A complete k-cell assignment is always available from greedy_seed().
    // It provides an initial answer; the exact search replaces it whenever a
    // strictly better complete assignment is found. It cannot safely prune
    // partial states because later cells add score to surviving samples.
    search_state incumbent = greedy_seed(cells, k);

    set trial_intersection;

    for (std::size_t row = 0; row < row_count; ++row) {
        const std::size_t rows_after = row_count - row - 1;

        // `next` still contains the layer from two rows ago after the prior
        // swap. Empty every bucket before writing this row's transitions.
        for (std::vector<search_state>& bucket : next) {
            bucket.clear();
        }

        for (std::uint32_t mask = 0; mask < mask_count; ++mask) {
            const std::size_t picked = picked_by_mask[mask];
            if (picked > k || current[mask].empty()) {
                continue;
            }

            // States can be moved to the skip transition only after all
            // select transitions have read them. The current layer is never
            // used again after this row finishes.
            for (search_state& partial : current[mask]) {
                // Select this row's cell in one previously unused column.
                if (picked < k) {
                    for (std::size_t column = 0;
                         column < column_count;
                         ++column) {
                        const std::uint32_t column_bit =
                            std::uint32_t{1} << column;
                        if ((mask & column_bit) != 0) {
                            continue;
                        }

                        const std::size_t picked_after = picked + 1;
                        const std::size_t still_needed = k - picked_after;
                        if (still_needed > rows_after) {
                            // Even if every later row contributes, this
                            // branch cannot reach exactly k selected cells.
                            continue;
                        }

                        const set& cell = cells[row][column];
                        search_state candidate;

                        if (picked == 0) {
                            // The first cell initializes the intersection; it
                            // must not be intersected with the empty-set
                            // placeholder in the empty-selection state.
                            candidate.common_elements = cell;
                        } else {
                            intersect(partial.common_elements,
                                      cell,
                                      trial_intersection);
                            candidate.common_elements = trial_intersection;
                        }

                        candidate.selected_cells = partial.selected_cells;
                        candidate.selected_cells.push_back({row, column});

                        if (picked_after == k) {
                            // A complete assignment's objective value is the
                            // sum of its accumulated sample scores. Partial
                            // states cannot be compared with this total
                            // because later selected cells add more score.
                            candidate.total_score = result::weighted_sum(
                                candidate.common_elements);
                            if (candidate.total_score > incumbent.total_score) {
                                incumbent = std::move(candidate);
                            }
                        } else {
                            const std::uint32_t next_mask = mask | column_bit;
                            insert_with_dominance(next[next_mask],
                                                  std::move(candidate));
                        }
                    }
                }

                // Skip this row. There must be enough later rows left to
                // provide every still-needed cell. The same state is moved
                // because no subsequent transition reads `partial`.
                if (k - picked <= rows_after) {
                    insert_with_dominance(next[mask], std::move(partial));
                }
            }
        }

        // Advance to the layer that includes the row just considered.
        current.swap(next);
    }

    // The greedy seed guarantees this has exactly k distinct coordinates.
    // The exact search replaces it only with a strictly heavier assignment.
    result answer;
    answer.common_elements = std::move(incumbent.common_elements);
    answer.selected_cells = std::move(incumbent.selected_cells);
    answer.k = answer.selected_cells.size();
    return answer;
}

} // namespace equinox::learner::objective
