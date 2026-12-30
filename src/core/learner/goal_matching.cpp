// ============================================================================
// goal_matching.cpp (depth-first branch and bound)
// ============================================================================
//
// Exact depth-first search for the contract declared in
// <learner/goal_matching.hpp>.
//
// Problem shape
// -------------
// `cells[row][column]` is a sorted list of samples that support assigning one
// derived-concept row to one goal-position column. A solution picks exactly
// k = min(row count, column count) cells. No two picked cells may share a row
// or column. A sample is part of the solution only if it occurs in every
// picked cell; its contribution is the sum of its scores in those cells. The
// objective is to maximize the sum of those surviving per-sample totals.
//
// Search shape
// ------------
// The search visits picked rows in increasing order. This gives every row
// subset one canonical traversal and avoids exploring permutations of the
// same assignment. At a row, unused columns are ordered by the score of the
// current intersection so a promising complete assignment is likely to be
// found early. The greedy assignment seeds that incumbent before the exact
// search starts.
//
// Pruning and time limits
// -----------------------
// An optimistic upper bound may skip a subtree only when it proves that no
// completion can strictly beat the incumbent. The bound deliberately relaxes
// the distinct-row constraint, so it may overestimate a completion but must
// never underestimate one. If its optional table cannot be used, search is
// still exact; it simply has less pruning. One deadline covers validation,
// preprocessing, seeding, table construction, and search. Checks are batched
// to reduce clock overhead, so an individual operation can finish shortly
// after the deadline before the next check notices it.
//
// Search recursion stores only the current selection path. Reusable
// per-depth/per-column intersection sets keep a parent level's prepared
// children intact while a child level is active. The optional bound table is
// capped by the configured number of entries: it prefers one suffix layer per
// row, can fall back to one all-rows maxima layer, and can be omitted entirely
// if neither allocation fits. All three modes preserve exactness. Clock reads
// are amortized across batches of 512 work items.
// ============================================================================

#include <algorithm>   // std::lower_bound, std::max, std::min, std::partial_sort, std::sort, std::unique
#include <array>       // std::array
#include <chrono>      // std::chrono::steady_clock, milliseconds
#include <cmath>       // std::isfinite
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint32_t
#include <functional>  // std::greater
#include <limits>      // std::numeric_limits
#include <new>         // std::bad_alloc
#include <stdexcept>   // std::length_error
#include <utility>     // std::move
#include <vector>      // std::vector

#include <learner/goal_matching.hpp>

namespace equinox::learner {

namespace {

// Keep the implementation helpers concise while leaving all public data
// types nested under the goal_matching class.
using element = goal_matching::element;
using set = goal_matching::set;
using matrix = goal_matching::matrix;
using coordinate = goal_matching::coordinate;
using result = goal_matching::result;

using clock_type = std::chrono::steady_clock;
using deadline_type = clock_type::time_point;

// Use a monotonic clock: wall-clock corrections must not extend or shorten a
// solve in progress. This helper is intentionally tiny so all deadline checks
// use the same comparison.
bool deadline_reached(deadline_type deadline) noexcept {
    return clock_type::now() >= deadline;
}

// Amortizes clock reads across many small search operations. `tick()` is
// called at work boundaries, but reads the clock only once per batch. Phase
// boundaries and the final result still use `check_now()` so a result that
// finishes after the deadline is discarded.
class deadline_monitor {
public:
    // The caller computes one absolute deadline and passes it through every
    // solver phase. Sharing it prevents preprocessing from silently getting a
    // fresh time budget when the search begins.
    explicit deadline_monitor(deadline_type deadline) noexcept
        : deadline_(deadline) {}

    bool tick() noexcept {
        // Once a timeout is observed it is sticky. Later work must not resume
        // merely because a subsequent clock read would be unnecessary.
        if (timed_out_) {
            return false;
        }
        // Most small loop iterations only increment this counter. Every 512th
        // work item performs the comparatively expensive steady_clock read.
        ++work_in_batch_;
        if (work_in_batch_ < checks_per_batch) {
            return true;
        }
        work_in_batch_ = 0;
        return check_now();
    }

    bool check_now() noexcept {
        // `||` preserves an earlier timeout and avoids changing it back to
        // false. Explicit checks are used at phase boundaries and on return.
        timed_out_ = timed_out_ || deadline_reached(deadline_);
        return !timed_out_;
    }

    bool timed_out() const noexcept { return timed_out_; }

private:
    static constexpr std::size_t checks_per_batch = 512;
    deadline_type deadline_;
    std::size_t work_in_batch_ = 0;
    bool timed_out_ = false;
};

// A partial or complete assignment explored by the exact search.
//
// `common_elements` contains precisely the samples that occur in every
// selected cell, and each record holds that sample's accumulated score across
// those selected cells. `selected_cells` is the path that produced the
// intersection. `total_score` is needed for complete assignments, which
// compete with the current incumbent.
struct search_state {
    // The current intersection. For a non-root path, only samples present in
    // every selected cell are stored here.
    set common_elements;
    // Coordinates selected so far, in increasing row order during DFS. The
    // greedy seed is normalized to that order before it is returned.
    std::vector<coordinate> selected_cells;
    // Meaningful for a complete assignment: weighted_sum(common_elements).
    // Partial paths keep this at zero; their bounds are computed separately.
    double total_score = 0.0;
};

// --------------------------------------------------------------------------
// Weighted sample-set intersection
// --------------------------------------------------------------------------

// Replaces `out` with the intersection of `left` and `right`, adding the two
// accumulated scores for each sample that survives.
//
// Both inputs are sorted by sample id and contain at most one record per
// sample. The two-pointer scan is linear in the combined input lengths.
void intersect(const set& left, const set& right, set& out) {
    // The output never contains more records than its smaller input. Reserve
    // that upper bound once; the two-pointer scan below may produce fewer.
    out.clear();
    out.reserve(std::min(left.size(), right.size()));

    std::size_t left_index = 0;
    std::size_t right_index = 0;
    while (left_index < left.size() && right_index < right.size()) {
        const std::uint32_t left_sample = left[left_index].sample;
        const std::uint32_t right_sample = right[right_index].sample;

        if (left_sample < right_sample) {
            // The left sample cannot occur later in the sorted right input.
            ++left_index;
        } else if (right_sample < left_sample) {
            // Symmetric case: advance the right side to catch up.
            ++right_index;
        } else {
            // This sample belongs to both sets. Keep it and accumulate the
            // score contributed by the newly selected cell.
            out.push_back(element{left_sample,
                                  left[left_index].score +
                                      right[right_index].score});
            ++left_index;
            ++right_index;
        }
    }
}

// --------------------------------------------------------------------------
// Defensive input validation
// --------------------------------------------------------------------------

// Checks matrix shape, matching dimensions, sample ordering, uniqueness, and
// score values before the search relies on those invariants.
bool valid_input(const matrix& cells,
                 std::size_t& column_count,
                 deadline_monitor& monitor) {
    // There is no assignment if there are no candidate rows.
    if (cells.empty()) {
        return false;
    }

    // The bit mask and fixed-size scratch arrays below support at most 20
    // columns. This check makes every later shift and array write safe.
    column_count = cells.front().size();
    if (column_count == 0 || column_count > 20) {
        return false;
    }

    // Validate each assumption used by the fast intersection and bound code.
    // This pass is part of the solve deadline, not an unbounded preflight.
    for (const std::vector<set>& row : cells) {
        if (!monitor.tick()) {
            return false;
        }
        if (row.size() != column_count) {
            return false;
        }

        for (const set& cell : row) {
            if (!monitor.tick()) {
                return false;
            }
            // A separate flag is needed because sample id zero is valid and
            // cannot double as a "no previous id" sentinel.
            bool have_previous = false;
            std::uint32_t previous_sample = 0;
            for (const element& item : cell) {
                if (!monitor.tick()) {
                    return false;
                }
                // Sorted, unique ids make every intersection deterministic
                // and allow the linear scans below.
                if (have_previous && item.sample <= previous_sample) {
                    return false;
                }
                previous_sample = item.sample;
                have_previous = true;

                // Scores are accumulated when cells are intersected and are
                // used in the upper bound, so reject invalid contributions.
                if (!std::isfinite(item.score) || item.score < 0.0) {
                    return false;
                }
            }
        }
    }

    return true;
}

// --------------------------------------------------------------------------
// Greedy initial complete assignment
// --------------------------------------------------------------------------

// Builds a valid k-cell assignment to seed the incumbent. At each step it
// picks the unused row/column cell that leaves the largest current
// intersection score. The seed is only an initial answer; the depth-first
// search remains responsible for finding the exact optimum.
search_state greedy_seed(const matrix& cells,
                         std::size_t k,
                         deadline_monitor& monitor) {
    const std::size_t row_count = cells.size();
    const std::size_t column_count = cells.front().size();

    // The greedy phase constructs a legal full assignment by maintaining
    // explicit resource masks. Rows and columns are both one-use resources.
    std::vector<bool> used_rows(row_count, false);
    std::vector<bool> used_columns(column_count, false);

    search_state incumbent;
    // Reuse one scratch intersection across alternatives at the current
    // greedy step. `best_common` owns a copy of the winning alternative.
    set trial_intersection;

    for (std::size_t picked = 0; picked < k; ++picked) {
        if (!monitor.tick()) {
            return {};
        }
        bool have_choice = false;
        std::size_t best_row = 0;
        std::size_t best_column = 0;
        set best_common;
        double best_score = -1.0;

        // Greedily choose the next cell from all currently unused row/column
        // pairs. `picked == 0` has no prior intersection, so its cell is the
        // whole current sample set. Later choices intersect with the samples
        // that survived all earlier choices.
        for (std::size_t row = 0; row < row_count; ++row) {
            if (!monitor.tick()) {
                return {};
            }
            if (used_rows[row]) {
                continue;
            }
            for (std::size_t column = 0; column < column_count; ++column) {
                if (!monitor.tick()) {
                    return {};
                }
                if (used_columns[column]) {
                    continue;
                }

                const set* common = nullptr;
                if (picked == 0) {
                    common = &cells[row][column];
                } else {
                    intersect(incumbent.common_elements,
                              cells[row][column], trial_intersection);
                    common = &trial_intersection;
                }

                // Immediate score is the exact score if this were the final
                // pick, and a useful heuristic otherwise. Greedy does not
                // claim optimality; it only supplies a complete incumbent.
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

        // Since k fits both dimensions, an unused row and column always
        // exist here. Retain the guard so a future dimension-contract change
        // cannot turn the initialized indexes above into an unsafe access.
        if (!have_choice) {
            return {};
        }

        // Commit the chosen pair. The next iteration cannot reuse either
        // coordinate, preserving the assignment constraint by construction.
        used_rows[best_row] = true;
        used_columns[best_column] = true;
        incumbent.common_elements = std::move(best_common);
        incumbent.total_score = best_score;
        incumbent.selected_cells.push_back({best_row, best_column});
    }

    // Greedy choices need not visit rows in order. Normalize the seed to the
    // same coordinate order returned by the exact search; its common set and
    // score do not depend on coordinate presentation order.
    std::sort(incumbent.selected_cells.begin(),
              incumbent.selected_cells.end(),
              [](const coordinate& left, const coordinate& right) {
                  return left.row < right.row;
              });
    return incumbent;
}

// --------------------------------------------------------------------------
// Optimistic score bound
// --------------------------------------------------------------------------

// Stores, for every future row, sample, and column, the largest single-cell
// score that sample can receive in that column at or after that row. For a
// partial selection needing t more cells, a surviving sample can contribute
// at most its current score plus the t largest such scores among unused
// columns. If it is absent from fewer than t unused columns, it cannot survive
// the completion at all.
//
// The bound ignores the requirement that those t values come from distinct
// rows. That can only make the estimate larger, so it remains optimistic and
// safe for pruning.
class upper_bound_table {
public:
    // `max_exponent` is a cap on DOUBLE ENTRIES, not bytes. Since each entry
    // is a double, the allocated payload is at most roughly 8 * 2^E bytes,
    // apart from vector bookkeeping and the sample-id index.
    upper_bound_table(const matrix& cells,
                      std::size_t column_count,
                      std::uint32_t max_exponent,
                      deadline_monitor& monitor)
        : columns_(column_count) {
        // Build a compact sorted index for samples that occur anywhere in the
        // matrix. A sample may appear in many row/column cells, but it needs
        // only one table block. `index_of()` later maps the public sample id
        // to that compact block with binary search.
        for (const std::vector<set>& row : cells) {
            if (!monitor.tick()) {
                return;
            }
            for (const set& cell : row) {
                if (!monitor.tick()) {
                    return;
                }
                for (const element& item : cell) {
                    if (!monitor.tick()) {
                        return;
                    }
                    samples_.push_back(item.sample);
                }
            }
        }
        std::sort(samples_.begin(), samples_.end());
        samples_.erase(std::unique(samples_.begin(), samples_.end()),
                       samples_.end());

        if (!monitor.check_now()) {
            return;
        }

        // The configured exponent is validated against the public limit
        // before this constructor runs. Use uint64_t for 2^32 so the shift is
        // defined even on a 32-bit size_t implementation. The division form
        // of the comparison below checks the product without overflowing.
        // An empty table is the sentinel for "search without upper-bound
        // pruning".
        const std::uint64_t max_entries = std::uint64_t{1} << max_exponent;
        if (samples_.empty() || columns_ == 0 ||
            static_cast<std::uint64_t>(samples_.size()) >
                max_entries / static_cast<std::uint64_t>(columns_)) {
            if (!samples_.empty() && columns_ != 0) {
                limit_exceeded_ = true;
            }
            return;
        }
        // One layer has one slot for every (sample, goal-column) pair. In a
        // suffix table each row boundary gets a layer; in the fallback table
        // there is only one layer covering all rows.
        const std::uint64_t stride =
            static_cast<std::uint64_t>(samples_.size()) *
            static_cast<std::uint64_t>(columns_);
        if (stride > static_cast<std::uint64_t>(
                         std::numeric_limits<std::size_t>::max())) {
            return;
        }

        stride_ = static_cast<std::size_t>(stride);
        const std::size_t single_layer_size = stride_;
        // `cells.size() + 1` is the number of suffixes, including the empty
        // suffix after the last row. Check addition before doing it in size_t.
        const bool can_index_layers =
            cells.size() < std::numeric_limits<std::size_t>::max();
        const std::uint64_t layer_count =
            static_cast<std::uint64_t>(cells.size()) + 1;
        const bool full_table_fits_cap =
            can_index_layers && layer_count <= max_entries / stride;
        // This diagnostic says the requested suffix table does not fit the
        // configured cap. It remains true even if the one-layer fallback can
        // be allocated successfully.
        if (!full_table_fits_cap) {
            limit_exceeded_ = true;
        }

        // Prefer exact suffix maxima: querying row r then sees only cells in
        // rows r and later, which can make the bound substantially tighter.
        // Allocation failure is not fatal; the fallback below preserves
        // correctness while reducing pruning power.
        if (full_table_fits_cap) {
            const std::uint64_t full_entries = layer_count * stride;
            if (full_entries <= static_cast<std::uint64_t>(
                                    std::numeric_limits<std::size_t>::max())) {
                const std::size_t full_size =
                    static_cast<std::size_t>(full_entries);
                if (full_size <= best_.max_size() && allocate(full_size)) {
                    suffix_layers_ = true;
                }
            }
        }

        // If the suffix table is too large or cannot be allocated, retain a
        // single sample-by-column layer containing maxima across all rows.
        // Those maxima can include rows already passed by a search state,
        // which makes the bound looser but never too small. The fallback is
        // still useful pruning and is subject to the same entry cap.
        if (best_.empty()) {
            if (single_layer_size > best_.max_size() ||
                static_cast<std::uint64_t>(single_layer_size) > max_entries ||
                !allocate(single_layer_size)) {
                return;
            }
            suffix_layers_ = false;
        }

        // The table is optional preprocessing. If its construction already
        // used the remaining budget, discard all partial data so search can
        // return the complete greedy incumbent immediately.
        if (!monitor.check_now()) {
            best_.clear();
            stride_ = 0;
            suffix_layers_ = false;
            return;
        }

        if (suffix_layers_) {
            // Fill backwards. Each layer starts with the next row's maxima,
            // then folds in this row, so a query at r covers rows >= r.
            // Start with the zero-filled final layer. Copying the next suffix
            // first carries forward its maxima; this row can only increase
            // them. `-1.0` means the sample never appears in that column.
            for (std::size_t row = cells.size(); row-- > 0;) {
                std::copy_n(best_.begin() + (row + 1) * stride_, stride_,
                            best_.begin() + row * stride_);
                if (!monitor.tick()) {
                    clear();
                    return;
                }
                for (std::size_t column = 0; column < columns_; ++column) {
                    for (const element& item : cells[row][column]) {
                        if (!monitor.tick()) {
                            clear();
                            return;
                        }
                        double& slot = best_[row * stride_ +
                                             index_of(item.sample) * columns_ +
                                             column];
                        slot = std::max(slot, item.score);
                    }
                }
            }
        } else {
            // The fallback layer spans every row, not a particular suffix.
            // It is an optimistic bound for every search depth.
            // Fallback construction takes a max over every row. It may count
            // a row unavailable to the current partial path, which is safe:
            // an upper bound may be loose, but may not be too small.
            for (const std::vector<set>& row : cells) {
                for (std::size_t column = 0; column < columns_; ++column) {
                    for (const element& item : row[column]) {
                        if (!monitor.tick()) {
                            clear();
                            return;
                        }
                        double& slot = best_[index_of(item.sample) * columns_ +
                                             column];
                        slot = std::max(slot, item.score);
                    }
                }
            }
        }
    }

    bool limit_exceeded() const noexcept { return limit_exceeded_; }

    // Returns true only when the optimistic score bound can strictly beat
    // `target`. A false result proves that no completion of this path is
    // better than the incumbent. If no table was allocated, conservatively
    // return true so the caller explores the path without pruning.
    bool can_beat(const set& current,
                  std::uint32_t used_columns,
                  std::size_t needed,
                  std::size_t first_row,
                  double target,
                  deadline_monitor& monitor) const {
        // No table means no proof is available. Returning true disables this
        // pruning check and leaves exact enumeration in charge.
        if (best_.empty()) {
            return true;
        }

        // Sum each surviving sample's independent best-case contribution.
        // This is optimistic because different samples may rely on mutually
        // incompatible row choices; ignoring that conflict can only increase
        // the calculated bound.
        double total_bound = 0.0;
        std::array<double, 20> column_scores{};
        for (const element& current_sample : current) {
            if (!monitor.tick()) {
                return false;
            }
            // In suffix mode, `first_row` is the earliest row still eligible
            // below this path. Fallback mode always uses its single all-row
            // layer, regardless of how deep the path is.
            const std::size_t layer = suffix_layers_ ? first_row * stride_ : 0;
            const double* future_scores =
                best_.data() + layer +
                index_of(current_sample.sample) * columns_;

            // A column already used by the partial assignment cannot be used
            // again. Keep only nonnegative slots: -1 marks absence, while a
            // real cell score is validated as >= 0 (so score zero is valid).
            std::size_t available_count = 0;
            for (std::size_t column = 0; column < columns_; ++column) {
                const bool unused =
                    (used_columns & (std::uint32_t{1} << column)) == 0;
                if (unused && future_scores[column] >= 0.0) {
                    column_scores[available_count++] = future_scores[column];
                }
            }

            // A sample absent from enough future columns cannot occur in a
            // full completion, so it contributes zero to this upper bound.
            if (available_count < needed) {
                continue;
            }

            // The sample must survive every remaining selected cell. Its
            // largest `needed` available column scores maximize its possible
            // future contribution when row conflicts are ignored.
            std::partial_sort(column_scores.begin(),
                              column_scores.begin() + needed,
                              column_scores.begin() + available_count,
                              std::greater<>{});
            double sample_bound = current_sample.score;
            for (std::size_t i = 0; i < needed; ++i) {
                sample_bound += column_scores[i];
            }
            total_bound += sample_bound;

            // The objective is a sum of non-negative contributions. Once
            // the partial upper-bound total exceeds the target, later
            // samples can only increase it, so return early.
            // Strict comparison mirrors the search's strict incumbent update:
            // equal-score completions do not need to be explored because ties
            // are allowed to resolve either way.
            if (total_bound > target) {
                return true;
            }
        }
        return false;
    }

private:
    bool allocate(std::size_t count) {
        // Initialize absent slots to -1.0, which is distinct from every valid
        // score and lets can_beat() tell "not present" from a present
        // zero-score cell. Allocation failure degrades to no pruning.
        try {
            best_.assign(count, -1.0);
            return true;
        } catch (const std::bad_alloc&) {
            best_.clear();
        } catch (const std::length_error&) {
            best_.clear();
        }
        return false;
    }

    void clear() noexcept {
        // After an interrupted or incomplete build, an empty table is safer
        // than exposing partially initialized maxima to the search.
        best_.clear();
        stride_ = 0;
        suffix_layers_ = false;
    }

    // The constructor inserts every sample before any query, so lower_bound
    // always finds the requested id. The returned offset selects that sample's
    // contiguous block of per-column entries in one table layer.
    std::size_t index_of(std::uint32_t sample) const {
        // Every id was collected before table construction and `samples_` is
        // sorted/unique, so this lookup is guaranteed to find the id. The
        // result is the first dimension in one layer's flattened layout.
        return static_cast<std::size_t>(
            std::lower_bound(samples_.begin(), samples_.end(), sample) -
            samples_.begin());
    }

    std::size_t columns_;
    std::size_t stride_ = 0;
    bool suffix_layers_ = false;
    bool limit_exceeded_ = false;
    std::vector<std::uint32_t> samples_;
    std::vector<double> best_;
};

// --------------------------------------------------------------------------
// Exact depth-first search
// --------------------------------------------------------------------------

class depth_first_search {
public:
    // Take ownership of the completed bound table and greedy incumbent. The
    // input matrix remains borrowed for the duration of the solve call.
    depth_first_search(const matrix& cells,
                       std::size_t k,
                       std::size_t column_count,
                       upper_bound_table bounds,
                       search_state incumbent,
                       deadline_monitor& monitor)
        : cells_(cells),
          k_(k),
          columns_(column_count),
          bounds_(std::move(bounds)),
          incumbent_(std::move(incumbent)),
          monitor_(monitor),
          buffers_(k, std::vector<set>(column_count)) {
        path_.reserve(k_);
    }

    search_state run() {
        // No cell has been selected at the root. `common` is deliberately an
        // empty placeholder; the first chosen cell initializes the real set.
        const set empty;
        // `first_row == 0`, no columns used, and an empty path represent the
        // root. Its common set is only a placeholder: explore() copies the
        // first selected cell instead of intersecting with this empty set.
        explore(empty, 0, 0);
        return std::move(incumbent_);
    }

private:
    struct child {
        // Score of the current common-sample set after choosing this column.
        double score;
        // Column identity is needed after children are sorted by score.
        std::size_t column;
    };

    // Enumerates completions in increasing row order. Recursion depth is at
    // most k because every recursive call selects one cell. Within a row,
    // cells are tried from highest immediate intersection score to lowest.
    void explore(const set& common,
                 std::uint32_t used_columns,
                 std::size_t first_row) {
        // This state is one prefix of a valid assignment. `path_.size()` is
        // also the recursion depth, and `first_row` enforces increasing rows.
        if (!monitor_.tick()) {
            return;
        }

        const std::size_t picked = path_.size();
        // The target assignment always has exactly k_ cells. If `needed` is
        // one, any legal child completes it; otherwise a child starts another
        // recursion level.
        const std::size_t needed = k_ - picked;
        const std::size_t last_start_row = cells_.size() - needed;

        // The last legal starting row leaves exactly `needed - 1` rows after
        // it. Later rows cannot be completed to k_ cells, so they are never
        // entered.
        for (std::size_t row = first_row; row <= last_start_row; ++row) {
            if (!monitor_.tick()) {
                return;
            }
            // As row moves forward, the available suffix only gets smaller.
            // Therefore, once its optimistic bound cannot beat the incumbent,
            // no later starting row in this loop can beat it either.
            if (picked != 0 &&
                !bounds_.can_beat(common, used_columns, needed, row,
                                  incumbent_.total_score, monitor_)) {
                return;
            }
            if (monitor_.timed_out()) {
                return;
            }

            // There are at most 20 columns by input validation. This stack
            // array avoids allocating a child list at every search node.
            std::array<child, 20> children{};
            std::size_t child_count = 0;
            for (std::size_t column = 0; column < columns_; ++column) {
                if (!monitor_.tick()) {
                    return;
                }
                // A 32-bit mask is ample because validation caps columns at
                // 20. The same bit is used to skip and then mark this column.
                const std::uint32_t column_bit =
                    std::uint32_t{1} << column;
                if ((used_columns & column_bit) != 0) {
                    continue;
                }

                // Each active recursion depth owns a reusable buffer for each
                // column. `picked` chooses the buffer row dedicated to this
                // depth, so a deeper call cannot overwrite this level's
                // prepared sibling intersections.
                set& next_common = buffers_[picked][column];
                if (picked == 0) {
                    next_common = cells_[row][column];
                } else {
                    intersect(common, cells_[row][column], next_common);
                }
                children[child_count++] = {
                    result::weighted_sum(next_common), column};
            }

            // Exploring the most promising child first tends to raise the
            // incumbent early, which makes the admissible bound more useful.
            // Sorting affects only exploration order, never which candidates
            // are considered. Equal scores may appear in either order because
            // any optimal tie is acceptable to the API.
            std::sort(children.begin(), children.begin() + child_count,
                      [](const child& left, const child& right) {
                          return left.score > right.score;
                      });

            for (std::size_t child_index = 0;
                 child_index < child_count;
                 ++child_index) {
                if (!monitor_.tick()) {
                    return;
                }
                const std::size_t column = children[child_index].column;
                const set& next_common = buffers_[picked][column];
                // Record the coordinate before completing or recursing so the
                // incumbent can copy the exact path that produced its set.
                path_.push_back({row, column});

                if (needed == 1) {
                    // This child is a complete k-cell assignment. Keep it
                    // only when it strictly improves the incumbent; ties may
                    // resolve to either assignment under the public contract.
                    if (children[child_index].score > incumbent_.total_score) {
                        incumbent_.total_score = children[child_index].score;
                        incumbent_.common_elements = next_common;
                        incumbent_.selected_cells = path_;
                    }
                } else {
                    // Reserve this column for the selected coordinate. Rows
                    // are handled by advancing the lower bound to row + 1.
                    const std::uint32_t next_mask =
                        used_columns | (std::uint32_t{1} << column);
                    if (bounds_.can_beat(next_common, next_mask, needed - 1,
                                         row + 1,
                                         incumbent_.total_score, monitor_)) {
                        if (monitor_.timed_out()) {
                            // Timeout may be noticed during the bound scan.
                            // Undo the local path mutation before unwinding.
                            path_.pop_back();
                            return;
                        }
                        explore(next_common, next_mask, row + 1);
                    }
                }

                // This branch is done whether it was complete, pruned, or
                // recursively explored. Restore the parent prefix before
                // trying another sibling.
                path_.pop_back();
                if (monitor_.timed_out()) {
                    return;
                }
            }
        }
    }

    const matrix& cells_;
    std::size_t k_;
    std::size_t columns_;
    upper_bound_table bounds_;
    search_state incumbent_;
    deadline_monitor& monitor_;
    std::vector<coordinate> path_;

    // Reusable intersection buffers are indexed by current path depth and
    // candidate column. This avoids allocating a fresh set for every branch
    // and preserves each active recursion level's child data.
    std::vector<std::vector<set>> buffers_;
};

} // namespace

// Returns the sum of accumulated sample scores in `elements`.
//
// solve() validates matrix records before using this helper. This public
// function itself is noexcept and does not repeat that validation.
double goal_matching::result::weighted_sum(
    const goal_matching::set& elements) noexcept {
    // Records are assumed already validated by solve() and carry the
    // accumulated score for one surviving sample each. There is no weighting
    // by sample id here; only the per-record score contributes to the total.
    double sum = 0.0;
    for (const goal_matching::element& item : elements) {
        sum += item.score;
    }
    return sum;
}

goal_matching::goal_matching(const hyperparams& params) noexcept
    // Keep the caller-owned settings by reference, as declared in the header.
    // The caller must keep `params` alive for this matcher's lifetime.
    : hyperparams_(params) {}

goal_matching::result goal_matching::solve(
    const goal_matching::matrix& cells) const {
    return solve_impl(cells, nullptr);
}

goal_matching::result goal_matching::solve(
    const goal_matching::matrix& cells,
    goal_matching::hyperparams::cumulative_report& report) const {
    return solve_impl(cells, &report);
}

goal_matching::result goal_matching::solve_impl(
    const goal_matching::matrix& cells,
    goal_matching::hyperparams::cumulative_report* report) const {
    // Establish the deadline at entry. Starting it before validation ensures
    // a huge malformed matrix cannot consume unbounded time outside the
    // advertised solve budget. steady_clock is monotonic, so this absolute
    // endpoint stays meaningful even if system time changes.
    const deadline_type deadline =
        clock_type::now() + std::chrono::milliseconds(
            static_cast<std::chrono::milliseconds::rep>(
                hyperparams_.time_limit_ms));
    // Zero milliseconds is explicitly treated as no work. The exponent guard
    // is defensive for callers that constructed hyperparams directly rather
    // than loading them through the validated configuration path.
    if (hyperparams_.time_limit_ms == 0 ||
        hyperparams_.bound_table_max_exponent >
            goal_matching::hyperparams::limits::bound_table_max_exponent) {
        return {};
    }

    deadline_monitor monitor(deadline);
    // All timeout exits that have not yet found a complete assignment use the
    // empty result. The optional report is cumulative and is incremented once
    // per solve call that observes its deadline.
    const auto note_timeout = [&]() {
        if (report != nullptr) {
            ++report->timeouts;
        }
        return goal_matching::result{};
    };
    // Validation also discovers the common rectangular width. If it stops
    // because of the deadline, distinguish that from ordinary invalid input
    // so timeout diagnostics remain accurate.
    std::size_t column_count = 0;
    if (!valid_input(cells, column_count, monitor)) {
        return monitor.timed_out() ? note_timeout() : goal_matching::result{};
    }
    if (monitor.timed_out() || !monitor.check_now()) {
        return note_timeout();
    }
    // The assignment uses as many pairs as possible. When dimensions differ,
    // every coordinate on the smaller side is used and some on the larger
    // side remain unused.
    const std::size_t k = std::min(cells.size(), column_count);

    // Find a complete legal assignment before doing optional, potentially
    // expensive bound-table work. This gives timeouts a useful fallback. The
    // greedy phase itself is bounded by the same deadline and does not return
    // a partial assignment on timeout.
    search_state incumbent = greedy_seed(cells, k, monitor);
    if (monitor.timed_out()) {
        return note_timeout();
    }
    // A malformed dimension contract or interrupted greedy pass can leave no
    // complete seed. Exact search requires a valid incumbent/result shape, so
    // return the no-solution sentinel in that case.
    if (incumbent.selected_cells.size() != k) {
        return {};
    }
    // Move rather than copy the winning sample set and coordinates; these can
    // be large, and the local search state will not be used afterward.
    const auto make_result = [](search_state&& best) {
        goal_matching::result answer;
        answer.common_elements = std::move(best.common_elements);
        answer.selected_cells = std::move(best.selected_cells);
        answer.k = answer.selected_cells.size();
        return answer;
    };

    // Build a complete fallback assignment before spending time on the bound
    // table. If the deadline expires while preparing that table or during
    // exact search, this seed (or a better complete assignment) is returned.
    // Check again before allocating the optional pruning structure. If the
    // greedy seed consumed the budget, preserve and return that valid result.
    if (monitor.timed_out() || !monitor.check_now()) {
        if (report != nullptr) {
            ++report->timeouts;
        }
        return make_result(std::move(incumbent));
    }

    // The table may be absent because of its cap, allocation failure, or a
    // deadline during construction. Each case merely disables or weakens
    // pruning; it does not make the search approximate.
    upper_bound_table bounds(cells, column_count,
                             hyperparams_.bound_table_max_exponent,
                             monitor);
    // Report only the configured-size limit event, not ordinary allocation
    // failure. The counter belongs to the caller and is not reset here.
    if (bounds.limit_exceeded() && report != nullptr) {
        ++report->buffer_limit_exceeded;
    }
    if (monitor.timed_out() || !monitor.check_now()) {
        if (report != nullptr) {
            ++report->timeouts;
        }
        return make_result(std::move(incumbent));
    }

    // Search starts from the complete seed. Every improvement replaces it;
    // therefore even a timeout during recursion leaves a complete answer.
    depth_first_search search(cells, k, column_count, std::move(bounds),
                              std::move(incumbent), monitor);
    search_state best = search.run();
    if (monitor.timed_out() || !monitor.check_now()) {
        if (report != nullptr) {
            ++report->timeouts;
        }
    }
    // run() retains only complete assignments in its incumbent, so its state
    // is the best solution found whether search finished exactly or timed out.
    // A final immediate check accounts for a deadline crossed after the last
    // batched tick but before return.
    return make_result(std::move(best));
}

} // namespace equinox::learner
