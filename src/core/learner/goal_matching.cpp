// ============================================================================
// goal_matching.cpp (depth-first branch and bound)
// ============================================================================
//
// Exact depth-first search for the contract declared in
// <learner/goal_matching.hpp>. A selection chooses cells in increasing row order.
// For each row, children are visited from greatest immediate score to least.
// An optimistic upper bound skips a subtree only when none of its completions
// can strictly beat the best complete assignment found so far.
//
// Search recursion stores only the current selection path. Reusable
// per-depth/per-column intersection sets avoid overwriting a parent's child
// while recursion is active. An optional bound table obeys the configured
// exponent cap. If the suffix table would exceed that cap or cannot be
// allocated, a single all-rows maxima layer is used when it fits; otherwise
// search remains exact and runs without bound pruning. The deadline covers
// input validation, preprocessing, and the exact search, with clock reads
// amortized across batches of 512 work items.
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

bool deadline_reached(deadline_type deadline) noexcept {
    return clock_type::now() >= deadline;
}

// Amortizes clock reads across many small search operations. `tick()` is
// called at work boundaries, but reads the clock only once per batch. Phase
// boundaries and the final result still use `check_now()` so a result that
// finishes after the deadline is discarded.
class deadline_monitor {
public:
    explicit deadline_monitor(deadline_type deadline) noexcept
        : deadline_(deadline) {}

    bool tick() noexcept {
        if (timed_out_) {
            return false;
        }
        ++work_in_batch_;
        if (work_in_batch_ < checks_per_batch) {
            return true;
        }
        work_in_batch_ = 0;
        return check_now();
    }

    bool check_now() noexcept {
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
    set common_elements;
    std::vector<coordinate> selected_cells;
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
    if (cells.empty()) {
        return false;
    }

    column_count = cells.front().size();
    if (column_count == 0 || column_count > 20) {
        return false;
    }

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

    std::vector<bool> used_rows(row_count, false);
    std::vector<bool> used_columns(column_count, false);

    search_state incumbent;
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

        used_rows[best_row] = true;
        used_columns[best_column] = true;
        incumbent.common_elements = std::move(best_common);
        incumbent.total_score = best_score;
        incumbent.selected_cells.push_back({best_row, best_column});
    }

    // Greedy choices need not visit rows in order. Normalize the seed to the
    // same coordinate order returned by the exact search.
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
    upper_bound_table(const matrix& cells,
                      std::size_t column_count,
                      std::uint32_t max_exponent,
                      deadline_monitor& monitor)
        : columns_(column_count) {
        // Build a compact sorted index for samples that occur anywhere in the
        // matrix. Cells can contain the same sample many times, so sort and
        // unique this temporary list once before filling the table.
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
        // defined even on a 32-bit size_t implementation. An empty table is
        // the sentinel for "search without upper-bound pruning".
        const std::uint64_t max_entries = std::uint64_t{1} << max_exponent;
        if (samples_.empty() || columns_ == 0 ||
            static_cast<std::uint64_t>(samples_.size()) >
                max_entries / static_cast<std::uint64_t>(columns_)) {
            if (!samples_.empty() && columns_ != 0) {
                limit_exceeded_ = true;
            }
            return;
        }
        const std::uint64_t stride =
            static_cast<std::uint64_t>(samples_.size()) *
            static_cast<std::uint64_t>(columns_);
        if (stride > static_cast<std::uint64_t>(
                         std::numeric_limits<std::size_t>::max())) {
            return;
        }

        stride_ = static_cast<std::size_t>(stride);
        const std::size_t single_layer_size = stride_;
        const bool can_index_layers =
            cells.size() < std::numeric_limits<std::size_t>::max();
        const std::uint64_t layer_count =
            static_cast<std::uint64_t>(cells.size()) + 1;
        const bool full_table_fits_cap =
            can_index_layers && layer_count <= max_entries / stride;
        if (!full_table_fits_cap) {
            limit_exceeded_ = true;
        }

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

        if (!monitor.check_now()) {
            best_.clear();
            stride_ = 0;
            suffix_layers_ = false;
            return;
        }

        if (suffix_layers_) {
            // Fill backwards. Each layer starts with the next row's maxima,
            // then folds in this row, so a query at r covers rows >= r.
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
        if (best_.empty()) {
            return true;
        }

        double total_bound = 0.0;
        std::array<double, 20> column_scores{};
        for (const element& current_sample : current) {
            if (!monitor.tick()) {
                return false;
            }
            const std::size_t layer = suffix_layers_ ? first_row * stride_ : 0;
            const double* future_scores =
                best_.data() + layer +
                index_of(current_sample.sample) * columns_;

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
            if (total_bound > target) {
                return true;
            }
        }
        return false;
    }

private:
    bool allocate(std::size_t count) {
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
        best_.clear();
        stride_ = 0;
        suffix_layers_ = false;
    }

    // The constructor inserts every sample before any query, so lower_bound
    // always finds the requested id. The returned offset selects that sample's
    // contiguous block of per-column entries in one table layer.
    std::size_t index_of(std::uint32_t sample) const {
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
        explore(empty, 0, 0);
        return std::move(incumbent_);
    }

private:
    struct child {
        double score;
        std::size_t column;
    };

    // Enumerates completions in increasing row order. Recursion depth is at
    // most k because every recursive call selects one cell. Within a row,
    // cells are tried from highest immediate intersection score to lowest.
    void explore(const set& common,
                 std::uint32_t used_columns,
                 std::size_t first_row) {
        if (!monitor_.tick()) {
            return;
        }

        const std::size_t picked = path_.size();
        const std::size_t needed = k_ - picked;
        const std::size_t last_start_row = cells_.size() - needed;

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

            std::array<child, 20> children{};
            std::size_t child_count = 0;
            for (std::size_t column = 0; column < columns_; ++column) {
                if (!monitor_.tick()) {
                    return;
                }
                const std::uint32_t column_bit =
                    std::uint32_t{1} << column;
                if ((used_columns & column_bit) != 0) {
                    continue;
                }

                // Each active recursion depth owns a reusable buffer for each
                // column. A child may recurse without overwriting a sibling's
                // prepared set at this depth.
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
                    const std::uint32_t next_mask =
                        used_columns | (std::uint32_t{1} << column);
                    if (bounds_.can_beat(next_common, next_mask, needed - 1,
                                         row + 1,
                                         incumbent_.total_score, monitor_)) {
                        if (monitor_.timed_out()) {
                            path_.pop_back();
                            return;
                        }
                        explore(next_common, next_mask, row + 1);
                    }
                }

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
    double sum = 0.0;
    for (const goal_matching::element& item : elements) {
        sum += item.score;
    }
    return sum;
}

goal_matching::goal_matching(const hyperparams& params) noexcept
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
    // One deadline bounds the complete solve call, including input checking,
    // upper-bound table construction, greedy seeding, and exact search.
    const deadline_type deadline =
        clock_type::now() + std::chrono::milliseconds(
            static_cast<std::chrono::milliseconds::rep>(
                hyperparams_.time_limit_ms));
    if (hyperparams_.time_limit_ms == 0 ||
        hyperparams_.bound_table_max_exponent >
            goal_matching::hyperparams::limits::bound_table_max_exponent) {
        return {};
    }

    deadline_monitor monitor(deadline);
    const auto note_timeout = [&]() {
        if (report != nullptr) {
            ++report->timeouts;
        }
        return goal_matching::result{};
    };
    std::size_t column_count = 0;
    if (!valid_input(cells, column_count, monitor)) {
        return monitor.timed_out() ? note_timeout() : goal_matching::result{};
    }
    if (monitor.timed_out() || !monitor.check_now()) {
        return note_timeout();
    }
    const std::size_t k = std::min(cells.size(), column_count);

    search_state incumbent = greedy_seed(cells, k, monitor);
    if (monitor.timed_out()) {
        return note_timeout();
    }
    if (incumbent.selected_cells.size() != k) {
        return {};
    }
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
    if (monitor.timed_out() || !monitor.check_now()) {
        if (report != nullptr) {
            ++report->timeouts;
        }
        return make_result(std::move(incumbent));
    }

    upper_bound_table bounds(cells, column_count,
                             hyperparams_.bound_table_max_exponent,
                             monitor);
    if (bounds.limit_exceeded() && report != nullptr) {
        ++report->buffer_limit_exceeded;
    }
    if (monitor.timed_out() || !monitor.check_now()) {
        if (report != nullptr) {
            ++report->timeouts;
        }
        return make_result(std::move(incumbent));
    }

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
    return make_result(std::move(best));
}

} // namespace equinox::learner
