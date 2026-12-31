// =========================================================================
// thinker/tree.cpp
// =========================================================================
//
// Implements the per-tree prediction result and connects node traversal to
// leaf expansion.
//
// The inference pipeline has two distinct pieces of state:
//
//   * nodes::think(state) follows exactly one path and returns the reached
//     leaf index plus the derived sets created by passing tests on that path;
//   * leafs::think(state, node_result) expands that leaf's bindings into a
//     flat sequence of goal constants, grouped by its reported arity.
//
// This file turns those tuples into tree::result records. It also implements
// the result's value semantics: each prediction maps to a vote count and a
// score sum, while tops_ caches every tuple tied for the highest average
// score. Histogram entry n counts how many source trees returned n distinct
// predictions.
// =========================================================================

#include <algorithm>  // std::lexicographical_compare, std::sort
#include <charconv>   // std::to_chars
#include <cmath>      // std::isfinite
#include <cstddef>    // std::size_t
#include <cstdint>    // std::uint32_t
#include <limits>     // std::numeric_limits
#include <string>     // std::string
#include <system_error> // std::errc
#include <utility>    // std::move
#include <vector>     // std::vector

#include <thinker/tree.hpp> // equinox::thinker::tree and nested result

namespace equinox::thinker {

// --------------------------------------------------------------------------
// thinker::tree::result::tuple
// --------------------------------------------------------------------------

bool tree::result::tuple::operator<(const tuple& other) const noexcept {
    // std::map and std::set need one strict ordering for arbitrary tuples.
    // Lexicographic comparison preserves tuple position: [1, 2] differs from
    // [2, 1], and a shorter prefix sorts before a longer tuple with that
    // prefix.
    return std::lexicographical_compare(values.begin(), values.end(),
                                        other.values.begin(),
                                        other.values.end());
}

bool tree::result::tuple::operator==(const tuple& other) const noexcept {
    // Equality is elementwise and length-sensitive, matching the key order
    // above. This is useful to callers that compare a goal tuple directly.
    return values == other.values;
}

// --------------------------------------------------------------------------
// thinker::tree::result::record
// --------------------------------------------------------------------------

double tree::result::record::true_score() const noexcept {
    // `score` accumulates all contributions for this tuple. Dividing by the
    // number of contributions gives the average used for ranking. The
    // caller must ensure votes is nonzero before relying on this value.
    return score / static_cast<double>(votes);
}

// --------------------------------------------------------------------------
// thinker::tree::result construction and queries
// --------------------------------------------------------------------------

tree::result::result(std::uint32_t goal_id,
                     std::size_t max_export_prediction)
    : goal_id_(goal_id),
      max_export_prediction_(max_export_prediction) {}

std::uint32_t tree::result::goal_id() const noexcept {
    // The goal id is fixed when the result is made and is never changed by a
    // merge. It determines whether another result is compatible with this
    // one.
    return goal_id_;
}

void tree::result::clear() noexcept {
    // Clearing removes prediction records, the cached top set, and all
    // observed source counts. The goal id and export limit remain unchanged.
    predictions_.clear();
    tops_.clear();
    top_score_ = 0.0;
    histogram_.clear();
}

tree::result& tree::result::operator+=(const result& other) {
    // Results for different goals cannot be combined. Keep this a no-op so
    // ensemble callers can merge without a separate goal-id branch.
    if (goal_id_ != other.goal_id_) {
        return *this;
    }

    // A self-merge means each prediction and each source occurs twice. The
    // copy gives the loop below a stable set of source records while add_()
    // modifies this object's prediction map and top cache.
    if (this == &other) {
        const result copy(other);
        return *this += copy;
    }

    // Merge vote and score totals, rather than averaging the two result-level
    // averages. This keeps each contribution weighted by its number of votes.
    for (const auto& [key, value] : other.predictions_) {
        add_(key, value.votes, value.score);
    }

    // The sparse ordered map stores only observed prediction counts. Map
    // indexing creates a zero-valued bucket when a count first appears.
    for (const auto& [prediction_count, trees] : other.histogram_) {
        histogram_[prediction_count] += trees;
    }
    return *this;
}

bool tree::result::is_top(const tuple& data) const {
    // tops_ contains copies of the current best keys, not references into the
    // prediction map, so this lookup remains safe across result copies.
    return tops_.find(data) != tops_.end();
}

std::size_t tree::result::top_count() const noexcept {
    // tops_ is maintained alongside predictions_, so this is a direct count
    // rather than a rescan of all records.
    return tops_.size();
}

double tree::result::top_score() const noexcept {
    // Every tuple in tops_ has this same average score. Empty results keep it
    // at zero.
    return top_score_;
}

std::size_t tree::result::prediction_count() const noexcept {
    // votes count repeated additions, but this API counts distinct tuple
    // keys, which is what the histogram records for each source.
    return predictions_.size();
}

// --------------------------------------------------------------------------
// thinker::tree::result JSON export
// --------------------------------------------------------------------------

bool tree::result::to_json(std::string& out) const {
    // Build a fresh document and publish it only at the end. A semantic
    // validation failure must leave the caller with an empty output, not a
    // partially written JSON prefix.
    out.clear();

    // The map's key order is only lexicographic. Export order is different:
    // rank by average score, then votes, then tuple. Keep map iterators in a
    // separate vector so we can sort the presentation without changing the
    // canonical storage order of predictions_.
    using prediction_iterator = decltype(predictions_)::const_iterator;
    std::vector<prediction_iterator> ordered;
    ordered.reserve(predictions_.size());
    for (auto it = predictions_.cbegin(); it != predictions_.cend(); ++it) {
        ordered.push_back(it);
    }

    std::sort(ordered.begin(), ordered.end(), [](prediction_iterator a,
                                                 prediction_iterator b) {
        const double a_score = a->second.true_score();
        const double b_score = b->second.true_score();
        // Normally all scores are finite and positive. Still make NaN sorting
        // deterministic before validation so the comparator remains a strict
        // weak ordering even if a result was corrupted through an invalid
        // internal contribution. NaNs sort after every non-NaN value.
        if (std::isnan(a_score) != std::isnan(b_score)) {
            return !std::isnan(a_score);
        }
        if (!std::isnan(a_score) && a_score != b_score) {
            return a_score > b_score;
        }
        // Equal average scores prefer the tuple that received more votes;
        // equal vote counts fall back to tuple order for a total,
        // insertion-order-independent ranking.
        if (a->second.votes != b->second.votes) {
            return a->second.votes > b->second.votes;
        }
        return a->first < b->first;
    });

    const std::size_t written =
        std::min(max_export_prediction_, ordered.size());
    std::size_t tuple_arity = 0;

    // The export limit chooses a prefix of ranked records. Validate that
    // prefix before writing anything: every output tuple must be nonempty
    // and have the same length, every record must have votes, and every
    // average score must be finite and positive. Records outside the prefix
    // do not appear in this JSON and do not affect its shape.
    for (std::size_t i = 0; i < written; ++i) {
        const auto& [key, value] = *ordered[i];
        const double score = value.true_score();
        if (value.votes == 0 || !std::isfinite(score) || !(score > 0.0) ||
            key.values.empty()) {
            return false;
        }
        if (i == 0) {
            tuple_arity = key.values.size();
        } else if (key.values.size() != tuple_arity) {
            return false;
        }
    }

    // std::to_chars(general) selects the shortest decimal representation
    // that round-trips to the same double. It is locale-independent, so the
    // JSON always uses a dot for decimals and stays stable across machines.
    const auto append_score = [](std::string& destination, double score) {
        char buffer[64];
        const auto converted = std::to_chars(
            buffer, buffer + sizeof(buffer), score, std::chars_format::general);
        if (converted.ec != std::errc{}) {
            return false;
        }
        destination.append(buffer, converted.ptr);
        return true;
    };

    // Emit fields in the documented order with four spaces per nesting
    // level. Integer values need no quoting or escaping because all of them
    // are unsigned decimal fields; tuple values are constants, not strings.
    std::string json;
    json += "{\n";
    json += "    \"goal_id\": " + std::to_string(goal_id_) + ",\n";
    json += "    \"total_prediction_count\": " +
            std::to_string(predictions_.size()) + ",\n";
    json += "    \"prediction_count\": " + std::to_string(written) + ",\n";
    json += "    \"predictions\": ";

    // Keep empty arrays on one line. For nonempty predictions, each object is
    // exactly one line and the tuple array has one space after each comma.
    if (written == 0) {
        json += "[],\n";
    } else {
        json += "[\n";
        for (std::size_t i = 0; i < written; ++i) {
            const auto& [key, value] = *ordered[i];
            json += "        {\"score\": ";
            if (!append_score(json, value.true_score())) {
                return false;
            }
            json += ", \"votes\": " + std::to_string(value.votes);
            json += ", \"tuple\": [";
            for (std::size_t j = 0; j < key.values.size(); ++j) {
                if (j != 0) json += ", ";
                json += std::to_string(key.values[j]);
            }
            json += "]}";
            json += i + 1 == written ? "\n" : ",\n";
        }
        json += "    ],\n";
    }

    // Histogram entries are emitted for nonzero counts only, in ascending
    // prediction-count order. Its export is complete even when the prediction
    // list above was truncated by max_export_prediction_.
    json += "    \"prediction_histogram\": ";
    if (histogram_.empty()) {
        json += "[]\n";
    } else {
        json += "[\n";
        bool first = true;
        for (const auto& [predictions, trees] : histogram_) {
            if (!first) json += ",\n";
            first = false;
            json += "        {\"predictions\": " +
                    std::to_string(predictions) + ", \"trees\": " +
                    std::to_string(trees) + "}";
        }
        json += "\n    ]\n";
    }
    json += "}";

    // The output is complete and valid; replace the caller's string in one
    // move so no half-formed document is observable.
    out = std::move(json);
    return true;
}

// --------------------------------------------------------------------------
// thinker::tree::result private prediction bookkeeping
// --------------------------------------------------------------------------

void tree::result::add_(const tuple& key,
                        std::size_t votes,
                        double score) {
    // This is the one insertion/update path used by a tree thinker and by
    // result merging. Its caller guarantees votes >= 1 and score > 0.
    // Keeping all top-cache updates here ensures every mutation follows the
    // same ranking rule.
    auto found = predictions_.find(key);
    if (found == predictions_.end()) {
        // A new tuple starts with exactly the incoming totals. Compare its
        // average to the cached best and either make it the sole top or add
        // it to the set of tied tops.
        predictions_.emplace(key, record{votes, score});
        const auto inserted = predictions_.find(key);
        const double true_score = inserted->second.true_score();
        if (true_score > top_score_) {
            top_score_ = true_score;
            tops_.clear();
            tops_.insert(key);
        } else if (true_score == top_score_) {
            tops_.insert(key);
        }
        return;
    }

    // Existing tuple: adding a contribution can change its average in either
    // direction. Remember whether it was a top before changing the record so
    // the cache can handle a falling score correctly.
    const bool was_top = tops_.find(key) != tops_.end();
    found->second.votes += votes;
    found->second.score += score;
    const double true_score = found->second.true_score();

    if (was_top) {
        if (true_score < top_score_) {
            // It has fallen below the old top score. Other tops may remain;
            // only scan the map if this was the last one.
            tops_.erase(key);
            if (tops_.empty()) {
                rescan_tops_();
            }
        } else if (true_score > top_score_) {
            // The average can rise as well (for example, a high-scoring
            // contribution can improve a previously tied tuple).
            top_score_ = true_score;
            tops_.clear();
            tops_.insert(key);
        }
    } else if (true_score > top_score_) {
        // A formerly non-top tuple may overtake all current tops.
        top_score_ = true_score;
        tops_.clear();
        tops_.insert(key);
    } else if (true_score == top_score_) {
        tops_.insert(key);
    }
}

void tree::result::rescan_tops_() {
    // Called only after the last cached top loses its rank. Rebuild from the
    // complete prediction map: averages are not monotonic as new votes arrive,
    // so the next best tuple may be anywhere in the map.
    tops_.clear();
    top_score_ = 0.0;
    for (const auto& [key, value] : predictions_) {
        // Replace the cached set whenever a strictly better average appears;
        // add every exact tie at the current best score.
        const double true_score = value.true_score();
        if (true_score > top_score_) {
            top_score_ = true_score;
            tops_.clear();
            tops_.insert(key);
        } else if (true_score == top_score_) {
            tops_.insert(key);
        }
    }
}

// --------------------------------------------------------------------------
// thinker::tree
// --------------------------------------------------------------------------

tree::tree(const equinox::tree& model, const hyperparams& settings)
    : tree_(model),
      hyperparams_(settings) {}

tree::output tree::think(const input& state) const {
    // A result is one source. SIZE_MAX lets a direct tree result export every
    // prediction it produces, up to the per-tree max_tree_prediction setting
    // enforced by thinker::leafs during Cartesian-product expansion.
    output predictions(hyperparams_.goal_id,
                       std::numeric_limits<std::size_t>::max());

    // A different goal means this model is for another prediction task. The
    // empty result remains a zero-source result in that case.
    if (tree_.goal_id() != hyperparams_.goal_id) {
        return predictions;
    }

    if (tree_) {
        // First resolve the unique path through the packed node stream. A
        // single input follows exactly one child per node, so it reaches at
        // most one leaf and carries only that path's derived context.
        nodes node_reader(tree_.nodes_);
        const nodes::result node_result = node_reader.think(state);

        // Invalid or malformed terminal nodes produce no tuples. The tree
        // has nevertheless been evaluated, so it will count as one source
        // with zero predictions below.
        if (node_result.well_formed && node_result.valid_leaf) {
            // The settings base is passed directly. A boost::hyperparams
            // object derives from tree::hyperparams, which derives from
            // leafs::hyperparams, so the filters can be used without making
            // a temporary settings object.
            leafs leaf_reader(
                tree_.leafs_,
                static_cast<const leafs::hyperparams&>(hyperparams_));
            const leafs::result leaf_result =
                leaf_reader.think(state, node_result);

            // The leaf result stores constants flat: tuple 0 occupies the
            // first `arity` entries, tuple 1 the next `arity`, and so forth.
            // Validate this shape before slicing so malformed helper output
            // cannot produce a short final tuple or an out-of-range range.
            const std::size_t arity = leaf_result.arity;
            const double score = leaf_result.score;
            const bool valid_flat_goals = arity != 0 &&
                leaf_result.goals.size() % arity == 0;
            if (valid_flat_goals && std::isfinite(score) &&
                score > 0.0 && score <= 1.0) {
                // leafs::think applies filters and removes duplicate tuples.
                // Turn each flat segment into a tuple key and add one vote
                // with the leaf's score.
                for (std::size_t start = 0;
                     start < leaf_result.goals.size();
                     start += arity) {
                    result::tuple tuple;
                    tuple.values.assign(
                        leaf_result.goals.begin() +
                            static_cast<std::ptrdiff_t>(start),
                        leaf_result.goals.begin() +
                            static_cast<std::ptrdiff_t>(start + arity));
                    predictions.add_(tuple, 1, score);
                }
            }
        }
    }

    // Record this evaluation as one source. A matching-goal empty tree,
    // malformed node stream, invalid leaf, or leaf with no candidates all
    // increment bucket zero. A nonempty prediction set increments its bucket
    // by distinct tuple count, not by votes or flattened constant count.
    ++predictions.histogram_[predictions.prediction_count()];
    return predictions;
}

} // namespace equinox::thinker
