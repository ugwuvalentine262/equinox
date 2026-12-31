// =========================================================================
// thinker/leafs.cpp
// =========================================================================
//
// Implements equinox::thinker::leafs, which turns one terminal-node result
// into the goal tuples predicted by the corresponding leaf record.
//
// The model relationship for goal position j is:
//
//     goal position j
//       -> model_.goal_concepts_[j]
//       -> model_.bindings_[leaf_index * arity + j]
//       -> node_result.derived_concepts[binding]
//
// The first lookup finds the input-state concept that supplies values for a
// goal argument. The binding then selects the derived concept to which the
// learned leaf bound that argument. Their sorted intersection is the set of
// legal values for this position. This is done independently for every
// position; goal positions may name the same concept or derived concept.
//
// Once every argument position has a nonempty value set, the valid goal
// tuples are the Cartesian product of those sets. This implementation walks
// that product in deterministic lexicographic order. Each complete tuple is
// checked against the filters before being appended to result.goals. Every
// accepted tuple is returned; rejected candidates do not appear, and the
// flat vector stores constants. As a result, goals always ends
// at a tuple boundary: its length is a multiple of arity.
//
// Node traversal and test evaluation happen elsewhere, in thinker::nodes.
// Its result contains the reached leaf index and the derived concepts from
// the path that actually passed. Derived role data is not needed here.
// =========================================================================

#include <cstddef>   // std::size_t
#include <cstdint>   // std::uint32_t
#include <limits>    // std::numeric_limits
#include <utility>   // std::move
#include <vector>    // std::vector

#include <state.hpp>         // state::intersect
#include <thinker/leafs.hpp> // thinker::leafs declaration

namespace equinox::thinker {

// --------------------------------------------------------------------------
// binding ordering
// --------------------------------------------------------------------------
//
// `filters` stores patterns in a std::set, and each pattern stores bindings
// in another std::set. Both sets need a strict weak ordering to reject exact
// duplicates and provide deterministic iteration order.
//
// Sort bindings by tuple position first, then by required constant. The
// boost configuration decoder separately rejects repeated positions, even
// when their constants differ. This comparator still orders such directly
// constructed values consistently.
bool binding::operator<(const binding& other) const noexcept {
    if (index != other.index) {
        return index < other.index;
    }
    return constant < other.constant;
}

// --------------------------------------------------------------------------
// pattern ordering
// --------------------------------------------------------------------------
//
// A pattern's binding set is a partial constraint on tuple positions. Compare
// those constraints lexicographically using the binding order above. If one
// sequence is a prefix of the other, the shorter sequence sorts first. If
// both sequences are identical, `reject` distinguishes the two meanings:
// false (permit) precedes true (reject).
//
// Including the flag matters because a permitting pattern and a rejecting
// pattern can name exactly the same position/constant pairs. They remain
// distinct entries with different effects during filtering.
bool pattern::operator<(const pattern& other) const noexcept {
    auto left = bindings.begin();
    auto right = other.bindings.begin();
    while (left != bindings.end() && right != other.bindings.end()) {
        if (*left < *right) return true;
        if (*right < *left) return false;
        ++left;
        ++right;
    }
    if (left == bindings.end() && right != other.bindings.end()) return true;
    if (left != bindings.end() && right == other.bindings.end()) return false;
    return reject < other.reject;
}

// --------------------------------------------------------------------------
// pattern matching
// --------------------------------------------------------------------------
//
// A pattern is a partial tuple constraint, not a complete tuple template.
// For example, bindings {(0, 7), (2, 9)} match a tuple of arity at least
// three when positions 0 and 2 contain 7 and 9. All other positions are
// unrestricted. An empty binding set therefore matches every tuple.
//
// A binding outside this tuple's arity makes this pattern fail to match. It
// is not malformed filter data: configurations can be reused with goals of
// different arities, and a pattern naming a missing position simply does
// not apply to the shorter tuple.
bool pattern::matches(
    const std::vector<std::uint32_t>& tuple) const noexcept {
    for (const binding& required : bindings) {
        if (static_cast<std::size_t>(required.index) >= tuple.size() ||
            tuple[required.index] != required.constant) {
            return false;
        }
    }
    return true;
}

namespace {

// --------------------------------------------------------------------------
// filter decision for one complete tuple
// --------------------------------------------------------------------------
//
// A tuple is allowed only when both conditions hold:
//
//   1. at least one permitting pattern matches; and
//   2. no rejecting pattern matches.
//
// The second condition has precedence: a broad permit does not override a
// narrower reject. An empty filter set accepts nothing because the first
// condition cannot be satisfied. The normal default contains an empty
// permitting pattern, which matches every tuple unless a reject matches.
//
// This helper is file-local because callers use leafs::think rather than
// evaluating filter rules independently.
bool accepts(const filters& rules,
             const std::vector<std::uint32_t>& tuple) noexcept {
    bool permitted = false;
    for (const pattern& rule : rules) {
        if (!rule.matches(tuple)) {
            continue;
        }
        if (rule.reject) {
            return false;
        }
        permitted = true;
    }
    return permitted;
}

} // namespace

leafs::leafs(const equinox::leafs& model, const hyperparams& settings)
    : model_(model),
      settings_(settings) {}

// --------------------------------------------------------------------------
// Expand one reached leaf into flat goal tuples
// --------------------------------------------------------------------------
//
// The result's goals vector is a sequence of fixed-width tuples. If arity is
// three, entries [0, 3) are one tuple, [3, 6) the next, and so forth. It is
// flat because thinker::tree consumes this compact representation and slices
// it back into tuple keys.
//
// The leaf model stores a score and `arity` derived-concept indexes for each
// leaf. The node result supplies the derived concepts for this input's
// actual path. Leaf expansion only reads those objects: it does not mutate
// the model, input state, or node result.
leafs::result leafs::think(const equinox::state& input_state,
                           const nodes::result& node_result) const {
    result answer;

    // result::arity is 32-bit. The normal serialized model and its binding
    // representation make a larger arity impractical, but avoid silently
    // truncating it if a model was assembled outside the normal reader. The
    // default result (including arity zero) marks this malformed case.
    if (model_.goal_concepts_.size() >
        static_cast<std::size_t>(
            std::numeric_limits<std::uint32_t>::max())) {
        return answer;
    }
    answer.arity = static_cast<std::uint32_t>(model_.goal_concepts_.size());

    // Leaf expansion is meaningful only when traversal reached a complete,
    // valid leaf. A malformed node stream has well_formed == false; a
    // deliberately invalid leaf has well_formed == true and valid_leaf ==
    // false. Neither case may read a leaf record or produce tuples. The
    // representable goal arity remains useful to the caller.
    if (!node_result.well_formed || !node_result.valid_leaf) {
        return answer;
    }

    const std::size_t arity = model_.goal_concepts_.size();
    const std::size_t leaf_index = node_result.leaf_index;

    // Zero arity cannot produce the positive-width tuples represented by
    // this result. Also confirm that the reached leaf index identifies a
    // score record before using it for either leaf array.
    if (arity == 0 || leaf_index >= model_.scores_.size()) {
        return answer;
    }

    // The bindings for every leaf share one flat array. This leaf's segment
    // starts at leaf_index * arity and contains exactly `arity` entries.
    // Guard the multiplication and validate the whole segment before reading
    // any binding. The ordinary model reader validates the serialized size;
    // these checks also cover a model assembled through another code path.
    if (leaf_index > std::numeric_limits<std::size_t>::max() / arity) {
        return answer;
    }
    const std::size_t binding_start = leaf_index * arity;
    if (binding_start > model_.bindings_.size() ||
        arity > model_.bindings_.size() - binding_start) {
        return answer;
    }

    // This stored score belongs to the leaf as a whole, so every tuple from
    // it carries the same score when thinker::tree records predictions.
    // Model loading guarantees that the score is finite and in (0, 1].
    const double leaf_score = model_.scores_[leaf_index];
    answer.score = leaf_score;

    // ----------------------------------------------------------------------
    // Build one candidate-value set for every goal position
    // ----------------------------------------------------------------------
    //
    // For each position j, intersect:
    //
    //   input_state.concepts_[model_.goal_concepts_[j]]
    //       with
    //   node_result.derived_concepts[
    //       model_.bindings_[binding_start + j]]
    //
    // The input concept supplies values the sample actually has for this
    // goal argument. The leaf binding selects the path-derived set that the
    // leaf learned to bind to the same argument. Their intersection is the
    // legal value set for that position. The sets are built independently;
    // there is no additional distinctness constraint across positions.
    //
    // A binding is all-or-nothing: every position must have a nonempty
    // intersection before any complete tuple can be formed. If any one set
    // is empty, return no partial tuple and clear the leaf score.
    std::vector<equinox::state::arg_vector> choices;
    choices.reserve(arity);
    for (std::size_t goal_position = 0; goal_position < arity;
         ++goal_position) {
        const std::uint32_t goal_concept =
            model_.goal_concepts_[goal_position];
        const std::size_t derived_index =
            model_.bindings_[binding_start + goal_position];
        if (derived_index >= node_result.derived_concepts.size()) {
            // A binding outside the node result's derived-concept vector is
            // inconsistent with the path that reached this leaf. Do not
            // index it; treat the leaf binding as unusable for this input.
            answer.goals.clear();
            answer.score = 0.0;
            return answer;
        }

        const equinox::state::arg_vector* input_values =
            input_state.find_concept(goal_concept);
        if (input_values == nullptr) {
            // A goal concept may be absent from a particular input even when
            // the leaf is structurally valid. Absence supplies no possible
            // value for this position, so the full binding fails.
            answer.goals.clear();
            answer.score = 0.0;
            return answer;
        }

        equinox::state::arg_vector values;
        equinox::state::intersect(
            *input_values,
            node_result.derived_concepts[derived_index],
            values);
        if (values.empty()) {
            // Both source sets existed, but their intersection is empty.
            // Since a full goal tuple needs one value at every position,
            // there is no Cartesian product to enumerate. Clear the score as
            // well so this result consistently describes an unusable bind.
            answer.goals.clear();
            answer.score = 0.0;
            return answer;
        }
        choices.push_back(std::move(values));
    }

    // ----------------------------------------------------------------------
    // Enumerate the Cartesian product and append accepted tuples
    // ----------------------------------------------------------------------
    //
    // positions[j] chooses one entry from choices[j]. Starting at all zeros
    // selects the first tuple. After each candidate, positions advances like
    // an odometer: the last tuple position changes fastest, and a carry moves
    // left when that choice vector is exhausted.
    //
    // Every choices vector is sorted and duplicate-free because it came from
    // state::intersect. The odometer therefore visits each tuple exactly
    // once, in lexicographic order. The full product is never materialized;
    // one scratch tuple is built at a time. Filters are evaluated on that
    // complete tuple before it is appended. Rejected candidates are not
    // included in the returned vector.
    std::vector<std::size_t> positions(arity, 0);
    std::vector<std::uint32_t> tuple(arity);
    // This limit counts complete tuples that pass the configured filters.
    // Keep it as a tuple count rather than a flat constant count: answer.goals
    // stores `arity` constants for each prediction, while the setting names
    // and limits predictions (tuples). A zero limit skips the product wholly.
    const std::size_t max_predictions = settings_.max_tree_prediction;
    if (max_predictions == 0) {
        return answer;
    }

    for (;;) {
        // Materialize the candidate selected by the current product
        // coordinates. Reuse `tuple` on every pass to avoid allocating a
        // separate vector for each Cartesian-product element.
        for (std::size_t i = 0; i < arity; ++i) {
            tuple[i] = choices[i][positions[i]];
        }

        if (accepts(settings_.filters, tuple)) {
            // The candidate passed the filter. Append all of its constants
            // together, maintaining the invariant that goals ends exactly
            // at a tuple boundary.
            answer.goals.insert(answer.goals.end(), tuple.begin(), tuple.end());

            // The leaf has produced its full allowance. Return immediately
            // instead of traversing the rest of a potentially enormous
            // Cartesian product. Since enumeration is lexicographic, the
            // retained set is a deterministic prefix of accepted tuples.
            if (answer.goals.size() / arity >= max_predictions) {
                break;
            }

        }

        // Advance the odometer from right to left. Incrementing the final
        // coordinate moves to the next value for the final goal argument.
        // When that vector is exhausted, reset its coordinate and carry into
        // the previous one. The first argument changes slowest, giving the
        // conventional lexicographic product order.
        std::size_t position = arity;
        while (position > 0) {
            --position;
            if (++positions[position] < choices[position].size()) {
                break;
            }
            positions[position] = 0;
        }
        if (position == 0 && positions[0] == 0) {
            // The carry reached the first coordinate and that coordinate
            // wrapped too, so every combination has been visited. This also
            // ends the single-combination case: after its only tuple, the
            // all-zero odometer wraps back to its starting state.
            break;
        }
    }

    // The vector now contains only complete tuples that passed the filters,
    // laid out in arity-sized slices, with every accepted candidate included.
    // The score is the reached leaf's stored score because every position
    // had a usable binding; earlier validation paths return an empty,
    // zero-score result.
    return answer;
}

} // namespace equinox::thinker
