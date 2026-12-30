// =========================================================================
// goal_matching_utils.hpp (PRIVATE: learner implementation helper)
// =========================================================================
//
// Builds the goal-matching matrix for one branch while evaluating a candidate
// split. Terminal leaf evaluation consumes the result saved from that split
// and does not build another matrix. Keeping matrix construction in one
// helper prevents branch scoring from disagreeing about row indexes, sample
// ordering, goal concepts, or per-cell scores.
//
// For a non-empty branch `samples`:
//   * each matrix row q represents derived_concepts[derived_concept_indexes[q]]
//     in the branch contexts. Indexes outside the bindable range, 0 through
//     65535, are ignored because leaf bindings are serialized as uint16_t;
//   * each column j represents goal tuple position j and uses
//     goal_concepts[j] as that position's input concept predicate;
//   * for each sample s, intersect the constants in
//     data[s].state.concepts()[goal_concepts[j]] with
//     contexts[s].derived_concepts[derived_concept_indexes[q]];
//   * insert {s, weights[s] / intersection_size} in cell [q][j] only when
//     the intersection is nonempty, contains data[s].goal[j], and the
//     calculated score is greater than zero.
//
// Preconditions:
//   * `samples` has unique, in-range dataset indexes;
//   * `derived_concept_indexes` maps matrix rows to unique original indexes;
//   * `goal_concepts.size() == data.goal_arity()`;
//   * `weights.size() == data.size()` and weights are finite, non-negative,
//     and sum to 1 (allowing the usual floating-point rounding error);
//   * every sample in `samples` has the same derived_concepts size in its
//     context, because contexts at one tree node follow the same path shape.
//
// Every cell is emitted in increasing sample-index order, with at most one
// record for each sample. The input list itself may be in any order: the
// helper sorts a local copy and does not modify `samples`. An empty `samples`
// list returns a matrix with zero rows. An empty derived-concept list also
// returns zero rows. This file declares only; implementation belongs in
// goal_matching_utils.cpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_GOAL_MATCHING_UTILS_HPP
#define EQUINOX_LEARNER_GOAL_MATCHING_UTILS_HPP

#include <cstddef>  // std::size_t
#include <vector>

#include <dataset.hpp>
#include <learner/goal_matching.hpp>
#include <learner/leafs.hpp>  // sample_indexes, weights

#include "context.hpp"

namespace equinox::learner {

goal_matching::matrix make_goal_matching_matrix(
    const equinox::dataset& data,
    const equinox::goal_concept_vector& goal_concepts,
    const weights& sample_weights,
    const sample_indexes& samples,
    const std::vector<std::size_t>& derived_concept_indexes,
    const std::vector<context>& contexts);

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_GOAL_MATCHING_UTILS_HPP
