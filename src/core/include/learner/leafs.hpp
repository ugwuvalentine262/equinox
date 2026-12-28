// =========================================================================
// learner/leafs.hpp
// =========================================================================
//
// The training side of the leafs (<leafs.hpp>). learner::leafs learns the
// leafs of a tree and returns them as an equinox::leafs. It does NOT keep
// the model: its members are only references to its inputs.
//
// Names: inside namespace equinox::learner, `leafs` means the class
// declared HERE; the model must be written equinox::leafs.
//
// This header only DECLARES things. Implement in learner/leafs.cpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_LEAFS_HPP
#define EQUINOX_LEARNER_LEAFS_HPP

#include <cstddef>    // std::size_t
#include <cstdint>    // std::uint32_t
#include <vector>     // std::vector

#include <leafs.hpp>  // equinox::leafs, equinox::goal_concept_vector

// Forward declaration: only references to a dataset are used here.
// leafs.cpp must include <dataset.hpp> to read it.
namespace equinox { class dataset; }

namespace equinox::learner {

// Indexes of samples in the dataset (i as in dataset[i], from 0). The
// caller guarantees that every index fits 32 bits.
using sample_indexes = std::vector<std::uint32_t>;

class leafs {
public:
    // The settings for learning the leafs. A plain struct.
    //
    // PRECONDITION: the CALLER ensures that every setting is valid. Nothing
    // is validated, corrected or logged.
    struct hyperparams {
        // The concept predicate of each goal tuple index: entry j is the
        // concept for argument j of the goal. Its size is the arity.
        //
        // MUST NOT BE EMPTY.
        // Default: EMPTY, so it must be filled in before training.
        equinox::goal_concept_vector goal_concepts = {};

    protected:
        // Protected: only a derived struct can default-construct this one.
        // Callers make a boost::hyperparams, which derives from this.
        // Copying stays public.
        hyperparams() = default;
    };

    // How the leafs classify the dataset. Plain data, all zero and empty by
    // default. learn() sets leaf_count only; learner::tree fills the rest,
    // since classifying needs the whole tree.
    struct report {
        // Number of leafs of the tree.
        std::size_t leaf_count = 0;

        // Samples for which the tree gave at least one prediction.
        std::size_t classified_count = 0;

        // Samples whose goal is among the tops of the result.
        std::size_t correct_count = 0;

        // Indexes of the correct samples, sorted ascending, no duplicates.
        sample_indexes correct_samples;

        // Certainty of the correct samples / certainty of the classified
        // samples, in [0, 1]. 0 if classified_count is 0.
        double precision = 0;
    };

    // Binds the learner to its inputs. Nothing is copied, read or checked,
    // so both arguments must outlive this object.
    //
    // Implement: initialize data_ with data and hyperparams_ with params,
    // in that order. Empty body.
    leafs(const equinox::dataset& data, const hyperparams& params);

    // Deleted so that a temporary cannot leave a dangling reference.
    leafs(const equinox::dataset&&, const hyperparams&) = delete;
    leafs(const equinox::dataset&, const hyperparams&&) = delete;

    // Learns the leafs and returns them. The caller owns the result.
    //
    // THE LEARNING ALGORITHM IS NOT SPECIFIED YET: how scores and bindings
    // are computed. For now the implementation is just
    //
    //     _report = report{};
    //     return equinox::leafs{hyperparams_.goal_concepts};
    //
    // which is a model with the right goal concepts and no leafs.
    //
    // What a later implementation must respect:
    //   * Build into a LOCAL variable,
    //     `equinox::leafs result{hyperparams_.goal_concepts};`, and return
    //     it by value. Do not store it in this class.
    //   * This class is a friend of equinox::leafs, so it may call the
    //     private result.add_(bindings, score), once per leaf. The first
    //     call is leaf 0, the next leaf 1, and so on.
    //   * add_ checks NOTHING. bindings must have exactly arity entries,
    //     entry j being the index into context.derived_concepts bound to
    //     goal tuple index j, and score must be in (0, 1] (not NaN).
    equinox::leafs learn(report& _report);

private:
    // The training samples. Not owned.
    const equinox::dataset& data_;

    // The settings. Not owned.
    const hyperparams& hyperparams_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_LEAFS_HPP
