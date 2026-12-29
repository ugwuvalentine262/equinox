// =========================================================================
// learner/tree.hpp
// =========================================================================
//
// The training side of the whole tree: equinox::learner::tree. It works on
// equinox::tree (<tree.hpp>), of which it is a friend.
//
// The whole algorithm is a custom BOOSTING algorithm. This class is the
// learner for a SINGLE tree of it.
//
// It holds its training inputs:
//   * the dataset to learn from,
//   * a vector of weights, and
//   * the hyperparameters.
// The dataset and the weights are held by CONSTANT REFERENCE: they are not
// copied and the learner never modifies them. The hyperparameters are held the
// same way. The node, branch-scoring, and terminal-leaf contracts are
// specified below and in nodes.hpp, leafs.hpp, and objective.hpp.
//
// The implementation contracts are in the comments below, nodes.hpp,
// leafs.hpp, objective.hpp and the private objective_utils.hpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_TREE_HPP
#define EQUINOX_LEARNER_TREE_HPP

#include <cstddef>       // std::size_t
#include <cstdint>       // std::uint32_t
#include <vector>        // std::vector (weights, indexes, test budgets)

#include <tree.hpp>      // equinox::tree (the model)

#include "leafs.hpp"     // learner::leafs (this folder)
#include "nodes.hpp"     // learner::nodes and learner::weights (this folder)

// Forward declaration: only references to a dataset are used here.
// tree.cpp must include <dataset.hpp> to read it.
namespace equinox { class dataset; }

namespace equinox::learner {

// Training side of the whole tree. Inside this namespace `tree` means this
// class; the model is always written equinox::tree.
class tree {
public:
    // ---------------------------------------------------------------------
    //  Hyperparameters
    // ---------------------------------------------------------------------

    // The settings of the training algorithm. A plain struct: every member
    // is mutable and there are no constructors.
    //
    // It INHERITS every member of nodes::hyperparams (see nodes.hpp):
    // min_samples_split, min_samples_leaf, test_budgets, their defaults,
    // and the types test_budget, test_budget_list and defaults. It also
    // inherits goal_concepts from leafs::hyperparams (see leafs.hpp). It
    // adds no members of its own.
    //
    // PRECONDITION: the CALLER of the learner must ensure that every setting
    // is valid. Nothing is validated anywhere: tree.cpp must not check,
    // correct, throw or log about these values.
    //
    // The learner keeps a reference to them in hyperparams_.
    struct hyperparams : nodes::hyperparams, leafs::hyperparams {
    protected:
        // Protected: only a derived struct can default-construct this one.
        // Callers make a boost::hyperparams, which derives from this.
        // Copying stays public.
        hyperparams() = default;
    };

    // ---------------------------------------------------------------------
    //  Report
    // ---------------------------------------------------------------------

    // A summary of a tree and of how it classifies the dataset. It has no
    // members of its own: see nodes::report and leafs::report.
    struct report : nodes::report, leafs::report {};

    // ---------------------------------------------------------------------
    //  Construction
    // ---------------------------------------------------------------------

    // Makes a learner that trains on `data` with the weights
    // `sample_weights` and the hyperparameters `params`.
    //
    // Implement in tree.cpp with the member initializer list only, and an
    // empty body:
    //     tree::tree(const equinox::dataset& data,
    //                const weights& sample_weights,
    //                const hyperparams& params)
    //         : dataset_(data),
    //           weights_(sample_weights),
    //           hyperparams_(params) {}
    //
    // Nothing is copied, read or validated (not the sizes, not the
    // hyperparameters, and not that the weights sum to 1, see `weights` in
    // leafs.hpp).
    //
    // LIFETIME: all three arguments must outlive the learner, and must not
    // be modified while the learner is using them.
    tree(const equinox::dataset& data,
         const weights& sample_weights,
         const hyperparams& params);

    // DELETED: a temporary argument would be destroyed at the end of the
    // statement and leave a dangling reference. Nothing to implement.
    tree(const equinox::dataset&&, const weights&,
         const hyperparams&) = delete;
    tree(const equinox::dataset&, const weights&&,
         const hyperparams&) = delete;
    tree(const equinox::dataset&, const weights&,
         const hyperparams&&) = delete;

    // Copying is fine: the copy refers to the same three objects.
    // Assignment is removed by the compiler because of the references.
    tree(const tree&) = default;

    // ---------------------------------------------------------------------
    //  Learning
    // ---------------------------------------------------------------------

    // Trains a tree on the dataset with the weights and the hyperparameters,
    // returns it (the MODEL, equinox::tree) and describes it in `_report`.
    //
    // It is const: it changes neither the learner, the dataset nor the
    // weights. The only thing it writes to, besides the returned tree, is
    // `_report`.
    //
    // Implement in tree.cpp as follows:
    //   1. Reset `_report`. If dataset_ is empty, or the number of
    //      hyperparams_.goal_concepts differs from dataset_.goal_arity(),
    //      return an empty model. The latter is a caller/configuration
    //      mismatch that must be caught before a binding can be appended.
    //   2. Construct a local equinox::leafs destination using
    //      hyperparams_.goal_concepts. Construct a learner::leafs helper
    //      bound to dataset_, weights_, hyperparams_ and
    //      static_cast<leafs::report&>(_report). Create one
    //      leafs::accumulation accumulator for this tree.
    //   3. Construct learner::nodes with dataset_, weights_, hyperparams_,
    //      and a callback capturing the destination and leaf helper. For each
    //      terminal branch, pass the same accumulator by reference to
    //      add_leaf(). It persists across callback calls and is initialized
    //      once before tree construction.
    //      The callback calls leaf_helper.add_leaf(destination, samples,
    //      contexts, matching, score, accumulation), passing through the
    //      objective result and score that the recursive node learner
    //      inherited from its parent split. It returns that optional index to
    //      the node learner. The node learner writes a valid or invalid
    //      terminal node based on whether the callback returned an index.
    //   4. Call nodes_learner.learn(static_cast<nodes::report&>(_report)) to
    //      produce the node stream and populate node_count and test_count.
    //      add_leaf() increments leaf_count and merges per-leaf accumulation
    //      into `_report` only after a valid leaf was appended. Leaf records
    //      are appended in terminal-node visitation order, so every returned
    //      index names its matching record.
    //   5. Move the node stream and leaf destination into
    //          equinox::tree model(dataset_.goal_id(), nodes, leaf_destination).
    //      If the model constructor rejects it, return the empty model and
    //      reset `_report` to report{}.
    //   6. Sort _report.correct_samples after all leaf callbacks complete.
    //      Return the completed model. The leaf report summarizes all valid
    //      leaves in the tree: classification counts, correct sample indexes
    //      and certainty-weighted precision are merged after each successful
    //      add_leaf(). Invalid leaves contribute nothing.
    //   7. Catch every exception raised during learning or model assembly.
    //      Log std::exception::what() to std::clog (or a generic message for
    //      a non-standard exception), reset `_report`, and return an empty
    //      model. No partial report or partially assembled local model escapes.
    //
    // Needs <dataset.hpp>, <algorithm> (to sort correct_samples),
    // <functional>, <iostream>, <exception> and <utility> (std::move) in
    // tree.cpp. Exceptions from these operations and from the delegated
    // learners are caught by learn().
    equinox::tree learn(report& _report) const;

private:
    // The training data. Bound by the constructor, never modified.
    const equinox::dataset& dataset_;

    // The weights (see `weights` in leafs.hpp). Bound by the
    // constructor, never modified through this reference.
    const weights& weights_;

    // The settings of the training algorithm (see `hyperparams` above).
    // Bound by the constructor. Declared last, matching the order of the
    // member initializer list.
    const hyperparams& hyperparams_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_TREE_HPP
