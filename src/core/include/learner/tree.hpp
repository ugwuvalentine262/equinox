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
// specified below and in nodes.hpp, leafs.hpp, and goal_matching.hpp.
//
// The implementation contracts are in the comments below, nodes.hpp,
// leafs.hpp, goal_matching.hpp and the private goal_matching_utils.hpp.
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
    // inherits goal_concepts and max_tree_prediction from leafs::hyperparams
    // (see leafs.hpp). Its defaults type combines the node and leaf defaults
    // so derived boost settings have one unambiguous defaults base.
    //
    // PRECONDITION: the CALLER of the learner must ensure that every setting
    // is valid. Nothing is validated anywhere: tree.cpp must not check,
    // correct, throw or log about these values.
    //
    // The learner keeps a reference to them in hyperparams_.
    struct hyperparams : nodes::hyperparams, leafs::hyperparams {
        // Combine both direct bases' defaults explicitly. Both bases own a
        // nested type named `defaults`; spelling out this combined type keeps
        // hyperparams::defaults unambiguous for learner::boost while
        // preserving every node and leaf default as a single source.
        struct defaults : nodes::hyperparams::defaults {
            static constexpr std::size_t max_tree_prediction =
                leafs::hyperparams::defaults::max_tree_prediction;
        };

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
    // members of its own: see nodes::report and leafs::report. During tree
    // learning, the leaf report also carries the sorted dataset indexes that
    // the valid leaves predict correctly.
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
    //      static_cast<leafs::report&>(_report), plus the destination model.
    //   3. Construct learner::nodes with dataset_, weights_, the
    //      nodes::hyperparams base, and a reference to the leaf helper. The
    //      nodes learner reads goal_concepts from that helper when building
    //      goal-matching matrices. For each terminal branch, the nodes
    //      learner calls leaf_helper.add_leaf(contexts, matching), passing
    //      the contexts and matching result inherited from the branch
    //      search. It returns that optional index to the node learner, which
    //      writes a valid or invalid terminal node accordingly.
    //   4. Call nodes_learner.learn(static_cast<nodes::report&>(_report)) to
    //      produce the node stream and populate node_count, test_count,
    //      duplicate_test_count, failed_test_count, and
    //      successful_test_complexities. test_count includes distinct
    //      non-empty generated tests evaluated across nodes. Duplicate
    //      detection hashes each test's meaningful bits; hash collisions are
    //      treated as duplicates. failed_test_count counts attempts that
    //      generate no usable test. successful_test_complexities counts each
    //      successfully generated non-empty test by its actual complexity,
    //      including duplicates.
    //      add_leaf() increments leaf_count and adds the matching common-set
    //      size to correct_count only after a valid leaf was appended. Leaf
    //      records are appended in terminal-node visitation order, so every
    //      returned index names its matching record.
    //   5. Move the node stream and leaf destination into
    //          equinox::tree model(dataset_.goal_id(), nodes, leaf_destination).
    //      If the model constructor rejects it, return the empty model and
    //      reset `_report` to report{}.
    //   6. Return the completed model. The leaf report summarizes valid leaves
    //      through leaf_count and correct_count. Invalid leaves contribute
    //      nothing. Boosting computes ensemble accuracy and precision directly
    //      from predictions, outside this leaf report.
    //   7. Catch every exception raised during learning or model assembly.
    //      Log std::exception::what() to std::clog (or a generic message for
    //      a non-standard exception), reset `_report`, and return an empty
    //      model. No partial report or partially assembled local model escapes.
    //
    // Needs <dataset.hpp>, <functional>, <iostream>, <exception> and
    // <utility> (std::move) in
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
