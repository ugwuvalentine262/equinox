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
// So far it only holds its training inputs:
//   * the dataset to learn from,
//   * a vector of weights, and
//   * the hyperparameters.
// The dataset and the weights are held by CONSTANT REFERENCE: they are not
// copied and the learner never modifies them. The hyperparameters are held the
// same way. The training algorithm is not specified yet.
//
// Everything that tree.cpp needs for the members declared here is written
// in the comments below.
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
    // nodes.hpp).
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
    //   1. Reset the report first, so nothing from an earlier use survives:
    //          _report = report{};
    //   2. If the dataset is empty (`!dataset_`), return equinox::tree{}.
    //   3. Build the node list and the leaf list:
    //        a. Make a leafs learner (dataset_, hyperparams_).
    //        b. Make a nodes learner (dataset_, weights_, hyperparams_,
    //           on_leaf), where on_leaf hands a leaf to the leafs learner
    //           and returns its index. HOW THE LEAFS LEARNER RECEIVES A
    //           LEAF IS NOT SPECIFIED YET.
    //        c. node_list = nodes_learner.learn(_report);
    //           leaf_list = leafs_learner.learn(_report);
    //           (_report converts to both base reports.)
    //   4. Construct the model, with the dataset's goal id:
    //          equinox::tree model(dataset_.goal_id(),
    //                              std::move(node_list),
    //                              std::move(leaf_list));
    //      The constructor does the semantic validation. If `!model`, return
    //      it (empty) and leave `_report` all zeros.
    //   5. Fill the rest of the report (node_count, test_count and
    //      leaf_count were set in step 3):
    //        b. Make a thinker::tree for `model` and, for every sample i in
    //           dataset order, call think(dataset_[i].state).
    //        c. If the result's prediction_count() is not 0, increment
    //           classified_count.
    //        d. If result.is_top({dataset_[i].goal}) is true, append i to
    //           correct_samples
    //           (static_cast<std::uint32_t>(i)).
    //        e. correct_count = correct_samples.size().
    //        f. If classified_count is not 0, set precision to the sum of
    //           dataset_[i].certainty over the correct samples, divided by
    //           the sum over the classified samples. Add up both sums
    //           (as doubles) while visiting the samples in step b.
    //           Otherwise leave it 0.
    //   6. Return the model.
    //
    // Needs <dataset.hpp>, <thinker/tree.hpp> and <utility> (std::move)
    // in tree.cpp.
    // May throw std::bad_alloc; `_report` may then be only partly filled.
    equinox::tree learn(report& _report) const;

private:
    // The training data. Bound by the constructor, never modified.
    const equinox::dataset& dataset_;

    // The weights (see `weights` in nodes.hpp). Bound by the
    // constructor, never modified through this reference.
    const weights& weights_;

    // The settings of the training algorithm (see `hyperparams` above).
    // Bound by the constructor. Declared last, matching the order of the
    // member initializer list.
    const hyperparams& hyperparams_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_TREE_HPP
