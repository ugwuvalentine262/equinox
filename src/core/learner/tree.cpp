// ============================================================================
// learner/tree.cpp
// ============================================================================
//
// Orchestrates the learning of one equinox::tree model. The node learner
// owns the recursive split search; the leaf learner turns terminal branches
// into model leaf records and accumulates the leaf-level report across the
// whole tree.
// ============================================================================

#include <algorithm>   // std::sort
#include <exception>   // std::exception
#include <functional>  // std::function callback type
#include <iostream>    // std::clog
#include <utility>     // std::move

#include <dataset.hpp>          // equinox::dataset
#include <leafs.hpp>            // equinox::leafs model destination
#include <learner/tree.hpp>     // equinox::learner::tree
#include <nodes.hpp>            // equinox::nodes model type

namespace equinox::learner {

// Binds the tree learner to its input objects. All are references, so this
// constructor does not copy the dataset, sample weights, or hyperparameters.
tree::tree(const equinox::dataset& data,
           const weights& sample_weights,
           const hyperparams& params)
    : dataset_(data),
      weights_(sample_weights),
      hyperparams_(params) {}

// Learns one complete tree and writes its combined node and leaf report.
//
// Report ownership is split by the helper APIs: nodes::learn updates only
// the nodes::report base, while learner::leafs holds a reference to the
// leafs::report base and updates that report only after successfully adding a
// valid leaf. The one accumulation object below is shared by all terminal
// callbacks so leaf precision is computed across the whole tree.
equinox::tree tree::learn(report& _report) const {
    try {
        // A report supplied for reuse must not retain counts from an earlier
        // training run. Both report base subobjects are reset together here.
        _report = report{};

        // No root can be trained for an invalid or empty dataset. A goal-concept
        // vector with a different length from the target tuple cannot represent
        // every target position, so reject it before creating any leaf records.
        if (!dataset_ ||
            hyperparams_.goal_concepts.size() != dataset_.goal_arity()) {
            return {};
        }

        // The tree model takes ownership of both containers. These locals remain
        // alive until the final model constructor has moved them into the model.
        equinox::leafs leaf_destination(hyperparams_.goal_concepts);
        leafs leaf_helper(
            dataset_, weights_,
            static_cast<const leafs::hyperparams&>(hyperparams_),
            static_cast<leafs::report&>(_report));

        // This state is cumulative for all valid leaf additions. add_leaf stages
        // a candidate leaf's metric contributions separately and merges them
        // here, and into the report, only after the leaf append succeeds.
        leafs::accumulation leaf_totals;

        // nodes::learn invokes this callback exactly when it finalizes a
        // terminal node. The callback forwards the inherited matching and score
        // produced by the parent split; it does not rebuild or solve an objective
        // matrix. The same accumulator is reused throughout the traversal.
        nodes::leaf_callback on_leaf =
            [&](const sample_indexes& samples,
                const std::vector<context>& contexts,
                const objective::result& matching,
                double score) {
                return leaf_helper.add_leaf(leaf_destination,
                                            samples,
                                            contexts,
                                            matching,
                                            score,
                                            leaf_totals);
            };

        // Train the packed node stream. Pass only the nodes report base so the
        // node learner cannot reset or overwrite the leaf report accumulated by
        // the callback above.
        nodes node_helper(
            dataset_, weights_,
            static_cast<const nodes::hyperparams&>(hyperparams_),
            std::move(on_leaf));
        equinox::nodes learned_nodes =
            node_helper.learn(static_cast<nodes::report&>(_report));

        // Leaf callbacks occur during recursive traversal, so their correct
        // sample indexes need not be in dataset order. The report contract keeps
        // this list sorted and unique for consumers such as the boosting learner.
        std::sort(_report.correct_samples.begin(),
                  _report.correct_samples.end());

        // The model constructor performs the model's semantic validation and
        // leaves an empty model on failure. In that case its report must also be
        // empty; a rejected model is not a successfully learned tree.
        equinox::tree learned(dataset_.goal_id(),
                              std::move(learned_nodes),
                              std::move(leaf_destination));
        if (!learned) {
            _report = report{};
            return {};
        }

        return learned;
    } catch (const std::exception& error) {
        // Node generation, objective evaluation, leaf construction, allocation,
        // and model assembly can all throw. Preserve the diagnostic at this
        // public boundary, then convert the failure to an empty result.
        std::clog << "tree learner failed: " << error.what() << '\n';
        _report = report{};
        return {};
    } catch (...) {
        // A non-standard exception has no what() message, but it still must
        // not let a partial report or model escape the tree-learning boundary.
        std::clog << "tree learner failed: unknown exception\n";
        _report = report{};
        return {};
    }
}

} // namespace equinox::learner
