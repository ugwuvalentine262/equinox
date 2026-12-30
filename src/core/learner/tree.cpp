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
// valid leaf. The leaf report also collects the sample indexes in each
// valid leaf's goal-matching intersection. Those per-leaf ranges are appended
// in terminal-node visitation order, so this function sorts the combined
// list once after node learning. Boosting uses that list for tree similarity
// without running a separate prediction pass for each standalone tree.
equinox::tree tree::learn(report& _report) const {
    try {
        // A report supplied for reuse must not retain counts from an earlier
        // training run. Both report base subobjects are reset together here.
        _report = report{};
        const auto reset_preserving_matching_totals = [&]() {
            const std::size_t timeouts = _report.timeouts;
            const std::size_t buffer_limit_exceeded =
                _report.buffer_limit_exceeded;
            _report = report{};
            _report.timeouts = timeouts;
            _report.buffer_limit_exceeded = buffer_limit_exceeded;
        };

        // No root can be trained for an invalid or empty dataset. A goal-concept
        // vector with a different length from the target tuple cannot represent
        // every target position, so reject it before creating any leaf records.
        if (!dataset_ ||
            hyperparams_.goal_concepts.size() !=
                static_cast<std::size_t>(dataset_.goal_arity())) {
            return {};
        }

        // The tree model takes ownership of both containers. These locals remain
        // alive until the final model constructor has moved them into the model.
        equinox::leafs leaf_destination(hyperparams_.goal_concepts);
        leafs leaf_helper(
            dataset_,
            static_cast<const leafs::hyperparams&>(hyperparams_),
            static_cast<leafs::report&>(_report),
            leaf_destination);

        // Train the packed node stream. Pass only the nodes report base so the
        // node learner cannot reset or overwrite the leaf report accumulated by
        // direct calls into leaf_helper during terminal-node handling.
        nodes node_helper(
            dataset_, weights_,
            static_cast<const nodes::hyperparams&>(hyperparams_),
            leaf_helper);
        equinox::nodes learned_nodes =
            node_helper.learn(static_cast<nodes::report&>(_report));

        // Each valid leaf contributes a sorted common-sample set, and a
        // sample reaches only one terminal leaf. Appending these sets during
        // recursive traversal does not make their combined order global, so
        // sort once here for the boost learner's linear similarity scans.
        std::sort(_report.correctly_predicted_samples.begin(),
                  _report.correctly_predicted_samples.end());

        // The model constructor performs the model's semantic validation and
        // leaves an empty model on failure. In that case its report must also be
        // empty; a rejected model is not a successfully learned tree.
        equinox::tree learned(dataset_.goal_id(),
                              std::move(learned_nodes),
                              std::move(leaf_destination));
        if (!learned) {
            reset_preserving_matching_totals();
            return {};
        }

        return learned;
    } catch (const std::exception& error) {
        // Node generation, goal-matching evaluation, leaf construction, allocation,
        // and model assembly can all throw. Preserve the diagnostic at this
        // public boundary, then convert the failure to an empty result.
        std::clog << "tree learner failed: " << error.what() << '\n';
        const std::size_t timeouts = _report.timeouts;
        const std::size_t buffer_limit_exceeded =
            _report.buffer_limit_exceeded;
        _report = report{};
        _report.timeouts = timeouts;
        _report.buffer_limit_exceeded = buffer_limit_exceeded;
        return {};
    } catch (...) {
        // A non-standard exception has no what() message, but it still must
        // not let a partial report or model escape the tree-learning boundary.
        std::clog << "tree learner failed: unknown exception\n";
        const std::size_t timeouts = _report.timeouts;
        const std::size_t buffer_limit_exceeded =
            _report.buffer_limit_exceeded;
        _report = report{};
        _report.timeouts = timeouts;
        _report.buffer_limit_exceeded = buffer_limit_exceeded;
        return {};
    }
}

} // namespace equinox::learner
