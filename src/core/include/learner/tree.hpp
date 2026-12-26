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
// copied and the learner never modifies them. The hyperparameters are the
// learner's own CONSTANT COPY. The training algorithm is not specified yet.
//
// Everything that tree.cpp needs for the members declared here is written
// in the comments below.
// =========================================================================

#ifndef EQUINOX_LEARNER_TREE_HPP
#define EQUINOX_LEARNER_TREE_HPP

#include <cstddef>       // std::size_t
#include <cstdint>       // std::uint32_t
#include <vector>        // std::vector (weights, indexes, test budgets)

#include <dataset.hpp>   // equinox::dataset (the training data)
#include <leafs.hpp>     // equinox::goal_concept_vector
#include <tree.hpp>      // equinox::tree (the model)

namespace equinox::learner {

// Training side of the whole tree. Inside this namespace `tree` means this
// class; the model is always written equinox::tree.
class tree {
public:
    // The type of the weights: a vector of doubles. Intended layout:
    // element i is the weight of sample i of the dataset (dataset[i]).
    //
    // PRECONDITION: the learner ASSUMES that the weights sum to 1. This is
    // the responsibility of the user of the class. It is NOT verified
    // anywhere: tree.cpp must not check the sum, normalise the weights,
    // throw or log about it. With weights that do not sum to 1 the training
    // results are not meaningful.
    using weights = std::vector<double>;

    // ---------------------------------------------------------------------
    //  Hyperparameters
    // ---------------------------------------------------------------------

    // The settings of the training algorithm. Every member is const, so a
    // hyperparams cannot be changed after it is constructed (and cannot be
    // assigned to). There are NO default values and no default constructor:
    // every setting must be given to the constructor.
    //
    // PRECONDITION: the CALLER of the learner must ensure that every setting
    // is valid. Nothing is validated anywhere: tree.cpp must not check,
    // correct, throw or log about these values.
    //
    // They are given to the learner's constructor, which stores a copy in
    // the member hyperparams_. learn() reads them from there.
    struct hyperparams {
        // How many tests of one complexity to try when looking for a split.
        struct test_budget {
            // The complexity of the generated tests: the number of
            // conditions in a test. 1 is a single condition; n is the
            // conjunction (AND) of n conditions. MUST BE POSITIVE.
            std::uint32_t complexity;

            // The number of tests to try out at this complexity.
            // MUST BE POSITIVE.
            std::uint32_t attempts;
        };

        // The type of `test_budgets`.
        using test_budget_list = std::vector<test_budget>;

        // Sets every member from the argument in the same position.
        //
        // Implement in tree.cpp with the member initializer list only, and
        // an empty body:
        //     tree::hyperparams::hyperparams(std::uint32_t min_split,
        //                                    std::uint32_t min_leaf,
        //                                    double alpha,
        //                                    test_budget_list budgets,
        //                                    equinox::goal_concept_vector concepts) noexcept
        //         : min_samples_split(min_split),
        //           min_samples_leaf(min_leaf),
        //           learning_rate(alpha),
        //           test_budgets(std::move(budgets)),
        //           goal_concepts(std::move(concepts)) {}
        //
        // `budgets` and `concepts` are taken by value and moved into the
        // members, so the constructor itself cannot throw. Making the
        // arguments (copying a list) may throw std::bad_alloc at the call
        // site. Needs <utility>
        // (std::move) in tree.cpp. Nothing is validated.
        hyperparams(std::uint32_t min_split,
                    std::uint32_t min_leaf,
                    double alpha,
                    test_budget_list budgets,
                    equinox::goal_concept_vector concepts) noexcept;

        // The fewest samples a node must hold to be allowed to split. A
        // node with fewer is not split.
        const std::uint32_t min_samples_split;

        // The fewest samples every leaf must hold. A split that would give
        // a child fewer than this is not allowed.
        const std::uint32_t min_samples_leaf;

        // The learning rate (alpha). Its exact role in the training
        // algorithm is NOT SPECIFIED YET.
        const double learning_rate;

        // Controls the generation of the tests used for splitting: each
        // entry asks for `attempts` tests of the given `complexity`, e.g.
        //     {{1, 3}, {2, 5}}
        // is 3 tests of complexity 1 and 5 tests of complexity 2.
        // MUST CONTAIN AT LEAST ONE ENTRY. How the tests are generated, the
        // order in which entries are used and the meaning of two entries
        // with the same complexity are NOT SPECIFIED YET.
        const test_budget_list test_budgets;

        // The concept predicate of each goal tuple index: entry j is the
        // concept for argument j of the goal atomic predicate (see
        // equinox::goal_concept_vector in <leafs.hpp>).
        //
        // MUST NOT BE EMPTY: its size is the arity of the goal. Like every
        // other setting, this is the CALLER's responsibility and is not
        // verified here.
        //
        // It is const, so it cannot change after construction.
        const equinox::goal_concept_vector goal_concepts;
    };

    // ---------------------------------------------------------------------
    //  Report
    // ---------------------------------------------------------------------

    // Indexes of samples in the dataset (i as in dataset[i], from 0).
    //
    // PRECONDITION: every index of the dataset fits in std::uint32_t. This is
    // the responsibility of the user of the class and is not verified.
    using sample_indexes = std::vector<std::uint32_t>;

    // A summary of a tree and of how it classifies the samples of the
    // dataset. It is plain data: no member functions, nothing to implement
    // in tree.cpp. A default-constructed report is all zeros and empty.
    //
    // Whoever fills a report must keep these true:
    //     correct_count == correct_samples.size()
    //     correct_count <= classified_count <= number of samples
    struct report {
        // Number of nodes of the tree, leafs included (the size of the
        // model's nodes_).
        std::size_t node_count = 0;

        // Number of leafs of the tree (the size of the model's leafs_).
        std::size_t leaf_count = 0;

        // Number of tests TRIED OUT while training the tree: every candidate
        // test that was evaluated for a split, at every node and every
        // complexity, whether or not it was chosen. It is not the number of
        // tests kept in the tree.
        std::size_t test_count = 0;

        // Number of samples that were classified AT ALL: those for which
        // thinking on the sample's state gave a NON-EMPTY result (at least
        // one prediction), right or wrong. A sample with an empty result is
        // not counted.
        std::size_t classified_count = 0;

        // Number of samples that were classified CORRECTLY: those whose goal
        // tuple is among the tops of the result, result.is_top({goal}). A
        // sample with an empty result is never correct.
        std::size_t correct_count = 0;

        // The indexes of the correctly classified samples, SORTED ascending
        // with NO duplicates, so std::binary_search can be used on it.
        // Appending while visiting the samples in dataset order keeps it
        // sorted without a separate sort.
        sample_indexes correct_samples;

        // Weighted by certainty: the certainties of the correct samples /
        // the certainties of the classified samples, in [0, 1], or 0 if
        // classified_count is 0. Unclassified samples do not lower it.
        double precision = 0;
    };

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
    // The two references are bound and `params` is copied. The dataset and
    // the weights are not copied or read. Nothing is validated (not the
    // sizes, not the hyperparameters, and not that the weights sum to 1, see
    // the alias `weights`). It is not noexcept: copying test_budgets and
    // goal_concepts allocates, so it may throw std::bad_alloc.
    //
    // LIFETIME: `data` and `sample_weights` must outlive the learner, and
    // must not be modified while the learner is using them. `params` has no
    // such requirement: it may be a temporary.
    tree(const equinox::dataset& data,
         const weights& sample_weights,
         const hyperparams& params);

    // DELETED: a temporary dataset or temporary weights would be destroyed
    // at the end of the statement and leave a dangling reference, so passing
    // either one as a temporary must not compile. Nothing to implement.
    tree(const equinox::dataset&&, const weights&,
         const hyperparams&) = delete;
    tree(const equinox::dataset&, const weights&&,
         const hyperparams&) = delete;
    tree(const equinox::dataset&&, const weights&&,
         const hyperparams&) = delete;

    // Copying is fine: the copy refers to the same dataset and weights and
    // has its own copy of the hyperparameters.
    // Assignment is removed by the compiler because of the reference and
    // const members.
    tree(const tree&) = default;

    // ---------------------------------------------------------------------
    //  Learning
    // ---------------------------------------------------------------------

    // Trains a tree on the dataset with the weights and the hyperparameters,
    // returns it (the MODEL, equinox::tree) and describes it in `out`.
    //
    // It is const: it changes neither the learner, the dataset nor the
    // weights. The only thing it writes to, besides the returned tree, is
    // `out`.
    //
    // Implement in tree.cpp as follows:
    //   1. Reset the report first, so nothing from an earlier use survives:
    //          out = report{};
    //   2. If the dataset is empty (`!dataset_`), return equinox::tree{}.
    //   3. Build the node list and the leaf list from dataset_ and weights_,
    //      using the settings in hyperparams_ (see `hyperparams` for what
    //      each one means).
    //      The leafs take their goal concepts (and so their arity) from
    //      hyperparams_.goal_concepts.
    //      THE TRAINING ALGORITHM IS NOT SPECIFIED YET.
    //      While doing so, count the tests tried out in a local variable
    //      (see report::test_count).
    //   4. Construct the model, with the dataset's goal id:
    //          equinox::tree model(dataset_.goal_id(),
    //                              std::move(node_list),
    //                              std::move(leaf_list));
    //      The constructor does the semantic validation. If `!model`, return
    //      it (empty) and leave `out` all zeros.
    //   5. Fill the report (see `report` for the exact meaning of each
    //      field):
    //        a. node_count = model.nodes_.size() and
    //           leaf_count = model.leafs_.size() (this class is a friend of
    //           equinox::tree). Set test_count to the number counted in
    //           step 3.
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
    // Needs <thinker/tree.hpp> and <utility> (std::move) in tree.cpp.
    // May throw std::bad_alloc; `out` may then be only partly filled.
    equinox::tree learn(report& out) const;

private:
    // The training data. Bound by the constructor, never modified.
    const equinox::dataset& dataset_;

    // The weights (see the alias `weights` above). Bound by the
    // constructor, never modified through this reference.
    const weights& weights_;

    // The settings of the training algorithm (see `hyperparams` above). The
    // learner's own copy, set by the constructor and never changed. Declared
    // last, matching the order of the member initializer list.
    const hyperparams hyperparams_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_TREE_HPP
