// =========================================================================
// learner/nodes.hpp
// =========================================================================
//
// The training side of the nodes (<nodes.hpp>). learner::nodes learns the
// nodes of a tree and returns them as an equinox::nodes. It does NOT keep
// the model: its members are only references to the training inputs.
//
// Names: inside namespace equinox::learner, `nodes` means the class
// declared HERE; the model must be written equinox::nodes.
//
// This header only DECLARES things. Implement in learner/nodes.cpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_NODES_HPP
#define EQUINOX_LEARNER_NODES_HPP

#include <cstdint>      // std::uint32_t
#include <vector>       // std::vector

#include <cstddef>      // std::size_t
#include <functional>   // std::function

#include <nodes.hpp>    // equinox::nodes

#include "leafs.hpp"    // learner::sample_indexes (this folder)

// Forward declaration: only references to a dataset are used here.
// nodes.cpp must include <dataset.hpp> to read it.
namespace equinox { class dataset; }

namespace equinox::learner {

// Defined in context.hpp, beside the learner .cpp files.
struct context;

// The sample weights: entry i is the weight of sample i of the dataset.
// The caller guarantees that they sum to 1. This is NOT checked.
using weights = std::vector<double>;

class nodes {
public:
    // The settings for learning the nodes. A plain struct: every member is
    // mutable and starts at its default (see `defaults`). No constructors.
    //
    // PRECONDITION: the CALLER ensures that every setting is valid. Nothing
    // is validated, corrected or logged.
    struct hyperparams {
        // The default values: the ONLY place these numbers are written.
        struct defaults {
            // The single entry of the default test_budgets.
            static constexpr std::uint32_t test_complexity = 1;
            static constexpr std::uint32_t test_attempts = 3;
            static constexpr std::uint32_t min_samples_split = 2;
            static constexpr std::uint32_t min_samples_leaf = 1;
        };

        // How many tests of one complexity to try when looking for a split.
        struct test_budget {
            // The number of OPERANDS (set descriptors) in each generated
            // test, as passed to the test constructor (test.hpp). The
            // operands are concepts and roles, derived or not, intersected
            // in order, so complexity n means n - 1 intersections.
            // No operand is repeated. At complexity 1 the operand is always
            // a concept from the state; above 1 it may also be derived.
            //
            // The running result is always a set of constants. Each next
            // operand narrows it: a concept keeps the constants it also
            // holds; a role_subject (role_object) keeps those that are the
            // subject (object) of one of its facts. The test passes if the
            // final result is not empty.
            //
            //   1: concept 10              passes if any constant is in 10
            //   2: concept 10, concept 20  some constant is in both
            //   3: concept 10, role_subject 30, concept 20
            //                              some constant is in 10 and 20
            //                              and is a subject of role 30
            //
            // A higher complexity gives a more specific test, which tends
            // to pass on fewer samples. MUST BE POSITIVE.
            std::uint32_t complexity;

            // The number of tests to try out at this complexity.
            // MUST BE POSITIVE.
            std::uint32_t attempts;
        };

        // The type of `test_budgets`.
        using test_budget_list = std::vector<test_budget>;

        // The fewest samples a node must hold to be allowed to split. A
        // node with fewer is not split.
        std::uint32_t min_samples_split = defaults::min_samples_split;

        // The fewest samples every leaf must hold. A split that would give
        // a child fewer than this is not allowed.
        std::uint32_t min_samples_leaf = defaults::min_samples_leaf;

        // Controls the generation of the tests used for splitting: each
        // entry asks for `attempts` tests of the given `complexity`, e.g.
        //     {{1, 3}, {2, 5}}
        // is 3 tests of complexity 1 and 5 tests of complexity 2.
        // MUST CONTAIN AT LEAST ONE ENTRY. How the tests are generated, the
        // order in which entries are used and the meaning of two entries
        // with the same complexity are NOT SPECIFIED YET.
        test_budget_list test_budgets = {
            {defaults::test_complexity, defaults::test_attempts}};

    protected:
        // Protected: only a derived struct can default-construct this one.
        // Callers make a boost::hyperparams, which derives from this.
        // Copying stays public.
        hyperparams() = default;
    };

    // How much work learning did. Plain data.
    struct report {
        // Nodes in the tree, leaf nodes (valid and invalid) included.
        std::size_t node_count = 0;

        // Candidate tests generated and evaluated, at every node.
        std::size_t test_count = 0;
    };

    // Called once for every VALID leaf node, when it is not split further.
    //     samples   the samples that reached the node.
    //     contexts  one per dataset sample, indexed by sample index. Only
    //               the entries named in `samples` describe this node.
    // Returns the index of the leaf just added, which is stored in the node.
    // Do not keep references to the arguments after returning.
    using leaf_callback = std::function<std::uint32_t(
        const sample_indexes& samples, const std::vector<context>& contexts)>;

    // Binds the learner to its training inputs. Nothing is copied or
    // checked, so all three arguments must outlive this object.
    // sample_weights has one entry per sample of data and sums to 1.
    // on_leaf is kept by value and must not be empty (not checked).
    //
    // Implement: initialize data_, weights_, hyperparams_ and on_leaf_
    // (std::move), in that order. Empty body.
    nodes(const equinox::dataset& data,
          const weights& sample_weights,
          const hyperparams& params,
          leaf_callback on_leaf);

    // Deleted so that a temporary cannot leave a dangling reference.
    nodes(const equinox::dataset&&, const weights&,
          const hyperparams&, leaf_callback) = delete;
    nodes(const equinox::dataset&, const weights&&,
          const hyperparams&, leaf_callback) = delete;
    nodes(const equinox::dataset&, const weights&,
          const hyperparams&&, leaf_callback) = delete;

    // Learns the nodes and returns them. The caller owns the result.
    // _report is reset first, then filled.
    //
    // RECURSIVE GREEDY SPLITTING, depth first. Locals: the result, and
    //     std::vector<context> contexts;   // contexts[i] is for data_[i]
    // built from every sample. The root gets all sample indexes.
    //
    // At a node holding `samples`, starting at bit `position`:
    //   1. Stop splitting if samples.size() < min_samples_split, or for any
    //      other reason.
    //   2. For each entry of test_budgets, `attempts` times: pick a random
    //      sample s of `samples` and generate
    //          test candidate(complexity, contexts[s]);
    //      Skip it if candidate.bits == 0. To evaluate it, call apply() on
    //      each context of `samples` (true = left, false = right), then
    //      retract() on those that returned true. A candidate giving a
    //      child fewer than min_samples_leaf samples is not allowed.
    //   3. Keep the best allowed candidate. THE SPLIT CRITERION IS NOT
    //      SPECIFIED YET. If there is no allowed candidate, stop splitting.
    //   4. Split: apply() the best test to each context of `samples`. The
    //      left child starts at position + bits + 68. Recurse left, then
    //      retract() on the left samples. Recurse right from where the left
    //      subtree ends. Then write this node with both child positions.
    //   5. Stop: if the leaf is VALID, write
    //          add_(position, nullptr, 0, 0, 0, true, true,
    //               on_leaf_(samples, contexts));
    //      else write it with is_valid false and leaf_index 0, WITHOUT
    //      calling on_leaf_. WHAT MAKES A LEAF INVALID IS NOT SPECIFIED YET.
    //
    // What the implementation must respect:
    //   * Build into a LOCAL variable, `equinox::nodes result;`, and return
    //     it by value. Do not store it in this class.
    //   * This class is a friend of equinox::nodes, so it may call the
    //     private result.add_(position, test, test_bits, left, right,
    //     is_leaf, is_valid, leaf_index). See <nodes.hpp> for its contract.
    //   * Positions are BIT positions. The root is at position 0. Nodes
    //     must not overlap.
    //   * A leaf node has no test: pass nullptr as test and 0 as test_bits.
    //   * A VALID leaf takes 34 bits (leaf bit, valid bit, leaf index).
    //     A leaf with no valid bindings in training is INVALID: pass
    //     is_valid false. It takes 2 bits and has no leaf index, so add
    //     nothing to the leafs for it.
    //   * Field widths are in equinox::nodes::field_width. Use them in
    //     nodes.cpp instead of repeating the numbers.
    //   * A non-leaf node takes test_bits + 68 bits. It needs at least one
    //     set descriptor. The test excludes the end of test field, which
    //     add_ writes itself.
    //   * The test struct, which encodes the set descriptors, is declared
    //     in a private header in the same folder as the learner .cpp
    //     files. Only nodes.cpp and the other learner sources need it, so
    //     this header does not include it.
    //   * The stream must not exceed 2^32 bits.
    //   * The leaf_index of a valid leaf must be smaller than the number
    //     of leafs.
    equinox::nodes learn(report& _report);

private:
    // The training samples. Not owned.
    const equinox::dataset& data_;

    // The sample weights, summing to 1. Not owned.
    const weights& weights_;

    // The settings. Not owned.
    const hyperparams& hyperparams_;

    // Adds a leaf and returns its index.
    leaf_callback on_leaf_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_NODES_HPP
