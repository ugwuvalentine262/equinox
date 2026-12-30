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
#include <optional>     // std::optional

#include <learner/objective.hpp> // objective::result from parent split scoring
#include <nodes.hpp>    // equinox::nodes

#include "leafs.hpp"    // learner::sample_indexes (this folder)

// Forward declaration: only references to a dataset are used here.
// nodes.cpp must include <dataset.hpp> to read it.
namespace equinox { class dataset; }

namespace equinox::learner {

// Defined in context.hpp, beside the learner .cpp files.
struct context;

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
        // is 3 attempts at complexity 1 followed by 5 attempts at complexity
        // 2 at each eligible node. Entries are used in vector order. Repeated
        // complexities are separate groups of attempts, not merged. Each
        // attempt uses a fresh random test generated from a randomly selected
        // sample in the current node. MUST CONTAIN AT LEAST ONE ENTRY.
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

    // Called once for every terminal node, when it is not split further.
    //     contexts  one per dataset sample, indexed by sample index. The
    //               samples in matching.common_elements reached this node.
    //     matching  objective result computed for this branch when its
    //               parent split was evaluated (empty/no solution at root).
    // Returns the index of the valid leaf just added, or nullopt when the
    // inherited matching is incomplete or its common sample set is empty.
    // The callback must use the supplied matching and must NOT solve the
    // objective again. The node learner writes a valid leaf node only for an
    // index; nullopt writes an invalid leaf node and adds no leaf record. Do
    // not keep references to arguments after returning.
    using leaf_callback = std::function<std::optional<std::uint32_t>(
        const std::vector<context>& contexts,
        const objective::result& matching)>;

    // Binds the learner to its training inputs. Nothing is copied or
    // checked, so the dataset, sample weights, goal-concept vector, and
    // hyperparameters must outlive this object.
    // sample_weights has one entry per sample of data and sums to 1.
    // on_leaf is kept by value and must not be empty (not checked).
    //
    // Implement: initialize data_, weights_, goal_concepts_, hyperparams_ and
    // on_leaf_ (std::move), in that order. Empty body.
    nodes(const equinox::dataset& data,
          const weights& sample_weights,
          const equinox::goal_concept_vector& goal_concepts,
          const hyperparams& params,
          leaf_callback on_leaf);

    // Deleted so that a temporary cannot leave a dangling reference.
    nodes(const equinox::dataset&&, const weights&,
          const equinox::goal_concept_vector&, const hyperparams&,
          leaf_callback) = delete;
    nodes(const equinox::dataset&, const weights&&,
          const equinox::goal_concept_vector&, const hyperparams&,
          leaf_callback) = delete;
    nodes(const equinox::dataset&, const weights&,
          const equinox::goal_concept_vector&&, const hyperparams&,
          leaf_callback) = delete;
    nodes(const equinox::dataset&, const weights&,
          const equinox::goal_concept_vector&, const hyperparams&&,
          leaf_callback) = delete;

    // Learns the nodes and returns them. The caller owns the result.
    // _report is reset first, then filled.
    //
    // RECURSIVE GREEDY SPLITTING, depth first. Build one context for every
    // dataset sample. Locals include the encoded node result and root sample
    // indexes 0..data_.size()-1. For every node holding
    // `samples`, starting at bit `position`, and carrying `matching` and
    // `score` from the parent split:
    //   1. Do not solve the current node again. `matching` is the objective
    //      result already computed for this branch while evaluating the
    //      split that produced it, and `score` is that branch's score. The
    //      root has no producing split, so it starts with an empty result
    //      and score 0.
    //   2. A node is not eligible to split when samples.size() is less than
    //      min_samples_split. Otherwise, for each entry of test_budgets and
    //      each of its attempts, pick a random sample s from `samples` and
    //      generate test candidate(complexity, contexts[s]). Skip an empty
    //      candidate (candidate.bits == 0). Increment test_count once for
    //      each non-empty generated candidate that is evaluated.
    //   3. Evaluate a candidate by applying it to each sample context in the
    //      node. A passing test routes left; an empty result routes right.
    //      Build one objective matrix per branch with
    //      make_objective_matrix(data_, goal_concepts_, weights_,
    //      branch_samples, contexts).
    //      That shared helper's full row/column/record contract is in the
    //      private objective_utils.hpp. Use
    //      k = min(matrix row count, data_.goal_arity()), then call
    //      objective::solve(matrix, k) for each branch. This maximizes the
    //      number of distinct goal positions bound by available rows, so a
    //      branch may carry a positive-scoring partial matching. For every
    //      sample surviving the selected-cell intersection, the objective
    //      result stores the sum of that sample's selected-cell contributions.
    //      The branch score is the sum of those accumulated values; no
    //      matching or an empty common set scores 0. Keep each branch's
    //      complete objective::result along with its score. The candidate
    //      score is left score + right score.
    //      Reject the candidate if either branch is empty or has fewer than
    //      min_samples_leaf samples. Retract the candidate on every context
    //      where apply() passed, including when evaluation fails by exception.
    //   4. Keep the candidate with the greatest combined branch score; when
    //      scores tie, keep the first candidate in budget/attempt order.
    //      If this node's inherited matching is partial (fewer than goal
    //      arity bindings), continue with the best candidate iff its combined
    //      score is greater than 0. A partial binding cannot form a valid
    //      terminal leaf, so it may keep growing even without improving its
    //      current partial score. If the inherited matching is complete,
    //      continue only when the best combined score is STRICTLY GREATER
    //      than this node's inherited score. Otherwise, or if no candidate is
    //      feasible, stop and make a terminal node. Ties do not split.
    //   5. For an accepted candidate, apply it to the node's sample
    //      contexts. The left child starts at position + bits + 68. Recurse
    //      left with the left branch's samples, contexts, objective result,
    //      and score; retract the test on the left samples after that
    //      recursion. Recurse right with the right branch's samples,
    //      objective result, and score; right contexts remain unchanged by
    //      this test. Start the right subtree at the end bit returned by the
    //      left subtree. Finally write this internal node with both child
    //      positions. The recursive helper returns the first free bit
    //      after its complete subtree, so siblings and ancestors never
    //      overlap. Write the parent after both child positions are known.
    //   6. For a terminal node, always call on_leaf_(contexts, matching). The
    //      callback uses this already-solved branch result; it never rebuilds
    //      the matrix or calls objective::solve. If it returns an index, write
    //      a valid leaf node with that index. If it returns nullopt, write an
    //      invalid leaf node with index 0.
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
    //   * A valid leaf takes 34 bits (leaf bit, valid bit, leaf index). An
    //     invalid leaf takes 2 bits and has no leaf index or leaf record.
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

    // The predicate used for each position of the goal tuple. Not owned;
    // provided explicitly because it belongs to the leaf/tree settings and
    // is needed to construct every branch's objective matrix.
    const equinox::goal_concept_vector& goal_concepts_;

    // The settings. Not owned.
    const hyperparams& hyperparams_;

    // Adds a leaf and returns its index.
    leaf_callback on_leaf_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_NODES_HPP
