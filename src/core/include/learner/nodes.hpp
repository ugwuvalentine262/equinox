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
#include <map>          // std::map: generated-test complexity distribution
#include <vector>       // std::vector

#include <cstddef>      // std::size_t

#include <learner/goal_matching.hpp> // goal_matching::result from split scoring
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
    struct hyperparams : goal_matching::hyperparams {
        // Node defaults extend the inherited goal-matching defaults. Those
        // base values are declared only in goal_matching::hyperparams.
        struct defaults : goal_matching::hyperparams::defaults {
            // The single entry of the default test_budgets.
            static constexpr std::uint32_t test_complexity = 1;
            static constexpr std::uint32_t test_attempts = 3;
            static constexpr std::uint32_t min_samples_split = 2;
            static constexpr std::uint32_t min_samples_leaf = 1;
            static constexpr std::uint32_t max_derived_concepts_for_matching =
                10000;
        };

        // How many tests with one maximum complexity to try when looking for
        // a split.
        struct test_budget {
            // The maximum number of OPERANDS (set descriptors) requested
            // from the test constructor (test.hpp). Generation may stop
            // early when it runs out of candidates; the constructor reports
            // the actual number through its in/out complexity argument. The
            // operands are concepts and roles, derived or not, intersected
            // in order, so n generated operands mean n - 1 intersections.
            // No operand is repeated. A maximum of 1 restricts the operand
            // to a concept from the state; above 1 the first operand may
            // also be derived.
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
            // A higher maximum complexity allows a more specific test, which
            // tends to pass on fewer samples. MUST BE POSITIVE.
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

        // Maximum number of derived-concept indexes considered as rows by
        // each goal-matching solve. It must be strictly greater than the goal
        // arity so every goal position has a candidate plus room for recently
        // derived concepts. Default: 10000.
        std::uint32_t max_derived_concepts_for_matching =
            defaults::max_derived_concepts_for_matching;

        // Controls the generation of the tests used for splitting: each
        // entry asks for `attempts` tests with at most the given `complexity`
        // operands, e.g.
        //     {{1, 3}, {2, 5}}
        // is 3 attempts with at most 1 operand followed by 5 attempts with at
        // most 2 operands at each eligible node. A generated test may contain
        // fewer operands when generation runs out of candidates. Entries are
        // used in vector order. Repeated complexities are separate groups of
        // attempts, not merged. Each attempt uses a fresh random test
        // generated from a randomly selected
        // sample in the current node. MUST CONTAIN AT LEAST ONE ENTRY.
        test_budget_list test_budgets = {
            {defaults::test_complexity, defaults::test_attempts}};

    protected:
        // Protected: only a derived struct can default-construct this one.
        // Callers make a boost::hyperparams, which derives from this.
        // Copying stays public.
        hyperparams() = default;
    };

    // How much work learning did. Also carries the goal-matching cumulative
    // counters inherited from goal_matching::hyperparams::cumulative_report.
    struct report : goal_matching::hyperparams::cumulative_report {
        // Nodes in the tree, leaf nodes (valid and invalid) included.
        std::size_t node_count = 0;

        // Distinct non-empty candidate tests evaluated, at every node. Test
        // identity is tracked by a hash of the meaningful encoded bits.
        std::size_t test_count = 0;

        // Non-empty generated tests whose hash was already seen at this
        // node. Hash collisions are counted as duplicates too.
        std::size_t duplicate_test_count = 0;

        // Test-generation attempts that produced no usable test (zero bits
        // or zero generated complexity).
        std::size_t failed_test_count = 0;

        // Distribution of successfully generated non-empty tests. The key
        // is their actual operand count, which can be lower than the budget.
        // Duplicates are included because generation itself succeeded.
        std::map<std::uint32_t, std::size_t> successful_test_complexities;
    };

    // Binds the learner to its training inputs. Nothing is copied or
    // checked, so the dataset, sample weights, hyperparameters, and leaf
    // learner must outlive this object. The goal-concept configuration is
    // read from the leaf learner when building goal-matching matrices.
    // sample_weights has one entry per sample of data and sums to 1.
    //
    // Implement: initialize data_, weights_, hyperparams_, matcher_ and
    // leaf_learner_, in that order. Construct matcher_ from params' inherited
    // goal_matching::hyperparams base. Empty body.
    nodes(const equinox::dataset& data,
          const weights& sample_weights,
          const hyperparams& params,
          leafs& leaf_learner);

    // Deleted so that a temporary cannot leave a dangling reference.
    nodes(const equinox::dataset&&, const weights&,
          const hyperparams&, leafs&) = delete;
    nodes(const equinox::dataset&, const weights&&,
          const hyperparams&, leafs&) = delete;
    nodes(const equinox::dataset&, const weights&,
          const hyperparams&&, leafs&) = delete;

    // Learns the nodes and returns them. The caller owns the result.
    // _report is reset first, then filled.
    //
    // RECURSIVE GREEDY SPLITTING, depth first. Build one context for every
    // dataset sample. Locals include the encoded node result and root sample
    // indexes 0..data_.size()-1. For every node holding
    // `samples`, starting at bit `position`, and carrying `matching` and
    // `score` from the parent split:
    //   1. Do not solve the current node again. `matching` is the goal-matching
    //      result already computed for this branch while evaluating the
    //      split that produced it, and `score` is that branch's score. The
    //      root has no producing split, so it starts with an empty result
    //      and score 0.
    //   2. A node is not eligible to split when samples.size() is less than
    //      min_samples_split. Otherwise, for each entry of test_budgets and
    //      each of its attempts, pick a random sample s from `samples` and
    //      generate test candidate(max_complexity, contexts[s]); the
    //      constructor writes its actual operand count back to the local
    //      complexity argument. A shorter generated test is still a
    //      candidate. Skip an empty candidate (candidate.bits == 0 or actual
    //      complexity == 0), incrementing failed_test_count. Otherwise
    //      increment successful_test_complexities at the actual complexity,
    //      including when the generated test is later found to be a
    //      duplicate. Convert exactly candidate.bits low-bit-first bits to a
    //      string and hash it. Skip the candidate when that hash has already
    //      been seen at this node, incrementing duplicate_test_count.
    //      Increment test_count once for
    //      each distinct non-empty candidate that is evaluated. Hash
    //      collisions are treated as duplicates.
    //   3. Evaluate a candidate by applying it to each sample context in the
    //      node. A passing test routes left; an empty result routes right.
    //      Rank derived-concept indexes using points accumulated along this
    //      node's ancestor path, with each selected row weighted by its
    //      one-based depth: the top goal-arity established indexes by
    //      points, then entries appended by this candidate split, then the
    //      remaining established indexes by points. Competing candidate tests
    //      start from the same inherited points, and left/right branches use
    //      separate point histories. Keep at most
    //      max_derived_concepts_for_matching indexes. Build each branch matrix
    //      from those original indexes and map selected matrix rows back to
    //      their original derived_concepts positions after solving.
    //      That shared helper's full row/column/record contract is in the
    //      private goal_matching_utils.hpp. Call matcher_.solve(matrix) for
    //      each branch; it derives k as the smaller matrix dimension. This
    //      maximizes the number of distinct goal positions bound by available
    //      rows, so a branch may carry a positive-scoring partial matching.
    //      For each sample surviving the selected-cell intersection, the
    //      matching result stores the sum of its selected-cell contributions.
    //      The branch score is the sum of those accumulated values; no
    //      matching or an empty common set scores 0. Keep each branch's
    //      complete goal_matching::result along with its score. The candidate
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
    //      left with the left branch's samples, contexts, matching result,
    //      and score; retract the test on the left samples after that
    //      recursion. Recurse right with the right branch's samples,
    //      matching result, and score; right contexts remain unchanged by
    //      this test. Start the right subtree at the end bit returned by the
    //      left subtree. Finally write this internal node with both child
    //      positions. The recursive helper returns the first free bit
    //      after its complete subtree, so siblings and ancestors never
    //      overlap. Write the parent after both child positions are known.
    //   6. For a terminal node, call
    //      leaf_learner_.add_leaf(contexts, matching) directly. The leaf
    //      learner uses this already-solved branch result; it never rebuilds
    //      the matrix or calls matcher_.solve again. If it returns an index, write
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

    // The settings. Not owned.
    const hyperparams& hyperparams_;

    // Reuses the inherited goal-matching settings for every branch solve.
    goal_matching matcher_;

    // Appends valid terminal leaves and updates the leaf portion of the tree
    // report. The tree learner owns the helper and guarantees its lifetime.
    leafs& leaf_learner_;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_NODES_HPP
