// ============================================================================
// nodes.cpp
// ============================================================================
//
// Recursive greedy learner for the packed equinox::nodes model.
//
// A candidate test partitions the samples by context::apply(): a non-empty
// result is the left branch and an empty result is the right branch. The
// goal matching and score for both branches are calculated while the
// candidate is being evaluated. If that candidate is later accepted, those
// exact matching results travel with their child branches. A terminal node
// passes its inherited result directly to the leaf learner; it does not solve
// the goal-matching solver again.
// ============================================================================

#include <algorithm>  // std::sort
#include <cstddef>    // std::size_t
#include <cstdint>    // std::uint32_t
#include <functional>    // std::hash
#include <limits>        // std::numeric_limits
#include <numeric>       // std::iota
#include <optional>      // std::optional
#include <random>        // thread-local engine and uniform sample selection
#include <stdexcept>     // std::length_error, std::logic_error
#include <string>        // std::string key for generated tests
#include <unordered_set> // per-node generated-test hashes
#include <utility>       // std::move
#include <vector>        // std::vector

#include <dataset.hpp>              // equinox::dataset
#include <learner/goal_matching.hpp> // goal matching and score
#include <learner/nodes.hpp>         // equinox::learner::nodes
#include <nodes.hpp>                 // equinox::nodes::field_width

#include "context.hpp"              // per-sample path state
#include "goal_matching_utils.hpp"  // shared branch-matrix construction
#include "test.hpp"                 // generated encoded split tests

namespace equinox::learner {

namespace {

// A candidate split together with all data needed to either recurse through
// it or discard it. The goal-matching results are retained because they become
// the inherited matching information of the left and right children if this
// candidate wins.
struct split_candidate {
    explicit split_candidate(test&& generated_test)
        : predicate(std::move(generated_test)) {}

    test predicate;
    sample_indexes left_samples;
    sample_indexes right_samples;
    goal_matching::result left_matching;
    goal_matching::result right_matching;
    double left_score = 0.0;
    double right_score = 0.0;
    double combined_score = 0.0;
};

// Hash exactly the meaningful low-bit-first sequence of an encoded test.
// The final byte can contain padding above test.bits; spelling only the
// significant bits into the string makes the hash input match the test's
// actual descriptor sequence. The caller stores only this hash, so a hash
// collision is treated as a duplicate by design.
std::size_t test_hash(const test& predicate) {
    std::string bit_key;
    bit_key.reserve(static_cast<std::size_t>(predicate.bits));
    for (std::uint32_t bit = 0; bit < predicate.bits; ++bit) {
        const std::size_t byte_index = static_cast<std::size_t>(bit / 8u);
        const unsigned bit_index = bit % 8u;
        const bool set =
            ((predicate.bytes[byte_index] >> bit_index) & 1u) != 0;
        bit_key.push_back(set ? '1' : '0');
    }
    return std::hash<std::string>{}(bit_key);
}

// Applies one test to the contexts for a branch and remembers exactly which
// contexts passed. The remembered sample indexes are the undo information:
// context::retract receives the same test, and it removes the derived entries
// that this test appended to each passing context.
//
// The guard is intentionally non-copyable. A single owner must be responsible
// for retracting these mutations, and the destructor provides rollback when
// matrix allocation, goal matching, or recursive learning throws.
class applied_test {
public:
    applied_test(std::vector<context>& contexts, const test& predicate)
        : contexts_(contexts), predicate_(predicate) {}

    applied_test(const applied_test&) = delete;
    applied_test& operator=(const applied_test&) = delete;

    ~applied_test() {
        retract_all();
    }

    // Partitions `samples` in its current order. A passing context is kept in
    // the left list and recorded for later retraction. A failing context is
    // already unchanged by context::apply and is put in the right list.
    void partition(const sample_indexes& samples,
                   sample_indexes& left,
                   sample_indexes& right) {
        left.clear();
        right.clear();

        // Reserve before the first mutation. Once apply() returns true, the
        // corresponding index can then be recorded without another allocation
        // that might throw before the undo list knows about the mutation.
        left.reserve(samples.size());
        right.reserve(samples.size());
        passed_.reserve(passed_.size() + samples.size());

        for (const std::uint32_t sample : samples) {
            context& sample_context = contexts_.at(sample);
            if (sample_context.apply(predicate_.bytes.data(), predicate_.bits)) {
                // `passed_` has enough capacity from reserve() above.
                passed_.push_back(sample);
                left.push_back(sample);
            } else {
                right.push_back(sample);
            }
        }
    }

    // Undo all successful applications in reverse order. This order matches
    // the stack-like nesting of recursive tests in the tree learner.
    void retract_all() noexcept {
        for (auto it = passed_.rbegin(); it != passed_.rend(); ++it) {
            contexts_[*it].retract(predicate_.bytes.data(), predicate_.bits);
        }
        passed_.clear();
    }

private:
    std::vector<context>& contexts_;
    const test& predicate_;
    sample_indexes passed_;
};

// A non-leaf stream node consists of the leaf flag, descriptors, end marker,
// and two child positions. The descriptor bytes are supplied separately to
// equinox::nodes::add_ (so only the fixed part is calculated here).
constexpr std::uint64_t kNonLeafFixedBits =
    equinox::nodes::field_width::leaf +
    equinox::nodes::field_width::type +
    2ULL * equinox::nodes::field_width::position;

constexpr std::uint64_t kMaximumStreamBits = std::uint64_t{1} << 32;
constexpr std::uint64_t kMaximumPosition =
    std::numeric_limits<std::uint32_t>::max();

// Checks that a node beginning at `position` fits in the serialized stream
// and that its start can be represented by the model's 32-bit positions.
void require_node_range(std::uint64_t position, std::uint64_t size_bits) {
    if (position > kMaximumPosition || position > kMaximumStreamBits ||
        size_bits > kMaximumStreamBits - position) {
        throw std::length_error("learned node stream exceeds 2^32 bits");
    }
}

// Computes the goal-matching score used for a branch. The branch solver is asked
// to match as many rows/goal columns as it can, up to the goal arity. A
// positive partial matching can therefore have a positive score and is useful
// while the learner is still growing a path toward a full terminal binding.
// No assignment, or an empty common sample set, scores zero.
double branch_score(const goal_matching::result& matching) noexcept {
    if (matching.k == 0 || matching.common_elements.empty()) {
        return 0.0;
    }
    return goal_matching::result::weighted_sum(matching.common_elements);
}

// Solves the branch matrix with the largest matching size its dimensions can
// support. When there are fewer derived-concept rows than goal columns, this
// returns a partial matching using every available row. When there are at
// least as many rows as columns, it requires every goal position to be bound.
goal_matching::result solve_branch(const goal_matching::matrix& cells,
                                   std::size_t goal_arity,
                                   const goal_matching& matcher) {
    const std::size_t k = std::min(cells.size(), goal_arity);
    if (k == 0) {
        return {};
    }
    // Reuse the node learner's configured matcher so the table-memory and
    // per-solve time limits flow from the inherited hyperparameters.
    return matcher.solve(cells, k);
}

// Scores one candidate after partitioning the current node's samples.
//
// Returns false when the split violates a branch-size constraint. On true,
// candidate owns the partition, both matching results and both branch scores.
// The applied_test guard always restores the contexts before this function
// returns, including when one of its allocations throws.
bool evaluate_candidate(split_candidate& candidate,
                        const sample_indexes& samples,
                        std::vector<context>& contexts,
                        const equinox::dataset& data,
                        const equinox::goal_concept_vector& goal_concepts,
                        const weights& sample_weights,
                        std::uint32_t min_samples_leaf,
                        const goal_matching& matcher) {
    applied_test applied(contexts, candidate.predicate);
    applied.partition(samples, candidate.left_samples,
                      candidate.right_samples);

    // Both sides must contain at least one sample, even if a malformed caller
    // supplies a zero minimum. A candidate that sends everything one way is
    // not a split.
    if (candidate.left_samples.empty() || candidate.right_samples.empty() ||
        candidate.left_samples.size() <
            static_cast<std::size_t>(min_samples_leaf) ||
        candidate.right_samples.size() <
            static_cast<std::size_t>(min_samples_leaf)) {
        return false;
    }

    // Build each matrix while the left contexts still contain the derived
    // entries created by this candidate. Right contexts were unchanged by
    // apply() and therefore describe the right branch as they stand.
    const goal_matching::matrix left_cells = make_goal_matching_matrix(
        data, goal_concepts, sample_weights, candidate.left_samples, contexts);
    const goal_matching::matrix right_cells = make_goal_matching_matrix(
        data, goal_concepts, sample_weights, candidate.right_samples, contexts);

    const std::size_t goal_arity = data.goal_arity();
    candidate.left_matching = solve_branch(left_cells, goal_arity, matcher);
    candidate.right_matching = solve_branch(right_cells, goal_arity, matcher);

    candidate.left_score = branch_score(candidate.left_matching);
    candidate.right_score = branch_score(candidate.right_matching);
    candidate.combined_score = candidate.left_score + candidate.right_score;

    // `applied` retracts the test here. The copied matching results remain
    // valid because they own their selected coordinates and common records.
    return true;
}

// Picks one dataset sample uniformly from the current node's non-empty list.
// One engine is reused per thread so recursive calls do not reseed it.
std::uint32_t choose_sample(const sample_indexes& samples) {
    static thread_local std::mt19937 engine{std::random_device{}()};
    std::uniform_int_distribution<std::size_t> choose(0, samples.size() - 1);
    return samples[choose(engine)];
}

} // namespace

nodes::nodes(const equinox::dataset& data,
             const weights& sample_weights,
             const hyperparams& params,
             leafs& leaf_learner)
    : data_(data),
      weights_(sample_weights),
      hyperparams_(params),
      matcher_(static_cast<const goal_matching::hyperparams&>(params)),
      leaf_learner_(leaf_learner) {}

equinox::nodes nodes::learn(report& _report) {
    // Reuse of a report must not preserve counters from an earlier tree.
    _report = report{};

    equinox::nodes result;

    // An empty dataset has no root sample and therefore no trainable tree.
    if (!data_) {
        return result;
    }

    // The sample index stored in goal-matching records and leaf bindings is
    // uint32_t. Reject a dataset whose last sample cannot be named.
    if (data_.size() - 1 > static_cast<std::size_t>(
                                std::numeric_limits<std::uint32_t>::max())) {
        throw std::length_error("dataset has more samples than 32-bit indexes can name");
    }

    // Build one context per sample. The contexts retain references to their
    // samples' base concept and role maps, so the dataset outlives this call.
    std::vector<context> contexts;
    contexts.reserve(data_.size());
    for (std::size_t sample = 0; sample < data_.size(); ++sample) {
        contexts.emplace_back(data_[sample]);
    }

    // The root contains all samples, in dataset order. Recursion partitions
    // this sorted vector without changing the order within either child.
    sample_indexes root_samples;
    root_samples.reserve(data_.size());
    for (std::size_t sample = 0; sample < data_.size(); ++sample) {
        root_samples.push_back(static_cast<std::uint32_t>(sample));
    }

    // There is no parent split for the root, so its inherited matching is the
    // default no-solution result and its score is zero. Every later node gets
    // the exact result and score calculated for its branch by its parent.
    const goal_matching::result no_parent_matching{};

    // The generic self parameter allows this recursive lambda to call itself
    // without type-erasing the function into std::function.
    auto recurse = [&](auto&& self,
                       const sample_indexes& samples,
                       std::uint64_t position,
                       const goal_matching::result& inherited_matching,
                       double inherited_score) -> std::uint64_t {
        // Choose the best feasible candidate in configured budget order.
        // Ties keep the first candidate because replacement below is strict.
        std::optional<split_candidate> best;
        // Duplicate detection is local to this node: different nodes have
        // different sample partitions and may need to evaluate the same test
        // independently. Store hashes only, as requested; distinct bit
        // sequences that collide will also be skipped.
        std::unordered_set<std::size_t> seen_test_hashes;

        if (samples.size() >= static_cast<std::size_t>(
                                  hyperparams_.min_samples_split)) {
            for (const hyperparams::test_budget& budget :
                 hyperparams_.test_budgets) {
                for (std::uint32_t attempt = 0;
                     attempt < budget.attempts;
                     ++attempt) {
                    // A new random seed sample and a newly generated test are
                    // used for every attempt at every eligible node.
                    const std::uint32_t seed_sample = choose_sample(samples);
                    // The budget is a maximum. The generator writes back how
                    // many operands it actually managed to build; a shorter
                    // non-empty test is still evaluated as a candidate.
                    std::uint32_t generated_complexity = budget.complexity;
                    test generated(generated_complexity,
                                   contexts.at(seed_sample));

                    // A failed random construction contributes no candidate
                    // test and does not increase test_count.
                    if (generated.bits == 0 || generated_complexity == 0) {
                        continue;
                    }

                    // Ignore padding outside the meaningful bit count when
                    // hashing. A test identical to one already tried at this
                    // node does not get re-applied to the same samples or
                    // recompute the same branch goal matchings.
                    if (!seen_test_hashes.insert(test_hash(generated)).second) {
                        continue;
                    }

                    split_candidate candidate(std::move(generated));

                    // Count each distinct non-empty test once when it is
                    // evaluated, including tests later rejected by
                    // child-size rules.
                    ++_report.test_count;

                    if (!evaluate_candidate(candidate, samples, contexts,
                                            data_,
                                            leaf_learner_.hyperparams_.goal_concepts,
                                            weights_,
                                            hyperparams_.min_samples_leaf,
                                            matcher_)) {
                        continue;
                    }

                    if (!best || candidate.combined_score > best->combined_score) {
                        best.emplace(std::move(candidate));
                    }
                }
            }
        }

        // A partial inherited matching cannot make a valid terminal leaf.
        // While this node still has fewer bindings than goal positions, any
        // positive-scoring split is enough to keep growing the path. Once the
        // inherited matching is complete, a split must strictly improve its
        // score. A full matching with an empty common set has score zero and
        // follows the ordinary strict-improvement rule.
        const bool inherited_is_partial =
            inherited_matching.k < data_.goal_arity();
        const bool improves_score = best &&
            best->combined_score > inherited_score;
        const bool extends_partial_binding = best && inherited_is_partial &&
            best->combined_score > 0.0;

        if (!best || (!improves_score && !extends_partial_binding)) {
            const std::optional<std::uint32_t> leaf_index =
                leaf_learner_.add_leaf(contexts, inherited_matching);

            if (leaf_index.has_value()) {
                require_node_range(position,
                                   equinox::nodes::field_width::leaf +
                                   equinox::nodes::field_width::valid +
                                   equinox::nodes::field_width::leaf_index);
                result.add_(static_cast<std::uint32_t>(position), nullptr, 0,
                            0, 0, true, true, *leaf_index);
            } else {
                require_node_range(position,
                                   equinox::nodes::field_width::leaf +
                                   equinox::nodes::field_width::valid);
                result.add_(static_cast<std::uint32_t>(position), nullptr, 0,
                            0, 0, true, false, 0);
            }

            ++_report.node_count;
            return position + (leaf_index.has_value()
                ? equinox::nodes::field_width::leaf +
                  equinox::nodes::field_width::valid +
                  equinox::nodes::field_width::leaf_index
                : equinox::nodes::field_width::leaf +
                  equinox::nodes::field_width::valid);
        }

        // Build this internal node's split layout. The end of its own header
        // is exactly the start position of its left child.
        const std::uint64_t node_header_bits =
            best->predicate.bits + kNonLeafFixedBits;
        require_node_range(position, node_header_bits);
        const std::uint64_t left_position = position + node_header_bits;
        if (left_position > kMaximumPosition) {
            throw std::length_error("left child position does not fit in 32 bits");
        }

        // Apply the winning test again. Candidate evaluation had retracted all
        // changes, so this creates exactly the left-branch contexts whose
        // matching was retained in `best`.
        applied_test chosen_test(contexts, best->predicate);
        sample_indexes actual_left;
        sample_indexes actual_right;
        chosen_test.partition(samples, actual_left, actual_right);

        // Recheck deterministic partitioning before using matching results
        // computed during candidate evaluation. A mismatch indicates a broken
        // context/test invariant and cannot safely build children.
        if (actual_left != best->left_samples || actual_right != best->right_samples) {
            throw std::logic_error("winning test produced a different partition on replay");
        }

        // Recursively write the left subtree first, then undo the parent test
        // on its passing contexts before entering the right subtree. The
        // right contexts were never changed by this parent test.
        const std::uint64_t left_end = self(
            self, best->left_samples, left_position,
            best->left_matching, best->left_score);
        chosen_test.retract_all();

        if (left_end > kMaximumPosition) {
            throw std::length_error("right child position does not fit in 32 bits");
        }
        const std::uint64_t right_position = left_end;

        const std::uint64_t right_end = self(
            self, best->right_samples, right_position,
            best->right_matching, best->right_score);

        // add_ writes the parent in place after both absolute child positions
        // are known. Its stream record encodes the test and then these two
        // uint32_t bit positions; no child bytes are shifted.
        result.add_(static_cast<std::uint32_t>(position),
                    best->predicate.bytes.data(), best->predicate.bits,
                    static_cast<std::uint32_t>(left_position),
                    static_cast<std::uint32_t>(right_position),
                    false, false, 0);

        ++_report.node_count;
        return right_end;
    };

    (void)recurse(recurse, root_samples, 0, no_parent_matching, 0.0);
    return result;
}

} // namespace equinox::learner
