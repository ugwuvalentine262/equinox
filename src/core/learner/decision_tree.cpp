// ============================================================================
//  decision_tree.cpp
// ============================================================================
//
//  Implementation of `decision_tree::learner`, declared in the learner header.
//
//  High-level picture
//  ------------------
//  The learner builds a decision tree over a dataset in which every sample is
//  described by a SET of attribute indexes (`sample.x`, a sorted vector<int>),
//  and by a number of targets (`sample.y[h]`, one per target h).
//
//  Each sample keeps a "decision path" (state::decision_path): the list of
//  groups of attributes it has been narrowed down to so far. The first group
//  of a path is the sample's full attribute set; every accepted split appends
//  one more group, formed by intersecting an existing group of the path with a
//  feature group from the configuration (schema_.x[group]).
//
//  At each node, recursive_greedy_splitting():
//    1. applies the split that led to this node to the state (apply()),
//    2. randomly selects up to max_features_ feature groups when that limit is
//       enabled, tries each selected group against every path position with
//       divide(), and keeps the best split found,
//    3. if the best split improves on the score of the current branch, it
//       recurses into the left and right branches; otherwise this node
//       becomes a leaf,
//    4. rolls the state back (undo()) before returning.
//
//  divide() scores a candidate split by building, for each of the two
//  branches, a matrix of sample sets (rows = leaf groups of the path,
//  columns = targets) and asking Objective::solve() for the best selection of
//  cells whose common intersection has the largest total sample weight. See
//  divide() for details.
//
//  Conventions used throughout
//  ---------------------------
//    * `indexes` is a std::vector<int> that is assumed to be sorted,
//      non-negative and free of repeated values.
//    * `set_intersect()` computes the intersection of two `indexes` values.
//    * A score of 0 means "not computed / rejected". A valid split must improve
//      on the score of its parent branch.
//    * "true branch" == left branch == samples that share at least one
//      attribute with the chosen feature group. "false branch" == right
//      branch == samples that share none.
//    * If max_features_ is positive, a random subset of at most
//      max_features_ feature groups is considered at each node. If it is
//      non-positive, every configured feature group is considered.
//
// ============================================================================

#include <algorithm>  // std::shuffle
#include <cmath>      // std::exp
#include <numeric>    // std::iota
#include <random>     // random feature selection

#include <learner/decision_tree.hpp>  // the learner declaration (and decision_tree)
#include <learner/objective.hpp>      // Objective::solve and weighted objective types

namespace PhantomX {

// ============================================================================
// recursive_greedy_splitting
// ============================================================================

// The recursive greedy splitting algorithm is the core of the decision tree
// learning algorithm. It divides the samples of a branch into smaller subsets
// using the feature group that best separates them, and then recurses into
// each subset.
//
// Parameters:
//   _state  - the decisions made so far on every sample of the dataset. It is
//             modified by apply() on entry and restored by undo() on exit.
//   _split  - the split that produced `_branch` (a default split for the root).
//   _branch - the branch (samples, score, args) this call is responsible for.
//
// Returns the index of the node created for this call. The index is the
// position of the node in the nodes_ vector, which is what lets a parent
// record where both of its children are located.
//
// Node indexes are handed out in pre-order (a node gets its index BEFORE its
// children are built), so a parent's index is always smaller than the indexes
// of its descendants and the root always has index 0.
int decision_tree::learner::recursive_greedy_splitting(state& _state,
                                                       const split& _split,
                                                       const branch& _branch) {
    // Claim the next free node index for this call.
    int node_idx = node_idx_++;

    // The best split found so far. A default split has score 0, so only a
    // positively scoring candidate can become the best split.
    split best_split;

    // Narrow the state down to the branch we are currently working on.
    _state.apply(schema_, _split, _branch);

    // Build the feature-group candidates for this node. Feature groups are
    // sampled without replacement when max_features_ is enabled, so one group
    // cannot be evaluated twice at the same node.
    //
    // The path length is read from the first sample of the branch. Paths of
    // samples in different branches can have different lengths (apply() only
    // extends the paths of the left branch), but all samples inside one
    // branch share the same path structure, so any of them can serve as the
    // reference. Requires `_branch.samples` to be non-empty.
    std::vector<std::size_t> feature_groups(schema_.x.size());
    std::iota(feature_groups.begin(), feature_groups.end(), 0);

    if (max_features_ > 0 &&
        static_cast<std::size_t>(max_features_) < feature_groups.size()) {
        // A thread-local engine is seeded once per thread. This keeps the
        // selection random across nodes without reconstructing an engine for
        // every recursive call.
        static thread_local std::mt19937 random_engine(std::random_device{}());
        std::shuffle(feature_groups.begin(), feature_groups.end(), random_engine);
        feature_groups.resize(static_cast<std::size_t>(max_features_));
    }

    // Evaluate every selected feature group against every position in the
    // decision path, and retain the highest-scoring split.
    for (std::size_t g : feature_groups) {
        for (std::size_t i = 0; i < _state.paths[_branch.samples.front()].size(); i++) {
            // (The local variable intentionally shadows the type name `split`.)
            split split = divide(_branch.samples, _state, g, i);
            if (split.score > best_split.score) {
                best_split = std::move(split);
            }
        }
    }

    // Accept a split when it improves the branch score. While the branch still
    // has fewer target arguments than the configuration requires, a positive
    // score is also enough to justify continuing the split. The positive-score
    // guard is important here: when no valid split was found, best_split is the
    // default zero-score value and must become a leaf instead of being recursed
    // into with empty child branches.
    const bool split_improves_score = best_split.score > _branch.score;
    const bool split_adds_target_argument =
        _branch.k < schema_.args.size() && best_split.score > 0.0;

    if (split_improves_score || split_adds_target_argument) {
        // The evaluation order of the two recursive calls is unspecified in
        // C++. This does not matter: each call returns its own node index, so
        // the tree is correct whichever branch is built first.
        add_node(node_idx,
                 recursive_greedy_splitting(_state, best_split, best_split.left),
                 recursive_greedy_splitting(_state, best_split, best_split.right),
                 best_split);
    } else {
        // No good split was found: this branch becomes a leaf.
        add_leaf(node_idx, _branch);
    }

    // Restore the state so the caller can continue exploring other branches.
    _state.undo(_branch);
    return node_idx;
}

// ============================================================================
// add_node / add_leaf
// ============================================================================

// Adds an internal node to the decision-tree model.
//
// Parameters:
//   _node_idx   - index of the node being written (position in nodes_).
//   _left_node  - index (in nodes_) of the left child.
//   _right_node - index (in nodes_) of the right child.
//   _split      - the split performed at this node; it supplies the feature
//                 group and the path position the split was made on.
void decision_tree::learner::add_node(int _node_idx,
                                      int _left_node,
                                      int _right_node,
                                      const split& _split) {
    // Children are built before their parent is written, so nodes_ may
    // already be larger than _node_idx. Grow it only if it is not.
    if (static_cast<std::size_t>(_node_idx) >= nodes_.size()) {
        nodes_.resize(_node_idx + 1);
    }

    auto& node = nodes_[_node_idx];

    node.left = _left_node;
    node.right = _right_node;
    node.group = _split.group;  // which feature group the node tests
    node.index = _split.index;  // which path position the test applies to
}

// Adds a leaf node to the decision-tree model.
//
// A leaf is stored twice: as an entry in nodes_ (so parents can point to it)
// and as an entry in leafs_ (which holds its `args` and its weight). The node
// refers to its leaf record through `node.index`.
void decision_tree::learner::add_leaf(int _node_idx, const branch& _branch) {
    // Ensure that the node slot exists before writing the terminal-node
    // metadata. Recursive construction assigns node indexes independently of
    // vector growth, so a leaf may be written into a newly allocated slot.
    if (static_cast<std::size_t>(_node_idx) >= nodes_.size()) {
        nodes_.resize(_node_idx + 1);
    }

    auto& node = nodes_[_node_idx];

    // A leaf has no child nodes. The tree representation uses zero as the
    // no-child marker; node zero is the root and is never referenced as a
    // child, so this marker is unambiguous for child links.
    node.left = 0;
    node.right = 0;

    // `group` and `index` describe a split only for internal nodes. They are
    // not read for a leaf, but are reset here so the node cannot retain stale
    // split metadata if a slot is reused.
    node.group = 0;

    // The node stores an index into the separate leaf-record vector. The new
    // record is appended below, so the current vector size is its future index.
    node.index = leafs_.size();

    // Every sample in the branch contributes to the report's denominator.
    // Accuracy reporting intentionally uses certainty only; learner weights
    // affect split selection and purity, but do not affect these report
    // totals.
    const double branch_certainty = std::accumulate(
        _branch.samples.begin(), _branch.samples.end(), 0.0,
        [&](double sum, int sample) {
            return sum + samples_[sample].certainty;
        });
    samples_weight_ += branch_certainty;

    // Only samples in common_elements were classified correctly. Their
    // Objective::element::score values are deliberately ignored here: report
    // correctness is weighted by dataset certainty alone.
    const double correct_weight = std::accumulate(
        _branch.common_elements.begin(), _branch.common_elements.end(), 0.0,
        [&](double sum, const Objective::element& element) {
            return sum + samples_[element.sample].certainty;
        });
    correct_samples_weight_ += correct_weight;

    // common_elements contains the samples classified correctly by this leaf.
    // Every sample in the branch that is not in that set contributes one to
    // the tree-level misclassification count. This is intentionally a plain
    // count, unlike the certainty-weighted accuracy components above.
    misclassified_samples_ +=
        _branch.samples.size() - _branch.common_elements.size();

    // Invalid or incomplete branches receive no prediction arguments and a
    // zero leaf weight. These defaults are also safe for an unscored branch.
    coordinates args;
    double weight = 0.0;

    // A branch is eligible for a meaningful leaf record when the
    // objective selected one argument for every configured target (`k` matches
    // the number of configured argument groups) and the branch has a positive
    // objective score. Otherwise it remains an empty, zero-weight leaf.
    if (_branch.k == schema_.args.size() &&  _branch.score > 0.0) {

        // The average certainty of all samples that were correctly classified by
        // this leaf node. Only samples in common_elements were classified correctly.
        // This value is bound by the range [0, 1].
        const double avg_certainty = correct_weight / _branch.common_elements.size();

        // Purity uses the sample's weight. This is intentionally separate 
        // from the report metric above.
        const double branch_weight = std::accumulate(
            _branch.samples.begin(), _branch.samples.end(), 0.0,
            [&](double sum, int sample) {
                return sum + weights_[sample];
            });

        // The sum of weights of all the samples that were correctly classified at
        // this leaf node.
        const double correct_weight = std::accumulate(
            _branch.common_elements.begin(), _branch.common_elements.end(), 0.0,
            [&](double sum, const Objective::element& element) {
                return sum + weights_[element.sample];
            });

        // Leaf weight is derived from branch purity:
        //
        //     purity = correct-weight / effective-branch-weight
        //     weight = e^(growth_ * avg_certainty * purity) - 1
        //
        // The objective score is the total weight of the common sample records
        // selected for this branch. The branch is expected to contain samples
        // with a positive effective weight before this normalization occurs.
        double purity = correct_weight / branch_weight;

        // `growth_` controls how sharply purity affects the final leaf weight.
        // With positive growth, non-negative average certainty, and non-negative purity, 
        // the result is non-negative.
        weight = std::exp(growth_ * avg_certainty * purity) - 1.0;
        args = _branch.args;
    }

    // Append the leaf payload after assigning its index to the node. Moving
    // `args` transfers the selected branch coordinates without another copy.
    leafs_.emplace_back(decision_tree::leaf{
        .args = std::move(args),
        .weight = weight,
    });
}

// ============================================================================
// state
// ============================================================================

// Updates the state to reflect that `_split` was applied for `_branch`.
//
// Only the left ("true") branch changes the state: its samples are narrowed
// down to the group obtained by intersecting the group at path position
// `_split.index` with the feature group `_schema.x[_split.group]`. Samples in
// the right ("false") branch keep their current paths, so nothing is done.
//
// Precondition: every sample's path must have more than `_split.index`
// entries.
void decision_tree::learner::state::apply(const Dataset::schema& _schema,
                                          const decision_tree::learner::split& _split,
                                          const branch& _branch) {
    // Right branch (and the root, which has true_branch == false): no change.
    if (!_branch.true_branch) {
        return;
    }

    // Extend the path of every sample in the branch by one group: the
    // intersection of the feature group (a) with the group being split (b).
    for (auto& i : _branch.samples) {
        auto& p = paths.at(i);
        auto& a = _schema.x.at(_split.group);
        auto& b = p.at(_split.index);

        // The new group's constructor marks `b` as no longer being a leaf and
        // remembers `b`'s POSITION in the path (`_split.index`) as its parent,
        // but only if `b` was a leaf. A position, unlike a pointer, stays
        // valid when the vector `p` reallocates while it grows.
        //
        // The group is built first and appended afterwards, so `b` is never
        // read from the vector while that vector is being grown.
        group g(a, b, _split.index);
        p.push_back(std::move(g));
    }
}

// Retracts the split that was applied to the state: the state returns to what
// it was before apply() was called.
//
// For every sample of a left ("true") branch, the group added by apply() is
// removed from its path, and the parent group it was formed from (if it
// recorded one in `parent`) becomes a leaf again. As in apply(), the right
// branch never changed the state, so nothing is undone for it.
void decision_tree::learner::state::undo(const branch& _branch) {
    if (!_branch.true_branch) {
        return;
    }

    for (std::size_t i = 0; i < _branch.samples.size(); i++) {
        auto& p = paths[_branch.samples[i]];
        const auto& q = p.back();  // the group appended by apply()

        // `q.parent` is a valid position (>= 0) only if the parent was a leaf
        // at the time q was created; in that case the parent regains its leaf
        // status. It is restored before q is removed, because q is read here.
        if (q.parent >= 0) {
            p[q.parent].leaf = true;
        }
        p.pop_back();
    }
}

// Constructor: initializes the state from a dataset.
//
// Every sample starts with a path that holds a single group: the sample's own
// attribute set (`sample.x`).
decision_tree::learner::state::state(const Dataset::samples& samples) {
    paths.reserve(samples.size());
    for (auto& sample : samples.instances) {
        paths.emplace_back(decision_path{group(sample.x)});
    }
}

// ============================================================================
// state::group
// ============================================================================

// Constructor.
// The new group is formed from the intersection of the specified groups: the
// feature group `_a` (from the configuration) and the existing group `_b`.
//
// The new group is initially a leaf, and `_b` stops being one.
//
// `_b_index` is the position of `_b` in the decision path. The new group
// remembers it in `parent` ONLY when `_b` was a leaf (otherwise `parent` is
// -1), so undo() knows whether it must make `_b` a leaf again. The check on
// `_b.leaf` happens in the initializer list, before the body marks `_b` as a
// non-leaf.
decision_tree::learner::state::group::group(const Dataset::schema::group& _a,
                                            decision_tree::learner::state::group& _b,
                                            int _b_index)
    : parent(_b.leaf ? _b_index : -1),
      leaf(true)
{
    set_intersect(_a.indexes, _b.indices, indices);
    _b.leaf = false;
}

// Constructor.
// Initializes a root group from a set of indexes. It has no parent
// (`parent` is -1) and is initially a leaf.
decision_tree::learner::state::group::group(const indexes& _indexes)
    : parent(-1),
      indices(_indexes),
      leaf(true) {}

// ============================================================================
// divide
// ============================================================================

// Splits the given samples using the specified feature group (`_group`) at the
// specified path position (`_index`), and returns the resulting split.
//
// How a sample is routed:
//   intersect = the set intersection of the sample's group at `_index` and
//               feature group `_group`
//   - intersect is empty     -> the sample goes to the RIGHT ("false") branch
//   - intersect is non-empty -> the sample goes to the LEFT ("true") branch
//
// How a branch is scored:
//   For each branch, a matrix is built where
//     row    = one leaf group of the path AS IT WOULD BE after the split,
//     column = one target h (there are `k = schema_.args.size()` targets),
//     cell   = the samples that were routed to this branch and whose target h
//              shares at least one index with the row's group.
//   Right branch: the rows are the current leaf groups of the path, unchanged
//   (no new group is created for it).
//   Left branch: the rows are the current leaf groups EXCEPT the group at
//   `_index` (if it is a leaf), followed by one last row for the new group
//   formed by `intersect`, which replaces it. If the group at `_index` is not
//   a leaf, nothing is excluded and the new group is simply one extra row.
//
//   Objective::solve() only sees the matrix, so the position of each row's
//   group in the decision path is lost. To recover it, one vector of path
//   positions is kept per branch (`right_leafs` and `left_leafs`): entry r is
//   the position, in the decision path, of the group that row r stands for.
//   After solving, the row (`.x`) of every selected cell is replaced by that
//   position, so the branch's `args` refer to groups of the decision path
//   instead of matrix rows. The column (`.y`, the target) is left as is.
//   The new left group is not in the path yet, so it is given the position it
//   will have once apply() appends it: the current length of the path.
//
//   Objective::solve() selects one cell per requested row (no two in the same
//   column) so that the total weight of the common sample records is as large
//   as possible. The learner requests min(k, number of rows) cells, where k is
//   the number of target columns. Therefore every row is represented when
//   there are enough target columns; when there are more rows than columns,
//   the objective performs a partial matching and some rows are intentionally
//   left unassigned. The weighted sum of the common sample records is the
//   branch score,
//   and the selected cells become the branch's `args`. The score of the split
//   is the sum of the scores of its two branches.
//
// A rejected split (too few samples, an empty branch, or a branch below the
// minimum leaf size) is returned with the default score of 0.
decision_tree::learner::split decision_tree::learner::divide(const indexes& _samples,
                                                             const state& _state,
                                                             int _group,
                                                             int _index) const {
    split split;

    // The number of samples at the node must reach the minimum required for
    // splitting. A non-positive min_samples_split_ disables this check.
    if (min_samples_split_ > 0 &&
        static_cast<std::size_t>(min_samples_split_) > _samples.size()) {
        return split;
    }

    // The path of the first sample is used as a representative for the whole
    // branch: all samples in `_samples` are assumed to share the same leaf
    // structure. Requires `_samples` to be non-empty.
    auto& first = _state.paths.at(_samples.front());

    // Number of targets (columns of the matrices).
    int k = schema_.args.size();

    // intersect would be computed to this buffer.
    indexes temp;

    // Positions, in the decision path, of the groups that make up the rows of
    // each matrix. Entry r belongs to row r.
    //   right_leafs: every leaf group of the path.
    //   left_leafs:  every leaf group of the path except the one at `_index`,
    //                followed by the new group (added after the loop).
    std::vector<int> right_leafs, left_leafs;
    for (int i = 0; i < static_cast<int>(first.size()); i++) {
        if (!first[i].leaf) {
            continue;
        }
        right_leafs.push_back(i);

        // The group at `_index` is the one being split. On the left branch it
        // is replaced by the new group, so it gets no row of its own. (If it
        // is not a leaf it was skipped above, so nothing is excluded.)
        if (i != _index) {
            left_leafs.push_back(i);
        }
    }

    // The new group formed by `intersect` is a leaf of the left branch and
    // always takes the last row. It is not in the path yet; once apply() adds
    // it, it will sit at the end, i.e. at the current path length.
    left_leafs.push_back(static_cast<int>(first.size()));

    // The matrices handed to Objective::solve(): one row per entry of the
    // matching vector above, one column per target.
    Objective::matrix left(left_leafs.size(), std::vector<Objective::set>(k));
    Objective::matrix right(right_leafs.size(), std::vector<Objective::set>(k));

    // Adds `_sample` to every cell of row `_row` of `_matrix` whose column
    // (target h) is compatible with the group whose indexes are `_indices`:
    // the group of the sample's target h must share at least one index with it.
    auto add_to_row = [&](Objective::matrix& _matrix,
                          std::size_t _row,
                          int _sample,
                          const indexes& _indices) {
        Objective::element element {.sample = _sample
            , .score = samples_[_sample].certainty * weights_[_sample]
        };
        for (int h = 0; h < k; h++) {
            if (!set_intersect(_indices,
                schema_.y[samples_[_sample].y[h]].indexes, temp).empty()) {
                _matrix[_row][h].push_back(element);
            }
        }
    };

    for (auto sample : _samples) {
        auto& path = _state.paths[sample];

        // Copy the intersection out of the scratch buffer. `add_to_row()` also
        // uses `temp`, so retaining a reference here would allow matrix
        // construction to overwrite the intersection for the new left group.
        indexes intersect;
        set_intersect(path[_index].indices, schema_.x[_group].indexes, intersect);

        // Route the sample (once) to the right branch if it shares no
        // attribute with the feature group, otherwise to the left branch,
        // and add it to the rows of that branch's matrix.
        if (intersect.empty()) {
            split.right.samples.push_back(sample);

            // One row per leaf group of the path.
            for (std::size_t row = 0; row < right_leafs.size(); row++) {
                add_to_row(right, row, sample, path[right_leafs[row]].indices);
            }
        } else {
            split.left.samples.push_back(sample);

            // All rows but the last stand for existing leaf groups of the path.
            for (std::size_t row = 0; row + 1 < left_leafs.size(); row++) {
                add_to_row(left, row, sample, path[left_leafs[row]].indices);
            }

            // The last row stands for the new group, whose indexes are
            // `intersect`.
            add_to_row(left, left_leafs.size() - 1, sample, intersect);
        }
    }

    // A split that leaves one side without samples does not split anything.
    if (split.right.samples.empty() || split.left.samples.empty()) {
        return split;
    }

    // Each side must hold at least min_samples_leaf_ samples. A non-positive
    // min_samples_leaf_ disables this check.
    if (min_samples_leaf_ > 0) {
        if (static_cast<std::size_t>(min_samples_leaf_) > split.right.samples.size() ||
            static_cast<std::size_t>(min_samples_leaf_) > split.left.samples.size()) {
            return split;
        }
    }

    // Score both branches. solve() picks exactly min(rows, k) cells with
    // distinct rows and columns. This intentionally permits a partial
    // matching when the path has more leaf groups than configured target
    // columns. If no valid selection exists it returns an empty result (score
    // 0, nothing selected).
    auto r_res = Objective::solve(right, std::min(k, static_cast<int>(right_leafs.size())));
    auto l_res = Objective::solve(left, std::min(k, static_cast<int>(left_leafs.size())));

    // Replaces the row (`.x`) of every selected cell by the position, in the
    // decision path, of the group that row stood for. The column (`.y`) is
    // untouched.
    auto replace_positions = [](coordinates& _selected, const std::vector<int>& _leafs) {
        for (auto& cell : _selected) {
            cell.x = _leafs[cell.x];
        }
    };

    replace_positions(r_res.selected_indices, right_leafs);
    replace_positions(l_res.selected_indices, left_leafs);

    // Right (false) branch.
    split.right.score = Objective::result::weighted_sum(r_res.common_elements);
    split.right.common_elements = std::move(r_res.common_elements);
    split.right.args = r_res.selected_indices;
    split.right.k = r_res.k;
    split.right.true_branch = false;

    // Left (true) branch.
    split.left.score = Objective::result::weighted_sum(l_res.common_elements);
    split.left.common_elements = std::move(l_res.common_elements);
    split.left.args = l_res.selected_indices;
    split.left.k = l_res.k;
    split.left.true_branch = true;

    // Quality of the whole split, and what it was made on.
    split.score = split.left.score + split.right.score;
    split.index = _index;
    split.group = _group;

    return split;
}

// ============================================================================
// learn
// ============================================================================

// Calls the main learning algorithm for the decision-tree model and returns
// the learned tree.
//
// The tree is built in the learner's own nodes_ and leafs_, which are then
// moved into the returned object. This is intentional: moving transfers
// ownership without copying the model data. The learner may be reused after
// the move; its working vectors are valid moved-from containers and are
// populated by the next training call. The hyper-parameters are kept.
decision_tree decision_tree::learner::learn(nlohmann::json& _report) {

    _report = nlohmann::json::object();
    _report["nodes"] = 0;
    _report["leafs"] = 0;
    _report["accuracy"] = 0.0;
    _report["misclassified_samples"] = 0;

    // The root has no parent split, so a default (empty) split is used.
    split null_split;

    // Train on every dataset sample. The local index vector is intentionally
    // rebuilt for every call so a learner can be reused safely.
    indexes samples(samples_.size());
    std::iota(samples.begin(), samples.end(), 0);

    // Every sample starts with a path made only of its own attributes.
    state state(samples_);

    // Reset the node numbering. The working vectors were transferred to the
    // previous returned tree by std::move, so no explicit clear() is needed.
    node_idx_ = 0;
    samples_weight_ = 0.0;
    correct_samples_weight_ = 0.0;
    misclassified_samples_ = 0;

    // The root branch holds all training samples. true_branch is false so
    // apply()/undo() leave the state untouched for the root.
    branch branch{
        .samples = std::move(samples),
        .common_elements = {},
        .args = {},
        .true_branch = false
    };

    // Build the tree. The returned node index of the root is always 0, so it
    // is discarded.
    (void)recursive_greedy_splitting(state, null_split, branch);

    // Hand the finished nodes and leaves over to the tree to return. The
    // learner is a nested class of decision_tree, so it may access the tree's
    // private members. Moving avoids copying; the learner's nodes_ and leafs_
    // are left in valid moved-from states and are reused by the next call
    // without copying the completed model.
    decision_tree tree;
    tree.nodes_ = std::move(nodes_);
    tree.leafs_ = std::move(leafs_);

    _report["nodes"] = tree.nodes_.size();
    _report["leafs"] = tree.leafs_.size();
    _report["accuracy"] = samples_weight_ > 0.0
        ? correct_samples_weight_ / samples_weight_
        : 0.0;
    _report["misclassified_samples"] = misclassified_samples_;
    return tree;
}

// ============================================================================
// Constructor
// ============================================================================

// The learning algorithm is initialized with a dataset and a
// configuration/grouping of the attributes and features. The hyper-parameters
// keep their defaults (constraints disabled, growth_ = 2.5) until set through
// the set_* functions below.
decision_tree::learner::learner(const Dataset::samples& _samples, const Dataset::schema& _schema, const weights& _weights)
    : samples_(_samples),
      schema_(_schema),
      weights_(_weights) {}

// ============================================================================
// Hyper-parameter setters
// ============================================================================
//
// Each setter returns true if the value was accepted (and stored) and false if
// it was rejected. On rejection the member keeps its previous value.

// Sets the number of feature groups considered while looking for a split
// point. Rejected only when `i` is 0. A negative value is accepted and means
// "no limit". When positive, a random subset of at most this many feature
// groups is sampled independently at each tree node.
bool decision_tree::learner::set_max_features(int i) {
    if (i == 0) {
        return false;
    }
    max_features_ = i;
    return true;
}

// Sets the minimum number of samples expected at a leaf.
// Rejected only when `i` is 0. A negative value is accepted and disables the
// constraint (see divide()).
bool decision_tree::learner::set_min_samples_leaf(int i) {
    if (i == 0) {
        return false;
    }
    min_samples_leaf_ = i;
    return true;
}

// Sets the minimum number of samples a node needs before a split is
// considered.
// Rejected only when `i` is 0. A negative value is accepted and disables the
// constraint (see divide()).
bool decision_tree::learner::set_min_samples_split(int i) {
    if (i == 0) {
        return false;
    }
    min_samples_split_ = i;
    return true;
}

// Sets the exponential growth constant `k` used in f(x) = e^(k * x) - 1 to
// weight leaf nodes (see add_leaf()).
// Accepted only when `v` is strictly greater than 0. Written as `!(v > 0)` so
// that NaN is rejected as well.
bool decision_tree::learner::set_growth_rate(float v) {
    if (!(v > 0.0f)) {
        return false;
    }
    growth_ = v;
    return true;
}

}  // namespace PhantomX
