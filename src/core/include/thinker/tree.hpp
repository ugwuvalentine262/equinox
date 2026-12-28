// =========================================================================
// thinker/tree.hpp
// =========================================================================
//
// The inference side of the decision tree: equinox::thinker::tree. It works
// on equinox::tree (<tree.hpp>), of which it is a friend, so it may access
// that class's private members. thinker::tree::result is implemented in a
// .cpp file from the comments below.
//
// The filtering types (thinker::binding, thinker::pattern and
// thinker::filters) are defined in <thinker/leaf.hpp>.
//
// Inside the namespace `tree` is thinker::tree, so the model is always
// written equinox::tree. There are no variables; generalisation is handled
// by a separate mechanism.
// =========================================================================

#ifndef EQUINOX_THINKER_TREE_HPP
#define EQUINOX_THINKER_TREE_HPP

#include <cstddef>   // std::size_t
#include <cstdint>   // std::uint32_t
#include <map>       // std::map
#include <set>       // std::set
#include <string>    // std::string
#include <vector>    // std::vector

#include <state.hpp>   // equinox::state (the thinker's input)
#include <tree.hpp>    // equinox::tree

#include <thinker/leaf.hpp>  // binding, pattern, filters

namespace equinox::thinker {

// Inference side of the whole tree.
class tree {
public:
    // ---------------------------------------------------------------------
    //  Type aliases required by the framework
    // ---------------------------------------------------------------------
    //
    //  A thinker is a function from an INPUT to an OUTPUT; the two aliases
    //  name them so generic code (for example an ensemble of thinkers) can
    //  write `typename T::input` and `typename T::output` without knowing
    //  the concrete thinker.
    //
    //  `output` is declared further down, right after the class `result`
    //  it names, because an alias cannot be declared before the type it
    //  refers to.
    using input = equinox::state;

    // ---------------------------------------------------------------------
    //  struct hyperparams
    // ---------------------------------------------------------------------

    // The hyperparameters of a tree thinker: the settings that control what
    // think() predicts.
    //
    // The struct is an aggregate: no constructor is declared, and every
    // member has a default. hyperparams{ filters, limit, goal_id } sets
    // them in declaration order.
    //
    // NONE of the members is const. They can be changed after construction,
    // and whole objects can be copy- and move-assigned.
    //
    // thinker::boost::hyperparams INHERITS from this struct, so a boost
    // thinker's settings can be given straight to a tree thinker, without
    // copying them.
    //
    // NOTE: a thinker keeps a REFERENCE to these settings (see the
    // constructor of thinker::tree), so do not change them while a thinker
    // is using them in think().
    //
    // Nothing here is validated. (Loading from JSON is done by
    // thinker::boost::hyperparams.)
    struct hyperparams {
        // The default values of the numeric members. This is the ONE place
        // these numbers are written. boost::hyperparams::defaults INHERITS
        // from this struct. `filters` has no entry here: its default is
        // written on the member itself.
        struct defaults {
            // The most predictions of ONE tree.
            static constexpr std::size_t max_tree_prediction = 50;

            // The goal id used when the caller sets none. 0 is also a legal
            // id, so it does not mean "unset".
            static constexpr std::uint32_t goal_id = 0;
        };

        // Which predicted tuples are accepted (see thinker::filters). The
        // default {{}} is ONE element, an empty pattern, which accepts every
        // tuple. It is NOT an empty set, which would accept nothing.
        // (The type is qualified because the member has the same name.)
        thinker::filters filters{{}};

        // The max prediction of each tree. 0 is legal and gives no
        // predictions.
        std::size_t max_tree_prediction = defaults::max_tree_prediction;

        // The id of the goal being predicted.
        std::uint32_t goal_id = defaults::goal_id;
    };

    // ---------------------------------------------------------------------
    //  class result : the output of think()
    // ---------------------------------------------------------------------
    //
    //  A result is a table
    //
    //          prediction (a tuple of constants)  ->  record {votes, score}
    //
    //  for ONE goal (identified by its 32-bit goal id).
    //    * `votes` is the TOTAL NUMBER OF TIMES the prediction was added
    //      (by a thinker, or by merging results).
    //    * `score` is the SUM of the scores of all those additions.
    //  The TRUE SCORE of a prediction is score / votes, the average score of
    //  its additions. Everything that ranks predictions (the tops, the JSON
    //  export) uses the TRUE SCORE. The JSON export also breaks ties: by
    //  votes, then by tuple (see to_json()). The tops do not: all predictions
    //  with the highest true score are tops, whatever their votes.
    //
    //  The result remembers which predictions currently have the HIGHEST
    //  true score (the "tops"), so asking "is this a top?" is cheap.
    //
    //  Results can be MERGED with operator+=. This is how the predictions of
    //  several trees (several thinkers) that predict the same goal are
    //  combined: when two trees predict the same tuple their votes are
    //  ADDED and their scores are ADDED, so the true score of the tuple
    //  becomes the average over all the additions.
    //
    //  A result also carries a HISTOGRAM of how many predictions the trees
    //  behind it produced:
    //
    //          prediction count  ->  number of trees with that count
    //
    //  It is a std::vector<std::uint32_t> indexed by prediction count. Entry
    //  n is the number of trees (thinker outputs, called SOURCES) that
    //  produced exactly n predictions. A result returned by think() is ONE
    //  source; a result built by hand has none (all entries 0). Its length
    //  is max_tree_prediction + 1, because a tree produces between 0 and max
    //  prediction predictions. max_tree_prediction is NOT stored: it only
    //  sets the length of the histogram when the result is made. Merging
    //  results adds their histograms (see operator+=).
    //
    //  ALL DATA MEMBERS ARE PRIVATE. The outside world works only through
    //  the member functions below.
    //
    //  Copying: every member is a value (a number, a map, a vector, a set of copies
    //  of keys), so the compiler-generated copy / move constructors and
    //  assignments are correct and are used as they are. A copied result
    //  is completely independent of the original.
    class result {
    public:
        // -----------------------------------------------------------------
        //  tuple : the key of a prediction
        // -----------------------------------------------------------------
        //
        //  The arguments of the goal, all constants. Example: a goal of
        //  arity 3 may hold {1, 5, 2}. A constant is a plain std::uint32_t
        //  and all 32 bits are its value.
        //
        //  The struct is an aggregate: tuple{ {a, b, c} }.
        //
        //  Ordering is the lexicographic order of `values` (needed by
        //  std::map and std::set). It is a plain unsigned
        //  integer comparison.
        struct tuple {
            std::vector<std::uint32_t> values;

            // Lexicographic comparison of `values`.
            bool operator<(const tuple& other) const noexcept;

            // true when both tuples have the same values in the same order.
            bool operator==(const tuple& other) const noexcept;
        };

        // -----------------------------------------------------------------
        //  record : the value of a prediction
        // -----------------------------------------------------------------
        //
        //  The struct is an aggregate: record{ 2, 1.5 }.
        //  A stored record always has votes >= 1 and score > 0.
        struct record {
            std::size_t votes;  // how many times the prediction was added
            double score;       // the sum of the scores of those additions

            // The TRUE SCORE: score / votes, as a double division. Only
            // meaningful when votes > 0.
            double true_score() const noexcept;
        };

        // -----------------------------------------------------------------
        //  Construction
        // -----------------------------------------------------------------

        // Makes an EMPTY result for the goal whose id is `goal_id`.
        //
        // PARAMETERS
        //
        //   goal_id
        //       Identifies which goal this result talks about and decides
        //       which results may be merged (see operator+=). All 32-bit
        //       values are legal ids. It has no default.
        //
        //   max_tree_prediction        (default 0)
        //       The most predictions ONE TREE can produce. It only sets the
        //       length of the histogram, which is made with
        //       max_tree_prediction + 1 entries (0 to max_tree_prediction,
        //       see the overview), all 0. It is NOT stored and NOT checked.
        //       It does NOT limit how many predictions the result can hold.
        //       With 0 the histogram has its single entry 0; merging a
        //       result with a longer histogram extends it (see operator+=).
        //
        //   max_export_prediction      (default 0)
        //       The most predictions to_json() WRITES. It is STORED (in
        //       max_export_prediction_) and not checked. It only limits the
        //       export: the result itself may hold more predictions.
        //       WARNING: with the default 0, to_json() writes an empty
        //       "predictions" list. Give a value if you want predictions in
        //       the JSON. Merging does not change it (see operator+=).
        //
        // A new result has no predictions, no tops and no sources (every
        // histogram entry is 0).
        //
        // Neither stored value is constant: they change when another result is
        // assigned to this one (`a = b;` makes `a` a copy of `b`). There is
        // no setter. `explicit` so that an integer or a braced list of
        // integers is never silently turned into a result.
        //
        // May throw std::bad_alloc (the histogram is allocated).
        explicit result(std::uint32_t goal_id,
                        std::size_t max_tree_prediction = 0,
                        std::size_t max_export_prediction = 0);

        // -----------------------------------------------------------------
        //  Getter
        // -----------------------------------------------------------------

        // The id of the goal this result is about.
        std::uint32_t goal_id() const noexcept;

        // -----------------------------------------------------------------
        //  Modifiers
        // -----------------------------------------------------------------

        // Removes every prediction (and therefore every top) and forgets the
        // sources: every histogram entry is set to 0. The goal id and the
        // LENGTH of the histogram are KEPT: a cleared result is an empty result for the
        // SAME goal and the SAME max prediction, ready to be filled again.
        void clear() noexcept;

        // Merges `other` into this result and returns *this (so calls can
        // be chained: a += b += c).
        //
        //  * If `other.goal_id()` differs from this->goal_id() the
        //    operation is IGNORED: nothing is changed (the histogram
        //    included), nothing is thrown, nothing is printed.
        //  * Otherwise, for every (tuple, record) of `other`, call
        //    add_(tuple, record.votes, record.score). That is:
        //        - the tuple is NEW to this result  -> it is inserted with
        //          those votes and that score;
        //        - the tuple already exists here    -> its votes and its
        //          score are each INCREMENTED (so the true score becomes
        //          the average of all the additions).
        //  * The tops are kept up to date by add_() (see there). Because a
        //    true score is an average, it can go DOWN when a merge adds a
        //    lower score, so the best true score is not monotonic.
        //  * The HISTOGRAMS are merged too: if `other`'s histogram is longer
        //    than this one's, this one is first extended with zeros to the
        //    same length; then the entries are ADDED one by one, so the
        //    histogram covers ALL the sources of both. The histogram of
        //    `other` is not changed. (A trailing
        //    overflow of an entry past 2^32 - 1 is not handled.)
        //  * Self-merge (`r += r`) is allowed: the votes and the score of
        //    every prediction are doubled, so every true score is unchanged. Every
        //    histogram entry is doubled too. The implementation
        //    must read `other` from a copy (or otherwise guard against the
        //    aliasing), because it would otherwise modify the map it is
        //    iterating over.
        //
        //  * max_export_prediction_ of `this` is kept; that of `other` is ignored.
        // May throw std::bad_alloc, like any operation that allocates.
        result& operator+=(const result& other);

        // -----------------------------------------------------------------
        //  Queries
        // -----------------------------------------------------------------

        // Receives a prediction tuple (like the keys of the map) and returns
        // true when that tuple is currently one of the TOPS, i.e. when it is
        // in the result and its TRUE SCORE is equal to the highest true
        // score of the result. A tuple that is not in the result, or is in
        // it with a lower true score, gives false. An empty result has no
        // tops, so the answer is always false.
        bool is_top(const tuple& data) const;

        // The number of tops: how many distinct predictions share the
        // highest true score. 0 when the result is empty, otherwise at least
        // 1.
        std::size_t top_count() const noexcept;

        // The highest TRUE SCORE in the result, i.e. the true score of every
        // top. 0.0 when the result is empty.
        double top_score() const noexcept;

        // The number of predictions: how many DISTINCT tuples the result
        // holds (the size of the map).
        std::size_t prediction_count() const noexcept;

        // -----------------------------------------------------------------
        //  JSON export
        // -----------------------------------------------------------------

        // Replaces the content of `out` by the JSON text of the result,
        // listing at most max_export_prediction_ predictions (set by the constructor).
        //
        // WHICH predictions: the first max_export_prediction_ predictions in the order
        // below, written in that order:
        //   1. DESCENDING true score;
        //   2. if the true scores are equal, DESCENDING votes;
        //   3. if the votes are also equal, ASCENDING tuple (operator<).
        // True scores are equal when the doubles returned by true_score()
        // compare equal with == (no tolerance). Tuples are distinct keys, so
        // the order is total: the output is always the same for the same
        // records (it does not depend on insertion order). With
        // max_export_prediction_ == 0 the list is empty; with max_export_prediction_ >=
        // prediction_count() every prediction is written.
        //
        // THE FORMAT. Indentation is 4 SPACES per level (never a tab
        // character). Each prediction, and each histogram entry, occupies ONE
        // line. There is no trailing newline after the closing brace.
        // Example (a result with 87 predictions, written with max_export_prediction_
        // == 3):
        //
        //  {
        //      "goal_id": 7,
        //      "total_prediction_count": 87,
        //      "prediction_count": 3,
        //      "predictions": [
        //          {"score": 0.75, "votes": 4, "tuple": [1, 5, 2]},
        //          {"score": 0.5, "votes": 3, "tuple": [4, 0, 1]},
        //          {"score": 0.5, "votes": 1, "tuple": [3, 1, 2]}
        //      ],
        //      "prediction_histogram": [
        //          {"predictions": 10, "trees": 1},
        //          {"predictions": 50, "trees": 2}
        //      ]
        //  }
        //
        // and for a result with nothing to write in either list:
        //
        //  {
        //      "goal_id": 7,
        //      "total_prediction_count": 0,
        //      "prediction_count": 0,
        //      "predictions": [],
        //      "prediction_histogram": []
        //  }
        //
        //  * "goal_id"    : goal_id() as an unsigned decimal integer.
        //  * "total_prediction_count" : prediction_count(), i.e. ALL the
        //    distinct predictions in the result, independently of
        //    max_export_prediction_, as an unsigned decimal integer.
        //  * "prediction_count" : the number of predictions written in the
        //    "predictions" list, i.e. the smaller of max_export_prediction_ and
        //    prediction_count(), as an unsigned decimal integer.
        //    The two counts are written after "goal_id" and before
        //    "predictions": "total_prediction_count" first, then
        //    "prediction_count".
        //  * "score"      : the TRUE SCORE (score / votes), a positive real
        //    number, written with the SHORTEST decimal text that reads back
        //    as exactly the same double (std::to_chars style, no precision
        //    is lost).
        //  * "votes"      : the record's votes, an unsigned decimal integer
        //    (how many times the prediction was added).
        //  * "tuple"      : the goal's constants as unsigned decimal integers.
        //  * "prediction_histogram" : the histogram, written AFTER
        //    "predictions", independently of max_export_prediction_ (always complete).
        //    One object per histogram entry n whose value is not 0, in
        //    ASCENDING order of n; zero entries are skipped. In each object
        //    "predictions" is n (how many predictions a tree produced) and
        //    "trees" is histogram[n] (how many trees produced that many),
        //    both unsigned decimal integers. When every entry is 0 the list
        //    is written as `[]` on the same line as the key.
        //  * Every tuple of the output has the SAME length (the goal
        //    arity). No whitespace is added inside the brackets other than
        //    the single space after each comma.
        //
        // RETURN VALUE. true when the text was produced. false when the
        // result cannot be written as valid JSON of that shape; in that
        // case `out` is left EMPTY. This happens when
        //   - two selected tuples have different lengths (inconsistent
        //     arity), or a tuple is empty;
        //   - a selected record has votes == 0, or its true score is not a
        //     finite positive number.
        // A result produced by a correct thinker never triggers any of
        // these; the checks protect against results that were built or
        // merged by hand from inconsistent data.
        //
        // May throw std::bad_alloc, like any operation that allocates.
        bool to_json(std::string& out) const;

    private:
        // Two classes get access to this private section; nothing else
        // does.
        //   * thinker::tree, the enclosing class, fills the result
        //     directly (see think()) and so adds predictions without going
        //     through another result.
        //   * thinker::leaf, the inference side of a leaf
        //     (<thinker/leaf.hpp>).
        friend class thinker::tree;
        friend class thinker::leaf;

        // Adds one contribution to the prediction `key`: `votes` is added
        // to its votes and `score` to its score. The prediction is inserted
        // (with those votes and that score) when it is new. Then the tops are
        // updated. With `t` the NEW true score of `key` (score / votes):
        //   * `key` was a top and t < top_score_: erase it from tops_. If
        //     tops_ is now empty call rescan_tops_(); otherwise the other
        //     tops still hold the best score and nothing else changes.
        //   * `key` was a top and t >= top_score_: if t > top_score_ then
        //     tops_ = { key } and top_score_ = t; if equal nothing changes.
        //   * `key` was not a top: t > top_score_ -> tops_ = { key } and
        //     top_score_ = t; t == top_score_ -> insert key into tops_;
        //     t < top_score_ -> nothing changes.
        // Scores are compared with ==, using the doubles computed by
        // true_score().
        // This is the ONE place that implements the top-tracking rule;
        // operator+= calls it once per entry of `other` and think() calls it
        // once per tuple generated, with 1 vote.
        // Preconditions: votes >= 1, score > 0.
        void add_(const tuple& key, std::size_t votes, double score);

        // Recomputes tops_ and top_score_ from scratch by scanning
        // predictions_: top_score_ is the highest true score and tops_ holds
        // every tuple with exactly that true score. Leaves both empty/0.0 for
        // an empty map. Called by add_() when the last top lost its place.
        void rescan_tops_();

        // The goal id. Set by the constructor, returned by goal_id(),
        // compared by operator+=. (Not const, so that results stay
        // assignable and can live in std::vector etc.)
        std::uint32_t goal_id_;

        // The most predictions to_json() writes. Set by the constructor.
        // operator+= does NOT change it: a merged result keeps the value of
        // the left-hand side.
        std::size_t max_export_prediction_;

        // The predictions: tuple -> record {votes, score}. Every record has
        // votes >= 1 and score > 0.
        std::map<tuple, record> predictions_;

        // The tops: COPIES of the keys of the predictions whose true score
        // equals top_score_. Copies (not iterators or pointers into
        // predictions_) are used on purpose: when a result is copied, the
        // copy must not hold iterators that point into the ORIGINAL map.
        // The set is small (usually a handful of ties), so the copies are
        // cheap.
        std::set<tuple> tops_;

        // The highest true score in predictions_ (the true score shared by
        // every tuple in tops_). 0.0 while the result is empty.
        double top_score_ = 0.0;

        // The histogram described in the overview: entry n is the number of
        // sources that produced n predictions. Its length is set by the
        // constructor (max_tree_prediction + 1) and can only grow, in
        // operator+=. think() records itself as ONE source when it finishes
        // (it can write this because it is a friend): it increments entry
        // prediction_count(), which is always inside the histogram because
        // think() never produces more than max_tree_prediction predictions.
        // clear() sets every entry to 0.
        std::vector<std::uint32_t> histogram_;
    };

    // The output of a thinker is a result. (Declared here, after `result`,
    // because the alias needs the complete name.)
    using output = result;

    // ---------------------------------------------------------------------
    //  Construction
    // ---------------------------------------------------------------------

    // Makes a thinker for `t` with the settings `settings`. The thinker
    // copies NEITHER of them: it keeps a CONST REFERENCE to each. So both
    // `t` and `settings` must outlive the thinker, and neither may be
    // modified while think() runs. A change made to `settings` between two
    // calls of think() IS seen by the next call.
    //
    // thinker::tree is a friend of equinox::tree, so it may read the private
    // members (nodes_, leafs_, goal_id_).
    //
    // `settings` may be a boost::hyperparams, since that derives from
    // hyperparams. Nothing is checked, and nothing is allocated.
    //
    // Implement by initialising tree_ with `t` and hyperparams_ with
    // `settings`, in that order.
    tree(const equinox::tree& t, const hyperparams& settings);

    // DELETED: a temporary would be destroyed at the end of the statement
    // and leave a reference dangling, so neither a temporary tree nor
    // temporary settings may compile. Nothing to implement.
    tree(const equinox::tree&&, const hyperparams&) = delete;
    tree(const equinox::tree&, const hyperparams&&) = delete;

    // Copying is fine (the copy refers to the same tree and the same
    // settings). Assignment is removed by the compiler because of the
    // references.
    tree(const tree&) = default;

    // ---------------------------------------------------------------------
    //  Thinking
    // ---------------------------------------------------------------------

    // Predicts the goal tuples for `state`, using the settings given to the
    // constructor: hyperparams_.filters and
    // hyperparams_.max_tree_prediction (called `limit` below).
    //   1. Make result(hyperparams_.goal_id, limit, limit), so that
    //      to_json() writes every prediction of a tree result.
    //      Then CHECK THE GOAL ID: hyperparams_.goal_id must match
    //      tree_.goal_id(), the goal of the tree model. If they differ,
    //      return that empty result at once: the tree is not evaluated, no
    //      source is recorded in the histogram (step 6 does not apply) and
    //      nothing is thrown.
    //   2. If limit is 0, return that empty result at once: the tree is not
    //      evaluated, NO source is recorded in the histogram (step 6 does
    //      not apply) and nothing is thrown. This matches the boost
    //      thinker. An empty tree also returns the result with no
    //      predictions, but still goes through step 6.
    //   3. Generate tuples from the tree. NOT SPECIFIED YET: depends on the
    //      contents of node and leaf.
    //      Add every generated tuple with add_(tuple, 1, score), where
    //      score > 0 comes from the tree (NOT SPECIFIED YET). A tuple
    //      generated several times gets votes > 1.
    //   4. Drop tuples the filters do not accept (see filters). Only
    //      accepted tuples count towards limit. The filters must hold at
    //      least one pattern; this is not checked, and empty filters accept
    //      nothing. Contradictions are not scanned for.
    //   5. Stop once the result holds limit distinct tuples. The
    //      enumeration order must be deterministic.
    //   6. Before returning (also when empty, except for the limit of 0
    //      in step 2), increment the histogram entry prediction_count()
    //      by 1 (this result is ONE source).
    // May throw std::bad_alloc. A limit of 0 is NOT an error.
    output think(const input& state) const;

private:
    // The tree this thinker predicts with.
    const equinox::tree& tree_;

    // The settings given to the constructor. NOT OWNED: a const reference,
    // so this thinker can never change them, and their owner must keep them
    // alive. Declared after tree_, so initialise in that order.
    const hyperparams& hyperparams_;
};

} // namespace equinox::thinker

#endif // EQUINOX_THINKER_TREE_HPP
