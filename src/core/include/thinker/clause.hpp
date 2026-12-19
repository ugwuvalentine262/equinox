// =========================================================================
//  thinker/clause.hpp
// =========================================================================
//
//  equinox::clause::thinker : the PREDICTION side of a clause.
//
//  THIS FILE CONTAINS DECLARATIONS ONLY. Every function declared here is
//  implemented later (thinker/clause.cpp). The comments below are therefore
//  written as a SPECIFICATION: they say exactly what each function must do
//  once it is implemented, so the implementation can be written from them.
//
// -------------------------------------------------------------------------
//  Where this file lives and why it is called "clause.hpp"
// -------------------------------------------------------------------------
//
//  The clause class (<clause.hpp>) forward-declares a nested class
//
//          class clause { ...  class thinker;  ... };
//
//  and this file DEFINES it. The thinker has to be NESTED inside clause
//  (and not an independent class) because it must read the private data of
//  the clause it works on (the flattened atoms, the goal hash, the
//  inequality pairs and the quality). A nested class is a member of its
//  enclosing class and therefore has the same access rights as any other
//  member function, so no `friend` declaration is needed.
//
//  The file has the same NAME as <clause.hpp> but sits in the `thinker`
//  sub-folder of the include directory, so it is included as
//
//          #include <thinker/clause.hpp>
//
//  while the clause itself stays <clause.hpp>. The two never clash: they
//  have DIFFERENT include guards (this one is EQUINOX_THINKER_CLAUSE_HPP)
//  and this file includes <clause.hpp> itself.
//
// -------------------------------------------------------------------------
//  What a thinker does, in one paragraph
// -------------------------------------------------------------------------
//
//  A clause is a first-order-logic RULE:
//
//          body atom 1  AND  body atom 2  AND ...   ==>   goal atom
//
//  (the "goal" atom is the one atom of the clause whose predicate type
//  equals the clause's goal hash; every OTHER atom of the clause is a "body"
//  atom). A state (<state.hpp>) is a set of FACTS: predicates whose
//  arguments are all constants. The thinker takes a state and finds every
//  way of replacing the clause's variables by constants such that ALL body
//  atoms become facts that exist in the state (and the clause's constraints
//  hold). Every such replacement turns the goal atom into a ground atom,
//  the PREDICTION: "the rule says this goal fact should hold".
//  The thinker collects the distinct predictions, together with their
//  quality, in a thinker::result.
//
// -------------------------------------------------------------------------
//  The MAX PREDICTION hyperparameter
// -------------------------------------------------------------------------
//
//  A clause can match a state in a huge number of ways, so the thinker
//  needs a brake: the MAX PREDICTION, the maximum number of DISTINCT
//  predictions (goal tuples) that ONE clause may generate in ONE call.
//
//  It is NOT a member of the thinker. It is a PARAMETER of both think()
//  functions, with the default value 50 (clause::thinker::
//  default_max_prediction), so every call states the limit it wants and the
//  same thinker can be used with different limits. It must be GREATER THAN 0
//  (0 makes think() throw std::invalid_argument).
//
//  The value that was used is recorded in the result
//  (result::max_prediction()), next to the AVERAGE PREDICTION COUNT
//  (result::avg_prediction_count(), a whole number), which tells how many
//  predictions each contributing clause produced on average, i.e. how close
//  the clauses
//  typically come to the limit.
//
// -------------------------------------------------------------------------
//  How numbers are encoded in this file (IMPORTANT)
// -------------------------------------------------------------------------
//
//  Exactly like <state.hpp> and <clause.hpp>, an "argument" is a 32-bit
//  unsigned integer whose two highest bits are FLAGS:
//
//      bit 31 (state::variable_flag, 0x80000000) : the number is a VARIABLE
//      bit 30 (state::constant_flag, 0x40000000) : the number is a CONSTANT
//      bits 0..29 (state::max_arg,   0x3fffffff) : the identity / value
//
//  Everything this file stores or accepts is in that TAGGED form:
//    * the variables of a substitution have bit 31 set (as they are inside
//      the clause),
//    * the constants of a substitution have bit 30 set (as they are inside
//      a state),
//    * the arguments inside a result's prediction tuples are constants and
//      therefore have bit 30 set.
//  The ONLY place where the flag is removed is the JSON text produced by
//  result::to_json(): the outside world sees plain numbers (1, 5, 2), not
//  (0x40000001, 0x40000005, 0x40000002).
//
//  Dependencies
//  ------------
//      <clause.hpp> : the class this file extends.
//      <state.hpp>  : the input of think(), and the encoding constants.
// =========================================================================
#ifndef EQUINOX_THINKER_CLAUSE_HPP
#define EQUINOX_THINKER_CLAUSE_HPP

#include <cstddef>   // std::size_t
#include <cstdint>   // std::uint32_t, std::uint64_t
#include <initializer_list>  // the deleted think() overload
#include <map>       // std::map   : predictions -> quality
#include <set>       // std::set   : constraints, tops
#include <string>    // std::string: result::to_json() output
#include <vector>    // std::vector: the arguments of a prediction

#include <clause.hpp>  // equinox::clause (declares clause::thinker)
#include <state.hpp>   // equinox::state  (the thinker's input)

namespace equinox {

// =========================================================================
//  class clause::thinker
// =========================================================================
class clause::thinker {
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
    //  The default MAX PREDICTION
    // ---------------------------------------------------------------------
    //
    //  The value used by think() (and recorded by a result) when the caller
    //  does not give a max prediction: 50. It is a named constant so that
    //  every default argument in this file (and in the boost thinker, which
    //  reuses it) comes from this ONE place. It is declared before the
    //  nested classes because their default arguments use it.
    static constexpr std::size_t default_max_prediction = 50;

    // ---------------------------------------------------------------------
    //  binding : one "variable -> constant" pair
    // ---------------------------------------------------------------------
    //
    //  Example: the pair "x:1" of {x:1, y:2} is the binding
    //          { variable = variable_flag | x_identity,
    //            constant = constant_flag | 1 }.
    //
    //  Both numbers are in TAGGED form (see the top of this file).
    //
    //  ORDERING: operator< compares ONLY THE VARIABLE; the constant is
    //  ignored. Two bindings of the same variable are therefore
    //  EQUIVALENT for std::set, whatever their constants are, so a
    //  std::set<binding> can never hold two bindings for one variable. That
    //  is exactly the intended rule: INSIDE ONE SUBSTITUTION A VARIABLE CAN
    //  MAP TO ONLY ONE CONSTANT. When a second binding of an already
    //  present variable is inserted the set silently keeps the FIRST one.
    //
    //  The struct is an aggregate, so it can be written
    //          thinker::binding{ x, constant_1 }.
    struct binding {
        std::uint32_t variable;  // tagged variable (bit 31 set)
        std::uint32_t constant;  // tagged constant (bit 30 set)

        // true when `variable` < `other.variable`. The constants are NOT
        // looked at (see above).
        bool operator<(const binding& other) const noexcept;
    };

    // ---------------------------------------------------------------------
    //  substitution : a set of variable -> constant bindings
    // ---------------------------------------------------------------------
    //
    //  Example: {x:1, y:2} is a substitution with two bindings.
    //
    //  The whole point of a substitution is to CONSTRAIN the values the
    //  variables of the clause may take during think(). See the second
    //  think() below for the exact meaning of a SET of substitutions.
    //
    //  ORDERING (needed because substitutions are stored in a std::set):
    //  operator< is the usual LEXICOGRAPHIC comparison of the two binding
    //  sequences, where each binding is compared by (variable, constant),
    //  in that order, i.e. by BOTH fields.
    //  This is deliberately NOT binding::operator<: if the outer set used
    //  the variable-only comparison, {x:1} and {x:2} would look equal and
    //  the set would drop one of them, which would silently destroy a
    //  constraint. Inside a substitution a variable has one constant;
    //  between two substitutions the constants may of course differ.
    struct substitution {
        std::set<binding> bindings;

        // Lexicographic comparison of the bindings by (variable, constant);
        // a shorter sequence that is a prefix of a longer one is smaller.
        bool operator<(const substitution& other) const noexcept;
    };

    // ---------------------------------------------------------------------
    //  class result : the output of think()
    // ---------------------------------------------------------------------
    //
    //  A result is a table
    //
    //          prediction (a tuple of constants)  ->  quality (a double)
    //
    //  for ONE goal predicate (identified by its FNV-1a hash). It also
    //  remembers which predictions currently have the HIGHEST quality (the
    //  "tops"), so asking "is this a top?" is cheap.
    //
    //  Results can be MERGED with operator+=. This is how the predictions of
    //  several clauses (several thinkers) that predict the same goal are
    //  combined: when two clauses predict the same tuple their qualities
    //  are ADDED, so a tuple supported by many good clauses gets a high
    //  total quality.
    //
    //  A result also carries two pieces of BOOKKEEPING about how it was
    //  produced:
    //    * the MAX PREDICTION hyperparameter: the per-clause limit that was
    //      in force when the predictions were generated (see think()). It is
    //      only RECORDED; the result itself never enforces it.
    //    * the AVERAGE PREDICTION COUNT: how many predictions, on average,
    //      each of the thinker outputs merged into this result contained
    //      (see avg_prediction_count()). For the result of one clause it
    //      is simply the number of that clause's predictions; for the sum of
    //      an ensemble it is the average over its clauses.
    //
    //  ALL DATA MEMBERS ARE PRIVATE. The outside world works only through
    //  the member functions below.
    //
    //  Copying: every member is a value (a number, a map, a set of copies
    //  of keys), so the compiler-generated copy / move constructors and
    //  assignments are correct and are used as they are. A copied result
    //  is completely independent of the original.
    class result {
    public:
        // -----------------------------------------------------------------
        //  tuple : the key of a prediction
        // -----------------------------------------------------------------
        //
        //  The arguments of the GOAL predicate after the clause's variables
        //  were replaced by constants. Example: if the goal atom is
        //  p(x, y, z) and the substitution found is {x:1, y:5, z:2}, the
        //  tuple holds { C|1, C|5, C|2 } where C stands for
        //  state::constant_flag (bit 30), i.e. the values are TAGGED.
        //
        //  The struct is an aggregate: tuple{ {a, b, c} }.
        //
        //  Ordering is the lexicographic order of `values` (needed by
        //  std::map and std::set). It is a plain integer comparison of the
        //  tagged numbers; since every value carries the same flag, this
        //  is the same order as comparing the untagged values.
        struct tuple {
            std::vector<std::uint32_t> values;

            // Lexicographic comparison of `values`.
            bool operator<(const tuple& other) const noexcept;

            // true when both tuples have the same values in the same order.
            bool operator==(const tuple& other) const noexcept;
        };

        // -----------------------------------------------------------------
        //  Construction
        // -----------------------------------------------------------------

        // Makes an EMPTY result for the goal predicate whose FNV-1a hash is
        // `goal_hash` (the hash of the predicate NAME, see
        // clause::predicate::type), and records `max_prediction`, the MAX
        // PREDICTION hyperparameter the predictions are (going to be)
        // generated with. It defaults to default_max_prediction (50).
        //
        // The hash identifies which goal this result talks about and
        // decides which results may be merged (see operator+=).
        //
        // `max_prediction` is stored exactly as given and is NOT checked
        // here: a result is a passive record, and the rule "must be greater
        // than 0" is enforced where the limit is used, by think().
        //
        // A new result has no predictions, no tops and no sources: its
        // average prediction count is 0.
        //
        // Neither value is constant: they change when another result is
        // assigned to this one (`a = b;` makes `a` a copy of `b`). There is
        // no setter. `explicit` so that a bare integer is never silently
        // turned into a result.
        explicit result(std::uint64_t goal_hash,
                        std::size_t max_prediction =
                            default_max_prediction) noexcept;

        // -----------------------------------------------------------------
        //  Getter
        // -----------------------------------------------------------------

        // The FNV-1a hash of the goal predicate this result is about.
        std::uint64_t goal_hash() const noexcept;

        // The MAX PREDICTION hyperparameter recorded in this result: the
        // per-clause limit on the number of predictions that applied when
        // the predictions were generated. For the result of think() it is
        // the `max_prediction` argument of that call. For a merged result
        // it is the value of the result that received the merges (operator+=
        // never changes it).
        std::size_t max_prediction() const noexcept;

        // The AVERAGE PREDICTION COUNT: the average number of predictions
        // per SOURCE, where a source is one output of think() that was
        // merged into this result (a result returned by think() is one
        // source; a result built by hand has none).
        //
        //     avg = (sum of the prediction counts of the sources)
        //           / (number of sources)
        //
        // It is a WHOLE NUMBER (std::size_t): the division is an INTEGER
        // division, so the fraction is DROPPED (rounded down). For example
        // two sources with 1 and 2 predictions give (1 + 2) / 2 = 1, not
        // 1.5. It is 0 when there are no sources. The prediction count of a
        // source is the number of predictions IT contained when it was
        // produced. Predictions are counted once per source: if two clauses
        // predict the same tuple, each counts it, although the merged map
        // holds the tuple only once. So the value is NOT
        // prediction_count() divided by the number of sources.
        //
        // Example: three clauses produced 10, 50 and 30 predictions (the
        // second hit a max prediction of 50). The merged result's average
        // prediction count is (10 + 50 + 30) / 3 = 30.
        std::size_t avg_prediction_count() const noexcept;

        // -----------------------------------------------------------------
        //  Modifiers
        // -----------------------------------------------------------------

        // Removes every prediction (and therefore every top) and forgets the
        // sources, so the average prediction count goes back to 0. The
        // goal hash and the max prediction are KEPT: a cleared result is an
        // empty result for the SAME goal and the SAME hyperparameter, ready
        // to be filled again.
        void clear() noexcept;

        // Merges `other` into this result and returns *this (so calls can
        // be chained: a += b += c).
        //
        //  * If `other.goal_hash()` differs from this->goal_hash() the
        //    operation is IGNORED: nothing is changed (the bookkeeping
        //    included), nothing is thrown, nothing is printed. Results about
        //    different goals cannot be combined, so the call simply has no
        //    effect.
        //  * Otherwise, for every (tuple, quality) of `other`:
        //        - the tuple is NEW to this result  -> it is inserted with
        //          that quality;
        //        - the tuple already exists here    -> its quality is
        //          INCREMENTED by that quality (the two are added).
        //  * The set of tops is kept up to date DURING the merge, with no
        //    rescan of the whole map. This is valid because qualities are
        //    always positive: a quality can only GROW, so the best quality
        //    never decreases. For each tuple touched, with `t` its new
        //    total:
        //        t > best quality so far -> the tops are replaced by
        //                                   { this tuple }, and the best
        //                                   quality becomes t;
        //        t == best quality       -> this tuple is ADDED to the tops
        //                                   (an exact tie; the qualities
        //                                   are compared with ==);
        //        t <  best quality       -> the tops do not change.
        //  * The BOOKKEEPING is merged too: the number of sources and the
        //    total of the sources' prediction counts of `other` are ADDED to
        //    those of this result, so avg_prediction_count() becomes the
        //    average over ALL the sources of both. The max prediction of THIS
        //    result is kept; the one of `other` is not looked at.
        //  * Self-merge (`r += r`) is allowed and means "double every
        //    quality": the implementation must read `other` from a copy (or
        //    otherwise guard against the aliasing), because it would
        //    otherwise modify the map it is iterating over.
        //
        // May throw std::bad_alloc, like any operation that allocates.
        result& operator+=(const result& other);

        // -----------------------------------------------------------------
        //  Queries
        // -----------------------------------------------------------------

        // Receives a prediction tuple (tagged constants, like the keys of
        // the map) and returns true when that tuple is currently one of the
        // TOPS, i.e. when it is in the result and its quality is equal to
        // the highest quality of the result. A tuple that is not in the
        // result, or is in it with a lower quality, gives false. An empty
        // result has no tops, so the answer is always false.
        bool is_top(const tuple& data) const;

        // The number of tops: how many distinct predictions share the
        // highest quality. 0 when the result is empty, otherwise at least
        // 1.
        std::size_t top_count() const noexcept;

        // The number of predictions: how many DISTINCT tuples the result
        // holds (the size of the map).
        std::size_t prediction_count() const noexcept;

        // -----------------------------------------------------------------
        //  JSON export
        // -----------------------------------------------------------------

        // Replaces the content of `out` by the JSON text of the
        // predictions, at most `max_count` of them.
        //
        // WHICH predictions: the `max_count` predictions with the HIGHEST
        // quality, written in DESCENDING order of quality. Predictions of
        // equal quality are written in ascending order of their tuple, so
        // the output is always the same for the same result (it does not
        // depend on insertion order). With `max_count` == 0 the list is
        // empty; with `max_count` >= prediction_count() every prediction
        // is written.
        //
        // THE FORMAT. Indentation is 4 SPACES per level (never a tab
        // character). Each prediction occupies ONE line, with its score
        // and its tuple on that same line. There is no trailing newline
        // after the closing brace. Example:
        //
        //  {
        //      "goal_fnv1a": 1234567890123456789,
        //      "predictions": [
        //          {"score": 0.75, "tuple": [1, 5, 2]},
        //          {"score": 0.5, "tuple": [3, 1, 2]}
        //      ]
        //  }
        //
        // and for a result with nothing to write:
        //
        //  {
        //      "goal_fnv1a": 1234567890123456789,
        //      "predictions": []
        //  }
        //
        //  * "goal_fnv1a" : goal_hash() as an unsigned 64-bit DECIMAL
        //    integer (a plain JSON number, not a string; note that some
        //    JSON readers, e.g. JavaScript, cannot hold integers above
        //    2^53 exactly: read it with a 64-bit-aware parser).
        //  * "score"      : the quality, a positive real number, written
        //    with the SHORTEST decimal text that reads back as exactly the
        //    same double (std::to_chars style, no precision is lost).
        //  * "tuple"      : the arguments of the goal predicate as plain
        //    unsigned integers. The CONSTANT FLAG (bit 30) of every value
        //    is STRIPPED first: the value stored as (constant_flag | 5) is
        //    written as 5.
        //  * Every tuple of the output has the SAME length (the arity of
        //    the goal predicate). No whitespace is added inside the
        //    brackets other than the single space after each comma.
        //
        // RETURN VALUE. true when the text was produced. false when the
        // result cannot be written as valid JSON of that shape; in that
        // case `out` is left EMPTY. This happens when
        //   - two selected tuples have different lengths (inconsistent
        //     arity), or a tuple is empty;
        //   - a value of a selected tuple is not a tagged constant (bit 30
        //     clear or bit 31 set), so the flag cannot be stripped
        //     meaningfully;
        //   - a selected quality is not a finite positive number.
        // A result produced by a correct thinker never triggers any of
        // these; the checks protect against results that were built or
        // merged by hand from inconsistent data.
        //
        // May throw std::bad_alloc, like any operation that allocates.
        bool to_json(std::string& out, std::size_t max_count) const;

    private:
        // The thinker fills the result directly (see think()); it is the
        // only class that needs to add a prediction without going through
        // another result. `friend` gives the enclosing class access to this
        // private section; nothing else gets it.
        friend class clause::thinker;

        // Adds `quality` to the prediction `key` (inserting the prediction
        // when it is new) and updates the tops exactly as described for
        // operator+=. This is the ONE place that implements the
        // top-tracking rule; operator+= calls it once per entry of `other`
        // and think() calls it once per prediction found.
        // Precondition: `quality` > 0.
        void add_(const tuple& key, double quality);

        // The FNV-1a hash of the goal predicate. Set by the constructor,
        // returned by goal_hash(), compared by operator+=. (Not const, so
        // that results stay assignable and can live in std::vector etc.)
        std::uint64_t goal_hash_;

        // The predictions: tuple -> accumulated quality (always > 0).
        std::map<tuple, double> predictions_;

        // The tops: COPIES of the keys of the predictions whose quality
        // equals top_quality_. Copies (not iterators or pointers into
        // predictions_) are used on purpose: when a result is copied, the
        // copy must not hold iterators that point into the ORIGINAL map.
        // The set is small (usually a handful of ties), so the copies are
        // cheap.
        std::set<tuple> tops_;

        // The highest quality in predictions_ (the quality shared by every
        // tuple in tops_). 0.0 while the result is empty.
        double top_quality_ = 0.0;

        // The MAX PREDICTION hyperparameter, recorded by the constructor and
        // returned by max_prediction(). Never enforced here.
        std::size_t max_prediction_;

        // Bookkeeping for avg_prediction_count(): how many sources
        // (outputs of think()) were merged in, and the sum of their
        // prediction counts. think() records itself as ONE source with its
        // own prediction count when it finishes (it can write these because
        // it is a friend); operator+= adds the two numbers of `other`;
        // clear() resets both to 0.
        std::size_t source_count_ = 0;
        std::size_t source_prediction_total_ = 0;
    };

    // The output of a thinker is a result. (Declared here, after `result`,
    // because the alias needs the complete name; see `input` above.)
    using output = result;

    // ---------------------------------------------------------------------
    //  Construction
    // ---------------------------------------------------------------------

    // Makes a thinker for `c`. The thinker does NOT copy the clause: it
    // keeps a CONST REFERENCE to it, so `c` must stay alive, and must not
    // be modified, for as long as this thinker is used. (A clause is
    // immutable after construction, so "not modified" is automatic; only
    // the lifetime needs care.)
    //
    // The constructor also reads the clause's GOAL HASH (the FNV-1a hash of
    // the predicate the clause is a rule for) and stores it in the
    // thinker's own member `goal_hash_`. That member initializes every
    // result think() returns, so a result always carries the goal it was
    // computed for. The hash comes from the clause itself (there is nothing
    // to pass), so it can never disagree with the clause. For an INVALID
    // clause (failed construction) the clause's goal hash is 0, and so is
    // the thinker's.
    //
    // `explicit` so a clause is never silently converted to a thinker.
    explicit thinker(const clause& c) noexcept;

    // A thinker built from a TEMPORARY clause would keep a reference to an
    // object that is destroyed at the end of the statement, i.e. a dangling
    // reference. This overload accepts temporaries only to DELETE them, so
    // the mistake `thinker t(clause(...));` does not compile.
    thinker(const clause&&) = delete;

    // Copying a thinker is fine (the copy refers to the same clause).
    // Assigning one is not possible, because a reference member cannot be
    // re-seated; the compiler removes the assignment operators by itself, so
    // nothing needs to be declared. (The thinker holds no other state: the
    // max prediction is a parameter of think(), not a member.)
    thinker(const thinker&) = default;

    // ---------------------------------------------------------------------
    //  Thinking
    // ---------------------------------------------------------------------

    // Predicts with NO constraints. Equivalent to
    //          think(state, std::set<substitution>{}, max_prediction);
    // (it simply calls the function below with an empty set).
    //
    // `max_prediction`: the MAX PREDICTION for this call, see the function
    // below. Default 50.
    //
    // About the second argument: write `think(s, 5)` for a limit, or pass a
    // typed set (`think(s, std::set<substitution>{})`) for constraints. The
    // call `think(s, {})` is ILLEGAL (it does not compile), see the deleted
    // overload right below.
    output think(const input& state,
                 std::size_t max_prediction = default_max_prediction) const;

    // DELETED ON PURPOSE: this overload is never meant to be called. It
    // exists only to make `think(state, {})` a COMPILE ERROR ("use of
    // deleted function").
    //
    // The problem it removes: an empty brace list `{}` can initialize
    // either a number or a std::set. For a number it is a plain conversion
    // to 0, for a set it goes through a constructor, and C++ prefers the
    // plain one. So without this line, `think(s, {})`, which looks like "no
    // constraints", would silently pick the max_prediction overload with the
    // value 0.
    //
    // How it works: C++ ranks a braced list that can initialize a
    // std::initializer_list parameter BETTER than one that cannot (rule
    // [over.ics.rank]). An empty `{}` can initialize
    // std::initializer_list<std::nullptr_t>, so this deleted overload wins
    // and the compiler stops with a clear message. The element type
    // nullptr_t is chosen so that nothing else is caught by accident:
    // `think(s, {20})`, `think(s, {some_substitution})` and the like do not
    // convert to it and keep working.
    //
    // The three-argument form is NOT affected: `think(s, {}, 20)` is fine
    // and means "no constraints, limit 20", because only the set overload
    // takes three arguments.
    output think(const input& state,
                 std::initializer_list<std::nullptr_t>) const = delete;

    // Predicts with CONSTRAINTS on the values of the variables.
    //
    // PARAMETERS
    //   state          : the facts to match the clause against.
    //   constraints    : alternative substitutions restricting the values of
    //                    the variables (step 4 below). An empty set imposes
    //                    nothing.
    //   max_prediction : the MAX PREDICTION: the maximum number of DISTINCT
    //                    goal tuples this call may generate FOR THIS CLAUSE
    //                    (step 7 below). Default 50. It must be GREATER THAN
    //                    0; with 0 the function throws std::invalid_argument
    //                    BEFORE doing anything else. The value is recorded in
    //                    the returned result (result::max_prediction()).
    //
    // THE ALGORITHM (what the implementation must do):
    //
    //  1. SPLIT THE ATOMS. The goal atom is the atom of the clause whose
    //     predicate type equals the clause's goal hash (the clause
    //     guarantees there is exactly one). All other atoms are the BODY.
    //
    //  2. EARLY EXITS. The function returns an EMPTY result (that is
    //     result(goal_hash_, max_prediction), with no predictions) in these
    //     cases:
    //       - the clause is INVALID (empty / failed construction): its goal
    //         hash is 0 (see the constructor), so the result is
    //         result(0, max_prediction);
    //       - some variable of the GOAL atom does not occur in any BODY
    //         atom. Such a variable can never be given a value from the
    //         state, so no goal tuple can be fully grounded; the clause is
    //         SKIPPED. (Constraints do not rescue it: constraints only
    //         RESTRICT values that the body already produced; they never
    //         create values.) Note that this also covers a clause that has
    //         no body at all.
    //
    //  3. MATCH THE BODY AGAINST THE STATE. A BINDING of the clause is an
    //     assignment of a constant to every variable of the BODY atoms.
    //     It is a MATCH when, after replacing the variables by their
    //     constants, EVERY body atom is a fact of `state` (the same
    //     predicate hash, the same arity, the same constants in every
    //     position). A variable that occurs several times, in one atom or
    //     in several, must receive the SAME constant everywhere. Two
    //     DIFFERENT variables may receive the same constant, unless the
    //     clause says otherwise in step 5. (The state's position_index is
    //     the tool to find the candidates for an atom quickly.)
    //
    //  4. APPLY THE CONSTRAINTS. `constraints` is a set of ALTERNATIVE
    //     substitutions. A match is ACCEPTED when
    //       - `constraints` is empty (nothing is imposed), or
    //       - for AT LEAST ONE substitution S in `constraints`, every
    //         binding (v : c) of S whose variable v occurs in the clause
    //         agrees with the match, i.e. the match gives v exactly the
    //         constant c.
    //     So the substitutions are alternatives (a logical OR) and the
    //     bindings inside one substitution all have to hold (a logical
    //     AND). Example: {{x:1, y:2}, {y:3, z:1}} accepts a match with
    //     (x=1, y=2) or a match with (y=3, z=1), and rejects, for
    //     instance, (x=1, y=3, z=7).
    //     Bindings whose variable does not occur in the clause are IGNORED
    //     (they restrict nothing). Consequently a substitution that has no
    //     binding about this clause at all (an empty one, or one made only
    //     of foreign variables) accepts every match.
    //     The variables to use are those that appear INSIDE THE CLAUSE,
    //     that is, after the clause's own equality substitution: a variable
    //     that the clause merged into another one no longer exists in it.
    //     The constraints can be tested while matching (to prune early) or
    //     afterwards; the result is the same.
    //
    //  5. APPLY THE CLAUSE'S INEQUALITIES. For every inequality pair
    //     (x != y) of the clause the match must give x and y DIFFERENT
    //     constants. A match that violates one is rejected.
    //
    //  6. BUILD THE PREDICTION. For an accepted match, the goal atom's
    //     arguments are replaced by the match's constants, giving a
    //     tuple (tagged constants, in the order of the goal atom). The
    //     tuple is added to the result with the clause's QUALITY. If the
    //     same tuple is produced again by another match, it is NOT added
    //     again: a distinct tuple counts once, with the clause's quality,
    //     however many matches produce it.
    //
    //  7. RESPECT MAX PREDICTION. As soon as the result holds
    //     `max_prediction` distinct tuples, the enumeration STOPS and the
    //     partial result is returned (no error, no message). Which tuples
    //     are kept is decided by the enumeration order, which is
    //     deterministic: the same clause, state, constraints and
    //     max_prediction always give the same result. The limit is PER
    //     CLAUSE: it bounds what this one clause generates, not what a
    //     later merge of several results may hold.
    //
    //  8. RECORD THE SOURCE. Before returning, the result is marked as
    //     coming from ONE source whose prediction count is the number of
    //     predictions it holds (also when it is empty, so a clause that
    //     predicted nothing still counts in an average). This is what
    //     result::avg_prediction_count() is computed from.
    //
    // THE RESULT is result(goal_hash_, max_prediction) filled as described
    // above, i.e. a result for the clause's goal hash (the member set by the
    // constructor), with the given max prediction and one source. It is a
    // fresh object each call; the thinker keeps no state between calls, so
    // think() is const and may be called repeatedly (and, as long as the
    // clause and the state are not modified meanwhile, from several
    // threads).
    //
    // May throw std::invalid_argument (max_prediction == 0) and
    // std::bad_alloc, like any operation that allocates.
    output think(const input& state,
                 const std::set<substitution>& constraints,
                 std::size_t max_prediction = default_max_prediction) const;

private:
    // The clause this thinker predicts with. A REFERENCE, not a copy (see
    // the constructor). Its private members (args_, goal_hash_,
    // quality_, the inequalities, ...) are readable from this class
    // because thinker is nested in clause.
    const clause& clause_;

    // The goal hash of `clause_`, copied from it by the constructor (0 for
    // an invalid clause). It is the first argument of every result that
    // think() creates, so results are initialized from the thinker, not
    // from a literal. Declared after `clause_` because the constructor
    // initializes the members in declaration order and reads the hash from
    // the clause.
    std::uint64_t goal_hash_;
};

} // namespace equinox

#endif // EQUINOX_THINKER_CLAUSE_HPP
