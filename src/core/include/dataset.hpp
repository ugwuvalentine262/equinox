// ============================================================================
//  dataset.hpp
// ============================================================================
//
//  Declares equinox::dataset, a collection of labelled training examples.
//
//  What a dataset is
//  -----------------
//  A dataset describes ONE learning problem: "given a state, predict the
//  goal tuple". The problem is identified by a goal id and a goal arity that
//  are shared by the whole dataset, and it is made of one or more samples.
//  Each sample holds
//
//      * a logical state (an equinox::state),
//      * the goal tuple that holds for that state (a list of constants), and
//      * a certainty in the interval (0, 1] saying how much that example is
//        to be trusted.
//
//  JSON format
//  -----------
//  A dataset document is one JSON object:
//
//      {
//          "goal": { "id": 7, "arity": 2 },
//          "samples": [
//              {
//                  "state":     { "concepts": [[10, 1], [10, 2]],
//                                 "roles":    [[30, 1, 2]] },
//                  "goal":      [1, 2],
//                  "certainty": 0.95
//              },
//              ...
//          ]
//      }
//
//    "goal"      an object with two required members:
//                  "id"     an unsigned integer, 0 ... 0xffffffff.  It is
//                           only a label for the learning problem.  It has
//                           NOTHING to do with the predicates used inside
//                           the states: it may equal one of them or none.
//                  "arity"  an unsigned integer, 1 ... 0xffffffff.  There is
//                           no upper limit other than the 32-bit range.
//    "samples"   an array with AT LEAST ONE entry.  Every entry is an object
//                with three required members:
//                  "state"      a state object, exactly as described in
//                               state.hpp.  Validation of its contents is
//                               left entirely to equinox::state.
//                  "goal"       an array of EXACTLY `arity` unsigned integers,
//                               each in 0 ... 0xffffffff (any constant).
//                               The array is kept exactly as written:
//                               it is NOT sorted, repeated terms are allowed
//                               and the order is meaningful.  Every term must
//                               be a constant that the sample's own state
//                               defines (see the rules below).
//                  "certainty"  a JSON floating-point number c with
//                               0 < c <= 1.  An integer literal such as 1 is
//                               rejected on purpose; write 1.0.
//
//  Rules checked on load (a violation makes the construction fail)
//  ----------------------------------------------------------------
//    1. The document is a JSON object with the members "goal" and
//       "samples".  Any OTHER member, at any level of the wrapper objects
//       described here, is silently ignored (and, being ignored, may even
//       be repeated; see rule 9).
//    2. "goal" is an object; "goal.id" is an unsigned integer that fits in
//       32 bits; "goal.arity" is an unsigned integer in 1 ... 0xffffffff.
//    3. "samples" is a non-empty array of objects, each with a "state"
//       object, a "goal" array and a floating-point "certainty".
//    4. Every state is valid according to equinox::state (a state that
//       fails to load is an empty state, and an empty state is rejected).
//    5. Every sample goal has exactly `arity` elements, each an unsigned
//       integer no larger than 0xffffffff.
//    6. Every goal term occurs among the constants of the sample's state.
//       Because a valid state requires every constant of its roles to occur
//       in its concepts, "the constants of the state" are exactly the
//       constants that appear in at least one concept fact, so the test only
//       has to look at the concept vectors.
//    7. The certainty is finite and lies in (0, 1].
//    8. A predicate is of ONE kind throughout the dataset: if it is a
//       concept predicate in one sample it cannot be a role predicate in
//       another sample, and vice versa.  (Inside one state this is already
//       guaranteed by equinox::state.)  Concept predicates always have one
//       argument and role predicates always have two, so keeping the kind
//       consistent also keeps the arity consistent.
//    9. No key that the loader reads may appear twice in the same object:
//       "goal" and "samples" in the root, "id" and "arity" in the goal
//       object, "state", "goal" and "certainty" in a sample, and "concepts"
//       and "roles" in a sample's state.  nlohmann::json would silently keep
//       only the last value of a repeated key, so the check is made while
//       the text is being parsed (parse_without_duplicate_keys in
//       dataset.cpp).  A repeated key in any other place is not checked,
//       because the loader never reads it.
//
//  How goal terms are stored
//  -------------------------
//  Goal terms are stored EXACTLY as written in the JSON, the same way states
//  store their constants, so a goal term can be compared directly with the
//  constants of the sample's state. There are no tag bits and no variables:
//  every goal term is a constant. Generalisation is handled by a separate
//  mechanism, not by the dataset.
//
//  Error handling policy
//  ---------------------
//  Identical to equinox::state: the stream constructor catches everything
//  that can go wrong, clears the object, writes the reason to std::clog and
//  returns normally.  Test the result with `if (my_dataset)`.
//
//  This header contains the declarations and the small read-only container
//  API.  Parsing and validation are implemented in dataset.cpp.
//
// ============================================================================

#ifndef EQUINOX_DATASET_HPP
#define EQUINOX_DATASET_HPP

#include <cstddef>   // std::size_t
#include <cstdint>   // std::uint32_t
#include <istream>   // std::istream (a constructor parameter type)
#include <stdexcept> // std::runtime_error (base of validation_error)
#include <string>    // std::string
#include <vector>    // std::vector

#include <state.hpp>

namespace equinox {

class dataset {
public:
    // ---------------------------------------------------------------
    // Basic type aliases
    // ---------------------------------------------------------------

    // Type of the goal id: any 32-bit unsigned number, stored as written.
    using goal_id_type = std::uint32_t;

    // Type of the goal arity: any 32-bit unsigned number greater than zero.
    using goal_arity_type = std::uint32_t;

    // Type of one goal term: a constant, stored exactly as written.  It is
    // the same type the states use for their constants.
    using term_type = state::arg_type;

    // A goal tuple, in exactly the order written in the JSON.  It is
    // deliberately a plain vector and not a set: it is NOT sorted, it may
    // contain the same term several times, and the position of a term is
    // meaningful.  Its size is always goal_arity() for a loaded dataset.
    using goal_vector = std::vector<term_type>;

    // ---------------------------------------------------------------
    // One training example
    // ---------------------------------------------------------------

    // The parser guarantees that every sample reachable through a dataset
    // has a valid (non-empty) state, a goal of exactly goal_arity()
    // constants that all occur in that state, and a finite certainty in
    // (0, 1].
    struct sample {
        // The parsed and validated logical state of this example.  The
        // member is called `state`, so inside this struct the TYPE has to be
        // spelled equinox::state.
        equinox::state state;

        // The goal tuple of this example: constants as written, unsorted,
        // possibly with repeats, exactly as they appear in the JSON.
        goal_vector goal;

        // How much this example is trusted: strictly greater than zero and
        // no greater than one for every sample produced by dataset parsing.
        double certainty = 0.0;
    };

    using const_iterator = std::vector<sample>::const_iterator;

    // ---------------------------------------------------------------
    // The exception used for every rule violation
    // ---------------------------------------------------------------

    // Thrown INSIDE the constructor for every rule violation (malformed
    // wrapper, bad goal, bad certainty, an invalid state, a kind conflict,
    // ...) and caught again there: the constructor then clears the dataset
    // and logs what() to std::clog.  It is public so the type can be named,
    // but code using the dataset will normally never see one.
    struct validation_error : public std::runtime_error {
        // Inherit the constructors of std::runtime_error, so
        // validation_error("message") works with a string or a C string.
        using std::runtime_error::runtime_error;
    };

    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    // Creates an empty (invalid) dataset.  Useful as the destination of a
    // later assignment from a loaded dataset, and it is what a failed parse
    // leaves behind.
    dataset() = default;

    // Reads one complete dataset JSON document from `in`, parses it and
    // validates it against every rule listed at the top of this file.  Any
    // parse, allocation, stream or validation failure is caught inside the
    // constructor: the object is cleared, the reason is written to std::clog
    // and the constructor returns normally, so no exception ever reaches the
    // caller.  A stream that is already in a failed state (failbit/badbit)
    // makes the construction fail.
    explicit dataset(std::istream& in);

    dataset(const dataset&) = default;
    dataset& operator=(const dataset&) = default;
    dataset(dataset&&) = default;
    dataset& operator=(dataset&&) = default;
    ~dataset() = default;

    // ---------------------------------------------------------------
    // Read-only interface
    // ---------------------------------------------------------------

    // True exactly when the dataset holds at least one sample.  The parser
    // rejects an empty "samples" array, so every successfully constructed
    // dataset converts to true, and a default-constructed or failed one
    // converts to false.  `explicit` means it works in `if (ds)` but does not
    // silently turn a dataset into an integer in arithmetic.
    explicit operator bool() const noexcept { return !samples_.empty(); }

    // The goal id from the JSON document.  It is zero for a default-
    // constructed or failed dataset, but zero is also a legal id, so use
    // operator bool() to tell whether the dataset is valid.
    goal_id_type goal_id() const noexcept { return goal_id_; }

    // The goal arity from the JSON document: the length of every sample's
    // goal.  It is zero for a default-constructed or failed dataset (a loaded
    // dataset always has an arity of at least one).
    goal_arity_type goal_arity() const noexcept { return goal_arity_; }

    // Number of samples stored.
    std::size_t size() const noexcept { return samples_.size(); }

    // Bounds-checked sample access: an out-of-range index throws
    // std::out_of_range (std::vector::at) rather than being undefined
    // behaviour.  Only a const overload exists: a caller could otherwise
    // replace a goal by one of the wrong length or a certainty outside
    // (0, 1] and silently break the invariants checked at construction.
    const sample& operator[](std::size_t index) const {
        return samples_.at(index);
    }

    // Const iteration over the samples in exactly the order in which they
    // appear in the JSON array.
    const_iterator begin() const noexcept { return samples_.begin(); }
    const_iterator end() const noexcept { return samples_.end(); }

private:
    // Validates `document` (the parsed JSON root) and fills the members.  May
    // throw; the public constructor catches everything.  Implemented in
    // dataset.cpp.
    void load_(const nlohmann::json& document);

    // Drops everything (used when construction fails).
    void clear_() noexcept {
        samples_.clear();
        goal_id_ = 0;
        goal_arity_ = 0;
    }

    // The goal id of the learning problem.
    goal_id_type goal_id_ = 0;

    // The length of every sample's goal tuple; at least 1 once loaded.
    goal_arity_type goal_arity_ = 0;

    // The samples, in the order of the JSON array.
    std::vector<sample> samples_;
};

} // namespace equinox

#endif // EQUINOX_DATASET_HPP
