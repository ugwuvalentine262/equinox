// ============================================================================
//  dataset.hpp
// ============================================================================
//
//  Declares equinox::dataset, the collection of states used as a dataset.
//
//  A dataset document has the following JSON shape:
//
//      {
//          "goal_predicate": "predicate-name",
//          "samples": [
//              {
//                  "state": { ...state JSON... },
//                  "certainty": 0.95
//              }
//          ]
//      }
//
//  The goal predicate is kept as its state::fnv1a hash.  Each sample is loaded
//  as an equinox::state and the dataset verifies the relationships that cannot
//  be checked by one state in isolation:
//
//    * every sample has a state and a certainty in the interval (0, 1];
//    * the goal occurs exactly once in every sample state;
//    * a predicate hash has one consistent arity in every sample state in
//      which it appears.
//
//  This header contains declarations and the small, read-only container API.
//  Parsing and validation are implemented in dataset.cpp.
//
// ============================================================================

#ifndef EQUINOX_DATASET_HPP
#define EQUINOX_DATASET_HPP

#include <cstddef>   // std::size_t
#include <cstdint>   // std::uint64_t
#include <iosfwd>    // std::istream
#include <stdexcept> // std::runtime_error
#include <string>    // std::string
#include <vector>    // std::vector

#include <state.hpp>

namespace equinox {

class dataset {
public:
    // One training example contains both its logical state and the certainty
    // attached to that state. The parser guarantees that every publicly
    // visible sample has a non-empty state and a finite certainty in (0, 1].
    struct sample {
        // The parsed and validated logical state for this example.
        equinox::state state;

        // The example certainty, strictly greater than zero and no greater
        // than one for every sample produced by dataset parsing.
        double certainty = 0.0;
    };
    using hash_type = state::hash_type;
    using const_iterator = std::vector<sample>::const_iterator;

    // Reports malformed JSON, an invalid root shape, an invalid goal name,
    // an invalid sample state, a missing state/certainty, an invalid
    // certainty, a missing/repeated goal, or an arity conflict. The public
    // constructor catches this exception, clears the dataset, logs its
    // message, and returns a null/invalid dataset instead of propagating it.
    struct validation_error : public std::runtime_error {
        explicit validation_error(const std::string& message)
            : std::runtime_error(message) {}
    };

    // Creates an empty (invalid) dataset.  This is useful as a destination for
    // a later load through the stream constructor or as the failure result of
    // a failed parse.
    dataset() = default;

    // Parses and validates one complete dataset JSON document from `in`.
    // Any parse, allocation, stream, or validation failure is caught inside
    // the constructor.  The object is cleared immediately and the failure is
    // written to std::clog, so construction never leaks an exception to the
    // caller.
    explicit dataset(std::istream& in);

    dataset(const dataset&) = default;
    dataset& operator=(const dataset&) = default;
    dataset(dataset&&) = default;
    dataset& operator=(dataset&&) = default;
    ~dataset() = default;

    // A dataset is valid exactly when it contains at least one valid sample
    // record. An empty "samples" array is rejected during construction, so
    // every successfully constructed dataset is non-empty and converts to
    // true. An empty/invalid state or out-of-range certainty is rejected
    // before the record is stored.
    explicit operator bool() const noexcept { return !samples_.empty(); }

    // The hash of the goal predicate string from the JSON document.
    // It is zero for a default-constructed or failed dataset unless the valid
    // goal name itself hashes to zero (the sample vector remains authoritative
    // for validity).
    hash_type goal_hash() const noexcept { return goal_hash_; }

    // Number of samples currently stored.
    std::size_t size() const noexcept { return samples_.size(); }

    // Bounds-checked sample access. std::vector::at() deliberately remains
    // visible in the behavior: an out-of-range index throws std::out_of_range
    // rather than causing undefined behavior. The non-const overload preserves
    // the original container API; callers that need invariant-preserving
    // access should use a const dataset (or the const overload below).
    sample& operator[](std::size_t index) { return samples_.at(index); }
    const sample& operator[](std::size_t index) const {
        return samples_.at(index);
    }

    // Only const iteration is exposed, preventing callers from replacing a
    // state and silently bypassing the dataset-wide invariants checked during
    // construction.
    const_iterator begin() const noexcept { return samples_.begin(); }
    const_iterator end() const noexcept { return samples_.end(); }

private:
    // Clears every piece of dataset state.  Keeping this operation private
    // ensures that all externally created datasets go through the validation
    // policy above.
    void clear_() noexcept {
        samples_.clear();
        goal_hash_ = 0;
    }

    // The goal predicate's FNV-1a identity.  Names are not retained because
    // states themselves are keyed by predicate hash.
    hash_type goal_hash_ = 0;

    // Sample records in exactly the order in which they appeared in the JSON
    // array. Each record contains both its parsed state and certainty.
    std::vector<sample> samples_;
};

} // namespace equinox

#endif // EQUINOX_DATASET_HPP
