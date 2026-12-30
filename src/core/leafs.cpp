// =========================================================================
// leafs.cpp   (CORE MODEL: equinox::leafs)
// =========================================================================
//
// Implements the compact leaf-record container declared in <leafs.hpp>.
// The model stores the common goal-concept vector once, then stores every
// leaf as one score and one derived-concept binding per goal position.
//
// The serialized form is deliberately simple and native-endian:
//
//     magic | arity | goal concept keys | leaf count | scores | bindings
//
// This is a model record, not a portable interchange format. The enclosing
// tree record is responsible for its own platform/endianness identification.
// This file still validates all sizes and score values it reads, since the
// stream contents are untrusted until the record has been fully decoded.
// =========================================================================

#include <algorithm>   // std::min
#include <array>       // std::array
#include <cmath>       // std::isfinite
#include <cstddef>     // std::size_t
#include <cstdint>     // fixed-width serialized fields
#include <istream>     // std::istream
#include <limits>      // std::numeric_limits
#include <ostream>     // std::ostream
#include <utility>     // std::move
#include <vector>      // std::vector

#include <leafs.hpp>   // equinox::leafs declaration

namespace equinox {

namespace {

// The serialized magic is exactly 13 bytes; the string's terminating NUL is
// not written to the file.
constexpr char kMagic[] = "EQUINOX-LEAFS";
constexpr std::size_t kMagicSize = sizeof(kMagic) - 1;

// A leaf index is a uint32. It can name 2^32 different leaves, numbered
// from zero through UINT32_MAX, so exactly 2^32 records are representable.
constexpr std::uint64_t kMaximumLeafCount = std::uint64_t{1} << 32;

// Serialize or deserialize one contiguous array in bounded byte chunks.
// The scalar representations are copied as stored in memory because this
// model format explicitly uses native byte order and native double layout.
// Multiplication is checked before forming a byte count, so malformed vector
// sizes cannot wrap the transfer length.
template <class T>
bool write_values(std::ostream& out, const std::vector<T>& values) {
    if (values.size() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return false;
    }

    const std::size_t total_bytes = values.size() * sizeof(T);
    constexpr std::size_t kChunkSize = 64 * 1024;
    std::size_t offset = 0;
    while (offset < total_bytes) {
        const std::size_t chunk = std::min(kChunkSize, total_bytes - offset);
        const char* data = reinterpret_cast<const char*>(values.data()) + offset;
        out.write(data, static_cast<std::streamsize>(chunk));
        if (!out) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

template <class T>
bool read_values(std::istream& in, std::vector<T>& values) {
    if (values.size() > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
        return false;
    }

    const std::size_t total_bytes = values.size() * sizeof(T);
    constexpr std::size_t kChunkSize = 64 * 1024;
    std::size_t offset = 0;
    while (offset < total_bytes) {
        const std::size_t chunk = std::min(kChunkSize, total_bytes - offset);
        char* data = reinterpret_cast<char*>(values.data()) + offset;
        in.read(data, static_cast<std::streamsize>(chunk));
        if (!in) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

// Write/read one fixed-size scalar in the record's native byte order. These
// helpers are intentionally thin: the caller checks the stream state and
// the public method catches exceptions from exception-enabled streams.
template <class T>
bool write_scalar(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value),
              static_cast<std::streamsize>(sizeof(T)));
    return static_cast<bool>(out);
}

template <class T>
bool read_scalar(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value),
            static_cast<std::streamsize>(sizeof(T)));
    return static_cast<bool>(in);
}

} // namespace

// --------------------------------------------------------------------------
// Construct an empty leaf model for the supplied goal concepts
// --------------------------------------------------------------------------
//
// The goal concepts define the arity and remain shared by every leaf. Moving
// the caller's vector avoids a second allocation and leaves the new model
// ready for add_() to append leaf payloads.
leafs::leafs(goal_concept_vector goal_concepts)
    : goal_concepts_(std::move(goal_concepts)) {}

// A model with no score records has no leaf records. Arity alone does not
// make the object nonempty: a freshly constructed learner destination knows
// its goal concepts before it has added any terminal leaves.
bool leafs::empty() const noexcept {
    return scores_.empty();
}

// --------------------------------------------------------------------------
// Append one fully prepared leaf
// --------------------------------------------------------------------------
//
// `add_()` is private and callable only by the learner leaf helper. Its
// contract says the binding vector has exactly the model arity and its score
// is valid. Reserve both arrays before changing either logical size. If an
// allocation is needed and fails, the leaf model remains logically unchanged;
// after both reserves succeed, copying uint16_t entries and appending a
// double cannot allocate and completes the paired append.
void leafs::add_(const binding_vector& bindings, double score) {
    // Caller-owned validation guarantees one binding for each goal position.
    // Reserve can throw, so do both potentially allocating operations before
    // inserting data into either vector.
    bindings_.reserve(bindings_.size() + bindings.size());
    scores_.reserve(scores_.size() + 1);

    // With capacity in place, these simple value insertions form one logical
    // record: the binding segment and score at the same leaf index.
    bindings_.insert(bindings_.end(), bindings.begin(), bindings.end());
    scores_.push_back(score);
}

// --------------------------------------------------------------------------
// Write one complete EQUINOX-LEAFS record
// --------------------------------------------------------------------------
//
// The serialized arrays are written in this order:
//
//   magic, arity, goal concept keys, leaf count, leaf scores, bindings
//
// All integer fields and double values are written in native byte order.
// Before writing, check the private arrays still satisfy the layout invariant
// `bindings.size() == leaf_count * arity`; this prevents emitting a record
// whose flat segments cannot be parsed consistently. The method catches all
// exceptions and reports stream failure with false, as declared in the API.
bool leafs::write(std::ostream& out) const {
    try {
        const std::uint64_t arity =
            static_cast<std::uint64_t>(goal_concepts_.size());
        const std::uint64_t count = static_cast<std::uint64_t>(scores_.size());

        // A leaf index is 32-bit. `count == 2^32` is still valid because its
        // final index is 2^32 - 1; larger counts cannot be named by a node.
        if (static_cast<std::uint64_t>(scores_.size()) > kMaximumLeafCount ||
            scores_.size() > std::numeric_limits<std::size_t>::max() /
                                 (goal_concepts_.empty() ? 1 : goal_concepts_.size())) {
            return false;
        }

        const std::size_t expected_bindings =
            scores_.size() * goal_concepts_.size();
        if (bindings_.size() != expected_bindings) {
            return false;
        }

        // Emit the fixed magic, then its arity. Every subsequent dynamic
        // array is length-delimited by one of these scalar counts.
        out.write(kMagic, static_cast<std::streamsize>(kMagicSize));
        if (!out || !write_scalar(out, arity) ||
            !write_values(out, goal_concepts_)) {
            return false;
        }

        if (!write_scalar(out, count) || !write_values(out, scores_) ||
            !write_values(out, bindings_)) {
            return false;
        }

        return static_cast<bool>(out);
    } catch (...) {
        // Keep serialization a bool-returning API even if the stream has an
        // exception mask or the standard library throws while writing.
        return false;
    }
}

// --------------------------------------------------------------------------
// Read one complete record transactionally
// --------------------------------------------------------------------------
//
// Every field is decoded into local temporary storage. The current leaf
// model is replaced only after the magic, all counts, every array entry, and
// every score have passed validation. Any short read, invalid count, invalid
// score, allocation failure, or stream exception returns false while leaving
// all three current member vectors untouched.
bool leafs::read(std::istream& in) {
    try {
        // First confirm the exact 13-byte record tag. A truncated or wrong
        // tag is rejected before any length is interpreted.
        std::array<char, kMagicSize> read_magic{};
        in.read(read_magic.data(), static_cast<std::streamsize>(kMagicSize));
        if (!in || read_magic != std::array<char, kMagicSize>{
                       'E','Q','U','I','N','O','X','-','L','E','A','F','S'}) {
            return false;
        }

        // Read the arity before allocating the goal-concept table. A uint64
        // on disk can be larger than size_t or a vector's max_size, so both
        // conditions are checked before resize().
        std::uint64_t arity_wire = 0;
        if (!read_scalar(in, arity_wire) ||
            arity_wire > static_cast<std::uint64_t>(
                             std::numeric_limits<std::size_t>::max())) {
            return false;
        }

        goal_concept_vector incoming_goal_concepts;
        const std::size_t arity = static_cast<std::size_t>(arity_wire);
        if (arity > incoming_goal_concepts.max_size()) {
            return false;
        }
        incoming_goal_concepts.resize(arity);
        if (!read_values(in, incoming_goal_concepts)) {
            return false;
        }

        // The count is limited by the 32-bit index stored in each valid leaf
        // node. Exactly 2^32 leaf records are representable, indexed 0 through
        // UINT32_MAX. It must also fit the host's size_t before allocation.
        std::uint64_t count_wire = 0;
        if (!read_scalar(in, count_wire) ||
            count_wire > kMaximumLeafCount ||
            count_wire > static_cast<std::uint64_t>(
                             std::numeric_limits<std::size_t>::max())) {
            return false;
        }

        // Validate the flat binding count before allocating the scores or
        // bindings arrays. Even though each separate wire count may fit,
        // their product could overflow either the wire arithmetic or the
        // host's size type.
        if (arity_wire != 0 &&
            count_wire > std::numeric_limits<std::uint64_t>::max() / arity_wire) {
            return false;
        }
        const std::uint64_t binding_count_wire = count_wire * arity_wire;
        if (binding_count_wire > static_cast<std::uint64_t>(
                                     std::numeric_limits<std::size_t>::max())) {
            return false;
        }
        const std::size_t binding_count =
            static_cast<std::size_t>(binding_count_wire);

        const std::size_t count = static_cast<std::size_t>(count_wire);
        std::vector<double> incoming_scores;
        if (count > incoming_scores.max_size()) {
            return false;
        }
        incoming_scores.resize(count);
        if (!read_values(in, incoming_scores)) {
            return false;
        }

        // This is the exact expected flat-array size, established above
        // before the large arrays were allocated.
        binding_vector incoming_bindings;
        if (binding_count > incoming_bindings.max_size()) {
            return false;
        }
        incoming_bindings.resize(binding_count);
        if (!read_values(in, incoming_bindings)) {
            return false;
        }

        // Scores are the only payload values with semantic constraints. This
        // comparison rejects zero, negatives, infinities, and NaN; positive
        // finite values through one are retained exactly as serialized.
        for (const double score : incoming_scores) {
            if (!std::isfinite(score) || score <= 0.0 || score > 1.0) {
                return false;
            }
        }

        // Every validation and exact read has succeeded. Move the complete
        // record into place together; no partially decoded vector was ever
        // visible through this object.
        goal_concepts_ = std::move(incoming_goal_concepts);
        scores_ = std::move(incoming_scores);
        bindings_ = std::move(incoming_bindings);
        return true;
    } catch (...) {
        // Covers bad_alloc, length_error, and exceptions from streams with
        // enabled exception masks. The member vectors are still unchanged
        // because commit is the final block above.
        return false;
    }
}

} // namespace equinox
