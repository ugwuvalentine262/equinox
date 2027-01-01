// ============================================================================
//  boost.hpp
// ============================================================================
//
//  Declares equinox::boost, the model-level container for a boosted ensemble
//  of trees.
//
//  This type deliberately has a very small responsibility.  A tree owns
//  the representation and validation of one learned rule; boost owns only
//  the ordered collection of those rules and the framing needed to store
//  several tree records next to one another.  Learning and inference are
//  separate concerns: they belong to equinox::learner::boost and
//  equinox::thinker::boost, classes in the namespaces equinox::learner and
//  equinox::thinker.
//
//  Those two classes are friends of boost, so their implementations may
//  access ensemble_ directly.
//
// ============================================================================

#ifndef EQUINOX_BOOST_HPP
#define EQUINOX_BOOST_HPP

#include <cstdint>  // std::uint64_t
#include <iosfwd>   // std::istream, std::ostream
#include <vector>   // std::vector

#include <tree.hpp> // equinox::tree

namespace equinox {

namespace learner {
class boost; // the trainer, <learner/boost.hpp>
}

namespace thinker {
class boost; // the predictor
}

// ----------------------------------------------------------------------------
// boost
// ----------------------------------------------------------------------------
//
// A boost is an ensemble of decision trees. ...
class boost {
public:
    // The trees of the model, in training order.
    typedef std::vector<tree> ensemble;

    // ------------------------------------------------------------------------
    // Construction
    // ------------------------------------------------------------------------
    //
    // The default constructor creates an empty ensemble.  Empty is a useful
    // state for a model that is about to be populated by a learner or a model
    // that is about to receive a serialized representation through read().
    boost() = default;

    // The ensemble consists entirely of value types, so the compiler's
    // member-wise copy and move operations are exactly the desired semantics.
    boost(const boost&) = default;
    boost& operator=(const boost&) = default;
    boost(boost&&) = default;
    boost& operator=(boost&&) = default;

    ~boost() = default;

    // ------------------------------------------------------------------------
    // Boolean conversion
    // ------------------------------------------------------------------------
    //
    // False if and only if the ensemble is empty (holds no trees).
    explicit operator bool() const noexcept { return !ensemble_.empty(); }

    // ------------------------------------------------------------------------
    // Serialization
    // ------------------------------------------------------------------------
    //
    // A boost model is serialized as the direct concatenation of its tree
    // records, in ensemble order:
    //
    //     tree record 0 | tree record 1 | ... | tree record N-1 | EOF
    //
    // There is no boost-level start marker, tree count, or end marker. Each
    // tree record is self-delimiting and validates its own format version,
    // byte order, payload length, digest, and semantics. The boost reader
    // repeatedly calls tree::read() until it reaches clean EOF before any
    // bytes of another tree magic have been consumed. A failed read after
    // consuming any bytes is a malformed or truncated tree, including a
    // partial magic at the end, and fails the entire boost read.
    //
    // EOF is the only ensemble boundary: nothing may follow the last tree in
    // the same stream. Consequently a serialized boost model cannot be
    // followed by another object. The empty ensemble is represented by an
    // empty stream, and is valid.
    //
    // The boost layer has no outer digest or byte-order marker. Those checks
    // belong to each tree's complete record format; no second integrity
    // envelope is needed around the sequence.

    // WRITE assembles every tree record into a temporary binary stream before
    // copying the complete sequence to `out`. A bad tree therefore cannot
    // leave a partial model in the caller's stream; the destination stream
    // itself can still fail during the final copy. An empty ensemble writes
    // zero bytes and returns success.
    bool write(std::ostream&) const;

    // READ accumulates tree records into a temporary ensemble until clean EOF.
    // The current model is replaced only after that EOF boundary is confirmed.
    // If tree::read() returns false, success is possible only when it consumed
    // no tree-magic bytes, the stream is at EOF, and the stream is not bad.
    // If any magic bytes were consumed, the last tree was malformed/truncated;
    // if EOF was not reached, the stream failed unexpectedly. Both conditions
    // return false and preserve this model unchanged.
    //
    // The stream is consumed through EOF on success. This is intentional:
    // trailing bytes cannot be interpreted as a following object because EOF
    // terminates the boost serialization itself. An empty input stream loads
    // a valid empty ensemble.
    bool read(std::istream&);

private:
    // The only state owned by the model: trees in their serialized/training
    // order.  The learner and the thinker are friends, so they can access
    // this member directly without exposing mutable model internals through
    // a public accessor.
    friend class equinox::learner::boost;
    friend class equinox::thinker::boost;

    ensemble ensemble_;
};

} // namespace equinox

#endif // EQUINOX_BOOST_HPP
