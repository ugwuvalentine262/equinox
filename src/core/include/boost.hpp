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
    // The boost-level record is a start marker, a count, the tree records and
    // an end marker:
    //
    //     19 bytes  "EQUINOX-BOOST-START"
    //     uint64_t  number of trees
    //     tree      tree record 0
    //     tree      tree record 1
    //     ...
    //     17 bytes  "EQUINOX-BOOST-END"
    //
    // The markers are raw ASCII bytes: no terminating '\0', no length prefix
    // and no padding.
    //
    // The count is written in the host's native representation.  There is no
    // boost-level endianness marker or format version by design: the tree
    // records already carry their own complete serialization envelope,
    // including their version and endianness marker.  Consequently the outer
    // layer supplies only sequence framing, while tree::read() and
    // tree::write() remain the authority for every tree's compatibility
    // and integrity checks.
    //
    // No boost-level SHA-256 digest is stored.  Adding one would duplicate
    // integrity coverage already provided independently by every tree and
    // would make the container responsible for details that belong to the
    // decision tree format.

    // IMPLEMENTING THIS IN boost.cpp
    //
    // Define the markers in boost.cpp, in an anonymous namespace, not in
    // this header:
    //
    //     constexpr char magic_start[] = "EQUINOX-BOOST-START";
    //     constexpr char magic_end[] = "EQUINOX-BOOST-END";
    //
    // Each array ends with a '\0' that is NOT serialized, so write and
    // compare exactly sizeof(...) - 1 bytes.

    // Writes the start marker, the decision tree count, every decision tree in
    // ensemble order and the end marker.  Invalid
    // decision trees cannot be serialized because decision tree::write() rejects them.
    // An empty ensemble is valid: it is written with a count of 0 and reads
    // back as an empty model.
    // The implementation first assembles the complete model in a temporary
    // binary stream, so a failure while building a later decision tree does not leave
    // a partial boost record in the caller's output stream.
    bool write(std::ostream&) const;

    // Reads one boost record, replacing the current ensemble only after both
    // markers, the count and every tree have been read successfully.  A
    // missing, truncated or different marker makes the read fail.  The stream
    // is left positioned immediately after the end marker; this permits
    // another serialized object to follow the model.  Bytes after that marker
    // are therefore not treated as boost-level trailing data.
    //
    // A failed read leaves the existing ensemble unchanged.  Individual
    // tree::read() calls perform their own validation and integrity checks;
    // this function additionally verifies that the declared count can safely
    // be represented by the host vector implementation before allocating.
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