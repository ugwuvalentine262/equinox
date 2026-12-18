// ============================================================================
//  boost.hpp
// ============================================================================
//
//  Declares equinox::boost, the model-level container for a boosted ensemble
//  of clauses.
//
//  This type deliberately has a very small responsibility.  A clause owns
//  the representation and validation of one learned rule; boost owns only
//  the ordered collection of those rules and the framing needed to store
//  several clause records next to one another.  Learning and inference are
//  separate concerns and are represented here only by forward declarations
//  of boost::learner and boost::thinker.
//
//  The nested types are declared before the private data member because their
//  implementations live in separate headers/source files.  As nested classes
//  of boost, they may access ensemble_ directly when those implementations
//  are eventually brought into this namespace.
//
// ============================================================================

#ifndef EQUINOX_BOOST_HPP
#define EQUINOX_BOOST_HPP

#include <cstdint>  // std::uint64_t
#include <iosfwd>   // std::istream, std::ostream
#include <vector>   // std::vector

#include <clause.hpp>

namespace equinox {

// ----------------------------------------------------------------------------
// boost
// ----------------------------------------------------------------------------
//
// A boost is an ordered sequence of clauses.  The order is significant: the
// learner/thinker pair may assign meaning to a clause's position, and even
// when the eventual scoring rule is commutative, preserving training order
// makes serialization a faithful representation of the model.
class boost {
public:
    // ------------------------------------------------------------------------
    // Algorithm-side nested types
    // ------------------------------------------------------------------------
    //
    // These declarations intentionally do not include or define the learner
    // and thinker.  Their implementations belong to their respective folders
    // and can be added later without making this model container depend on
    // either algorithm.
    class learner;
    class thinker;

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
    // Serialization
    // ------------------------------------------------------------------------
    //
    // The boost-level record is intentionally only a count followed by clause
    // records:
    //
    //     uint64_t  number of clauses
    //     clause    clause record 0
    //     clause    clause record 1
    //     ...
    //
    // The count is written in the host's native representation.  There is no
    // boost-level endianness marker or format version by design: the clause
    // records already carry their own complete serialization envelope,
    // including their version and endianness marker.  Consequently the outer
    // layer supplies only sequence framing, while clause::read() and
    // clause::write() remain the authority for every clause's compatibility
    // and integrity checks.
    //
    // No boost-level SHA-256 digest is stored.  Adding one would duplicate
    // integrity coverage already provided independently by every clause and
    // would make the container responsible for details that belong to the
    // clause format.

    // Writes the clause count and every clause in ensemble order.  Invalid
    // clauses cannot be serialized because clause::write() rejects them.
    // The implementation first assembles the complete model in a temporary
    // binary stream, so a failure while building a later clause does not leave
    // a partial boost record in the caller's output stream.
    bool write(std::ostream&) const;

    // Reads one boost record, replacing the current ensemble only after the
    // count and every clause have been read successfully.  The stream is left
    // positioned immediately after the last clause; this permits another
    // serialized object to follow the model.  Bytes after that last clause
    // are therefore not treated as boost-level trailing data.
    //
    // A failed read leaves the existing ensemble unchanged.  Individual
    // clause::read() calls perform their own validation and integrity checks;
    // this function additionally verifies that the declared count can safely
    // be represented by the host vector implementation before allocating.
    bool read(std::istream&);

private:
    // The only state owned by the model: clauses in their serialized/training
    // order.  boost::learner and boost::thinker are nested classes, so their
    // eventual implementations can access this member directly without
    // exposing mutable model internals through a public accessor.
    std::vector<clause> ensemble_;
};

} // namespace equinox

#endif // EQUINOX_BOOST_HPP
