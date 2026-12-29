// =========================================================================
// leafs.hpp
// =========================================================================
//
// ALL the leafs of a decision tree, used for generating goal tuples. There
// is no struct for a single leaf: the data is stored in flat vectors, and a
// leaf is just an index (the 32-bit index held by a leaf node, see
// <nodes.hpp>).
//
// With arity = number of arguments of the goal atomic predicate:
//
//     goal_concepts_     arity entries, shared by all leafs. Entry j is the
//                        concept predicate of goal tuple index j.
//     scores_            one entry per leaf, in (0, 1].
//     bindings_          leaf count * arity entries. For leaf i and goal
//                        tuple index j, entry [i * arity + j] is the index
//                        into context.derived_concepts whose constants are
//                        bound to index j.
//
// Example with arity 2: bindings_ = { 4, 7,  2, 2 } means leaf 0 binds
// index 0 from derived_concepts[4] and index 1 from derived_concepts[7],
// and leaf 1 binds both indexes from derived_concepts[2].
//
// The thinker side is in <thinker/leafs.hpp> and the learner side in
// <learner/leafs.hpp>; both are friends, so they can read the private data.
//
// -------------------------------------------------------------------------
// Serialized record
// -------------------------------------------------------------------------
//
//     magic bytes       "EQUINOX-LEAFS" (13 bytes, no terminating '\0')
//     uint64            arity
//     uint32[arity]     goal_concepts_
//     uint64            leaf count
//     double[count]     scores_
//     uint16[count * arity]  bindings_
//
// All numbers are in native byte order.
//
// write() and read() own this whole record. <tree.hpp> only calls them.
//
// This header only DECLARES things.
// =========================================================================

#ifndef EQUINOX_LEAFS_HPP
#define EQUINOX_LEAFS_HPP

#include <cstdint>  // std::uint16_t, std::uint32_t
#include <iosfwd>   // std::istream, std::ostream
#include <vector>   // std::vector

namespace equinox {

// The inference and training sides. Only declared here, so that leafs can
// name them as friends.
namespace thinker { class leafs; }
namespace learner { class leafs; }

// The concept predicate associated with each index of the goal tuple. Its
// size is the arity of the goal atomic predicate.
using goal_concept_vector = std::vector<std::uint32_t>;

class leafs {
public:
    // Indexes into context.derived_concepts, one per goal tuple index.
    using binding_vector = std::vector<std::uint16_t>;

    // Makes an empty object: arity 0 and no leafs.
    leafs() = default;

    // Sets the goal concepts, and with them the arity. There are no leafs
    // yet.
    explicit leafs(goal_concept_vector goal_concepts);

    // True if there are no leafs.
    bool empty() const noexcept;

    // Writes the record described at the top. Returns true if every byte
    // was written and `out` is still good, else false. Never throws.
    bool write(std::ostream& out) const;

    // Reads one record written by write().
    //   1. Check the 13 magic bytes.
    //   2. Read the arity and the goal concepts.
    //   3. Read the leaf count. Reject a count above 2^32: a 32-bit leaf
    //      index cannot reach further.
    //   4. Read the scores. Reject any that is not in (0, 1] (this also
    //      rejects NaN).
    //   5. Read count * arity bindings, rejecting a product that overflows.
    //   6. Only if all of that worked, move the temporaries into *this.
    //
    // Read the arrays in chunks into temporaries, because the sizes are not
    // trusted yet. Consumes exactly this record. Returns false on any
    // failure, leaving *this unchanged. Never throws.
    bool read(std::istream& in);

private:
    friend class tree;
    friend class thinker::leafs;
    friend class learner::leafs;

    // Adds one leaf: appends `bindings` to bindings_ and `score` to
    // scores_. NOTHING is checked: the caller (a friend) guarantees that
    // bindings.size() equals the arity and that score is in (0, 1].
    void add_(const binding_vector& bindings, double score);

    // Concept predicate of each goal tuple index (size = arity).
    goal_concept_vector goal_concepts_;

    // Score of each leaf, in (0, 1].
    std::vector<double> scores_;

    // Flat, arity entries per leaf: indexes into context.derived_concepts.
    binding_vector bindings_;
};

} // namespace equinox

#endif // EQUINOX_LEAFS_HPP
