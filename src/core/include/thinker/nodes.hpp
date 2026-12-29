// =========================================================================
// thinker/nodes.hpp
// =========================================================================
//
// Inference helper for traversing the packed equinox::nodes model. One call
// follows the input through the tree and returns the reached leaf together
// with the derived context values needed by thinker::leafs. The caller passes
// the original input state to the leaf helper separately.
//
// This header declares the helper and its private working context. The
// implementation belongs in thinker/nodes.cpp.
// =========================================================================

#ifndef EQUINOX_THINKER_NODES_HPP
#define EQUINOX_THINKER_NODES_HPP

#include <cstdint> // std::uint32_t
#include <vector>  // std::vector

#include <nodes.hpp> // equinox::nodes model
#include <state.hpp> // equinox::state and its context data types

namespace equinox::thinker {

class nodes {
public:
    // The outcome of traversing one input through the node stream. This is
    // passed to leafs::think() alongside the original input state; it owns
    // only the derived path values needed by the leaf bindings.
    struct result {
        // False means the packed stream was malformed or ended before a
        // complete node was decoded. True includes a well-formed invalid
        // leaf, in which case valid_leaf is false.
        bool well_formed = false;

        // True only when traversal reached a valid leaf record.
        bool valid_leaf = false;

        // Index into equinox::tree::leafs_. Meaningful only when
        // well_formed and valid_leaf are true.
        std::uint32_t leaf_index = 0;

        // Derived values accumulated by passing tests, in the exact order
        // they were created. A leaf binding indexes derived_concepts. These
        // types match the private inference context's owned vectors.
        std::vector<equinox::state::arg_vector> derived_concepts;
        std::vector<equinox::state::role_data> derived_roles;
    };

    // Binds the helper to a packed node stream. The model is not copied and
    // must outlive the helper. No stream validation or allocation occurs.
    explicit nodes(const equinox::nodes& model);

    // Deleted to prevent a dangling model reference.
    nodes(const equinox::nodes&&) = delete;

    // Copying is safe: a copy refers to the same immutable model.
    nodes(const nodes&) = default;

    // Follows `input_state` from the root at bit position 0 until it reaches
    // a leaf. For each non-leaf, decode the ordered descriptors, evaluate
    // their intersection against the current context, then follow left for
    // a non-empty result or right for an empty result. Passing tests commit
    // their derived values to the context; failing tests leave it unchanged.
    //
    // The returned result owns copies of the derived vectors. A malformed
    // node encoding returns well_formed=false. A well-formed invalid leaf
    // returns well_formed=true and valid_leaf=false. No leaf record is read
    // here; the leaf thinker resolves leaf_index.
    result think(const equinox::state& input_state) const;

private:
    // Working state for a single input traversal. The base concept and role
    // tables refer to the input state; derived vectors belong to this context
    // and are appended by passing tests. Keeping this type private means the
    // leaf helper receives only the copied derived values in result.
    struct context {
        // The two base tables are references into the input state; only the
        // derived vectors are owned and changed during traversal.
        explicit context(const equinox::state& source);

        // Base operands in a descriptor use their predicate as a key in
        // these tables. They stay read-only for the whole traversal.
        const equinox::state::concept_map& concepts;
        const equinox::state::role_map& roles;

        // Derived operands use 16-bit positions in these vectors. Appending
        // a passing test's outputs preserves those positions for descendants.
        std::vector<equinox::state::arg_vector> derived_concepts;
        std::vector<equinox::state::role_data> derived_roles;
    };

    // Reads a low-bit-first field from the packed stream. A width must be
    // from 1 through 32, and the complete field must fit in bytes_. On
    // failure it changes neither `position` nor `value`; this lets callers
    // reject truncation without accidentally skipping ahead in the stream.
    bool read_field_(std::uint64_t& position,
                     unsigned width,
                     std::uint32_t& value) const noexcept;

    // Reads one complete test descriptor sequence starting at `position`;
    // it stops after consuming the end_of_test type but does not read child
    // positions. The first operand must be a base or derived concept. Every
    // following concept intersects the running constants; every following
    // role projects the running constants through the requested side of the
    // role and also retains the selected whole role facts as a derived role.
    // Each post-seed operand appends the new running constants as a derived
    // concept, so later descriptors can refer to values created by this test.
    //
    // Returns false only for malformed/truncated encoding or unavailable
    // derived indexes. On a well-formed sequence, writes whether its final
    // intersection is non-empty to `passes`. Missing base predicates are
    // valid empty operands and therefore make the test fail. Derived entries
    // are committed only when it passes; a failed test restores both vectors
    // to their entry sizes so the right child sees exactly its old context.
    bool evaluate_test_(context& working,
                        std::uint64_t& position,
                        bool& passes) const;

    // The packed model being read. Not owned.
    const equinox::nodes& model_;
};

} // namespace equinox::thinker

#endif // EQUINOX_THINKER_NODES_HPP
