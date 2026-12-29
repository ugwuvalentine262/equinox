// =========================================================================
// context.hpp
// =========================================================================
//
// The evaluation context of one pass through a tree. Only the derived
// members are updated while navigating; the two tables are read only.
//
// It holds the data that the set descriptors of a node's test refer to. A
// test in the node stream (see <nodes.hpp>) holds no constants itself.
// Each set descriptor only says WHERE its data is: which of the four
// members below, and which entry of it.
//
//     set type            member used          selected by
//     ---------------------   ------------------   -------------------
//     concept                 concepts             32-bit map key
//     derived_concept         derived_concepts     16-bit vector index
//     role_subject            roles                32-bit map key
//     role_object             roles                32-bit map key
//     derived_role_subject    derived_roles        16-bit vector index
//     derived_role_object     derived_roles        16-bit vector index
//
// This header only DECLARES things.
// =========================================================================

#ifndef EQUINOX_CONTEXT_HPP
#define EQUINOX_CONTEXT_HPP

#include <vector>      // std::vector

#include <state.hpp>   // equinox::state

namespace equinox::thinker {

struct context {
    // Derived roles. A set descriptor names one by its 16-bit position.
    using derived_role_vector = std::vector<state::role_data>;

    // Derived concepts: each one a sorted, duplicate-free list of
    // constants. A set descriptor names one by its 16-bit position.
    using derived_concept_vector = std::vector<state::arg_vector>;

    // Binds the context to the concept and role tables of `source`. The
    // tables are not copied, so `source` must stay alive for as long as
    // this context is used. derived_roles and derived_concepts always start
    // empty.
    explicit context(const state& source);

    // The concept table of a state: predicate -> sorted, duplicate-free
    // constants.
    //
    // A REFERENCE, not a copy. The state that owns the table must stay
    // alive for as long as this context is used.
    const state::concept_map& concepts;

    // The role table of a state: predicate -> flat facts plus the subject
    // and object indexes. Also a reference, with the same lifetime rule.
    const state::role_map& roles;

    // Derived roles, OWNED by the context. A set descriptor names one by
    // its position in this vector. The position is stored in 16
    // bits, so only positions
    // 0 ... 65535 can be named.
    derived_role_vector derived_roles;

    // Derived concepts, OWNED by the context. Each entry is a list of
    // constants, sorted ascending and free of duplicates, like the lists in
    // `concepts`. Named by a 16-bit position, as above.
    derived_concept_vector derived_concepts;
};

} // namespace equinox::thinker

#endif // EQUINOX_CONTEXT_HPP
