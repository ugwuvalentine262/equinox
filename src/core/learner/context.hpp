// =========================================================================
// context.hpp   (LEARNER, PRIVATE: keep it beside test.hpp)
// =========================================================================
//
// The evaluation context of ONE training sample at one point in the tree:
// everything a set descriptor can refer to, plus the sample's goal.
//
//     set type                member used
//     ---------------------   ----------------
//     concept_                concepts         (32-bit map key)
//     derived_concept         derived_concepts (16-bit vector index)
//     role_subject / object   roles            (32-bit map key)
//     derived_role_subject /
//     derived_role_object     derived_roles    (16-bit vector index)
//
// The derived vectors grow as tests are applied on the way down the tree:
//     concept with concept: the result is appended to derived_concepts.
//     role with concept:    the selected facts are appended to
//                           derived_roles and the matched constants to
//                           derived_concepts.
// Each intersection appends its OWN entry: role facts are never merged into
// an earlier derived role, e.g. [ [(1,2), (2,5)], [(1,2)] ]. A descriptor
// names an entry by its 16-bit index, counting from 0.
// Contexts that followed the same path have the same number of entries, so
// an index means the same thing in each of them.
//
// This is equinox::learner::context. The thinker has its own
// equinox::context; the two are unrelated types.
//
// This header only DECLARES things. Implement in context.cpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_CONTEXT_HPP
#define EQUINOX_LEARNER_CONTEXT_HPP

#include <cstdint>      // std::uint8_t, std::uint32_t
#include <vector>       // std::vector

#include <dataset.hpp>  // equinox::dataset::sample (includes state.hpp)

namespace equinox::learner {

struct context {
    using derived_role_vector    = std::vector<equinox::state::role_data>;
    using derived_concept_vector = std::vector<equinox::state::arg_vector>;

    // Binds the context to `source`. Nothing is copied, so `source` must
    // outlive this context. The derived vectors start empty.
    //
    // Implement: initialize, in this order, concepts with
    // source.state.concepts(), roles with source.state.roles() and goal
    // with source.goal. Empty body.
    explicit context(const equinox::dataset::sample& source);

    // Deleted so that a temporary sample cannot leave dangling references.
    context(equinox::dataset::sample&&) = delete;

    // The sample's concept table: predicate -> sorted, unique constants.
    const equinox::state::concept_map& concepts;

    // The sample's role table: predicate -> facts and indexes.
    const equinox::state::role_map& roles;

    // The sample's goal tuple. Seeds test generation.
    const equinox::dataset::goal_vector& goal;

    // OWNED. Only positions 0 ... 65535 can be named by a descriptor.
    derived_role_vector derived_roles;

    // OWNED. Each entry is sorted ascending and free of duplicates.
    derived_concept_vector derived_concepts;

    // Applies a test to this context. `test` and `test_bits` are the
    // encoded descriptors (test.hpp), without the end of test field. Every
    // derived index in them must be valid here. Invalid/truncated descriptor
    // encodings return false after restoring this context. A valid-format
    // descriptor with an out-of-range derived index throws from vector::at;
    // the context is restored before the exception propagates.
    //
    // The running result starts as the first operand. Each further operand
    // is intersected with it, and each intersection appends:
    //     concept with concept: one derived concept (the result).
    //     role with concept:    one derived role (the selected facts) and
    //                           one derived concept (matched constants).
    // A test with one operand therefore appends nothing.
    //
    // A derived index in a later operand may name an entry appended earlier
    // by THIS SAME test, so append as each step is done and do not hold a
    // reference into the derived vectors across an append.
    //
    // Returns true (the test passes) if the final result is not empty, and
    // keeps the appended entries. Returns false if it is empty, leaving the
    // context as it was. If an allocation fails, the context is also left
    // as it was and the exception propagates.
    bool apply(const std::uint8_t* test, std::uint32_t test_bits);

    // Undoes an apply() that returned true, given the SAME test: decode the
    // operand types, count what apply() appended (as above) and remove that
    // many entries from the ends of derived_roles and derived_concepts.
    // Undo in reverse order of applying. Never call it after a false
    // apply(). This is noexcept; malformed input or counts that cannot fit
    // the vectors leave the context unchanged. Valid callers pass the same
    // descriptor sequence that previously passed apply().
    void retract(const std::uint8_t* test, std::uint32_t test_bits) noexcept;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_CONTEXT_HPP
