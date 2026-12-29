// =========================================================================
// context.cpp   (LEARNER, PRIVATE: keep it beside context.hpp)
// =========================================================================
//
// Implements the training-time context for one sample. A context is the
// sample's immutable base state plus two append-only vectors that describe
// the derived sets created by tests along the current tree path.
//
// `apply()` evaluates one encoded test against this context. Every successful
// descriptor after the first adds a derived concept, and every role
// descriptor also adds a derived role containing the matching whole facts.
// These appends make the descriptor indexes in later tests meaningful. A
// test is transactional: it keeps all of its appends only if the final
// intersection is nonempty. An empty result or an exception restores both
// vectors to the sizes they had on entry.
//
// `retract()` is the matching stack operation. Given the exact same encoded
// test that previously passed, it counts the entries that test appended and
// removes them from the ends of the vectors. It does not need to preserve a
// separate undo record because the encoded descriptors fully determine those
// counts, and tree traversal retracts tests in reverse application order.
// =========================================================================

#include <cstddef>   // std::size_t
#include <cstdint>   // fixed-width descriptor fields
#include <utility>   // std::move

#include <nodes.hpp> // packed descriptor types and field widths

#include "context.hpp" // equinox::learner::context

namespace equinox::learner {

namespace {

// --------------------------------------------------------------------------
// Read one low-bit-first field from a learner test encoding
// --------------------------------------------------------------------------
//
// Learner tests use the same compact field layout as the eventual node
// stream, but the test bytes do not contain the end_of_test descriptor. A
// field begins at the bit offset passed by reference. Bit zero of a field is
// stored in the lowest available bit of the current byte; a field can cross
// byte boundaries without padding.
//
// The helper checks the complete field before reading it. On failure it
// leaves both `position` and `value` untouched, which lets apply() abandon a
// malformed/truncated descriptor sequence and roll back cleanly.
bool read_field(const std::uint8_t* bytes,
                std::uint32_t bit_count,
                std::uint32_t& position,
                unsigned width,
                std::uint32_t& value) noexcept {
    // Descriptor fields in this format are 3, 16, or 32 bits wide. Keep the
    // helper general for widths from 1 through 32; a 32-bit field is valid,
    // and the loop below never shifts by 32 because its largest shift is 31.
    if (bytes == nullptr || width == 0 || width > 32 ||
        position > bit_count || width > bit_count - position) {
        return false;
    }

    // Decode into a temporary. This avoids partially changing `value` if the
    // field's representation is ever changed to include further validation.
    std::uint32_t decoded = 0;
    for (unsigned bit = 0; bit < width; ++bit) {
        const std::uint32_t absolute_bit = position + bit;
        const unsigned byte_index = absolute_bit / 8;
        const unsigned bit_index = absolute_bit % 8;
        const std::uint32_t set_bit = (bytes[byte_index] >> bit_index) & 1u;
        decoded |= set_bit << bit;
    }

    // Commit both outputs only after the field has been read in full.
    position += width;
    value = decoded;
    return true;
}

// Whether a descriptor names a derived vector index rather than a predicate
// key. Derived operands have 16-bit values; base predicate keys have 32-bit
// values. This predicate intentionally does not classify end_of_test, which
// is not part of the encoded learner test passed to context::apply().
bool is_derived(equinox::nodes::set_type type) noexcept {
    return type == equinox::nodes::set_type::derived_concept ||
           type == equinox::nodes::set_type::derived_role_subject ||
           type == equinox::nodes::set_type::derived_role_object;
}

// The first descriptor seeds the running constant set and therefore must be
// a concept descriptor. Roles can only filter an existing running set; they
// cannot provide the first one.
bool is_concept(equinox::nodes::set_type type) noexcept {
    return type == equinox::nodes::set_type::concept_ ||
           type == equinox::nodes::set_type::derived_concept;
}

// These two predicates describe which side of a role fact is compared with
// the running constants. The selected whole facts are copied to the derived
// role, while only their matching subject/object constants remain in the
// running concept set.
bool is_role_subject(equinox::nodes::set_type type) noexcept {
    return type == equinox::nodes::set_type::role_subject ||
           type == equinox::nodes::set_type::derived_role_subject;
}

bool is_role_object(equinox::nodes::set_type type) noexcept {
    return type == equinox::nodes::set_type::role_object ||
           type == equinox::nodes::set_type::derived_role_object;
}

} // namespace

// --------------------------------------------------------------------------
// Construct a context that refers to one dataset sample
// --------------------------------------------------------------------------
//
// The context does not copy the sample's maps or goal. The references are
// safe because the dataset owns its samples and is required to outlive the
// learner contexts. Derived data belongs to this context alone and starts
// empty; as the learner descends through the tree, successful tests append
// path-local derived entries here.
context::context(const equinox::dataset::sample& source)
    : concepts(source.state.concepts()),
      roles(source.state.roles()),
      goal(source.goal) {}

// --------------------------------------------------------------------------
// Apply one test to this context
// --------------------------------------------------------------------------
//
// The bytes contain a packed sequence of descriptors and no terminator. The
// bit count identifies the exact end of the sequence. Its first descriptor
// must be a concept (base or derived), which initializes `running` but does
// not append a derived entry. Every following descriptor narrows `running`:
//
//   concept       -> intersect running with its constant vector
//   role subject  -> keep running constants appearing as role subjects
//   role object   -> keep running constants appearing as role objects
//
// Each post-seed descriptor appends the resulting constants to
// derived_concepts. A role descriptor additionally appends its matched whole
// facts to derived_roles. Later descriptors in this same sequence can refer
// to those just-appended entries.
//
// No derived entry is committed for a failing test. This includes an empty
// base lookup or role lookup: the descriptor itself remains valid, but its
// operand is an empty set, so the eventual intersection is empty. A malformed
// encoding or an invalid derived index is outside the documented precondition;
// here it is handled as a failed application after restoring any appends.
bool context::apply(const std::uint8_t* test, std::uint32_t test_bits) {
    // Save the path state before doing any work. Resizing back to these sizes
    // is the rollback operation for both a normal failing test and an
    // exception partway through parsing/intersection/appending.
    const std::size_t concepts_before = derived_concepts.size();
    const std::size_t roles_before = derived_roles.size();

    const auto rollback = [&]() noexcept {
        derived_concepts.resize(concepts_before);
        derived_roles.resize(roles_before);
    };

    try {
        // `running` is a private scratch set. It is always kept sorted and
        // duplicate-free because its initial values come from a state or a
        // derived concept, and each later step uses state::intersect().
        equinox::state::arg_vector running;
        bool have_seed = false;
        std::uint32_t position = 0;

        // Decode exactly the supplied bit range. There is no end marker in
        // `test`; the node serializer adds that after copying these bits.
        while (position < test_bits) {
            // First read the 3-bit descriptor type. Values 0 and 7 are not
            // valid operands here: 0 is only the node stream's terminator,
            // and 7 is reserved.
            std::uint32_t raw_type = 0;
            if (!read_field(test, test_bits, position,
                            equinox::nodes::field_width::type, raw_type)) {
                rollback();
                return false;
            }
            if (raw_type == static_cast<std::uint32_t>(
                                equinox::nodes::set_type::end_of_test) ||
                raw_type > static_cast<std::uint32_t>(
                               equinox::nodes::set_type::derived_role_object)) {
                rollback();
                return false;
            }

            const auto type = static_cast<equinox::nodes::set_type>(raw_type);

            // Decode an operand at the width prescribed by its type. The
            // helper accepts a 32-bit destination for both widths; for a
            // derived operand the upper 16 bits remain zero by construction.
            std::uint32_t operand = 0;
            const unsigned operand_width = is_derived(type)
                ? equinox::nodes::field_width::derived_index
                : equinox::nodes::field_width::key;
            if (!read_field(test, test_bits, position, operand_width, operand)) {
                rollback();
                return false;
            }

            // The first operand establishes the running set. By format it
            // must be a concept; accepting a role here would have no defined
            // set of constants to match against. A missing base predicate is
            // a valid empty seed, not malformed input, so later descriptors
            // are still decoded and append empty results as usual.
            if (!have_seed) {
                if (!is_concept(type)) {
                    rollback();
                    return false;
                }

                if (type == equinox::nodes::set_type::concept_) {
                    const auto found = concepts.find(operand);
                    if (found != concepts.end()) {
                        running = found->second;
                    }
                } else {
                    // `at()` enforces the documented valid-index precondition.
                    // If it throws, the catch below restores the context and
                    // propagates the exception to the caller.
                    running = derived_concepts.at(operand);
                }
                have_seed = true;
                continue; // the seed itself appends no derived entry
            }

            // Resolve and intersect the operand for every later descriptor.
            // `next` starts empty so a missing base predicate/role naturally
            // produces an empty intersection. Do not append it yet: for a
            // role step, matched.facts must first be built successfully too.
            equinox::state::arg_vector next;
            if (is_concept(type)) {
                const equinox::state::arg_vector* values = nullptr;
                if (type == equinox::nodes::set_type::concept_) {
                    const auto found = concepts.find(operand);
                    if (found != concepts.end()) {
                        values = &found->second;
                    }
                } else {
                    values = &derived_concepts.at(operand);
                }

                if (values != nullptr) {
                    equinox::state::intersect(running, *values, next);
                }

                // Even an empty concept intersection consumes one derived
                // concept index. Keeping this entry is essential: later
                // descriptors in this very test may refer to its index, and
                // the test will eventually fail when `running` is empty.
                derived_concepts.push_back(next);
            } else if (is_role_subject(type) || is_role_object(type)) {
                // Find either the base role keyed by predicate or a role
                // copied by an earlier test step. A missing base role is a
                // valid empty operand. An invalid derived index violates the
                // precondition and is reported by vector::at().
                const equinox::state::role_data* role = nullptr;
                if (type == equinox::nodes::set_type::role_subject ||
                    type == equinox::nodes::set_type::role_object) {
                    const auto found = roles.find(operand);
                    if (found != roles.end()) {
                        role = &found->second;
                    }
                } else {
                    role = &derived_roles.at(operand);
                }

                equinox::state::role_data selected_facts;
                if (role != nullptr) {
                    equinox::state::role_intersection matched;
                    // The Boolean chooses which side of each two-argument
                    // role fact is matched against `running`. The state
                    // helper returns both those matching constants and the
                    // complete facts that contain them.
                    equinox::state::intersect(
                        *role, running, is_role_subject(type), matched);
                    next = std::move(matched.constants);
                    selected_facts = std::move(matched.facts);
                }

                // A role step always appends one derived role and one
                // derived concept, even when the role is absent or nothing
                // matched. Append the role first to match the documented
                // layout; the catch block rolls both vectors back if the
                // second append throws.
                derived_roles.push_back(std::move(selected_facts));
                derived_concepts.push_back(next);
            } else {
                // The descriptor enum was range-checked above, so this path
                // is unreachable with the current set_type definition. Keep
                // the defensive rollback in case a new enum value is added
                // without implementing its learner semantics here.
                rollback();
                return false;
            }

            // Only the matching constants become the next running result.
            // For roles the other endpoint remains available in the derived
            // role facts, but never joins this concept intersection.
            running = std::move(next);
        }

        // Empty/no-seed encodings cannot establish a passing test. Valid
        // generated tests always have one or more operands, but handle this
        // explicitly so an empty byte sequence cannot be treated as a pass.
        if (!have_seed || running.empty()) {
            rollback();
            return false;
        }

        // A nonempty final intersection commits the derived entries already
        // appended during this call. The scratch running vector is discarded;
        // descendants use the newly appended entries by their encoded indexes.
        return true;
    } catch (...) {
        // The two append-only vectors together represent the path context.
        // If any operation throws after one of them has grown, restoring both
        // sizes keeps them aligned with the path before this test. Preserve
        // the original exception for the node learner to handle.
        rollback();
        throw;
    }
}

// --------------------------------------------------------------------------
// Retract one previously passing test
// --------------------------------------------------------------------------
//
// Applying a test appends entries in descriptor order, but the test itself
// gives enough information to count them: the seed descriptor appends
// nothing; each later concept appends one derived concept; each later role
// appends one derived role and one derived concept. Because the learner
// retracts tests in reverse tree order, all of this test's entries are still
// at the ends of their respective vectors and can be removed by resizing.
//
// `retract()` is noexcept and its contract requires the exact same valid test
// from a successful apply(). The decoding below therefore does not allocate
// or inspect any state predicates. Defensive malformed-input checks simply
// return without changing the context; valid callers never take those paths.
void context::retract(const std::uint8_t* test,
                      std::uint32_t test_bits) noexcept {
    std::uint32_t position = 0;
    std::size_t concept_appends = 0;
    std::size_t role_appends = 0;
    bool have_seed = false;

    // Decode only enough information to count the append operations. We do
    // not need operand values beyond skipping their prescribed bit widths.
    while (position < test_bits) {
        std::uint32_t raw_type = 0;
        if (!read_field(test, test_bits, position,
                        equinox::nodes::field_width::type, raw_type) ||
            raw_type == static_cast<std::uint32_t>(
                            equinox::nodes::set_type::end_of_test) ||
            raw_type > static_cast<std::uint32_t>(
                           equinox::nodes::set_type::derived_role_object)) {
            return;
        }

        const auto type = static_cast<equinox::nodes::set_type>(raw_type);
        std::uint32_t ignored_operand = 0;
        const unsigned operand_width = is_derived(type)
            ? equinox::nodes::field_width::derived_index
            : equinox::nodes::field_width::key;
        if (!read_field(test, test_bits, position,
                        operand_width, ignored_operand)) {
            return;
        }

        if (!have_seed) {
            // The first operand is the seed and has no derived append. It
            // must be a concept just as it was for apply().
            if (!is_concept(type)) {
                return;
            }
            have_seed = true;
            continue;
        }

        // Every later descriptor appends one concept result. A role
        // descriptor additionally appends its selected whole facts.
        ++concept_appends;
        if (is_role_subject(type) || is_role_object(type)) {
            ++role_appends;
        }
    }

    // An empty descriptor sequence is not an apply() that could have passed.
    if (!have_seed) {
        return;
    }

    // The same-test and reverse-application-order preconditions guarantee
    // these counts fit. Avoid underflow if a caller violates the contract;
    // since this function is noexcept, a defensive no-op is safer than
    // corrupting either vector's size.
    if (concept_appends > derived_concepts.size() ||
        role_appends > derived_roles.size()) {
        return;
    }

    // Resize both vectors back to the state immediately before this test.
    // Entries from earlier tests are preserved; only the suffix created by
    // this test is discarded. Shrinking destroys contained vectors but does
    // not allocate.
    derived_concepts.resize(derived_concepts.size() - concept_appends);
    derived_roles.resize(derived_roles.size() - role_appends);
}

} // namespace equinox::learner
