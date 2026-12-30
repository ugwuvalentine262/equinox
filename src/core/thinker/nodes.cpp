// =========================================================================
// thinker/nodes.cpp
// =========================================================================
//
// Traverses the packed node stream for one input state. The public operation
// is deliberately small; bit decoding and transactional test evaluation live
// in private helpers below.
// =========================================================================

#include <cstddef>   // std::size_t
#include <cstdint>   // fixed-width fields and indexes
#include <limits>    // std::numeric_limits
#include <set>       // visited node positions, to reject cycles
#include <utility>   // std::move

#include <nodes.hpp>         // packed model and descriptor definitions
#include <state.hpp>         // intersection helpers
#include <thinker/nodes.hpp> // thinker::nodes declaration

namespace equinox::thinker {

nodes::context::context(const equinox::state& source)
    : concepts(source.concepts()),
      roles(source.roles()) {}

nodes::nodes(const equinox::nodes& model)
    : model_(model) {}

// Reads one low-bit-first field without changing either output on failure.
// Node records are bit-packed rather than byte-aligned, so every call works
// from the absolute bit position and may read across one or more bytes.
bool nodes::read_field_(std::uint64_t& position,
                        unsigned width,
                        std::uint32_t& value) const noexcept {
    // Avoid overflow when converting the byte count to a bit count. The
    // stream format is bounded to 2^32 bits, but a malformed in-memory model
    // still must not make this arithmetic wrap.
    if (width == 0 || width > 32 ||
        static_cast<std::uint64_t>(model_.bytes_.size()) >
            std::numeric_limits<std::uint64_t>::max() / 8) {
        return false;
    }

    const std::uint64_t stream_bits =
        static_cast<std::uint64_t>(model_.bytes_.size()) * 8;
    if (position > stream_bits || width > stream_bits - position) {
        return false;
    }

    // Fields store their least-significant bit first. Decode into a temporary
    // so a failed bounds check above leaves the caller's output untouched.
    std::uint32_t decoded = 0;
    for (unsigned bit = 0; bit < width; ++bit) {
        const std::uint64_t absolute = position + bit;
        const unsigned bit_in_byte = static_cast<unsigned>(absolute % 8);
        const std::uint32_t one =
            (model_.bytes_[static_cast<std::size_t>(absolute / 8)] >>
             bit_in_byte) & 1u;
        decoded |= one << bit;
    }

    position += width;
    value = decoded;
    return true;
}

// Decodes and evaluates one non-leaf test. This method owns all of the
// descriptor-specific work, including rolling back derived data on a failed
// intersection or malformed encoding.
bool nodes::evaluate_test_(context& working,
                           std::uint64_t& position,
                           bool& passes) const {
    // Tests are transactional with respect to the path context. Every
    // derived entry emitted while parsing this test is appended after these
    // saved sizes; rollback truncates only this test's additions.
    const std::size_t concepts_before = working.derived_concepts.size();
    const std::size_t roles_before = working.derived_roles.size();
    const auto rollback_and_fail = [&]() {
        working.derived_concepts.resize(concepts_before);
        working.derived_roles.resize(roles_before);
        return false;
    };
    const auto can_append_derived = [](std::size_t size) {
        // Existing indexes are encoded in 16 bits: index 65535 is valid, so
        // a vector may grow from 65535 to 65536 entries, but no further.
        return size <= static_cast<std::uint64_t>(
                           std::numeric_limits<std::uint16_t>::max());
    };

    equinox::state::arg_vector running;
    bool first_operand = true;

    // A descriptor consists of its three-bit set_type followed by an
    // operand. end_of_test is only the three-bit type and has no operand.
    for (;;) {
        std::uint32_t raw_type = 0;
        if (!read_field_(position, equinox::nodes::field_width::type,
                         raw_type)) {
            return rollback_and_fail();
        }

        if (raw_type == static_cast<std::uint32_t>(
                            equinox::nodes::set_type::end_of_test)) {
            break;
        }

        const auto type = static_cast<equinox::nodes::set_type>(raw_type);
        // Only derived descriptors carry a 16-bit vector index. All base
        // concept and role descriptors carry a 32-bit predicate key.
        const bool derived_operand =
            type == equinox::nodes::set_type::derived_concept ||
            type == equinox::nodes::set_type::derived_role_subject ||
            type == equinox::nodes::set_type::derived_role_object;
        const bool concept_operand =
            type == equinox::nodes::set_type::concept_ ||
            type == equinox::nodes::set_type::derived_concept;
        const bool role_subject_operand =
            type == equinox::nodes::set_type::role_subject ||
            type == equinox::nodes::set_type::derived_role_subject;
        const bool role_object_operand =
            type == equinox::nodes::set_type::role_object ||
            type == equinox::nodes::set_type::derived_role_object;

        if (!concept_operand && !role_subject_operand &&
            !role_object_operand) {
            return rollback_and_fail(); // reserved descriptor type 7
        }

        std::uint32_t operand = 0;
        if (!read_field_(position,
                         derived_operand
                             ? equinox::nodes::field_width::derived_index
                             : equinox::nodes::field_width::key,
                         operand)) {
            return rollback_and_fail();
        }

        if (first_operand) {
            // The first operand seeds the intersection; only a concept can
            // do that. A role descriptor needs an existing constant set.
            if (!concept_operand) {
                return rollback_and_fail();
            }

            if (type == equinox::nodes::set_type::concept_) {
                // A base predicate can be absent from this input even though
                // the test is valid for another input. Treat absence as an
                // empty set so this sample follows the right branch.
                const auto found = working.concepts.find(operand);
                if (found != working.concepts.end()) {
                    running = found->second;
                }
                // A missing base concept is a valid empty operand and makes
                // the test fail. It does not make the encoding malformed.
            } else {
                // Unlike an absent base predicate, an invalid derived index
                // means the stream does not match the path context and is
                // malformed. A valid derived set seeds the running values.
                if (operand >= working.derived_concepts.size()) {
                    return rollback_and_fail();
                }
                running = working.derived_concepts[operand];
            }
            first_operand = false;
            continue;
        }

        equinox::state::arg_vector next;
        if (concept_operand) {
            // Concept operands are already sorted, unique constant vectors.
            // Intersecting them preserves those invariants for the next step.
            const equinox::state::arg_vector* values = nullptr;
            if (type == equinox::nodes::set_type::concept_) {
                const auto found = working.concepts.find(operand);
                if (found != working.concepts.end()) {
                    values = &found->second;
                }
            } else {
                if (operand >= working.derived_concepts.size()) {
                    return rollback_and_fail();
                }
                values = &working.derived_concepts[operand];
            }

            if (values != nullptr) {
                equinox::state::intersect(running, *values, next);
            }
        } else {
            // Role operands select constants from exactly one side. The
            // other argument of each matching fact is retained in the
            // derived role but never enters the running concept result.
            const equinox::state::role_data* role = nullptr;
            if (type == equinox::nodes::set_type::role_subject ||
                type == equinox::nodes::set_type::role_object) {
                const auto found = working.roles.find(operand);
                if (found != working.roles.end()) {
                    role = &found->second;
                }
            } else {
                if (operand >= working.derived_roles.size()) {
                    return rollback_and_fail();
                }
                role = &working.derived_roles[operand];
            }

            equinox::state::role_data derived_role;
            if (role != nullptr) {
                equinox::state::role_intersection matched;
                equinox::state::intersect(
                    *role, running, role_subject_operand, matched);
                next = std::move(matched.constants);
                derived_role = std::move(matched.facts);
            }
            // A missing base role leaves `next` and `derived_role` empty. The
            // empty role is still appended to keep test-local indexes aligned
            // while the remainder of the encoding is decoded.
            if (!can_append_derived(working.derived_roles.size())) {
                return rollback_and_fail();
            }
            working.derived_roles.push_back(std::move(derived_role));
        }

        if (!can_append_derived(working.derived_concepts.size())) {
            return rollback_and_fail();
        }
        // Every operand after the seed adds a derived concept, even when the
        // operand is a role. Later descriptors can refer to this index.
        // This append happens for both concept and role operands. Its index
        // is available to a later derived_concept descriptor in this same
        // test, and remains available to later nodes if the test passes.
        working.derived_concepts.push_back(next);
        running = std::move(next);
    }

    if (first_operand) {
        return rollback_and_fail(); // no seed operand before end marker
    }

    passes = !running.empty();
    if (!passes) {
        // A failed test never changes the context seen by the right child.
        // This also discards derived values from earlier successful steps of
        // this test; none of them belong to the path when the complete
        // intersection is empty.
        working.derived_concepts.resize(concepts_before);
        working.derived_roles.resize(roles_before);
    }
    return true;
}

nodes::result nodes::think(const equinox::state& input_state) const {
    result answer;
    context working(input_state);
    std::uint64_t position = 0;
    std::set<std::uint32_t> visited_positions;

    // The model stream starts at bit 0. At each iteration position names the
    // first bit of one node. The loop follows exactly one child, so only the
    // derived context of the actual prediction path is retained.
    for (;;) {
        // Child positions are 32-bit fields. Reject a cycle so malformed
        // model data cannot trap inference in an endless traversal.
        if (position > static_cast<std::uint64_t>(
                           std::numeric_limits<std::uint32_t>::max()) ||
            !visited_positions.insert(static_cast<std::uint32_t>(position)).second) {
            return answer;
        }

        std::uint32_t leaf_bit = 0;
        if (!read_field_(position, equinox::nodes::field_width::leaf,
                         leaf_bit)) {
            return answer;
        }

        if (leaf_bit != 0) {
            // A leaf contains a valid flag and, only for a valid leaf, a
            // 32-bit index into the model's separate leaf records.
            std::uint32_t valid_bit = 0;
            if (!read_field_(position, equinox::nodes::field_width::valid,
                             valid_bit)) {
                return answer;
            }

            answer.well_formed = true;
            answer.valid_leaf = valid_bit != 0;
            if (answer.valid_leaf &&
                !read_field_(position,
                             equinox::nodes::field_width::leaf_index,
                             answer.leaf_index)) {
                return result{};
            }

            answer.derived_concepts = std::move(working.derived_concepts);
            return answer;
        }

        // A non-leaf contains descriptors through end_of_test, followed by
        // the absolute left and right child bit positions. Test evaluation
        // consumes only the descriptors; the traversal loop reads the links.
        bool passes = false;
        if (!evaluate_test_(working, position, passes)) {
            return answer;
        }

        std::uint32_t left = 0;
        std::uint32_t right = 0;
        if (!read_field_(position, equinox::nodes::field_width::position,
                         left) ||
            !read_field_(position, equinox::nodes::field_width::position,
                         right)) {
            return answer;
        }

        // Empty intersection means failure and selects right; a non-empty
        // intersection means success and selects left.
        position = passes ? left : right;
    }
}

} // namespace equinox::thinker
