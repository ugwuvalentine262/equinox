// =========================================================================
// test.cpp   (PRIVATE: keep it in the folder of the learner .cpp files)
// =========================================================================
//
// Generates a likely-to-pass split test around a constant linked to one of
// the seed sample's goal constants. Tests may be shorter than their requested
// maximum complexity when an anchor runs out of distinct operands.
// =========================================================================

#include <algorithm>   // std::binary_search, std::lower_bound, std::shuffle
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint16_t, std::uint32_t
#include <limits>      // std::numeric_limits
#include <random>      // std::mt19937, std::random_device
#include <set>         // std::set
#include <utility>     // std::move
#include <vector>      // std::vector

#include <nodes.hpp>   // descriptor types and field widths
#include <state.hpp>   // sorted state sets and role intersections

#include "context.hpp" // seed context
#include "test.hpp"    // test declaration

namespace equinox::learner {

namespace {

// Give the implementation short names for the public model types used while
// assembling one test. A test operand always stores the exact descriptor type
// that will be encoded into the packed node stream.
using set_type = equinox::nodes::set_type;
using arg_type = equinox::state::arg_type;
using arg_vector = equinox::state::arg_vector;
using role_data = equinox::state::role_data;

// One not-yet-encoded descriptor. `value` is a predicate key for a base
// descriptor and a vector index for a derived descriptor. The descriptor
// type tells the encoder which operand width is required.
struct operand {
    set_type type;
    std::uint32_t value;
};

// Scratch state for a single anchor choice. The seed context is immutable;
// derived entries created while simulating this test therefore live here in
// local vectors. Their positions are the seed vector sizes plus their local
// indexes, exactly as they will be when context::apply() evaluates the test.
struct anchor_attempt {
    std::vector<operand> chosen;
    arg_vector running;
    context::derived_concept_vector new_concepts;
    context::derived_role_vector new_roles;
};

// Both base and derived role descriptors use the same subject/object
// matching rule. This helper lets the simulation pass that rule directly to
// state::intersect(role, constants, by_subject, result).
bool is_role_subject(set_type type) noexcept {
    return type == set_type::role_subject ||
           type == set_type::derived_role_subject;
}

// A role operand is any descriptor that narrows the running constants by
// matching one side of role facts. Concept descriptors take the separate
// constant-vector intersection path in build_attempt().
bool is_role(set_type type) noexcept {
    return type == set_type::role_subject ||
           type == set_type::role_object ||
           type == set_type::derived_role_subject ||
           type == set_type::derived_role_object;
}

// State concept vectors are sorted and duplicate-free. Binary search makes
// candidate discovery cheap and gives an exact membership test for the
// anchor constant.
bool contains(const arg_vector& values, arg_type value) {
    return std::binary_search(values.begin(), values.end(), value);
}

// Role indexes are sorted by (constant, fact-position), so lower_bound finds
// the first fact mentioning `value` on the requested side. A single equality
// check is enough to establish that at least one such fact exists.
bool has_role_value(const std::vector<equinox::state::indexed_arg>& index,
                    arg_type value) {
    const auto found = std::lower_bound(
        index.begin(), index.end(), equinox::state::indexed_arg{value, 0});
    return found != index.end() && found->arg == value;
}

// Add whichever orientations of this role contain the anchor. A role can
// therefore contribute a subject descriptor, an object descriptor, or both.
// Each orientation is a distinct test operand because it filters the running
// constants against a different side of the facts.
void add_role_candidates(std::vector<operand>& candidates,
                         const role_data& role,
                         std::uint32_t value,
                         bool derived,
                         arg_type anchor) {
    if (has_role_value(role.subject_index, anchor)) {
        candidates.push_back({derived ? set_type::derived_role_subject
                                      : set_type::role_subject,
                             value});
    }
    if (has_role_value(role.object_index, anchor)) {
        candidates.push_back({derived ? set_type::derived_role_object
                                      : set_type::role_object,
                             value});
    }
}

// Append one low-bit-first field to the test encoding. `position` is a bit
// offset, not a byte offset: fields can begin partway through a byte and can
// cross any number of byte boundaries. The vector is extended with zeroed
// bytes as soon as a bit position enters a new byte, even when the field's
// remaining bits are all zero. This preserves the complete encoded length.
void encode_field(equinox::nodes::byte_vector& bytes,
                  std::uint32_t& position,
                  std::uint32_t value,
                  unsigned width) {
    for (unsigned bit = 0; bit < width; ++bit) {
        const std::size_t byte_index = position / 8;
        if (byte_index == bytes.size()) {
            bytes.push_back(0);
        }
        if (((value >> bit) & 1u) == 0) {
            ++position;
            continue;
        }

        bytes[byte_index] |= static_cast<std::uint8_t>(1u << (position % 8));
        ++position;
    }
}

// Encode the chosen descriptors without adding the node-stream terminator.
// nodes::add_ writes that marker after copying these bits. The type field is
// always three bits; only derived operands use the 16-bit index width, while
// base predicate operands use the full 32-bit key width.
equinox::nodes::byte_vector encode(const std::vector<operand>& operands,
                                   std::uint32_t& bit_count) {
    equinox::nodes::byte_vector bytes;
    bit_count = 0;
    for (const operand& item : operands) {
        const bool derived = item.type == set_type::derived_concept ||
                             item.type == set_type::derived_role_subject ||
                             item.type == set_type::derived_role_object;
        encode_field(bytes, bit_count,
                     static_cast<std::uint32_t>(item.type),
                     equinox::nodes::field_width::type);
        encode_field(bytes, bit_count, item.value,
                     derived ? equinox::nodes::field_width::derived_index
                             : equinox::nodes::field_width::key);
    }
    return bytes;
}

// Try one anchor once, with no backtracking. The anchor was selected because
// it is linked by role facts to a goal witness. Candidate operands are built
// around that anchor so every selected operand contains or matches it, which
// makes every prefix of the generated test nonempty on the seed context.
//
// `first` contains only operands allowed to initialize the running constant
// set. A one-operand request requires a base concept. A larger request also
// permits an existing derived concept as the seed. `all` contains every
// currently available descriptor that can be selected after the seed. The
// selected descriptor is erased from `all`, and every later selection is
// erased before it is applied, so a descriptor is never repeated.
//
// The loop may finish before `requested` operands have been selected. Its
// result still reports all chosen operands; the constructor decides whether
// the one-operand derived-concept case is a failed test.
anchor_attempt build_attempt(const context& seed,
                             arg_type anchor,
                             std::uint32_t requested,
                             std::mt19937& rng) {
    std::vector<operand> all;
    std::vector<operand> first;

    // Every base concept containing the anchor can start a test and can also
    // be used later as a narrowing step. Predicate maps are already sorted;
    // no extra ordering or deduplication is needed here.
    for (const auto& [predicate, values] : seed.concepts) {
        if (contains(values, anchor)) {
            const operand item{set_type::concept_, predicate};
            all.push_back(item);
            first.push_back(item);
        }
    }

    // Derived indexes are encoded in 16 bits, so inspect at most indexes
    // 0...65535. Existing derived concepts that contain the anchor can be
    // later operands. They can initialize a test only when the requested
    // maximum is at least two, because a derived concept alone is not an
    // accepted test.
    const std::size_t derived_limit =
        std::min(seed.derived_concepts.size(),
                 static_cast<std::size_t>(
                     std::numeric_limits<std::uint16_t>::max()) + 1);
    for (std::size_t i = 0; i < derived_limit; ++i) {
        if (contains(seed.derived_concepts[i], anchor)) {
            const operand item{set_type::derived_concept,
                               static_cast<std::uint32_t>(i)};
            all.push_back(item);
            if (requested > 1) {
                first.push_back(item);
            }
        }
    }

    // Add base role orientations that mention the anchor. These descriptors
    // are legal only after a concept descriptor has initialized `running`.
    for (const auto& [predicate, role] : seed.roles) {
        add_role_candidates(all, role, predicate, false, anchor);
    }

    // Derived role descriptors follow the same encoding limit and matching
    // rules as base roles. They refer to entries already present in `seed`.
    const std::size_t role_limit =
        std::min(seed.derived_roles.size(),
                 static_cast<std::size_t>(
                     std::numeric_limits<std::uint16_t>::max()) + 1);
    for (std::size_t i = 0; i < role_limit; ++i) {
        add_role_candidates(all, seed.derived_roles[i],
                            static_cast<std::uint32_t>(i), true, anchor);
    }

    if (first.empty()) {
        // No concept operand is available to establish a running set for this
        // anchor, so this anchor cannot produce a test.
        return {};
    }

    // Choose one permitted seed operand uniformly. The same descriptor also
    // appears in `all`; remove that copy so it cannot be selected a second
    // time as a later operand.
    std::uniform_int_distribution<std::size_t> first_pick(0, first.size() - 1);
    const operand initial = first[first_pick(rng)];
    const auto selected = std::find_if(
        all.begin(), all.end(), [&](const operand& item) {
            return item.type == initial.type && item.value == initial.value;
        });
    if (selected != all.end()) {
        all.erase(selected);
    }

    // The initial concept is only a seed. context::apply() does not append a
    // derived entry for its first descriptor, so the simulation starts with
    // this value and empty local derived vectors.
    anchor_attempt attempt;
    attempt.chosen.push_back(initial);
    if (initial.type == set_type::concept_) {
        attempt.running = seed.concepts.at(initial.value);
    } else {
        attempt.running = seed.derived_concepts.at(initial.value);
    }

    // Continue until the requested maximum is reached or the available
    // descriptor list is exhausted. A shorter prefix is still useful: every
    // chosen operand was selected because it contains the anchor, and the
    // test format has no requirement to match a configured complexity exactly.
    while (attempt.chosen.size() < static_cast<std::size_t>(requested) &&
           !all.empty()) {
        std::uniform_int_distribution<std::size_t> pick(0, all.size() - 1);
        const std::size_t selected_index = pick(rng);
        const operand next_operand = all[selected_index];
        all.erase(all.begin() + static_cast<std::ptrdiff_t>(selected_index));

        arg_vector narrowed;
        role_data selected_facts;
        if (is_role(next_operand.type)) {
            // Resolve the role from the same storage that will own it when
            // context::apply() evaluates the descriptor. A base operand uses
            // the immutable state map; a derived index can address either
            // the seed's path entries or entries appended earlier in this
            // very attempt.
            const role_data* source = nullptr;
            if (next_operand.type == set_type::role_subject ||
                next_operand.type == set_type::role_object) {
                source = &seed.roles.at(next_operand.value);
            } else if (static_cast<std::size_t>(next_operand.value) <
                       seed.derived_roles.size()) {
                source = &seed.derived_roles.at(next_operand.value);
            } else {
                const std::size_t local_index =
                    static_cast<std::size_t>(next_operand.value) -
                    seed.derived_roles.size();
                source = &attempt.new_roles.at(local_index);
            }

            equinox::state::role_intersection matched;
            // Matching keeps only constants on the descriptor's chosen side
            // in `narrowed`, while `matched.facts` preserves complete facts
            // for possible use by a later descriptor in the same test.
            equinox::state::intersect(*source, attempt.running,
                                      is_role_subject(next_operand.type),
                                      matched);
            narrowed = std::move(matched.constants);
            selected_facts = std::move(matched.facts);
            const std::size_t role_index =
                seed.derived_roles.size() + attempt.new_roles.size();
            attempt.new_roles.push_back(std::move(selected_facts));

            // A derived-role index is usable only if it fits in the packed
            // 16-bit operand field. A role descriptor that created this entry
            // has already used one orientation; only the opposite
            // orientation can further narrow the running constants.
            constexpr std::size_t max_derived_index =
                static_cast<std::size_t>(
                    std::numeric_limits<std::uint16_t>::max());
            if (role_index <= max_derived_index) {
                const role_data& derived_role = attempt.new_roles.back();
                if (is_role_subject(next_operand.type)) {
                    if (has_role_value(derived_role.object_index, anchor)) {
                        all.push_back({set_type::derived_role_object,
                                       static_cast<std::uint32_t>(role_index)});
                    }
                } else if (has_role_value(derived_role.subject_index, anchor)) {
                    all.push_back({set_type::derived_role_subject,
                                   static_cast<std::uint32_t>(role_index)});
                }
            }
        } else {
            // Concept operands intersect two sorted sets of constants. A
            // derived-concept descriptor may name a seed entry; the local
            // branch is retained for completeness if local concepts become
            // eligible as candidates in a future generator revision.
            const arg_vector* values = nullptr;
            if (next_operand.type == set_type::concept_) {
                values = &seed.concepts.at(next_operand.value);
            } else if (static_cast<std::size_t>(next_operand.value) <
                       seed.derived_concepts.size()) {
                values = &seed.derived_concepts.at(next_operand.value);
            } else {
                const std::size_t local_index =
                    static_cast<std::size_t>(next_operand.value) -
                    seed.derived_concepts.size();
                values = &attempt.new_concepts.at(local_index);
            }
            equinox::state::intersect(attempt.running, *values, narrowed);
        }

        // Every descriptor after the first appends exactly one derived
        // concept, including a role descriptor. Role descriptors additionally
        // append the selected whole facts above. Keep the local vectors in
        // sync with context::apply(), then make the newly narrowed constants
        // the input to the next step.
        attempt.chosen.push_back(next_operand);
        attempt.new_concepts.push_back(narrowed);
        attempt.running = std::move(narrowed);
    }

    return attempt;
}

} // namespace

test::test(std::uint32_t& complexity, const context& seed) {
    // Encoding uses a uint32 bit count. Even the widest possible descriptor
    // occupies only 35 bits (3 for its type plus 32 for its operand), so this
    // is a conservative maximum number of operands representable by `bits`.
    constexpr std::uint32_t max_encodable_operands =
        std::numeric_limits<std::uint32_t>::max() / 35u;
    // Preserve the incoming request before changing the in/out argument. From
    // this point, `complexity` is the number successfully generated, starting
    // at zero for every ordinary early return.
    const std::uint32_t requested = complexity;
    complexity = 0;

    if (requested == 0 || seed.goal.empty()) {
        return;
    }

    // A huge requested maximum is harmless when generation naturally stops
    // early. Cap the working limit only at the greatest count whose encoded
    // length can still fit the public uint32 bit-count field.
    const std::uint32_t generation_limit =
        std::min(requested, max_encodable_operands);

    // One independent generator is reused per thread. This avoids sharing
    // mutable random state between parallel learner workers while keeping
    // every random choice in this constructor on the same engine.
    static thread_local std::mt19937 rng{std::random_device{}()};
    // Goal entries are possible witnesses. Randomizing their order avoids
    // consistently favoring the first tuple position or first constant.
    std::vector<arg_type> witnesses(seed.goal.begin(), seed.goal.end());
    std::shuffle(witnesses.begin(), witnesses.end(), rng);
    std::set<arg_type> visited;

    for (const arg_type witness : witnesses) {
        if (!visited.insert(witness).second) {
            continue;
        }

        // Walk the base role graph breadth first from this goal witness.
        // Following both indexes treats each role fact as an undirected link
        // for anchor discovery. The visited set is shared across witnesses:
        // once one connected component has been traversed, another witness
        // in it would reveal no additional linked constants. Derived roles
        // copy state facts, so they cannot connect a witness to a new value.
        std::vector<arg_type> linked{witness};
        for (std::size_t cursor = 0; cursor < linked.size(); ++cursor) {
            const arg_type current = linked[cursor];
            for (const auto& [predicate, role] : seed.roles) {
                (void)predicate;
                // A constant can occur as a subject or an object. Search
                // each side's sorted index independently; the opposite value
                // is recovered from the original flat fact vector.
                for (const auto* index : {&role.subject_index,
                                          &role.object_index}) {
                    auto found = std::lower_bound(
                        index->begin(), index->end(),
                        equinox::state::indexed_arg{current, 0});
                    while (found != index->end() && found->arg == current) {
                        const arg_type neighbour = role.args[found->index ^ 1u];
                        // Inserting into `visited` both detects newly found
                        // graph vertices and prevents cycles from growing
                        // `linked` without bound.
                        if (visited.insert(neighbour).second) {
                            linked.push_back(neighbour);
                        }
                        ++found;
                    }
                }
            }
        }

        // Witness order and anchor order are separate random choices. The
        // witness determines which connected component is considered; the
        // shuffled `linked` vector determines which constant in that
        // component gets a single no-backtracking construction attempt first.
        std::shuffle(linked.begin(), linked.end(), rng);
        for (const arg_type anchor : linked) {
            anchor_attempt attempt =
                build_attempt(seed, anchor, generation_limit, rng);
            if (attempt.chosen.empty()) {
                // This anchor had no usable concept seed. Continue looking
                // among the remaining anchors and witnesses.
                continue;
            }

            // Store the number of operands actually made, even for the
            // special failed one-derived-operand case. Callers can therefore
            // distinguish a zero-operand construction from an attempt that
            // reached one operand but could not add the required second.
            complexity = static_cast<std::uint32_t>(attempt.chosen.size());
            if (attempt.chosen.size() == 1 &&
                attempt.chosen.front().type == set_type::derived_concept) {
                // A derived concept can seed a multi-descriptor test, but a
                // singleton test is required by the packed-model semantics
                // to use a base concept. With no later operand, this derived
                // seed cannot narrow the running set. Leave bytes and bits
                // empty so the validator never sees an invalid singleton,
                // then try a different anchor.
                continue;
            }

            // A base-concept singleton is valid, and any result with at least
            // two operands is valid even if it is shorter than requested.
            // Encoding happens only after that validity decision, so a failed
            // attempt never exposes a partial byte sequence to its caller.
            bytes = encode(attempt.chosen, bits);
            return;
        }
    }
}

bool test::operator<(const test& other) const noexcept {
    // Order the complete encoding so std::set can remove byte-identical
    // tests. Bit count comes first because two byte vectors can contain the
    // same padded bytes while describing different numbers of meaningful
    // bits. For equal lengths, vector comparison supplies lexicographic byte
    // order. This is an identity ordering only; it says nothing about how
    // well either test splits the training samples.
    if (bits != other.bits) {
        return bits < other.bits;
    }
    return bytes < other.bytes;
}

} // namespace equinox::learner
