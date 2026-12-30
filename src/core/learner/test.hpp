// =========================================================================
// test.hpp   (PRIVATE: keep it in the folder of the learner .cpp files)
// =========================================================================
//
// equinox::learner::test is a randomly generated test for one non-leaf
// node: the intersection of up to `complexity` operands, encoded in the form
// that equinox::nodes::add_ takes. The constructor writes the number of
// operands it actually generated back through its complexity reference.
//
// -------------------------------------------------------------------------
// What a descriptor (one operand) names
// -------------------------------------------------------------------------
//
// A descriptor is (set_type, value). What the value is depends on the type:
//
//   concept_, role_subject, role_object
//       a BASE set of the state, named by its 32-bit PREDICATE (the map
//       key). (role_subject, 30) is the role with predicate 30, matched on
//       the first constant of its facts.
//   derived_concept, derived_role_subject, derived_role_object
//       a DERIVED set, named by its 16-bit INDEX in derived_concepts or
//       derived_roles, counting from 0. (derived_role_subject, 0) is the
//       first derived role. Only indexes 0 ... 65535 can be named.
//
// Each role step appends its OWN entry to derived_roles. Entries are never
// merged or replaced:
//
//     derived_roles = [ [(1,2), (2,5)],  [(1,2)],  ... ]
//                        index 0         index 1
//
// A later descriptor may name ANY existing entry, not only the newest, from
// its subject or its object side (see step 7 below for which of them can
// change the result).
//
// -------------------------------------------------------------------------
// How a plausible test is generated
// -------------------------------------------------------------------------
//
// A blind choice of operands mostly gives an empty intersection. So the
// test is built AROUND ONE CONSTANT, the anchor, which is linked to the
// goal by roles:
//
//   1. The witness w is drawn uniformly from the entries of context.goal.
//   2. A constant c is LINKED to w if c == w, or a chain of role facts
//      leads from w to c. Each step is one fact of any role in the state,
//      followed in either direction. The chain may have any length.
//      (Derived roles only copy state facts, so they add no links.)
//   3. The anchor c is drawn from the constants linked to w.
//   4. Only operands that contain c are candidates:
//        concept P containing c                  -> (concept_, P)
//        derived_concepts[i] containing c        -> (derived_concept, i)
//        role R with a fact R(c, x)              -> (role_subject, R)
//        role R with a fact R(x, c)              -> (role_object, R)
//        derived_roles[i] with a fact (c, x)     -> (derived_role_subject, i)
//        derived_roles[i] with a fact (x, c)     -> (derived_role_object, i)
//      Derived indexes above 65535 cannot be encoded and are skipped.
//   5. Operands are applied in order to a RUNNING RESULT S, as in
//      context::apply and equinox::state::intersect. S is the first
//      concept. A later concept keeps the constants of S it holds. A
//      role_subject (role_object) keeps the constants of S that are the
//      subject (object) of one of its facts. ONLY those matched constants
//      stay in S: the other end of a fact never enters it.
//   6. Every step after the first appends S to derived_concepts, and a role
//      step also appends the selected facts (WHOLE) to derived_roles. The
//      seed context is NEVER MODIFIED, so the generator keeps what its own
//      test would append in two local vectors. Their indexes always come
//      AFTER the seed's derived data:
//          new_concepts[k]  ->  seed.derived_concepts.size() + k
//          new_roles[k]     ->  seed.derived_roles.size() + k
//   7. A later descriptor may name new_roles[k] on the side OPPOSITE to the
//      one that made it (made by *_subject: use derived_role_object, and
//      the reverse), if that side of its facts contains c.
//      The SAME side, and every derived concept appended by this test,
//      still holds all of S, so naming it could never change the result.
//      Those are never candidates.
//
// RULES
//   * A requested maximum complexity of 1 restricts the first operand to a
//     concept_ from the state; it is never a derived_concept.
//   * A requested maximum complexity of 2 or more allows the FIRST operand
//     to be a concept_ or a derived_concept; later operands may be any
//     available candidate.
//   * Generation may stop early when no more distinct candidates can be
//     selected. A test with one concept_ operand is valid. A test with one
//     derived_concept operand is invalid because a derived seed by itself
//     does not make a test; at least one following operand must narrow it.
//   * NO REPEATS: no two operands have the same (type, operand) pair.
//     (concept_ 10) and (derived_concept 10) differ, as do
//     (role_subject 30) and (role_object 30).
//
// Every operand contains c, so every partial result contains c: the test
// PASSES on the seed context, by construction. The chain only chooses c; it
// is NOT encoded in the test, so on other samples the test does not require
// the matched constant to be linked to the goal.
//
// Example. Concepts [10,1] [20,2] [21,2], roles [30,1,2], goal [1], no
// derived entries, complexity 3. w = 1, linked constants {1, 2}. Anchor 1
// has only (concept_,10) and (role_subject,30): too few. Anchor 2 has
// (concept_,20) (concept_,21) (role_object,30): a valid test.
//
// -------------------------------------------------------------------------
// Encoding (see <nodes.hpp> sections 1 and 2)
// -------------------------------------------------------------------------
//
// For each operand: type (3 bits), then the operand: 32 bits for concept_
// and role_*, 16 bits for derived_*. In test.cpp take these widths from
// equinox::nodes::field_width (type, key, derived_index). Lowest bit of a field first. Bit p is
// bit (p % 8) of byte (p / 8). No padding, NO end of test field (add_
// writes it), unused high bits of the last byte are 0.
//
// Examples: (concept_,10) is 35 bits {0x51,0x00,0x00,0x00,0x00}.
// (derived_concept,5) is 19 bits {0x2A,0x00,0x00}.
//
// This header only DECLARES things. Implement in test.cpp.
// =========================================================================

#ifndef EQUINOX_LEARNER_TEST_HPP
#define EQUINOX_LEARNER_TEST_HPP

#include <cstdint>      // std::uint32_t

#include <nodes.hpp>    // equinox::nodes

#include "context.hpp"  // equinox::learner::context (this folder)

namespace equinox::learner {

struct test {
    // Tries to generate up to the requested number of operands from `seed`.
    // `complexity` is an in/out parameter: its incoming value is the maximum
    // requested operand count, and its outgoing value is the count actually
    // generated on normal return. It is set to zero before generation and
    // reports 1 when a one-derived-operand attempt fails.
    //
    // The result is RANDOM: equal arguments may give different tests.
    // `seed` is only read (it is NOT updated with the test's results) and
    // is not kept.
    //
    // An unsuccessful test has empty bytes and bits 0. Generation is
    // allowed to stop before the requested maximum: that alone is not a
    // failure. A one-operand result is valid when its first operand is a
    // concept_, but fails when that operand is a derived_concept. If two or
    // more operands were added, the test succeeds even when fewer than the
    // requested maximum were available. The output reference always reports
    // the number added before success or failure.
    // Each anchor gets one random attempt, with no backtracking. An unlucky
    // order can therefore produce a shorter test than another random order.
    //
    // Implement in test.cpp (needs <algorithm>, <random>, <set>, <utility>,
    // <vector>). Let allocation and other unexpected exceptions propagate;
    // they are not ordinary generation failures:
    //
    //   1. Save the incoming complexity as the requested maximum and set the
    //      reference to 0. The caller supplies a nonzero maximum and a valid
    //      seed with a non-empty goal. Do not reject a large maximum merely
    //      because the requested test would exceed the encoding's bit limit:
    //      generation may stop at a shorter, encodable operand count.
    //   2. Keep one `thread_local std::mt19937 rng{std::random_device{}()};`
    //      and use it for every std::shuffle and random index.
    //   3. Copy seed.goal and shuffle it: these are the witnesses, tried in
    //      order. Keep a std::set of visited constants across witnesses, and
    //      skip a witness already in it.
    //   4. For witness w, collect its linked constants by breadth first
    //      search. Start with `linked = {w}`. For each c in linked (the
    //      vector grows while you walk it by index), and each role in
    //      seed.roles: find the entries with arg == c in subject_index and
    //      in object_index, using std::lower_bound with
    //      equinox::state::indexed_arg{c, 0} and reading on while
    //      it->arg == c. The neighbour is args[it->index ^ 1]. Append it to
    //      linked if it is new to the visited set.
    //   5. Shuffle linked. For each c in it, build two lists of
    //      {set_type, operand}: `first` and `all`.
    //        all:   every candidate containing c (see the top of the file).
    //               A constant list v contains c if
    //               std::binary_search(v.begin(), v.end(), c). A role index
    //               contains c if the lower_bound above finds an entry with
    //               arg == c. For derived vectors visit
    //               i < min(size(), 65536).
    //        first: the concept_ and derived_concept entries of all; only
    //               the concept_ entries if complexity == 1.
    //      Each candidate is listed once, so drawing without replacement
    //      gives no repeats. c is usable if `first` is not empty. Otherwise
    //      try the next c, then the next witness. If none is left, fail.
    //   6. Start an attempt with an EMPTY local
    //          context::derived_concept_vector new_concepts;
    //          context::derived_role_vector    new_roles;
    //      Entry k of each has derived index seed's size + k. Never write
    //      to seed.
    //      Choose one random entry of `first`, remove it from `all`, and
    //      set S to its constant list. Nothing is appended for it. Then,
    //      until the requested maximum is reached or no candidate remains:
    //        a. If `all` is empty, stop this attempt with the operands
    //           already chosen; do not discard a valid partial test.
    //        b. Take one random entry out of `all`.
    //        c. Apply it to S:
    //             concept: equinox::state::intersect(S, list, next).
    //             role:    equinox::state::intersect(role, S, by_subject,
    //                      m). next = m.constants (the matched side only).
    //           next still contains c.
    //        d. For a role: let k = new_roles.size() and push_back m.facts.
    //           If the OPPOSITE index of m.facts (object_index after a
    //           *_subject step, subject_index after *_object) has an entry
    //           with arg == c, and seed.derived_roles.size() + k <= 65535,
    //           add {derived_role_object (or _subject), that index} to
    //           `all`. Do not hold a reference into new_roles across a
    //           push_back.
    //        e. push_back next to new_concepts (concept and role steps
    //           alike), so it mirrors what context::apply appends. It is
    //           never added to `all`: it could not change the result.
    //        f. S = next.
    //   7. Encode the chosen operands, in order, into a local byte_vector,
    //      appending zero bytes as needed. For each field, for i in
    //      [0, width):
    //          if ((value >> i) & 1) out[p / 8] |= 1u << (p % 8);
    //      where p = the field's start + i.
    //   8. If exactly one operand was chosen and it is a derived_concept,
    //      leave bytes empty and bits 0 (the reference remains 1). Otherwise
    //      encode the chosen operands, move the result into `bytes`, set
    //      `bits`, and leave the reference equal to the actual operand count.
    test(std::uint32_t& complexity, const context& seed);

    // Strict weak ordering, so tests can be sorted or kept in a std::set to
    // drop duplicates. It orders by encoding and says NOTHING about quality.
    // Two tests are equivalent only if bits and bytes are both equal, so the
    // same operands in another order count as a different test. All failed
    // tests are equivalent and come first.
    //
    // Implement in test.cpp:
    //     if (bits != other.bits) return bits < other.bits;
    //     return bytes < other.bytes;   // lexicographic
    bool operator<(const test& other) const noexcept;

    // The encoded operands. Pass bytes.data() as `test` to add_.
    equinox::nodes::byte_vector bytes;

    // Number of bits used in bytes. Pass it as `test_bits`.
    std::uint32_t bits = 0;
};

} // namespace equinox::learner

#endif // EQUINOX_LEARNER_TEST_HPP
