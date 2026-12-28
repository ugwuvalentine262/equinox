// =========================================================================
// test.hpp   (PRIVATE: keep it in the folder of the learner .cpp files)
// =========================================================================
//
// equinox::learner::test is a randomly generated test for one non-leaf
// node: the intersection of `complexity` operands, encoded in the form that
// equinox::nodes::add_ takes.
//
// -------------------------------------------------------------------------
// How a plausible test is generated
// -------------------------------------------------------------------------
//
// A blind choice of operands mostly gives an empty intersection. So the
// test is built AROUND ONE CONSTANT, the witness:
//
//   1. The witness w is drawn uniformly from the entries of context.goal.
//   2. Only operands that contain w are candidates:
//        concept P containing w                  -> (concept_, P)
//        derived_concepts[i] containing w        -> (derived_concept, i)
//        role R with a fact R(w, x)              -> (role_subject, R)
//        role R with a fact R(x, w)              -> (role_object, R)
//        derived_roles[i] with a fact (w, x)     -> (derived_role_subject, i)
//        derived_roles[i] with a fact (x, w)     -> (derived_role_object, i)
//      Derived indexes above 65535 cannot be encoded and are skipped.
//   3. Every operand contains w, so every partial result contains w: the
//      test PASSES on the seed context, by construction.
//
// The FIRST operand is a concept_ or derived_concept, because every
// intersection is concept with concept or role with concept. Operands only
// refer to derived entries that exist BEFORE this test.
//
// Example. Concepts [10,1] [20,1] [20,2], roles [30,1,2], goal [1],
// derived_concepts { {1,2} }. w = 1. Candidates: (concept_,10)
// (concept_,20) (derived_concept,0) (role_subject,30).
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
    // Generates a test with exactly `complexity` operands from `seed`.
    //
    // The result is RANDOM: equal arguments may give different tests.
    // `seed` is only read (it is NOT updated with the test's results) and
    // is not kept.
    //
    // Failure just leaves bytes empty and bits 0: nothing is logged and
    // nothing is thrown. It happens when complexity is 0, complexity * 35
    // exceeds 0xffffffff, seed.goal is empty, no concept or derived concept
    // contains w, or any exception is thrown.
    //
    // Implement in test.cpp (needs <algorithm>, <random>, <utility>,
    // <vector>), all inside try / catch (...)
    // with an empty catch body:
    //
    //   1. Make the checks above. Compare complexity * 35 in std::uint64_t.
    //   2. Keep one `thread_local std::mt19937 rng{std::random_device{}()};`
    //      and draw indexes with std::uniform_int_distribution<std::size_t>
    //      over [0, n - 1].
    //   3. w = seed.goal[random index].
    //   4. Build two local lists of {set_type, operand}: `first` holds the
    //      concept_ and derived_concept candidates, `all` holds every
    //      candidate (including those in `first`).
    //      A constant list v contains w if
    //      std::binary_search(v.begin(), v.end(), w).
    //      A role_data index v (subject_index or object_index) contains w
    //      if, with
    //          auto it = std::lower_bound(v.begin(), v.end(),
    //                        equinox::state::indexed_arg{w, 0});
    //      it != v.end() && it->arg == w.
    //      For the derived vectors visit i < min(size(), 65536).
    //      Return as a failure if `first` is empty.
    //   5. Choose one random entry of `first` and remove it from `all` too.
    //      Then complexity - 1 times take a random entry of `all` and
    //      remove it. If `all` runs out, draw the rest from the operands
    //      already chosen (a repeat does not change the result).
    //   6. Encode the chosen operands, in order, into a local byte_vector,
    //      appending zero bytes as needed. For each field, for i in
    //      [0, width):
    //          if ((value >> i) & 1) out[p / 8] |= 1u << (p % 8);
    //      where p = the field's start + i.
    //   7. Only now move it into `bytes` and set `bits`.
    test(std::uint32_t complexity, const context& seed);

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
