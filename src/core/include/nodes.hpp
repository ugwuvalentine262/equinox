// =========================================================================
// nodes.hpp
// =========================================================================
//
// ALL the nodes of a decision tree, packed into ONE vector of bytes. There
// is no class for a single node: a node is just a run of bits inside that
// vector. Inference decodes the bits where they are, applies the test, and
// jumps to the position of the left or right child in the same vector.
//
// -------------------------------------------------------------------------
// 1. Bits and positions
// -------------------------------------------------------------------------
//
// The bytes are read as one long sequence of BITS:
//
//     bit number p  is  bit (p % 8) of byte (p / 8),  bit 0 = lowest bit
//
// A field of width w that starts at position p occupies the bits
// p ... p + w - 1. Its LOWEST bit comes first. Fields are packed back to
// back: they may start in the middle of a byte and may cross bytes. There
// is no padding between fields or between nodes. Only the unused high bits
// of the very last byte are padding, and they are 0.
//
// Because the order of the bits is fixed here, the bytes mean the same on
// little-endian and big-endian machines.
//
// A "position" is always a BIT number counted from the start of the vector,
// not a byte number. The root node starts at position 0.
//
// -------------------------------------------------------------------------
// 2. Layout of one node
// -------------------------------------------------------------------------
//
// Every node starts with its leaf bit:
//
//     1 bit         leaf bit: 1 = this node is a leaf, 0 = it is not
//
// A LEAF node has a second flag:
//
//     1 bit         valid bit: 1 = the leaf is valid, 0 = it is not (it had
//                   no valid bindings during training)
//
// so it is one of
//
//     [leaf bit 1] [valid bit 1] [leaf index]
//     [leaf bit 1] [valid bit 0]
//
//     32 bits       index into the tree's vector of leafs (0 = first). It
//                   must be smaller than the number of leafs. Only a VALID
//                   leaf has one.
//
// A leaf node has no test at all: no set descriptors and no end of test.
//
// A NON-LEAF node is
//
//     [leaf bit 0] [descriptor] ... [descriptor] [end of test]
//     [left] [right]
//
//     32 bits       position of the LEFT child
//     32 bits       position of the RIGHT child
//
// The test is an INTERSECTION of sets. Each set descriptor names one
// operand in the state or in the derived data (see context.hpp, which is
// private to the thinker sources). An intersection is always one of:
//
//     concept with concept   (either may be derived). The result is a new
//                            concept, added to context.derived_concepts.
//     role with concept      (either may be derived). The result is added
//                            to BOTH context.derived_roles and
//                            context.derived_concepts.
//
// A derived index may name an entry appended by an earlier step of the SAME
// test.
//
// The CONCEPT result (never the role) is intersected with the operand of
// the next set descriptor, and so on until the end of test field.
//
//     result empty:      the test FAILS. Continue at the RIGHT child.
//     result not empty:  the test PASSES. Continue at the LEFT child.
//
// A non-leaf node has at least one set descriptor.
//
// IMPORTANT SINGLE-DESCRIPTOR RULE: if the test has exactly ONE descriptor,
// that descriptor MUST be a base `concept` (type 1), with its 32-bit
// predicate key in context.concepts. A one-descriptor `derived_concept`
// (type 2) is invalid, even though derived concepts are legal as the first
// descriptor of a test with TWO OR MORE descriptors. A singleton test has no
// later operand to narrow its seed, so it is specifically the direct test
// "does this input concept contain any constants?" A derived singleton would
// only reuse a path result and is not a valid model encoding. The tree
// semantic validator rejects this encoding when constructing or reading a
// tree; producers of packed nodes must obey the same rule.
//
// Each set descriptor is:
//
//     3 bits        set type, 1 ... 6
//     16 or 32 bits operand: which concept or role (width depends on type)
//
//     type  name                   operand
//     ----  ---------------------  ------------------------------------
//      0    end_of_test            none
//      1    concept                32 bits, key in context.concepts
//      2    derived_concept        16 bits, index in context.derived_concepts
//      3    role_subject           32 bits, key in context.roles
//      4    role_object            32 bits, key in context.roles
//      5    derived_role_subject   16 bits, index in context.derived_roles
//      6    derived_role_object    16 bits, index in context.derived_roles
//      7    (unused)               a stream containing it is invalid
//
// Seed rule for tests with multiple descriptors: the first descriptor must
// still be either `concept` or `derived_concept`. Role descriptors can only
// narrow an existing running concept set, so they cannot seed a test. The
// special singleton rule above further requires that a one-descriptor seed
// be the base `concept` type.
//
// Type 0 ends the list of set descriptors.
//
// -------------------------------------------------------------------------
// 3. Sizes
// -------------------------------------------------------------------------
//
//     set descriptor with a 32-bit operand          35 bits
//     set descriptor with a 16-bit operand          19 bits
//     valid leaf node (two flags + leaf index)      34 bits
//     invalid leaf node (two flags)                  2 bits
//     non-leaf node, besides its set descriptors    68 bits
//         (leaf bit + end of test + two positions)
//
// -------------------------------------------------------------------------
// 4. Example
// -------------------------------------------------------------------------
//
// A root testing concept 10, with a valid and an invalid leaf child:
//
//     position  width  value  meaning
//     --------  -----  -----  ------------------------
//            0      1      0  root: not a leaf
//            1      3      1  set type: concept
//            4     32     10  concept predicate
//           36      3      0  end of test
//           39     32    103  position of left child
//           71     32    137  position of right child
//          103      1      1  left child: leaf
//          104      1      1              valid
//          105     32      0              leaf index
//          137      1      1  right child: leaf
//          138      1      0               not valid
//
// 139 bits, stored in 18 bytes (5 padding bits). The first byte is 0xA2.
//
// -------------------------------------------------------------------------
// 5. Serialized record
// -------------------------------------------------------------------------
//
//     magic bytes       "EQUINOX-NODES" (13 bytes, no terminating '\0')
//     uint64            number of bytes in the stream (native byte order)
//     byte[that many]   the stream, exactly as held in memory
//
// write() and read() own this whole record. <tree.hpp> only calls them.
//
// This header only DECLARES things.
// =========================================================================

#ifndef EQUINOX_NODES_HPP
#define EQUINOX_NODES_HPP

#include <cstdint>   // std::uint8_t, std::uint32_t
#include <iosfwd>    // std::istream, std::ostream
#include <vector>    // std::vector

namespace equinox {

// The inference and training sides. Only declared here, so that nodes can
// name them as friends.
namespace thinker { class nodes; }
namespace learner { class nodes; }

class nodes {
public:
    // The type field of a set descriptor. It is 3 bits wide in the
    // stream. The value 7 has no name because it is not used.
    //
    // The concept enumerator is called concept_ since `concept` is a
    // reserved word in C++20.
    enum class set_type : std::uint8_t {
        end_of_test          = 0,  // no operand; the positions follow
        concept_             = 1,  // 32-bit key in context.concepts
        derived_concept      = 2,  // 16-bit index in context.derived_concepts
        role_subject         = 3,  // 32-bit key in context.roles
        role_object          = 4,  // 32-bit key in context.roles
        derived_role_subject = 5,  // 16-bit index in context.derived_roles
        derived_role_object  = 6   // 16-bit index in context.derived_roles
    };

    // Widths of the fields, in bits.
    struct field_width {
        static constexpr unsigned type               = 3;   // set type
        static constexpr unsigned key                = 32;  // map key
        static constexpr unsigned derived_index      = 16;  // derived_* index
        static constexpr unsigned leaf               = 1;   // leaf bit
        static constexpr unsigned valid              = 1;   // valid bit
        static constexpr unsigned position           = 32;  // child position
        static constexpr unsigned leaf_index         = 32;  // index into leafs
    };

    // The encoded stream: all the nodes, packed as described above.
    using byte_vector = std::vector<std::uint8_t>;

    // Makes an empty object: no bytes, so no nodes.
    nodes() = default;

    // Takes an already encoded stream. The bytes are NOT checked here.
    explicit nodes(byte_vector bytes);

    // True when the packed stream contains no bytes (and therefore no
    // encoded nodes).
    bool empty() const noexcept;

    // Writes the record described in section 5. Returns true if every byte
    // was written and `out` is still good, else false. Never throws.
    bool write(std::ostream& out) const;

    // Reads one record written by write().
    //   1. Check the 13 magic bytes.
    //   2. Read the byte count, in native byte order.
    //   3. Reject a count above 2^29: a 32-bit position cannot reach past
    //      2^32 bits.
    //   4. Read that many bytes into a temporary, in chunks, because the
    //      count is not trusted yet.
    //   5. Only if all of that worked, move the temporary into *this.
    //
    // Consumes exactly this record. Returns false on any failure, leaving
    // *this unchanged. Never throws.
    bool read(std::istream& in);

private:
    friend class tree;
    friend class thinker::nodes;
    friend class learner::nodes;

    // Reads one field of `width` bits (1 ... 32) starting at `position`,
    // stores it in `value` and advances `position` by `width`.
    //
    // Returns false, changing neither argument, if the width is out of
    // range or the field would run past the end of the stream.
    bool read_bits_(std::uint64_t& position,
                   unsigned width,
                   std::uint32_t& value) const noexcept;

    // Encodes one node into bytes_, starting at bit `position`, as described
    // in section 2.
    //
    //     position    bit position of this node in the stream
    //     test        the encoded set descriptors, WITHOUT the end of
    //                 test field, in the bit order of section 1, starting
    //                 at bit 0 of test[0].
    //     test_bits   number of bits of `test` to copy
    //     left        bit position of the left child
    //     right       bit position of the right child
    //     is_leaf     the leaf bit
    //     is_valid    the valid bit of a leaf
    //     leaf_index  number of the leaf. Stored as given: it is NOT
    //                 multiplied by the goal arity. Whoever reads the
    //                 leafs' bindings does that: they start at
    //                 leaf_index * arity (see <leafs.hpp>).
    //
    // Written, in order:
    //     is_leaf true:   leaf bit 1, valid bit, then leaf_index only if
    //                     is_valid. test, test_bits, left and right are
    //                     ignored.
    //     is_leaf false:  leaf bit 0, the test, the end of test field, left,
    //                     right. is_valid and leaf_index are ignored.
    //
    // The node is written IN PLACE: nothing is shifted, so the positions of
    // other nodes stay valid. bytes_ grows as needed and new bytes are 0.
    // Bits outside this node are left as they are.
    //
    // Nothing is checked. The caller (a friend) guarantees that the node
    // does not overlap another one, and that test_bits is not 0 when
    // is_leaf is false.
    void add_(std::uint32_t position,
              const std::uint8_t* test,
              std::uint32_t test_bits,
              std::uint32_t left,
              std::uint32_t right,
              bool is_leaf,
              bool is_valid,
              std::uint32_t leaf_index);

    // Every node of the tree, encoded as described above.
    byte_vector bytes_;
};

} // namespace equinox

#endif // EQUINOX_NODES_HPP
