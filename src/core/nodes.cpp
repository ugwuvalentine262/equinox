// =========================================================================
// nodes.cpp   (CORE MODEL: equinox::nodes)
// =========================================================================
//
// Implements the compact node-stream container declared in <nodes.hpp>.
// This file is the shared model implementation used by the learner when it
// writes packed nodes and by the thinker when it reads individual fields.
//
// The stream is a sequence of least-significant-bit-first fields. It is not
// byte-aligned between fields or between nodes, so all node positions and
// field operations in this file are measured in BITS. The serialized record
// wraps the exact byte vector with a short magic value and a native-endian
// 64-bit byte count.
// =========================================================================

#include <array>       // std::array, fixed-size stream transfer buffer
#include <cstddef>     // std::size_t
#include <cstdint>     // std::uint8_t, std::uint32_t, std::uint64_t
#include <istream>     // std::istream
#include <limits>      // std::numeric_limits
#include <ostream>     // std::ostream
#include <utility>     // std::move
#include <vector>      // std::vector

#include <nodes.hpp>   // equinox::nodes declaration

namespace equinox {

namespace {

// The record magic is exactly 13 bytes. The terminating C++ string NUL is
// not part of the on-disk format.
constexpr char kMagic[] = "EQUINOX-NODES";
constexpr std::size_t kMagicSize = sizeof(kMagic) - 1;

// A node's positions are 32-bit bit offsets. A stream may therefore contain
// at most 2^32 bits, which is 2^29 bytes. Keep this as a 64-bit value so the
// limit itself is representable and comparisons do not wrap.
constexpr std::uint64_t kMaximumStreamBytes = std::uint64_t{1} << 29;

// Read/write the field at the given absolute bit position. Field bit zero
// comes from the least-significant bit of the first byte. The caller is
// responsible for ensuring the destination bytes have already been grown.
// This is an internal writer: add_() uses it after calculating and allocating
// the complete node range.
void write_field(equinox::nodes::byte_vector& bytes,
                 std::uint64_t position,
                 unsigned width,
                 std::uint32_t value) noexcept {
    for (unsigned bit = 0; bit < width; ++bit) {
        const std::uint64_t absolute_bit = position + bit;
        const std::size_t byte_index =
            static_cast<std::size_t>(absolute_bit / 8);
        const unsigned bit_index = static_cast<unsigned>(absolute_bit % 8);
        const std::uint8_t mask = static_cast<std::uint8_t>(1u << bit_index);

        // A node can be rewritten in place. Clear the destination bit first
        // so writing zero also removes a previously stored one, while every
        // bit outside this field remains exactly as it was.
        bytes[byte_index] = static_cast<std::uint8_t>(bytes[byte_index] & ~mask);
        if ((value >> bit) & 1u) {
            bytes[byte_index] = static_cast<std::uint8_t>(bytes[byte_index] | mask);
        }
    }
}

// Copy a field from an independently packed source bit stream into the
// model's stream. The source always starts at bit zero; the destination may
// begin at any bit position. This is how add_() copies the learner's test
// descriptors without adding byte padding.
void copy_bits(const std::uint8_t* source,
               equinox::nodes::byte_vector& destination,
               std::uint64_t destination_position,
               std::uint32_t bit_count) noexcept {
    for (std::uint32_t bit = 0; bit < bit_count; ++bit) {
        const unsigned source_bit = bit % 8;
        const std::uint8_t source_value =
            static_cast<std::uint8_t>((source[bit / 8] >> source_bit) & 1u);

        const std::uint64_t target = destination_position + bit;
        const std::size_t target_byte = static_cast<std::size_t>(target / 8);
        const unsigned target_bit = static_cast<unsigned>(target % 8);
        const std::uint8_t mask = static_cast<std::uint8_t>(1u << target_bit);

        // As with write_field(), preserve all neighboring stream bits and
        // explicitly copy zero-valued source bits over any old destination
        // contents in the node range.
        destination[target_byte] = static_cast<std::uint8_t>(
            destination[target_byte] & static_cast<std::uint8_t>(~mask));
        if (source_value != 0) {
            destination[target_byte] = static_cast<std::uint8_t>(
                destination[target_byte] | mask);
        }
    }
}

} // namespace

// --------------------------------------------------------------------------
// Construct from an already encoded stream
// --------------------------------------------------------------------------
//
// The caller owns validation of the packed content. This constructor only
// takes ownership of the bytes and does not inspect node boundaries,
// descriptors, child positions, or padding bits.
nodes::nodes(byte_vector bytes)
    : bytes_(std::move(bytes)) {}

// An empty byte stream contains no node records. This cheap query is used by
// equinox::tree to enforce that a constructed tree has a node stream.
bool nodes::empty() const noexcept {
    return bytes_.empty();
}

// --------------------------------------------------------------------------
// Write one complete EQUINOX-NODES record
// --------------------------------------------------------------------------
//
// Layout:
//
//     13-byte magic | uint64 byte count (native order) | stream bytes
//
// The node format's 32-bit bit positions cap a valid stream at 2^29 bytes.
// Reject a larger in-memory vector so this writer never emits a record that
// this class's reader must reject. The method catches every exception,
// including stream exceptions and allocation/runtime failures from the
// stream implementation, and reports failure with false as promised by the
// header.
bool nodes::write(std::ostream& out) const {
    try {
        if (static_cast<std::uint64_t>(bytes_.size()) >
            kMaximumStreamBytes) {
            return false;
        }

        // The count field is explicitly uint64_t in the record. Since the
        // maximum above is much smaller, this conversion cannot truncate.
        const std::uint64_t byte_count =
            static_cast<std::uint64_t>(bytes_.size());

        // Write the fixed header first, followed by the payload exactly as
        // represented in memory. No byte swapping is performed: the format
        // specifies native byte order for this count.
        out.write(kMagic, static_cast<std::streamsize>(kMagicSize));
        if (!out) {
            return false;
        }

        out.write(reinterpret_cast<const char*>(&byte_count),
                  static_cast<std::streamsize>(sizeof(byte_count)));
        if (!out) {
            return false;
        }

        // Stream writes take a signed size. The configured maximum is 2^29,
        // comfortably representable by std::streamsize on supported targets.
        if (!bytes_.empty()) {
            out.write(reinterpret_cast<const char*>(bytes_.data()),
                      static_cast<std::streamsize>(bytes_.size()));
        }
        return static_cast<bool>(out);
    } catch (...) {
        // The public serialization API is deliberately non-throwing. A
        // caller can use the bool result for ordinary stream failure and
        // does not need to catch exceptions from an exception-enabled stream.
        return false;
    }
}

// --------------------------------------------------------------------------
// Read one complete EQUINOX-NODES record transactionally
// --------------------------------------------------------------------------
//
// Read the fixed header and payload into temporaries. Only a fully read,
// correctly identified record replaces bytes_. A bad magic, impossible byte
// count, short payload, or thrown stream/allocation exception leaves this
// object exactly as it was before the call. The stream is consumed only as
// far as the attempted record; bytes belonging to a following record are
// left unread.
bool nodes::read(std::istream& in) {
    try {
        // Read the magic into a local array so a partial/mismatched header
        // cannot modify the existing model. `read()` may set failbit or throw
        // depending on the stream's exception mask; both cases are handled
        // by this function's false return.
        std::array<char, kMagicSize> read_magic{};
        in.read(read_magic.data(),
                static_cast<std::streamsize>(read_magic.size()));
        if (!in || read_magic != std::array<char, kMagicSize>{
                       'E','Q','U','I','N','O','X','-','N','O','D','E','S'}) {
            return false;
        }

        // The byte count is a native-endian uint64_t, exactly as written by
        // write(). Do not allocate based on it until the format limit has
        // been checked.
        std::uint64_t byte_count = 0;
        in.read(reinterpret_cast<char*>(&byte_count),
                static_cast<std::streamsize>(sizeof(byte_count)));
        if (!in || byte_count > kMaximumStreamBytes ||
            byte_count > static_cast<std::uint64_t>(
                             std::numeric_limits<std::size_t>::max())) {
            return false;
        }

        // Build the replacement payload privately. resize() zero-initializes
        // storage, and the following exact chunk reads overwrite every byte
        // before this vector can be committed to the object.
        byte_vector incoming;
        incoming.resize(static_cast<std::size_t>(byte_count));

        // Keep each stream read modest and representable as streamsize. The
        // count is capped already, but chunking avoids relying on a single
        // enormous read request and makes short-read detection straightforward.
        constexpr std::size_t kChunkSize = 64 * 1024;
        std::size_t offset = 0;
        while (offset < incoming.size()) {
            const std::size_t remaining = incoming.size() - offset;
            const std::size_t chunk = remaining < kChunkSize
                ? remaining
                : kChunkSize;
            in.read(reinterpret_cast<char*>(incoming.data() + offset),
                    static_cast<std::streamsize>(chunk));
            if (!in) {
                return false;
            }
            offset += chunk;
        }

        // Commit only after the entire payload has been read. Moving a
        // standard vector with its default allocator transfers ownership and
        // leaves this object holding the complete replacement record.
        bytes_ = std::move(incoming);
        return true;
    } catch (...) {
        // Includes bad_alloc from the temporary payload and exceptions from
        // streams configured to throw. Until the final move assignment,
        // bytes_ is untouched.
        return false;
    }
}

// --------------------------------------------------------------------------
// Read one packed field for thinker traversal
// --------------------------------------------------------------------------
//
// `position` is an absolute bit position into bytes_. The field is decoded
// least-significant bit first, matching the writer below and the format in
// nodes.hpp. Bounds are checked with subtraction after verifying the start
// is in range, avoiding overflow in position + width.
bool nodes::read_bits_(std::uint64_t& position,
                       unsigned width,
                       std::uint32_t& value) const noexcept {
    if (width == 0 || width > 32 ||
        static_cast<std::uint64_t>(bytes_.size()) >
            std::numeric_limits<std::uint64_t>::max() / 8) {
        return false;
    }

    const std::uint64_t stream_bits =
        static_cast<std::uint64_t>(bytes_.size()) * 8;
    if (position > stream_bits || width > stream_bits - position) {
        return false;
    }

    // Decode into a temporary so a failed validation above leaves the caller's
    // output unchanged. Every source bit has an index below stream_bits, so
    // its byte index is within bytes_.
    std::uint32_t decoded = 0;
    for (unsigned bit = 0; bit < width; ++bit) {
        const std::uint64_t absolute_bit = position + bit;
        const std::size_t byte_index =
            static_cast<std::size_t>(absolute_bit / 8);
        const unsigned bit_index = static_cast<unsigned>(absolute_bit % 8);
        const std::uint32_t one = (bytes_[byte_index] >> bit_index) & 1u;
        decoded |= one << bit;
    }

    // Advance only after the complete field has been decoded successfully.
    position += width;
    value = decoded;
    return true;
}

// --------------------------------------------------------------------------
// Encode one node in place
// --------------------------------------------------------------------------
//
// The learner computes all node positions before writing children. A node is
// therefore written into its assigned bit range without shifting any bytes
// that follow it. New bytes are zero-initialized by vector::resize(), and the
// field writers below alter only bits belonging to this node. Existing bits
// outside the node are preserved.
void nodes::add_(std::uint32_t position,
                 const std::uint8_t* test,
                 std::uint32_t test_bits,
                 std::uint32_t left,
                 std::uint32_t right,
                 bool is_leaf,
                 bool is_valid,
                 std::uint32_t leaf_index) {
    const std::uint64_t start = position;
    std::uint64_t node_bits = field_width::leaf;

    if (is_leaf) {
        // Every leaf has a valid flag, but only valid leaves have an index.
        node_bits += field_width::valid;
        if (is_valid) {
            node_bits += field_width::leaf_index;
        }
    } else {
        // A non-leaf is its descriptors, a three-bit end marker, then the
        // absolute bit positions of its left and right child nodes.
        node_bits += test_bits + field_width::type +
                     field_width::position + field_width::position;
    }

    const std::uint64_t end = start + node_bits;
    const std::uint64_t required_bytes = (end + 7) / 8;
    if (required_bytes > bytes_.size()) {
        // vector growth zeroes newly allocated bytes. This establishes the
        // defined zero padding around the node's final partial byte and
        // ensures all destination bits exist before the bit helpers run.
        bytes_.resize(static_cast<std::size_t>(required_bytes), 0);
    }

    std::uint64_t cursor = start;

    // The leaf flag is always the first bit. In-place write_field clears the
    // destination bit before setting it, so a previous value is overwritten.
    write_field(bytes_, cursor, field_width::leaf, is_leaf ? 1u : 0u);
    cursor += field_width::leaf;

    if (is_leaf) {
        // Leaf node layout: leaf marker, valid marker, and (only if valid)
        // the index into the separate equinox::leafs record. The test and
        // child-position arguments are intentionally ignored for leaves.
        write_field(bytes_, cursor, field_width::valid, is_valid ? 1u : 0u);
        cursor += field_width::valid;
        if (is_valid) {
            write_field(bytes_, cursor, field_width::leaf_index, leaf_index);
        }
        return;
    }

    // Non-leaf node: copy the test's bits exactly as encoded by learner. A
    // non-empty test is a caller precondition; test_bits also determines how
    // much source data copy_bits() reads and how far the following marker is.
    copy_bits(test, bytes_, cursor, test_bits);
    cursor += test_bits;

    // Type zero is the end-of-test marker and has no operand. It aligns the
    // variable-length descriptor list with the fixed child-link fields that
    // follow immediately afterwards (without byte padding).
    write_field(bytes_, cursor, field_width::type,
                static_cast<std::uint32_t>(set_type::end_of_test));
    cursor += field_width::type;

    // Child links store absolute bit positions, not byte offsets. Their
    // fixed 32-bit widths are what let the thinker jump directly into this
    // same byte vector after evaluating the test.
    write_field(bytes_, cursor, field_width::position, left);
    cursor += field_width::position;
    write_field(bytes_, cursor, field_width::position, right);
}

} // namespace equinox
