// =========================================================================
// tree.cpp   (CORE MODEL: equinox::tree)
// =========================================================================
//
// Implements the owning tree model and its version-1 binary record. A tree
// record is a small integrity-protected envelope around a payload containing
// the goal id followed by exactly one nodes record and one leafs record.
//
// All multi-byte payload fields use native byte order. The envelope records
// the writer's byte order and the reader rejects a mismatch before trying to
// interpret the version, payload size, or any nested model fields. The
// payload's SHA-256 digest detects accidental corruption before nested counts
// can cause allocations.
// =========================================================================

#include <algorithm>   // std::min
#include <array>       // std::array for magic and digest bytes
#include <bit>         // std::endian
#include <cstddef>     // std::size_t
#include <cstdint>     // fixed-width binary fields
#include <cstring>     // std::memcmp
#include <exception>   // std::exception
#include <iostream>    // std::clog
#include <istream>     // std::istream
#include <limits>      // std::numeric_limits
#include <ostream>     // std::ostream
#include <sstream>     // binary payload buffers
#include <string>      // std::string payload storage
#include <unordered_set> // visited node positions
#include <utility>     // std::move
#include <vector>      // explicit traversal stack and node intervals

#include <tree.hpp>    // equinox::tree, nodes, and leafs

#include "picosha2.h"     // SHA-256 over the payload

namespace equinox {

namespace {

// The tree magic is exactly ten bytes; the terminating NUL in the string
// literal is not part of the record.
constexpr char kMagic[] = "EQUINOX-DT";
constexpr std::size_t kMagicSize = sizeof(kMagic) - 1;

// This implementation understands exactly version 1 of the tree envelope.
constexpr std::uint32_t kFormatVersion = 1;

// Keep stream transfers bounded even when the record size is large. This
// avoids asking iostreams to perform one multi-gigabyte operation and keeps
// every transfer length comfortably representable by std::streamsize.
constexpr std::size_t kTransferChunk = 64 * 1024;

// The on-disk marker values are part of tree format version 1: one means
// little-endian and two means big-endian. std::endian identifies the host;
// translate it explicitly rather than relying on the enum's implementation
// values being the same as our wire markers. A zero marker means this host
// reports a mixed byte order that the format cannot represent.
constexpr std::uint8_t native_order_marker() noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        return 1;
    } else if constexpr (std::endian::native == std::endian::big) {
        return 2;
    } else {
        return 0;
    }
}

// --------------------------------------------------------------------------
// Error reporting helpers
// --------------------------------------------------------------------------
//
// The serialization interface reports errors with false and a diagnostic on
// std::clog. Logging itself must not accidentally turn a handled serialization
// failure back into an exception, so these helpers swallow stream exceptions
// from clog.
void log_error(const char* operation, const char* message) noexcept {
    try {
        std::clog << operation << ": " << message << '\n';
    } catch (...) {
        // Error reporting is best effort. The caller still receives false.
    }
}

void log_exception(const char* operation,
                   const std::exception& error) noexcept {
    log_error(operation, error.what());
}

void log_unknown_exception(const char* operation) noexcept {
    log_error(operation, "unknown error");
}

// --------------------------------------------------------------------------
// Exact, bounded stream transfers
// --------------------------------------------------------------------------
//
// These helpers do not interpret bytes. They transfer exactly the requested
// number of bytes in modest chunks, returning false on the first short or
// failed operation. Stream exceptions are allowed to propagate to the public
// tree method, which catches and reports them.
bool write_bytes(std::ostream& out,
                 const char* data,
                 std::size_t byte_count) {
    std::size_t offset = 0;
    while (offset < byte_count) {
        const std::size_t chunk =
            std::min(kTransferChunk, byte_count - offset);
        out.write(data + offset, static_cast<std::streamsize>(chunk));
        if (!out) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

bool read_bytes(std::istream& in,
                char* data,
                std::size_t byte_count) {
    std::size_t offset = 0;
    while (offset < byte_count) {
        const std::size_t chunk =
            std::min(kTransferChunk, byte_count - offset);
        in.read(data + offset, static_cast<std::streamsize>(chunk));
        if (!in) {
            return false;
        }
        offset += chunk;
    }
    return true;
}

template <class T>
bool write_scalar(std::ostream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value),
              static_cast<std::streamsize>(sizeof(T)));
    return static_cast<bool>(out);
}

template <class T>
bool read_scalar(std::istream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value),
            static_cast<std::streamsize>(sizeof(T)));
    return static_cast<bool>(in);
}

// --------------------------------------------------------------------------
// Collect the complete nested records into one payload
// --------------------------------------------------------------------------
//
// The enclosing tree payload starts with a native-endian goal id. The nodes
// and leafs classes then append their own self-framing records. Building this
// separately means the tree can hash exactly the bytes it will place between
// the envelope header and digest.
bool make_payload(std::uint32_t goal_id,
                  const equinox::nodes& node_data,
                  const equinox::leafs& leaf_data,
                  std::string& payload) {
    std::ostringstream buffer(std::ios::out | std::ios::binary);
    if (!write_scalar(buffer, goal_id) || !node_data.write(buffer) ||
        !leaf_data.write(buffer)) {
        return false;
    }

    payload = buffer.str();
    return static_cast<bool>(buffer);
}

} // namespace

// --------------------------------------------------------------------------
// Build a semantically nonempty tree from its model components
// --------------------------------------------------------------------------
//
// The node stream and leaf table are taken by value so callers can either
// pass copies or move completed learner output into this model. Validate both
// inputs before assigning any member: a failed construction is represented
// by the ordinary empty-tree state (goal id zero and empty components), and
// no exception is allowed to escape.
tree::tree(std::uint32_t goal_id, nodes node_data, leafs leaf_list)
    : goal_id_(goal_id),
      nodes_(std::move(node_data)),
      leafs_(std::move(leaf_list)) {
    // Construction and loading share one validation path. A structural
    // violation raises validation_error; tree::read() catches it while
    // constructing its temporary and returns false without replacing *this.
    validate_();
}

// The goal identifier is metadata for this tree. Empty trees keep the
// default value zero, but zero is also a legal identifier for a nonempty one.
std::uint32_t tree::goal_id() const noexcept {
    return goal_id_;
}

// A tree is structurally nonempty when either owned component has content.
// The validating constructor normally ensures both are present together;
// this query intentionally follows the header's simpler public definition
// and does not inspect their internal consistency.
tree::operator bool() const noexcept {
    return !nodes_.empty() || !leafs_.empty();
}

// --------------------------------------------------------------------------
// Validate packed nodes and path-local references
// --------------------------------------------------------------------------
//
// The validator checks every property that can be decided from the tree
// model alone: node encoding, packed layout, graph topology, descriptor
// syntax, derived-index availability along each branch, and the bindings of
// every valid leaf. It cannot decide whether a test's set intersection is
// empty for a particular input; that depends on the state supplied at
// prediction time.
//
// Traversal uses an explicit stack. Even within the 32-bit bit-position
// limit, a malformed stream could describe a very deep path, so recursive
// validation would let input depth exhaust the native call stack.
void tree::validate_() const {
    if (nodes_.bytes_.empty()) {
        throw validation_error("tree has an empty node stream");
    }
    if (static_cast<std::uint64_t>(nodes_.bytes_.size()) >
        (std::uint64_t{1} << 29)) {
        throw validation_error("node stream exceeds the 32-bit bit-position limit");
    }
    if (leafs_.scores_.empty()) {
        throw validation_error("tree has no leaf records");
    }
    if (leafs_.goal_concepts_.empty()) {
        throw validation_error("leaf table has zero goal arity");
    }

    const std::size_t arity = leafs_.goal_concepts_.size();
    if (leafs_.scores_.size() >
        std::numeric_limits<std::size_t>::max() / arity) {
        throw validation_error("leaf binding count overflows size_t");
    }
    const std::size_t expected_bindings = leafs_.scores_.size() * arity;
    if (leafs_.bindings_.size() != expected_bindings) {
        throw validation_error(
            "leaf binding vector length does not match leaf count and goal arity");
    }
    for (std::size_t leaf = 0; leaf < leafs_.scores_.size(); ++leaf) {
        const double score = leafs_.scores_[leaf];
        if (!(score > 0.0 && score <= 1.0)) {
            throw validation_error("leaf " + std::to_string(leaf) +
                                   " has a score outside (0, 1]");
        }
    }

    // One set descriptor is a type and its correctly sized operand. Keeping
    // the parsed sequence lets the branch walk update derived-vector counts
    // in exactly the order context::apply() does.
    struct descriptor {
        equinox::nodes::set_type type;
        std::uint32_t operand;
    };

    // A node's interval covers its own complete encoding, including child
    // links for a non-leaf. Its children are separate intervals referenced by
    // the two absolute bit positions.
    struct parsed_node {
        std::uint64_t start = 0;
        std::uint64_t end = 0;
        bool leaf = false;
        bool valid_leaf = false;
        std::uint32_t leaf_index = 0;
        std::uint32_t left = 0;
        std::uint32_t right = 0;
        std::vector<descriptor> test;
    };

    // Decode a node at an arbitrary child position. read_bits_ performs the
    // lower-level range check before every access, so corrupt offsets and
    // truncated fields become descriptive validation errors, not out-of-range
    // reads.
    const auto parse_node = [this](std::uint32_t start) {
        parsed_node node;
        node.start = start;
        std::uint64_t cursor = start;

        std::uint32_t leaf_flag = 0;
        if (!nodes_.read_bits_(cursor, nodes::field_width::leaf, leaf_flag)) {
            throw validation_error("node at bit " + std::to_string(start) +
                                   " is outside the stream");
        }
        node.leaf = leaf_flag != 0;

        if (node.leaf) {
            std::uint32_t valid_flag = 0;
            if (!nodes_.read_bits_(cursor, nodes::field_width::valid, valid_flag)) {
                throw validation_error("leaf node at bit " +
                                       std::to_string(start) +
                                       " is missing its valid flag");
            }
            node.valid_leaf = valid_flag != 0;
            if (node.valid_leaf &&
                !nodes_.read_bits_(cursor, nodes::field_width::leaf_index,
                                   node.leaf_index)) {
                throw validation_error("valid leaf node at bit " +
                                       std::to_string(start) +
                                       " is missing its leaf index");
            }
            node.end = cursor;
            return node;
        }

        // A non-leaf has one or more operands, followed by the zero type
        // marker. Type seven is reserved. Only derived descriptors use the
        // narrower 16-bit operand field.
        bool saw_descriptor = false;
        bool seed_is_concept = false;
        for (;;) {
            std::uint32_t raw_type = 0;
            if (!nodes_.read_bits_(cursor, nodes::field_width::type, raw_type)) {
                throw validation_error("test at node bit " +
                                       std::to_string(start) +
                                       " has no complete descriptor terminator");
            }
            if (raw_type == static_cast<std::uint32_t>(
                                equinox::nodes::set_type::end_of_test)) {
                break;
            }
            if (raw_type > static_cast<std::uint32_t>(
                               equinox::nodes::set_type::derived_role_object)) {
                throw validation_error("test at node bit " +
                                       std::to_string(start) +
                                       " uses reserved descriptor type 7");
            }

            const auto type = static_cast<equinox::nodes::set_type>(raw_type);
            const bool derived =
                type == equinox::nodes::set_type::derived_concept ||
                type == equinox::nodes::set_type::derived_role_subject ||
                type == equinox::nodes::set_type::derived_role_object;
            const unsigned operand_width = derived
                ? nodes::field_width::derived_index
                : nodes::field_width::key;
            std::uint32_t operand = 0;
            if (!nodes_.read_bits_(cursor, operand_width, operand)) {
                throw validation_error("test at node bit " +
                                       std::to_string(start) +
                                       " has a truncated descriptor operand");
            }

            if (!saw_descriptor) {
                seed_is_concept =
                    type == equinox::nodes::set_type::concept_ ||
                    type == equinox::nodes::set_type::derived_concept;
            }
            saw_descriptor = true;
            node.test.push_back({type, operand});
        }

        if (!saw_descriptor) {
            throw validation_error("non-leaf node at bit " +
                                   std::to_string(start) + " has an empty test");
        }
        // A one-descriptor test has no later operand with which to narrow
        // the seed. It therefore represents an ordinary base-concept test;
        // accepting a derived concept here would only re-check an already
        // established path value and is not a valid learned model test.
        if (node.test.size() == 1 &&
            node.test.front().type != equinox::nodes::set_type::concept_) {
            throw validation_error(
                "single-descriptor test at node bit " +
                std::to_string(start) +
                " must use a base concept descriptor");
        }
        if (!seed_is_concept) {
            throw validation_error("test at node bit " +
                                   std::to_string(start) +
                                   " does not start with a concept descriptor");
        }

        // Child pointers follow the terminator directly, without byte
        // alignment or padding between any of these fields.
        if (!nodes_.read_bits_(cursor, nodes::field_width::position, node.left) ||
            !nodes_.read_bits_(cursor, nodes::field_width::position, node.right)) {
            throw validation_error("non-leaf node at bit " +
                                   std::to_string(start) +
                                   " has a truncated child position");
        }
        node.end = cursor;
        return node;
    };

    // The derived counts visible at a node depend on its path. The left
    // child sees the outputs appended by this node's passing test. The right
    // child sees the incoming counts because failed tests are rolled back.
    struct visit {
        std::uint32_t position;
        std::uint64_t derived_concepts;
        std::uint64_t derived_roles;
    };

    std::vector<visit> pending;
    pending.push_back({0, 0, 0}); // root begins at bit zero, with empty context
    std::unordered_set<std::uint32_t> visited;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> intervals;

    while (!pending.empty()) {
        const visit current = pending.back();
        pending.pop_back();

        // A node position may be visited only once. Reaching it again means
        // a cycle or a child shared by multiple parents, neither of which is
        // a tree and both of which make inherited contexts ambiguous.
        if (!visited.insert(current.position).second) {
            throw validation_error("node position " +
                                   std::to_string(current.position) +
                                   " is reached more than once");
        }

        const parsed_node node = parse_node(current.position);
        intervals.emplace_back(node.start, node.end);

        if (node.leaf) {
            if (!node.valid_leaf) {
                // Invalid leaves intentionally have no leaf record.
                continue;
            }
            if (node.leaf_index >= leafs_.scores_.size()) {
                throw validation_error("valid leaf node at bit " +
                                       std::to_string(node.start) +
                                       " points to nonexistent leaf " +
                                       std::to_string(node.leaf_index));
            }

            // Each valid model leaf has one derived concept index for each
            // goal argument. Every one must exist in the context on this
            // particular path; an index produced only on another branch does
            // not make this binding valid.
            const std::size_t binding_start =
                static_cast<std::size_t>(node.leaf_index) * arity;
            for (std::size_t goal_position = 0; goal_position < arity;
                 ++goal_position) {
                const std::uint16_t binding =
                    leafs_.bindings_[binding_start + goal_position];
                if (binding >= current.derived_concepts) {
                    throw validation_error(
                        "leaf " + std::to_string(node.leaf_index) +
                        " binds goal position " + std::to_string(goal_position) +
                        " to unavailable derived concept " +
                        std::to_string(binding));
                }
            }
            continue;
        }

        // Replay the descriptor bookkeeping from context::apply(). An
        // operand is checked before its own step appends anything, so a test
        // may reference prior-path values or entries created by earlier
        // descriptors in this same test, but never a future entry.
        std::uint64_t left_concepts = current.derived_concepts;
        std::uint64_t left_roles = current.derived_roles;
        for (std::size_t i = 0; i < node.test.size(); ++i) {
            const descriptor& item = node.test[i];
            const bool role_operand =
                item.type == equinox::nodes::set_type::role_subject ||
                item.type == equinox::nodes::set_type::role_object ||
                item.type == equinox::nodes::set_type::derived_role_subject ||
                item.type == equinox::nodes::set_type::derived_role_object;

            if (item.type == equinox::nodes::set_type::derived_concept &&
                item.operand >= left_concepts) {
                throw validation_error(
                    "test at node bit " + std::to_string(node.start) +
                    " references unavailable derived concept " +
                    std::to_string(item.operand));
            }
            if ((item.type == equinox::nodes::set_type::derived_role_subject ||
                 item.type == equinox::nodes::set_type::derived_role_object) &&
                item.operand >= left_roles) {
                throw validation_error(
                    "test at node bit " + std::to_string(node.start) +
                    " references unavailable derived role " +
                    std::to_string(item.operand));
            }

            // The seed merely initializes the running intersection. Each
            // later descriptor appends one derived concept; role steps also
            // append one derived role. Make those positions visible to the
            // next descriptor and to the left child's inherited context.
            if (i != 0) {
                ++left_concepts;
                if (role_operand) {
                    ++left_roles;
                }
            }
        }

        // Process left first by pushing right before left. Their inherited
        // path counts differ exactly as described above.
        pending.push_back({node.right,
                           current.derived_concepts,
                           current.derived_roles});
        pending.push_back({node.left, left_concepts, left_roles});
    }

    // Finally prove the reachable node intervals occupy the packed stream
    // exactly once, in a contiguous range beginning at bit zero. This catches
    // gaps, overlaps, hidden unreachable node bytes, and child pointers that
    // skip over part of the encoded tree.
    std::sort(intervals.begin(), intervals.end());
    std::uint64_t expected_start = 0;
    for (const auto& [start, end] : intervals) {
        if (start != expected_start) {
            throw validation_error("node stream has a gap or overlapping node near bit " +
                                   std::to_string(expected_start));
        }
        expected_start = end;
    }

    const std::uint64_t stream_bits =
        static_cast<std::uint64_t>(nodes_.bytes_.size()) * 8;
    if ((expected_start + 7) / 8 != nodes_.bytes_.size()) {
        throw validation_error("node stream contains bytes not occupied by the tree");
    }
    for (std::uint64_t bit = expected_start; bit < stream_bits; ++bit) {
        std::uint64_t position = bit;
        std::uint32_t padding = 0;
        if (!nodes_.read_bits_(position, 1, padding) || padding != 0) {
            throw validation_error("node stream has nonzero trailing padding bits");
        }
    }
}

// --------------------------------------------------------------------------
// Write a version-1 tree envelope
// --------------------------------------------------------------------------
//
// The method performs all nested serialization in memory first. That way a
// failure to serialize nodes or leafs emits no partial outer record. Once the
// payload exists, its digest is calculated and the envelope is written in
// order: magic, byte-order marker, version, payload byte count, payload, and
// 32 digest bytes. The destination stream itself can still fail partway
// through, as no stream format can roll back bytes already written.
bool tree::write(std::ostream& out) const {
    try {
        if (!static_cast<bool>(*this)) {
            log_error("tree::write", "cannot write an empty tree");
            return false;
        }

        // Build exactly the payload that will be hashed. Each nested record
        // is self-delimiting through its own magic and length fields.
        std::string payload;
        if (!make_payload(goal_id_, nodes_, leafs_, payload)) {
            log_error("tree::write", "could not serialize tree payload");
            return false;
        }

        // The wire length is uint64. A std::string cannot normally exceed
        // that on supported targets, but check before converting so the
        // record never advertises a truncated payload length.
        if constexpr (sizeof(std::size_t) > sizeof(std::uint64_t)) {
            if (payload.size() > static_cast<std::size_t>(
                                     std::numeric_limits<std::uint64_t>::max())) {
                log_error("tree::write", "tree payload is too large");
                return false;
            }
        }
        const std::uint64_t payload_size =
            static_cast<std::uint64_t>(payload.size());

        // Hash only the payload, not the envelope header or digest. The
        // reader performs the same calculation before parsing nested counts.
        std::array<unsigned char, picosha2::k_digest_size> digest{};
        picosha2::hash256(payload.begin(), payload.end(),
                          digest.begin(), digest.end());

        // These fixed fields use native byte order. The one-byte endianness
        // marker is read before them, so incompatible readers can reject the
        // record before interpreting any multi-byte value.
        const std::uint8_t byte_order = native_order_marker();
        if (byte_order == 0) {
            log_error("tree::write",
                      "the host byte order is not supported by the tree format");
            return false;
        }
        const std::uint32_t version = kFormatVersion;

        if (!write_bytes(out, kMagic, kMagicSize) ||
            !write_scalar(out, byte_order) ||
            !write_scalar(out, version) ||
            !write_scalar(out, payload_size) ||
            !write_bytes(out, payload.data(), payload.size()) ||
            !write_bytes(out,
                         reinterpret_cast<const char*>(digest.data()),
                         digest.size())) {
            log_error("tree::write", "output stream failed while writing record");
            return false;
        }

        return static_cast<bool>(out);
    } catch (const std::exception& error) {
        log_exception("tree::write", error);
        return false;
    } catch (...) {
        log_unknown_exception("tree::write");
        return false;
    }
}

// --------------------------------------------------------------------------
// Read one tree envelope transactionally
// --------------------------------------------------------------------------
//
// The current tree is left untouched until every outer check, nested record,
// and semantic constructor validation succeeds. The stream is not rewound on
// failure: this matters to callers reading a sequence of records. The
// `magic_read` output is true once even one byte has been consumed while
// attempting to read the magic, so callers can distinguish clean EOF at a
// record boundary from truncated or unexpected trailing bytes.
bool tree::read(std::istream& in, bool& magic_read) {
    magic_read = false;

    try {
        // Step 1: identify the record. Record whether any byte was consumed,
        // even if the complete magic was not available or did not match. A
        // zero-byte read at EOF is a clean boundary between tree records;
        // partial magic at EOF is a truncated tree and must remain a failure.
        std::array<char, kMagicSize> read_magic{};
        try {
            in.read(read_magic.data(), static_cast<std::streamsize>(kMagicSize));
        } catch (...) {
            // Streams with an exception mask may throw on the short read
            // used to discover EOF. Preserve the consumed-byte fact before
            // deciding whether it was the expected zero-byte EOF boundary.
            magic_read = in.gcount() != 0;
            if (!magic_read && in.eof() && !in.bad()) {
                return false;
            }
            // A partial magic or a non-EOF I/O exception is not a clean
            // boundary. Let the outer handler log it and return false.
            throw;
        }
        magic_read = in.gcount() != 0;
        if (!in || std::memcmp(read_magic.data(), kMagic, kMagicSize) != 0) {
            // A zero-byte read at EOF is the expected end-of-sequence probe
            // made by boost::read(). Do not log that normal boundary as a
            // malformed tree. Any consumed byte or non-EOF stream failure is
            // still an actual missing, incorrect, or truncated magic.
            if (magic_read || !in.eof() || in.bad()) {
                log_error("tree::read", "missing or incorrect tree magic");
            }
            return false;
        }
        // A complete matching magic was read. magic_read is already true and
        // stays true if any later part of this tree record fails.

        // Step 2: read the single-byte order marker before any native-order
        // multi-byte fields. Unknown markers and cross-endian input are
        // rejected here; do not read the version or payload size afterward.
        std::uint8_t byte_order = 0;
        if (!read_scalar(in, byte_order)) {
            log_error("tree::read", "truncated endianness marker");
            return false;
        }
        if (byte_order != 1 && byte_order != 2) {
            log_error("tree::read", "unknown endianness marker");
            return false;
        }
        const std::uint8_t local_order = native_order_marker();
        if (local_order == 0) {
            log_error("tree::read",
                      "the host byte order is not supported by the tree format");
            return false;
        }
        if (byte_order != local_order) {
            log_error("tree::read",
                      "endianness mismatch: the tree was written on a machine with a different byte order");
            return false;
        }

        // Step 3: accept only the currently supported envelope version.
        std::uint32_t version = 0;
        if (!read_scalar(in, version)) {
            log_error("tree::read", "truncated format version");
            return false;
        }
        if (version != kFormatVersion) {
            log_error("tree::read", "unsupported tree format version");
            return false;
        }

        // Step 4: read the payload size, then ensure it is representable by
        // this host and by the string that will hold it. It is still
        // untrusted, so the payload is read in bounded chunks below.
        std::uint64_t payload_size_wire = 0;
        if (!read_scalar(in, payload_size_wire)) {
            log_error("tree::read", "truncated payload size");
            return false;
        }
        if (payload_size_wire > static_cast<std::uint64_t>(
                                    std::numeric_limits<std::size_t>::max())) {
            log_error("tree::read", "payload size does not fit in memory index type");
            return false;
        }

        std::string payload;
        const std::size_t payload_size =
            static_cast<std::size_t>(payload_size_wire);
        if (payload_size > payload.max_size()) {
            log_error("tree::read", "payload size exceeds string capacity");
            return false;
        }
        payload.resize(payload_size);
        if (!read_bytes(in, payload.data(), payload.size())) {
            log_error("tree::read", "truncated tree payload");
            return false;
        }

        // Step 5: read and verify the payload digest before parsing its goal
        // id or nested array counts. This catches corruption before those
        // values can influence allocations in nodes::read() or leafs::read().
        std::array<unsigned char, picosha2::k_digest_size> stored_digest{};
        if (!read_bytes(in,
                        reinterpret_cast<char*>(stored_digest.data()),
                        stored_digest.size())) {
            log_error("tree::read", "truncated payload digest");
            return false;
        }

        std::array<unsigned char, picosha2::k_digest_size> actual_digest{};
        picosha2::hash256(payload.begin(), payload.end(),
                          actual_digest.begin(), actual_digest.end());
        if (stored_digest != actual_digest) {
            log_error("tree::read", "payload SHA-256 digest does not match");
            return false;
        }

        // Step 6: parse nested records from the authenticated payload. Each
        // reader consumes exactly its own record and builds into a temporary
        // object, preserving this tree until all three payload pieces pass.
        std::istringstream payload_stream(payload,
                                          std::ios::in | std::ios::binary);
        std::uint32_t goal_id = 0;
        if (!read_scalar(payload_stream, goal_id)) {
            log_error("tree::read", "payload is missing its goal id");
            return false;
        }

        equinox::nodes node_data;
        if (!node_data.read(payload_stream)) {
            log_error("tree::read", "could not read node record from payload");
            return false;
        }

        equinox::leafs leaf_data;
        if (!leaf_data.read(payload_stream)) {
            log_error("tree::read", "could not read leaf record from payload");
            return false;
        }

        // Step 7: nested readers must account for every payload byte. An
        // extra byte means the declared payload contains an unsupported
        // extension or malformed trailing data, so reject the whole record.
        if (payload_stream.peek() != std::char_traits<char>::eof()) {
            log_error("tree::read", "unexpected bytes remain in tree payload");
            return false;
        }
        if (payload_stream.bad()) {
            log_error("tree::read", "failed while checking payload boundary");
            return false;
        }

        // Step 8: constructor validation ensures both components are
        // nonempty. Its failure is logged there and represented by an empty
        // temporary tree. Do not replace *this unless this succeeds.
        equinox::tree loaded(
            goal_id, std::move(node_data), std::move(leaf_data));
        if (!loaded) {
            log_error("tree::read", "decoded tree failed semantic validation");
            return false;
        }

        // Step 9: commit the fully validated temporary in one move. On every
        // earlier return or exception, this object's original contents stay
        // unchanged.
        *this = std::move(loaded);
        return true;
    } catch (const std::exception& error) {
        log_exception("tree::read", error);
        return false;
    } catch (...) {
        log_unknown_exception("tree::read");
        return false;
    }
}

} // namespace equinox
