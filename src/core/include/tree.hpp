// =========================================================================
// tree.hpp
// =========================================================================
//
// The decision tree of Equinox (the model). It is the learning model that
// replaces the clause.
//
//   * There are NO variables anywhere. Generalisation is handled by a
//     separate mechanism.
//   * A decision tree is made of
//       - a vector of nodes (leafs included), and
//       - a vector of leafs, used for generating goal tuples.
//   * The inference and training sides are the classes tree, node and leaf
//     of the namespaces equinox::thinker (<thinker/tree.hpp>) and
//     equinox::learner (<learner/tree.hpp>). Inside those
//     namespaces `tree` means the thinker's or learner's tree; the model
//     itself is always written equinox::tree (likewise node and leaf).
//   * The model classes make their thinker and learner counterparts friends,
//     so these can read the private data.
//
// The algorithm is not specified yet: this file only defines the layout.
//
// -------------------------------------------------------------------------
// Binary format, version 1 (a whole tree)
// -------------------------------------------------------------------------
//
//     magic bytes          "EQUINOX-DT" (10 bytes, no terminating '\0')
//     uint8                writer endianness (enum from serialization.hpp)
//     uint32               format version (1)
//     uint64               payload size in bytes
//     byte[payload size]   payload
//     byte[32]             SHA-256 digest of the payload (picosha2.h)
//
// The payload is:
//
//     uint32               goal id
//     uint64               node count
//     uint64               leaf count
//     node records         node count of them, in vector order
//     leaf records         leaf count of them, in vector order
//
// Each node and leaf serializes itself: node::write()/read() and
// leaf::write()/read() own the whole record, including its magic bytes
// ("EQUINOX-DN" for a node, "EQUINOX-DL" for a leaf). The tree only calls
// them, in order, and never writes or checks these magic bytes itself. The
// record formats are described in <node.hpp> and <leaf.hpp>.
//
// Byte order: everything multi-byte, including the fields inside node and
// leaf payloads, uses the writer's native order. Only the tree stores the
// endianness byte. There is NO byte swapping: tree::read() rejects a tree
// whose byte order differs from this machine's, so a file can only be read
// on a machine with the same byte order as the one that wrote it.
//
// SHA-256 detects corruption but does not authenticate who wrote the file.
// Streams must be opened with std::ios::binary.
// =========================================================================

#ifndef EQUINOX_TREE_HPP
#define EQUINOX_TREE_HPP

#include <cstdint>     // std::uint32_t
#include <iosfwd>      // std::istream, std::ostream
#include <stdexcept>   // std::runtime_error
#include <vector>      // std::vector

#include <leaf.hpp>    // equinox::leaf, equinox::leafs
#include <node.hpp>    // equinox::node, equinox::nodes

namespace equinox {

// The inference and training sides of tree. Only declared here, so that
// tree can name them as friends.
namespace thinker { class tree; }
namespace learner { class tree; }

// The decision tree itself. It owns its nodes and leafs, which are private.
// thinker::tree and learner::tree are friends, so they can access them. A
// default-constructed tree is empty (converts to false).
class tree {
public:

    // Thrown by the constructor's validation for every broken rule. what()
    // says which rule was broken. The constructor catches it itself, so it
    // never reaches the caller.
    struct validation_error : public std::runtime_error {
        // Inherit std::runtime_error's constructors, so no code is needed.
        using std::runtime_error::runtime_error;
    };

    // Makes an empty tree (converts to false) with goal id 0.
    tree() = default;

    // Makes a tree for the goal `goal_id` from a list of nodes and a list of
    // leafs. The lists are taken BY VALUE, so the caller may copy or move
    // them in. Every 32-bit value is a legal goal id.
    //
    // This constructor is the ONE place where a tree is validated
    // semantically. If the tree is still empty after the call, validation
    // failed.
    //
    // Implement in tree.cpp as follows:
    //   1. Inside a try block, check node_list and leaf_list BEFORE touching
    //      any member. Throw validation_error, with a message naming the
    //      broken rule, when:
    //        a. node_list is empty;
    //        b. leaf_list is empty.
    //      node and leaf hold no data yet, so there are no other rules. Add
    //      the rules about their contents here once they have members.
    //   2. If every rule passes, set goal_id_ to goal_id and move node_list
    //      into nodes_ and leaf_list into leafs_.
    //   3. Catch everything. Write the reason to std::clog (what() for a
    //      std::exception, a fixed message otherwise) and leave nodes_ and
    //      leafs_ empty and goal_id_ 0. Do not rethrow.
    //
    // The caller detects failure with `if (!t)`.
    // Needs <iostream> in tree.cpp for std::clog, and <utility> for
    // std::move.
    tree(std::uint32_t goal_id, nodes node_list, leafs leaf_list);

    // The id of the goal this tree predicts (0 for an empty tree).
    std::uint32_t goal_id() const noexcept;

    // Tells whether the tree holds anything.
    //
    // Returns false if and only if ALL the members are empty, that is,
    // `nodes_` is empty AND `leafs_` is empty (the goal id is not looked at). Returns true if at least one of
    // the two vectors has an element.
    //
    // It only reads the tree (const) and never throws (noexcept). It does not
    // check that the nodes and leafs are consistent with each other.
    // `explicit` allows `if (t)` but no silent conversion to a number.
    //
    // Implement in tree.cpp.
    explicit operator bool() const noexcept;

    // Writes the whole tree in the binary format described at the top.
    //   1. If the tree is empty, write nothing and return false.
    //   2. Build the payload in a std::ostringstream (binary): goal id,
    //      node count, leaf count, then call write() on every node and every
    //      leaf. Each call writes its complete record, magic bytes included.
    //      Stop and return false if one fails.
    //   3. Compute the digest of the payload string:
    //        std::array<unsigned char, 32> digest;
    //        picosha2::hash256(payload.begin(), payload.end(),
    //                          digest.begin(), digest.end());
    //   4. Write magic, endianness, version 1, payload size, payload and
    //      digest to `out`.
    //
    // Returns true if `out` is still good afterwards. Catch everything,
    // log the reason to std::clog and return false.
    bool write(std::ostream& out) const;

    // Replaces this tree with one read from `in`.
    //   1. Read the magic; reject it if it is not "EQUINOX-DT".
    //   2. Read the endianness byte; reject unknown enum values. If it
    //      differs from this machine's order, write a message to std::clog
    //      saying so, for example
    //          "tree::read: endianness mismatch: the tree was written on a
    //           machine with a different byte order"
    //      and return false. Nothing is byte-swapped, and nothing after
    //      this byte is read.
    //   3. Read the version; reject anything but 1.
    //   4. Read the payload size, then exactly that many bytes. The size is
    //      not yet verified, so read in chunks instead of allocating it all
    //      at once, and reject a size that does not fit std::size_t.
    //   5. Read the 32-byte digest and compare it with the SHA-256 of the
    //      payload. Do this BEFORE parsing counts or allocating vectors.
    //   6. Parse the payload through a std::istringstream. Read the goal id
    //      first. Reject a count
    //      larger than payload size / 10 (a record is at least 10 bytes).
    //      Call read(payload_stream, false) on each node, then each leaf,
    //      into TEMPORARY vectors. Each call reads and checks its complete
    //      record, magic bytes included; return false if one fails. The
    //      second argument (swap_bytes) is
    //      always false, because step 2 has already rejected a mismatch.
    //   7. Reject any bytes left over in the payload.
    //   8. Build a temporary tree from the temporary vectors:
    //        tree loaded(goal_id, std::move(node_list), std::move(leaf_list));
    //      If `!loaded`, validation failed: return false.
    //   9. Only now move-assign: *this = std::move(loaded);
    //
    // Consume exactly one tree (a boost ensemble may follow it with more
    // data). Returns true on success. On any failure, catch everything, log
    // the reason to std::clog, return false and leave this tree UNCHANGED.
    bool read(std::istream& in);

private:
    friend class thinker::tree;
    friend class learner::tree;

    // The goal this tree predicts. 0 while the tree is empty.
    std::uint32_t goal_id_ = 0;

    // All the nodes of the tree, leafs included.
    nodes nodes_;

    // The leafs used for generating goal tuples.
    leafs leafs_;
};

} // namespace equinox

#endif // EQUINOX_TREE_HPP
