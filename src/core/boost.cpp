// ============================================================================
//  boost.cpp
// ============================================================================
//
//  Implements the serialization of equinox::boost, declared in <boost.hpp>:
//
//      boost::write()   saves an ensemble to a binary stream
//      boost::read()    loads an ensemble from a binary stream
//
//  Everything else in the class (the constructors, the assignments, the
//  destructor and operator bool) is defaulted or defined in the header, so
//  there is nothing to write for it here.
//
//  THE RECORD
//
//      +-------------------------+-----------+----------------------------+
//      | part                    | size      | written by                 |
//      +-------------------------+-----------+----------------------------+
//      | "EQUINOX-BOOST-START"   | 19 bytes  | this file                  |
//      | number of trees         | 8 bytes   | this file                  |
//      | tree 0, tree 1, ...     | varies    | equinox::tree::write()     |
//      | "EQUINOX-BOOST-END"     | 17 bytes  | this file                  |
//      +-------------------------+-----------+----------------------------+
//
//  An empty ensemble is valid. Its record is the start marker, a count of 0
//  and the end marker: 19 + 8 + 17 = 44 bytes.
//
//  WHO CHECKS WHAT
//
//  This layer only frames a sequence of trees. Each tree record carries its
//  own version, endianness byte and SHA-256 digest, and equinox::tree checks
//  them. So none of those appear here.
//
//  BYTE ORDER
//
//  The tree count is written in the machine's native byte order, and the
//  record holds no endianness marker of its own. Nothing is ever
//  byte-swapped: a record with at least one tree cannot be read on a machine
//  with a different byte order. read() then fails in one of two places:
//
//    * the misread count is impossibly large, and is rejected here; or
//    * tree::read() sees the first tree's endianness byte, logs the mismatch
//      and returns false.
//
//  (An empty record has a count of 0, which reads the same in either order.)
//
//  ERRORS
//
//  Both functions report failure by returning false, after writing the reason
//  to std::clog. No exception leaves them because of bad data or a bad stream.
//
//  STREAMS
//
//  The caller must open file streams with std::ios::binary. Otherwise some
//  platforms translate newline bytes and corrupt the record.
//
// ============================================================================

#include <boost.hpp>   // equinox::boost (this also brings in equinox::tree)

#include <cstring>     // std::memcmp, to compare the markers byte by byte
#include <exception>   // std::exception
#include <iostream>    // std::clog, std::istream, std::ostream
#include <sstream>     // std::ostringstream, the in-memory write buffer
#include <string>      // std::string
#include <utility>     // std::move

namespace equinox {

// ----------------------------------------------------------------------------
// Private to this file
//
// Names in an unnamed namespace cannot be seen from other .cpp files, so they
// cannot clash with names used elsewhere (tree.cpp has markers of its own).
// ----------------------------------------------------------------------------
namespace {

// The marker that opens a boost record. It lets read() notice at once that it
// has been given something else.
constexpr char magic_start[] = "EQUINOX-BOOST-START";

// The marker that closes a boost record. Finding it after the last tree shows
// that the record is complete and that the count matched the trees.
constexpr char magic_end[] = "EQUINOX-BOOST-END";

// The number of bytes of each marker AS STORED. A string literal ends with a
// hidden '\0', which sizeof counts but which is NOT serialized, hence "- 1".
// The type is std::streamsize because that is what stream read() and write()
// expect.
constexpr std::streamsize magic_start_size = sizeof(magic_start) - 1;
constexpr std::streamsize magic_end_size = sizeof(magic_end) - 1;

// ----------------------------------------------------------------------------
// read_marker
//
// Reads `size` bytes from `in` and tells whether they are all there and equal
// to `marker`. Used for both the start and the end marker.
//
// `size` must not exceed sizeof(magic_start), the longer of the two markers,
// because that is the size of the local buffer.
// ----------------------------------------------------------------------------
bool read_marker(std::istream& in, const char* marker, std::streamsize size) {
    // Room for the longer marker. "= {}" fills it with zeros, so it never
    // holds indeterminate values.
    char bytes[sizeof(magic_start)] = {};

    // in.read() returns the stream, which converts to false if fewer than
    // `size` bytes were available. Because && stops at the first false
    // operand, a truncated record is never compared.
    //
    // std::memcmp returns 0 when the two blocks are identical. It compares
    // raw bytes and does not look for a terminating '\0'.
    return in.read(bytes, size) &&
           std::memcmp(bytes, marker, static_cast<std::size_t>(size)) == 0;
}

} // namespace

// ----------------------------------------------------------------------------
// write
//
// Writes one boost record to `out`. Returns true on success.
//
// The record is first assembled in memory and only then copied to `out`. If a
// tree fails to serialize half way through, `out` has not been touched, so it
// never receives a record that stops in the middle for that reason.
//
// (A failure of `out` itself during the final copy, such as a full disk, can
// still leave part of the record behind. No buffering can prevent that.)
//
// It is const: the model is not changed.
// ----------------------------------------------------------------------------
bool boost::write(std::ostream& out) const {
    // Everything is inside the try block, so that an allocation failure or an
    // exception from a stream becomes a `false` result.
    try {
        // The in-memory stream the record is built in. Binary mode, so bytes
        // are stored exactly as given.
        std::ostringstream buffer(std::ios::binary);

        // ---- Part 1: the start marker ----
        // write() copies raw bytes. operator<< is not used anywhere here,
        // because it formats values as text.
        buffer.write(magic_start, magic_start_size);

        // ---- Part 2: the number of trees ----
        // Stored as exactly 64 bits, whatever the size of std::size_t on this
        // machine. 0 is allowed.
        const std::uint64_t count = ensemble_.size();

        // write() takes a char pointer, so the bytes of the integer are
        // viewed as chars. They go out in the machine's native order.
        buffer.write(reinterpret_cast<const char*>(&count), sizeof(count));

        // ---- Part 3: the trees ----
        // In vector order, which is training order. read() keeps that order.
        // The loop does nothing for an empty ensemble.
        for (const tree& member : ensemble_) {
            // tree::write() writes one complete tree record. It returns false
            // for an empty (invalid) tree or on a failure of its own.
            if (!member.write(buffer)) {
                // Give up. `buffer` is discarded and `out` is untouched.
                std::clog << "boost::write: a tree could not be written\n";
                return false;
            }
        }

        // ---- Part 4: the end marker ----
        buffer.write(magic_end, magic_end_size);

        // A stream remembers that any earlier write failed, so one check here
        // covers all the writes this function made into the buffer.
        if (!buffer) {
            std::clog << "boost::write: could not assemble the record\n";
            return false;
        }

        // ---- Hand the finished record to the caller's stream ----
        // str() returns a copy of the bytes. The string may contain '\0'
        // bytes, so it is written with its length, not as a C string.
        const std::string record = buffer.str();
        out.write(record.data(), static_cast<std::streamsize>(record.size()));

        // Did the caller's stream accept it? (This does not flush the stream,
        // so an error may still show up when the caller flushes or closes it.)
        if (!out) {
            std::clog << "boost::write: could not write to the stream\n";
            return false;
        }
        return true;
    } catch (const std::exception& error) {
        // Standard exceptions, such as std::bad_alloc, have a message.
        std::clog << "boost::write: " << error.what() << '\n';
        return false;
    } catch (...) {
        // Anything else has no message to show.
        std::clog << "boost::write: unknown error\n";
        return false;
    }
}

// ----------------------------------------------------------------------------
// read
//
// Reads one boost record from `in` and replaces the ensemble with it. Returns
// true on success.
//
// ALL OR NOTHING: the trees are collected in a local vector, and ensemble_ is
// changed only after the end marker has been checked. On any failure the
// model is exactly as it was before the call.
//
// The STREAM is not restored on failure: some of its bytes have been consumed.
// On success it is left just after the end marker, so another object stored
// after the model can be read next.
// ----------------------------------------------------------------------------
bool boost::read(std::istream& in) {
    // As in write(), any exception is turned into a `false` result.
    try {
        // ---- Part 1: the start marker ----
        // If it is missing or different, this is not a boost record.
        if (!read_marker(in, magic_start, magic_start_size)) {
            std::clog << "boost::read: missing or wrong start marker\n";
            return false;
        }

        // ---- Part 2: the number of trees ----
        std::uint64_t count = 0;

        // Read the 8 bytes straight into the integer, in native order. The
        // test fails if the stream ends before all 8 have arrived.
        if (!in.read(reinterpret_cast<char*>(&count), sizeof(count))) {
            std::clog << "boost::read: truncated tree count\n";
            return false;
        }

        // The new trees are gathered here, not in ensemble_.
        ensemble loaded;

        // A count larger than a vector can ever hold is certainly wrong. It
        // comes from a corrupt record, or from one written with the other
        // byte order, whose small count reads here as an enormous number. The
        // message names both, because the two cannot be told apart here.
        if (count > static_cast<std::uint64_t>(loaded.max_size())) {
            std::clog << "boost::read: tree count is too large (corrupt "
                         "record, or endianness mismatch)\n";
            return false;
        }

        // ---- Part 3: the trees ----
        // Deliberately NO loaded.reserve(count). The count comes from the
        // stream and nothing has verified it: a corrupt value could ask for a
        // huge amount of memory. Instead the vector grows only as trees are
        // actually read, and a count that is too big simply fails when the
        // data runs out.
        for (std::uint64_t i = 0; i < count; ++i) {
            // A fresh, empty tree to read into.
            tree member;
            bool tree_magic_read = false;

            // tree::read() consumes exactly one tree record and does its own
            // checks (magic, version, digest and validity). The magic flag is
            // required by tree::read() so callers can distinguish a missing
            // tree record from a truncated/corrupt one.
            if (!member.read(in, tree_magic_read)) {
                // `loaded` is discarded, so ensemble_ keeps its old trees.
                std::clog << "boost::read: could not read tree " << i << '\n';
                return false;
            }

            // Move the tree into the list: its node and leaf vectors are
            // handed over, not copied.
            loaded.push_back(std::move(member));
        }

        // ---- Part 4: the end marker ----
        // A wrong marker here means the record is damaged, for example the
        // count is smaller than the number of trees actually stored.
        if (!read_marker(in, magic_end, magic_end_size)) {
            std::clog << "boost::read: missing or wrong end marker\n";
            return false;
        }

        // ---- Success ----
        // Every check passed: replace the old ensemble in one step. For an
        // empty record this leaves the model empty.
        ensemble_ = std::move(loaded);
        return true;
    } catch (const std::exception& error) {
        std::clog << "boost::read: " << error.what() << '\n';
        return false;
    } catch (...) {
        std::clog << "boost::read: unknown error\n";
        return false;
    }
}

} // namespace equinox
