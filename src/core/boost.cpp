// ============================================================================
//  boost.cpp
// ============================================================================
//
//  Implements the serialization of equinox::boost, declared in <boost.hpp>.
//  The layout of a record is described there.
//
// ============================================================================

#include <boost.hpp>   // equinox::boost

#include <cstring>     // std::memcmp
#include <exception>   // std::exception
#include <iostream>    // std::clog, std::istream, std::ostream
#include <sstream>     // std::ostringstream
#include <string>      // std::string
#include <utility>     // std::move

namespace equinox {

namespace {

// The record markers. The '\0' ending each array is NOT serialized, hence the
// "sizeof - 1" sizes below.
constexpr char magic_start[] = "EQUINOX-BOOST-START";
constexpr char magic_end[] = "EQUINOX-BOOST-END";

constexpr std::streamsize magic_start_size = sizeof(magic_start) - 1;
constexpr std::streamsize magic_end_size = sizeof(magic_end) - 1;

// Reads `size` bytes (at most the size of the start marker) and tells whether
// they are all there and equal to `marker`.
bool read_marker(std::istream& in, const char* marker, std::streamsize size) {
    char bytes[sizeof(magic_start)] = {};
    // A truncated stream makes read() fail, so nothing partial is compared.
    return in.read(bytes, size) &&
           std::memcmp(bytes, marker, static_cast<std::size_t>(size)) == 0;
}

} // namespace

// Writes one boost record. It is assembled in memory first, so that a tree
// that fails to serialize leaves `out` untouched.
bool boost::write(std::ostream& out) const {
    try {
        std::ostringstream buffer(std::ios::binary);

        buffer.write(magic_start, magic_start_size);

        // The number of trees, in the host's byte order. 0 is allowed.
        const std::uint64_t count = ensemble_.size();
        buffer.write(reinterpret_cast<const char*>(&count), sizeof(count));

        for (const tree& member : ensemble_) {
            // tree::write() rejects invalid trees and logs the reason.
            if (!member.write(buffer)) {
                std::clog << "boost::write: a tree could not be written\n";
                return false;
            }
        }

        buffer.write(magic_end, magic_end_size);
        if (!buffer) {
            std::clog << "boost::write: could not assemble the record\n";
            return false;
        }

        const std::string record = buffer.str();
        out.write(record.data(), static_cast<std::streamsize>(record.size()));
        if (!out) {
            std::clog << "boost::write: could not write to the stream\n";
            return false;
        }
        return true;
    } catch (const std::exception& error) {
        std::clog << "boost::write: " << error.what() << '\n';
        return false;
    } catch (...) {
        std::clog << "boost::write: unknown error\n";
        return false;
    }
}

// Reads one boost record. ALL OR NOTHING: ensemble_ changes only if the whole
// record is good. Nothing past the end marker is consumed.
bool boost::read(std::istream& in) {
    try {
        if (!read_marker(in, magic_start, magic_start_size)) {
            std::clog << "boost::read: missing or wrong start marker\n";
            return false;
        }

        std::uint64_t count = 0;
        if (!in.read(reinterpret_cast<char*>(&count), sizeof(count))) {
            std::clog << "boost::read: truncated tree count\n";
            return false;
        }

        ensemble loaded;
        if (count > loaded.max_size()) {
            std::clog << "boost::read: tree count is too large\n";
            return false;
        }

        // No reserve(count): the count is not verified, and a corrupt one
        // must not cause a huge allocation. The vector grows as trees arrive.
        for (std::uint64_t i = 0; i < count; ++i) {
            tree member;
            // tree::read() does its own checks and logs the reason.
            if (!member.read(in)) {
                std::clog << "boost::read: could not read tree " << i << '\n';
                return false;
            }
            loaded.push_back(std::move(member));
        }

        if (!read_marker(in, magic_end, magic_end_size)) {
            std::clog << "boost::read: missing or wrong end marker\n";
            return false;
        }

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
