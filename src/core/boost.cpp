// ============================================================================
//  boost.cpp
// ============================================================================
//
//  Implements the deliberately thin serialization layer of equinox::boost.
//  A boost is only a sequence container here; clause owns the format and
//  validation of each individual member.
//
// ============================================================================

#include <boost.hpp>

#include <cstdint>
#include <iostream>
#include <limits>
#include <sstream>
#include <utility>

namespace equinox {

namespace {

// The outer format has no metadata other than this count.  Writing the fixed
// width type directly keeps the model framing independent of size_t, whose
// width is platform-dependent.  The clause records that follow contain their
// own endianness markers; the count intentionally has no separate marker as
// specified by the boost format.
bool write_count(std::ostream& out, std::uint64_t count) {
    out.write(reinterpret_cast<const char*>(&count), sizeof count);
    return static_cast<bool>(out);
}

bool read_count(std::istream& in, std::uint64_t& count) {
    in.read(reinterpret_cast<char*>(&count), sizeof count);
    return static_cast<bool>(in);
}

} // namespace

// ----------------------------------------------------------------------------
// boost::write
// ----------------------------------------------------------------------------
//
// Construct the complete byte sequence in a temporary binary string stream
// before touching the caller's stream.  This is useful for two reasons:
//
//   1. A clause later in the ensemble may be invalid or may encounter an I/O
//      failure.  In that case the caller receives no half-written outer
//      record from this function.
//   2. clause::write() already knows how to assemble its own self-contained
//      record.  The boost layer can therefore simply concatenate those records
//      without inspecting or duplicating their internal format.
bool boost::write(std::ostream& out) const {
    try {
        std::ostringstream record(std::ios::out | std::ios::binary);

        // uint64_t makes the serialized count independent of size_t's width.
        // The checked conversion is defensive: a conforming vector cannot
        // normally contain more elements than uint64_t can describe, but the
        // check keeps the format contract explicit on unusual platforms.
        if (ensemble_.size() >
            static_cast<std::size_t>((std::numeric_limits<std::uint64_t>::max)())) {
            std::clog << "boost::write failed: ensemble is too large to serialize\n";
            return false;
        }
        if (!write_count(record, static_cast<std::uint64_t>(ensemble_.size()))) {
            return false;
        }

        // Each clause writes exactly one self-delimiting record.  Its own
        // writer rejects an invalid clause and performs its own digest work.
        for (const clause& member : ensemble_) {
            if (!member.write(record)) {
                std::clog << "boost::write failed: a clause could not be serialized\n";
                return false;
            }
        }

        const std::string bytes = record.str();
        out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
        return static_cast<bool>(out);
    } catch (const std::exception& error) {
        std::clog << "boost::write failed: " << error.what() << '\n';
        return false;
    } catch (...) {
        std::clog << "boost::write failed: unknown error\n";
        return false;
    }
}

// ----------------------------------------------------------------------------
// boost::read
// ----------------------------------------------------------------------------
//
// Decode into a separate vector and commit only after every declared clause
// succeeds.  This gives boost the same useful replacement behavior as a
// well-formed value load: a truncated or corrupt incoming model cannot leave
// the object containing a partially loaded ensemble.
bool boost::read(std::istream& in) {
    try {
        std::uint64_t count = 0;
        if (!read_count(in, count)) {
            std::clog << "boost::read failed: stream ended before the clause count\n";
            return false;
        }

        // Check both conversions before reserve().  The first protects the
        // narrowing conversion; the second protects this vector's actual
        // allocation limit.  Neither check trusts a file-provided count.
        if (count > (std::numeric_limits<std::size_t>::max)() ||
            count > static_cast<std::uint64_t>(ensemble_.max_size())) {
            std::clog << "boost::read failed: clause count is too large\n";
            return false;
        }

        std::vector<clause> loaded;
        loaded.reserve(static_cast<std::size_t>(count));

        for (std::uint64_t index = 0; index < count; ++index) {
            clause member;
            if (!member.read(in)) {
                std::clog << "boost::read failed: clause " << index
                          << " could not be read\n";
                return false;
            }
            loaded.push_back(std::move(member));
        }

        ensemble_ = std::move(loaded);
        return true;
    } catch (const std::exception& error) {
        std::clog << "boost::read failed: " << error.what() << '\n';
        return false;
    } catch (...) {
        std::clog << "boost::read failed: unknown error\n";
        return false;
    }
}

} // namespace equinox
