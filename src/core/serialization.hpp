// ============================================================================
//  serialization.hpp
// ============================================================================
//
//  Private metadata shared by PhantomX's native binary model serializers.
//
//  Model records contain native binary integers and floating-point values.
//  Every record stores the writer's byte order before any multi-byte field.
//  Readers compare that marker with their own byte order before interpreting
//  the rest of the record.
//
//  Configuration JSON does not use this metadata: it is text, so its strings
//  and JSON syntax are independent of machine endianness.
//
// ============================================================================

#ifndef EQUINOX_SERIALIZATION_HPP
#define EQUINOX_SERIALIZATION_HPP

#include <cstdint>

namespace equinox {

// These numeric values are part of the private on-disk format. Do not renumber
// them without also changing the relevant model format version.
enum class endianness : std::uint8_t {
    little = 1,
    big = 2,
};

// The marker is intentionally one byte. This assertion protects the binary
// format if the enum declaration is edited in the future.
static_assert(sizeof(endianness) == sizeof(std::uint8_t));

// Detect the byte order of the host running the reader or writer. The marker
// itself is one byte, so this check can happen safely before reading any
// native-endian uint32_t, uint64_t, int32_t, or double.
inline endianness native_endianness() noexcept {
    const std::uint16_t value = 0x0001;
    const auto* bytes = reinterpret_cast<const std::uint8_t*>(&value);
    return bytes[0] == 0x01 ? endianness::little : endianness::big;
}

} // namespace equinox

#endif // EQUINOX_SERIALIZATION_HPP
