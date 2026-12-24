// ============================================================================
//  common/json_utils.hpp
// ============================================================================
//
//  Duplicate-free JSON parsing, shared by the Equinox tools (thinker and
//  learner). Header only: there is no json_utils.cpp.
// ============================================================================

#ifndef EQUINOX_JSON_UTILS_HPP
#define EQUINOX_JSON_UTILS_HPP

#include <set>                 // std::set (keys seen in one object)
#include <stdexcept>           // std::runtime_error (reporting a duplicate key)
#include <string>              // std::string
#include <vector>              // std::vector (stack of key sets)

#include <nlohmann/json.hpp>   // JSON parsing library

namespace equinox {

// Parses JSON text like json::parse(), but REFUSES any object that repeats a
// key. Throws std::runtime_error for a repeated key, and the library's own
// exception for malformed JSON.
//
// Why this is needed: json::parse() silently keeps only the LAST of two equal
// keys, so afterwards there is no way to tell that there were two. The check
// must therefore happen WHILE the text is being read, which is what the
// parser callback below is for.
//
// `inline` is required because the body lives in a header: it lets every .cpp
// file that includes this header carry the definition without the linker
// complaining that the function is defined more than once.
inline nlohmann::json parse_no_duplicates(const std::string& text) {
    using json = nlohmann::json;  // shorter name, local to this function

    // One set of keys for each object that is currently OPEN, used as a
    // stack: the innermost object's set is at the back. A nested object may
    // reuse a key of the object around it, which is why one set is not enough.
    std::vector<std::set<std::string>> open_objects;

    // The parser calls this as it reads. `parsed` holds the key's name for a
    // `key` event. The first argument (the nesting depth) is not needed.
    // Returning true means "keep what was just read".
    const auto check = [&open_objects](int, json::parse_event_t event, json& parsed) {
        if (event == json::parse_event_t::object_start) {
            open_objects.emplace_back();  // a new object: no keys seen yet
        } else if (event == json::parse_event_t::object_end) {
            open_objects.pop_back();      // object finished: forget its keys
        } else if (event == json::parse_event_t::key) {
            const std::string key = parsed.get<std::string>();
            // insert().second is false when the key was already in the set.
            if (!open_objects.back().insert(key).second) {
                throw std::runtime_error("duplicate key '" + key + "'");
            }
        }
        return true;
    };

    return json::parse(text, check);
}

}  // namespace equinox

#endif  // EQUINOX_JSON_UTILS_HPP
