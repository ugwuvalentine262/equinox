// =========================================================================
// state.cpp
// =========================================================================
//
// Implementation of equinox::state.
// See state.hpp for the public description, the JSON format, the data
// layout of the concept and role tables and the error handling policy
// (every constructor catches everything, clears its members and reports the
// reason through std::clog).
//
// Layout of this file
// -------------------
//   1. Internal helpers (anonymous namespace)  - not visible to other files
//   2. state                                   - constructors, lookups and
//                                                the validation/loading code
// =========================================================================

// ---- the header this file implements ---------------------------------
#include <state.hpp>

// ---- standard library --------------------------------------------------
#include <algorithm>  // std::sort, std::unique, std::binary_search
#include <array>      // std::array : key of the "roles already seen" table
#include <cstddef>    // std::size_t
#include <cstdint>    // std::uint32_t, std::uint64_t, std::int64_t
#include <iostream>   // std::clog
#include <iterator>   // std::back_inserter
#include <limits>     // std::numeric_limits
#include <map>        // std::map : scratch tables
#include <string>     // std::string, std::to_string
#include <utility>    // std::move, std::forward, std::pair, std::make_pair
#include <vector>     // std::vector

namespace equinox {

// ===================================================================
// 1. Internal helpers (invisible outside this file)
// ===================================================================
//
// Everything inside an anonymous namespace has internal linkage: other .cpp
// files cannot see it and it cannot clash with their names.
namespace {

// A note on which container is used where
// ---------------------------------------
//  * Data that LIVES ON inside a state (the two predicate tables, the
//    sorted constant vectors, the role index vectors) is stored in std::map
//    and sorted std::vector: built once, then only read.
//  * SCRATCH data that is thrown away when construction ends (the "already
//    seen" tables used to spot duplicates, the duplicate counters) lives in
//    std::map as well, which handles many insertions in O(log n) each.

// Throws a validation_error carrying `message`.
// [[noreturn]] tells the compiler that control never comes back from this
// function. That silences "control reaches end of non-void function"
// warnings and lets the optimiser treat the call as a dead end.
[[noreturn]] void fail(const std::string& message) {
    throw state::validation_error(message);
}

// Reads `value` as an integer >= 0 and returns it as std::uint64_t.
//
// Rejects (by throwing validation_error whose message mentions `what`):
//   * decimals such as 2.0 or 2.5 (nlohmann stores them as floating point),
//   * integers too big for 64 bits (nlohmann also stores those as floating
//     point),
//   * anything that is not a number (string, bool, null, array, object),
//   * negative integers.
// Zero IS accepted. It does NOT check an upper limit; the callers check the
// range that applies to them (32 bits, for predicates and constants
// alike).
std::uint64_t non_negative_integer(const nlohmann::json& value,
                                   const std::string& what) {
    // nlohmann holds a number as a double when it is written with a
    // fraction or exponent (2.0, 2.5, 1e3) AND when it is an integer too big
    // for 64 bits (e.g. 18446744073709551616). All of these are rejected, so
    // the message names both possible causes and shows the offending number
    // (dump() renders it back as JSON text) instead of calling it just a
    // "decimal".
    if (value.is_number_float()) {
        fail(what + " must be an integer between 0 and 18446744073709551615 "
             "written without a fraction or exponent, but " + value.dump() +
             " was given");
    }

    // At this point the value is either an integer or not a number at all.
    // (Booleans are NOT integers for nlohmann, so `true` is caught here.)
    if (!value.is_number_integer()) {
        fail(what + " must be a non-negative integer, but a JSON " +
             value.type_name() + " was given");
    }

    // nlohmann stores non-negative integers parsed from text as "unsigned"
    // and negative ones as "signed". (A json built in code from a plain int
    // is "signed" even when positive, so both representations must be
    // handled.)
    if (value.is_number_unsigned()) {
        // Read it as a 64-bit unsigned number; no information is lost.
        return value.get<std::uint64_t>();
    }

    // Signed branch: negative numbers, or positive numbers built in code.
    const std::int64_t s = value.get<std::int64_t>();
    if (s < 0) {
        fail(what + " must not be negative, but " + std::to_string(s) +
             " was given");
    }
    // s >= 0 here, so converting to unsigned preserves the value.
    return static_cast<std::uint64_t>(s);
}

// Reads a PREDICATE: any integer in 0 ... 0xffffffff. The value is returned
// untouched. Predicates and constants share the same range.
state::predicate_type read_predicate(const nlohmann::json& value,
                                     const std::string& what) {
    const std::uint64_t v = non_negative_integer(value, what);

    // `(std::numeric_limits<T>::max)()` is written with extra parentheses on
    // purpose: on Windows <windows.h> defines a function-like macro called
    // `max`, and the parentheses stop the macro from expanding there. It is
    // harmless everywhere else.
    constexpr std::uint64_t kMaxPredicate =
        (std::numeric_limits<state::predicate_type>::max)();
    if (v > kMaxPredicate) {
        fail(what + " is too large: " + std::to_string(v) +
             " exceeds the maximum of " + std::to_string(kMaxPredicate));
    }
    return static_cast<state::predicate_type>(v);
}

// Reads a CONSTANT: any integer in 0 ... 0xffffffff. The value is returned
// EXACTLY as written; nothing is added to it and no bit of it has a special
// meaning. There are no variables, so every argument is read by this function.
state::arg_type read_constant(const nlohmann::json& value,
                              const std::string& what) {
    // Rejects negatives, decimals and non-numbers.
    const std::uint64_t v = non_negative_integer(value, what);

    // The only limit is what fits in 32 bits. A larger number is rejected
    // instead of being silently truncated.
    constexpr std::uint64_t kMaxArg =
        (std::numeric_limits<state::arg_type>::max)();  // 0xffffffff
    if (v > kMaxArg) {
        fail(what + " is too large: " + std::to_string(v) +
             " exceeds the maximum constant of " + std::to_string(kMaxArg));
    }

    // Safe narrowing: v is known to fit in 32 bits.
    return static_cast<state::arg_type>(v);
}

// Checks that `entry` (one element of the "concepts" or "roles" array) is a
// JSON array with exactly `expected_size` elements.
//   where : a phrase identifying the entry, used in the messages.
void check_entry(const nlohmann::json& entry, std::size_t expected_size,
                 const std::string& where) {
    // The entry itself must be a JSON array, e.g. [10, 1].
    if (!entry.is_array()) {
        fail(where + " must be an array of " + std::to_string(expected_size) +
             " integers, but a JSON " + entry.type_name() + " was given");
    }

    // The size is fixed by the format: 2 for a concept, 3 for a role.
    if (entry.size() != expected_size) {
        fail(where + " has " + std::to_string(entry.size()) +
             " entries, but exactly " + std::to_string(expected_size) +
             " are required");
    }
}

// ---- duplicate bookkeeping ---------------------------------------------
//
// Repeated entries are dropped. Instead of one log line per duplicate (which
// could flood std::clog on big inputs) every predicate gets ONE summary line
// after its list has been read. This struct is what is remembered for one
// predicate until then.
struct duplicate_summary {
    std::size_t count = 0;                 // how many entries were dropped
    std::size_t first_duplicate_index = 0; // list index of the first repeat
    std::size_t first_original_index  = 0; // list index of the kept copy
    // The values of the first dropped entry as written in the JSON (constants are
    // stored that way too), without the predicate: one number for a concept, two for a
    // role. Used to print an example.
    state::arg_vector first_values;
};

// Notes that the entry at list index `duplicate_index` repeats the entry at
// `original_index`. Only the FIRST repeat of a predicate is described in
// detail; later ones are just counted.
void record_duplicate(
    std::map<state::predicate_type, duplicate_summary>& summaries,
    state::predicate_type predicate, std::size_t duplicate_index,
    std::size_t original_index, state::arg_vector plain_values) {
    // operator[] creates a zeroed summary the first time a predicate is seen.
    duplicate_summary& summary = summaries[predicate];
    if (summary.count == 0) {
        summary.first_duplicate_index = duplicate_index;
        summary.first_original_index  = original_index;
        summary.first_values          = std::move(plain_values);
    }
    ++summary.count;
}

// Writes the one-line summary of a predicate's duplicates to std::clog, e.g.
//   [equinox::state] "roles" predicate 30: 2 duplicate entries ignored
//   (first one: 30(1, 2) at list index 5, same as list index 0)
// The indices are 0-based positions in the JSON list called `list_name`
// ("concepts" or "roles"), so both copies can be found in the input.
void log_duplicates(const char* list_name, state::predicate_type predicate,
                    const duplicate_summary& summary) {
    std::clog << "[equinox::state] \"" << list_name << "\" predicate "
              << predicate << ": " << summary.count << " duplicate entr"
              << (summary.count == 1 ? "y" : "ies") << " ignored (first one: "
              << predicate << '(';
    for (std::size_t i = 0; i < summary.first_values.size(); ++i) {
        // Separator before every value except the first.
        std::clog << (i == 0 ? "" : ", ") << summary.first_values[i];
    }
    std::clog << ") at list index " << summary.first_duplicate_index
              << ", same as list index " << summary.first_original_index
              << ")\n";
}

// Parses JSON from `input` (a std::istream& or a std::string) and, while
// doing so, refuses a top-level object that contains the key "concepts" or
// the key "roles" twice.
//
// Why this is needed: nlohmann::json silently keeps only the LAST value of
// a repeated key, so once parsing is over the duplicate is undetectable.
// We therefore watch the parse as it happens, using the parser-callback API.
// The library calls our function for every structural event:
//   * object_start / array_start -> a "{" or "[" was read: nesting grows,
//   * object_end   / array_end   -> the matching closer was read: it shrinks,
//   * key                        -> a key was read: if it sits directly in
//                                   the top-level object (nesting == 1) and
//                                   is "concepts" or "roles", fail when that
//                                   key was already seen, else remember it.
// Keys of nested objects, and any OTHER top-level key, are not looked at:
// they are ignored by the loader anyway.
// The callback always returns true, which means "keep this value".
//
// Parse errors thrown by the library itself (nlohmann::json::parse_error)
// are not touched here; the constructors catch them.
//
// It is a template so one body serves both std::istream& and std::string
// inputs; `Input&&` is a forwarding reference.
template <typename Input>
nlohmann::json parse_without_duplicate_keys(Input&& input) {
    // Local shorthand for the nlohmann type.
    using json = nlohmann::json;

    // How many arrays/objects are currently open. Inside the top-level
    // object it is exactly 1.
    int nesting = 0;
    // Whether the top-level object has already shown these two keys.
    bool seen_concepts = false;
    bool seen_roles    = false;

    // A lambda capturing the three counters BY REFERENCE. They must refer to
    // the real variables: the parser stores its callback inside a
    // std::function which may copy it, and a copy of the counters would
    // diverge from the originals.
    // Parameters: nesting depth (unused; we count ourselves), the event
    // kind, and the value concerned by the event.
    auto callback = [&nesting, &seen_concepts, &seen_roles](
                        int /*depth*/, json::parse_event_t event,
                        json& parsed) -> bool {
        switch (event) {
        case json::parse_event_t::object_start:
        case json::parse_event_t::array_start:
            // Something opened.
            ++nesting;
            break;

        case json::parse_event_t::object_end:
        case json::parse_event_t::array_end:
            // Something closed.
            --nesting;
            break;

        case json::parse_event_t::key: {
            // Only keys that sit directly in the top-level object matter.
            if (nesting != 1) {
                break;
            }
            // For a "key" event `parsed` holds the key as a JSON string;
            // copy it out as a std::string.
            const std::string key = parsed.get<std::string>();
            if (key == "concepts") {
                if (seen_concepts) {
                    fail("duplicate key \"concepts\" in the JSON object");
                }
                seen_concepts = true;
            } else if (key == "roles") {
                if (seen_roles) {
                    fail("duplicate key \"roles\" in the JSON object");
                }
                seen_roles = true;
            }
            break;
        }

        default:
            // Plain values need no attention.
            break;
        }
        // Keep every value; we only wanted to observe the parse.
        return true;
    };

    // Run the real parse with our callback attached. Exceptions thrown from
    // inside the callback (our validation_error) propagate out of parse().
    // std::forward keeps the argument's value category (lvalue stream,
    // lvalue/rvalue string) exactly as the caller supplied it.
    return json::parse(std::forward<Input>(input), callback);
}

// Called from inside a `catch (...)` block of a constructor.
//
// A catch-all handler (`catch (...)`) cannot see the exception's type or
// message. This function recovers them: `throw;` with no operand re-throws
// the exception that is CURRENTLY being handled, and the nested try/catch
// below then sorts it by type and prints a description to std::clog. This
// pattern (a shared "exception dispatcher") lets all four constructors use
// one short handler and still print a precise reason.
//
// It must only be called while an exception is being handled; otherwise
// `throw;` would terminate the program.
void report_failure() {
    try {
        throw;  // re-throw the active exception just to classify it
    } catch (const state::validation_error& e) {
        // One of OUR rules was broken; the message already says which.
        std::clog << "[equinox::state] validation error: "
                  << e.what() << '\n';
    } catch (const nlohmann::json::exception& e) {
        // Syntax errors, type errors, out-of-range errors raised by the
        // nlohmann library. `id` is the library's numeric error code.
        std::clog << "[equinox::state] JSON error (id " << e.id
                  << "): " << e.what() << '\n';
    } catch (const std::exception& e) {
        // Anything else derived from std::exception, e.g. std::bad_alloc.
        std::clog << "[equinox::state] error: " << e.what() << '\n';
    } catch (...) {
        // Something that is not even a std::exception.
        std::clog << "[equinox::state] unknown error\n";
    }
}

// Fills `out` for ONE side of a role (the one `index` belongs to).
//
//   role                : the role whose facts are selected from,
//   index               : the role's subject_index or object_index,
//   constants           : sorted, duplicate-free constants to look for,
//   by_subject          : true when `index` is the subject index.
//
// The function walks `constants` and `index` together, like the merge step of
// a merge sort. Both are sorted by the constant value, so at every step the
// smaller of the two current values can be skipped, because the other list
// holds nothing smaller that could still match it. When the values are equal,
// the constant is recorded and then EVERY index entry with that value is
// handled (there is one entry per fact, so a constant that is the subject of
// three facts has three entries in a row, ordered by slot).
void select_facts(const state::role_data& role,
                  const std::vector<state::indexed_arg>& index,
                  const state::arg_vector& constants,
                  bool by_subject, state::role_intersection& out) {
    // Start from an empty result. clear() keeps the capacity, so a result
    // object reused over many calls stops allocating.
    out.constants.clear();
    out.facts.args.clear();
    out.facts.subject_index.clear();
    out.facts.object_index.clear();

    auto c = constants.begin();
    const auto c_end = constants.end();
    auto e = index.begin();
    const auto e_end = index.end();

    while (c != c_end && e != e_end) {
        if (*c < e->arg) {
            ++c;                       // this constant is not in the index
        } else if (e->arg < *c) {
            ++e;                       // this entry's value is not wanted
        } else {
            // Equal: `value` is in both. Record it once...
            const state::arg_type value = *c;
            out.constants.push_back(value);

            // ...and take every fact that has it on this side.
            for (; e != e_end && e->arg == value; ++e) {
                // The entry's slot is either the subject slot (even) or the
                // object slot (odd) of its fact; rounding down to an even
                // number gives the start of the fact either way.
                const std::size_t start = e->index - (e->index % 2);

                // The fact will be appended at the end of the new args.
                const std::size_t new_start = out.facts.args.size();
                const state::arg_type subject = role.args[start];
                const state::arg_type object  = role.args[start + 1];
                out.facts.args.push_back(subject);
                out.facts.args.push_back(object);

                // Index both of its constants under the NEW slot numbers.
                // Each fact is selected at most once per side (a fact has
                // exactly one subject entry and one object entry), so the
                // new vector is never longer than the role's own args and
                // the slots fit in index_type, as they did in the original.
                out.facts.subject_index.push_back(state::indexed_arg{
                    subject, static_cast<state::index_type>(new_start)});
                out.facts.object_index.push_back(state::indexed_arg{
                    object, static_cast<state::index_type>(new_start + 1)});
            }
            ++c;  // the next constant is strictly larger (no duplicates)
        }
    }

    // Sorting. Entries were visited in ascending (arg, index) order of the
    // MATCHED side's index and facts were appended in that same order, so
    // their new slot numbers grow along with the visiting order: the matched
    // side's new index is therefore already sorted by (arg, index). The
    // other side's constants arrive in no particular order, so only that
    // vector has to be sorted.
    std::vector<state::indexed_arg>& other =
        by_subject ? out.facts.object_index : out.facts.subject_index;
    std::sort(other.begin(), other.end());
}

} // anonymous namespace

// ===================================================================
// 2. state
// ===================================================================

// --- constructors --------------------------------------------------
// All four follow the same pattern:
//     try   { parse (when needed) and load }
//     catch { clear everything, report the reason on std::clog }
// so a failed construction yields a null state (operator bool == false) and
// never throws. (When a constructor body throws, the object would not exist
// at all; catching inside the constructor is what lets us hand back a
// "null" object instead.)

state::state(std::istream& in) {
    try {
        // A stream that is already in a failed state (failbit or badbit set,
        // e.g. a file that could not be opened) is refused up front.
        // nlohmann reads the underlying buffer directly and would otherwise
        // ignore those flags and parse the data anyway. `!in` is true when
        // failbit or badbit is set.
        if (!in) {
            fail("the input stream is not in a good state "
                 "(failbit or badbit is set)");
        }

        // Parse the stream (rejecting duplicate "concepts"/"roles" keys),
        // then validate it and build the internal structures.
        load_(parse_without_duplicate_keys(in));
    } catch (...) {
        clear_();          // leave the state completely empty
        report_failure();  // print the reason to std::clog
    }
}

state::state(const nlohmann::json& json) {
    try {
        // Already parsed: nothing to parse, only validate and build.
        load_(json);
    } catch (...) {
        clear_();
        report_failure();
    }
}

state::state(const std::string& text) {
    try {
        // Parse the JSON text (rejecting duplicate keys), then validate.
        load_(parse_without_duplicate_keys(text));
    } catch (...) {
        clear_();
        report_failure();
    }
}

state::state(const char* text) {
    try {
        // A null pointer is not a string; building a std::string from it
        // would be undefined behaviour, so refuse it explicitly.
        if (text == nullptr) {
            fail("the JSON text pointer is null");
        }
        load_(parse_without_duplicate_keys(std::string(text)));
    } catch (...) {
        clear_();
        report_failure();
    }
}

// --- lookups -------------------------------------------------------

const state::arg_vector*
state::find_concept(predicate_type predicate) const {
    // std::map::find does a binary search in the tree: O(log n).
    const auto it = concepts_.find(predicate);
    return it == concepts_.end() ? nullptr : &it->second;
}

const state::role_data* state::find_role(predicate_type predicate) const {
    const auto it = roles_.find(predicate);
    return it == roles_.end() ? nullptr : &it->second;
}

// --- intersections -----------------------------------------------------

const state::arg_vector& state::intersect(const arg_vector& first,
                                          const arg_vector& second,
                                          arg_vector& result) {
    // Writing into `result` while still reading an input that is the same
    // object would corrupt the input, so that case goes through a temporary
    // and is moved into place at the end.
    if (&result == &first || &result == &second) {
        arg_vector temporary;
        std::set_intersection(first.begin(), first.end(), second.begin(),
                              second.end(), std::back_inserter(temporary));
        result = std::move(temporary);
        return result;
    }

    // Normal case: start from empty (the capacity is kept) and let
    // std::set_intersection append the common values in ascending order.
    // It needs both inputs sorted with the same ordering (operator<), which
    // is the stated precondition.
    result.clear();
    std::set_intersection(first.begin(), first.end(), second.begin(),
                          second.end(), std::back_inserter(result));
    return result;
}

const state::role_intersection&
state::intersect(const role_data& role, const arg_vector& constants,
                 bool by_subject, role_intersection& result) {
    // Only the requested side is computed.
    const std::vector<indexed_arg>& index =
        by_subject ? role.subject_index : role.object_index;
    select_facts(role, index, constants, by_subject, result);
    return result;
}

// --- validation and loading ---------------------------------------------

// Validates the whole JSON document and fills concepts_ and roles_.
// Any rule violation is reported by throwing validation_error; the caller
// (a constructor) catches it, clears the members and logs the message, so
// this function never needs to undo a half-finished load.
void state::load_(const nlohmann::json& json) {
    // 1. The document must be an object with the two required keys.
    if (!json.is_object()) {
        fail(std::string("the state must be a JSON object with the keys "
                         "\"concepts\" and \"roles\", but a JSON ") +
             json.type_name() + " was given");
    }

    // find() returns end() when the key is missing. Any other top-level key
    // is simply never looked at, i.e. it is ignored.
    const auto concepts_it = json.find("concepts");
    if (concepts_it == json.end()) {
        fail("the required key \"concepts\" is missing");
    }
    const auto roles_it = json.find("roles");
    if (roles_it == json.end()) {
        fail("the required key \"roles\" is missing "
             "(use \"roles\": [] for a state without roles)");
    }

    const nlohmann::json& concepts_json = *concepts_it;
    const nlohmann::json& roles_json    = *roles_it;

    if (!concepts_json.is_array()) {
        fail(std::string("\"concepts\" must be an array, but a JSON ") +
             concepts_json.type_name() + " was given");
    }
    if (concepts_json.empty()) {
        fail("\"concepts\" must contain at least one entry");
    }
    if (!roles_json.is_array()) {
        fail(std::string("\"roles\" must be an array, but a JSON ") +
             roles_json.type_name() + " was given");
    }

    // ---------------------------------------------------------------
    // 2. Concepts: [[predicate, constant], ...]
    // ---------------------------------------------------------------

    // Every (predicate, constant) pair read so far, mapped to the list
    // index where it was first met. It is what tells a repeated entry from a
    // new one, and where the kept copy is (for the summary line).
    std::map<std::pair<predicate_type, arg_type>, std::size_t> concepts_seen;

    // Per-predicate duplicate counters, logged after the loop.
    std::map<predicate_type, duplicate_summary> concept_duplicates;

    // Position of the entry in the JSON list (for messages).
    std::size_t index = 0;
    for (const auto& entry : json.at("concepts")) {
        // Remember this entry's own list index, then advance the counter for
        // the next iteration (post-increment returns the old value).
        const std::size_t entry_index = index++;

        // A phrase identifying this entry, reused in every message below.
        const std::string where = "entry at index " +
                                  std::to_string(entry_index) +
                                  " of \"concepts\"";

        // Exactly [predicate, constant].
        check_entry(entry, 2, where);

        const predicate_type predicate =
            read_predicate(entry[0], "the predicate of the " + where);
        // The constant, exactly as written.
        const arg_type constant =
            read_constant(entry[1], "the constant of the " + where);

        // A concept fact repeated adds nothing, so only the first copy is
        // kept. emplace() returns {iterator, bool}: the bool is false when
        // the pair was already in the table, and the iterator then points
        // at that existing entry (whose value is the list index of the
        // original).
        const auto result = concepts_seen.emplace(
            std::make_pair(predicate, constant), entry_index);
        if (!result.second) {
            record_duplicate(concept_duplicates, predicate, entry_index,
                             result.first->second,
                             {constant});
            continue;  // do not store this occurrence
        }

        // operator[] creates the predicate's (empty) vector on first use.
        concepts_[predicate].push_back(constant);
    }

    // Each vector is sorted ascending. There are no duplicates to remove
    // here: repeated pairs were already filtered out above, so after sorting
    // the vector is strictly increasing, as state.hpp promises.
    for (auto& item : concepts_) {
        std::sort(item.second.begin(), item.second.end());
    }

    // One summary line per predicate that had duplicates (ascending
    // predicate order, because the scratch table is a std::map).
    for (const auto& item : concept_duplicates) {
        log_duplicates("concepts", item.first, item.second);
    }

    // All the constants that occur in ANY concept, sorted and unique. It is
    // used below to check rule 5 ("every role constant appears in the
    // concepts") with a binary search per constant.
    arg_vector all_constants;
    for (const auto& item : concepts_) {
        all_constants.insert(all_constants.end(), item.second.begin(),
                             item.second.end());
    }
    std::sort(all_constants.begin(), all_constants.end());
    // std::unique moves the distinct values to the front and returns the
    // new end; erase() then cuts off the leftover tail.
    all_constants.erase(
        std::unique(all_constants.begin(), all_constants.end()),
        all_constants.end());

    // ---------------------------------------------------------------
    // 3. Roles: [[predicate, constant, constant], ...]
    // ---------------------------------------------------------------

    // Every (predicate, first, second) triple read so far -> list index of
    // its first appearance. std::array has operator<, so it can be a map key.
    std::map<std::array<std::uint32_t, 3>, std::size_t> roles_seen;

    // Per-predicate duplicate counters, logged after the loop.
    std::map<predicate_type, duplicate_summary> role_duplicates;

    // The flat args vector of every role predicate, filled while reading.
    // role_data (with the index) is built from it after the loop, once all
    // facts of the predicate are known.
    std::map<predicate_type, arg_vector> staged_args;

    index = 0;
    for (const auto& entry : json.at("roles")) {
        const std::size_t entry_index = index++;
        const std::string where = "entry at index " +
                                  std::to_string(entry_index) +
                                  " of \"roles\"";

        // Exactly [predicate, constant, constant].
        check_entry(entry, 3, where);

        const predicate_type predicate =
            read_predicate(entry[0], "the predicate of the " + where);

        // Rule 4: a predicate cannot be a concept and a role at once.
        // concepts_ is complete at this point, so a lookup is enough.
        if (concepts_.find(predicate) != concepts_.end()) {
            fail("the predicate of the " + where + " (" +
                 std::to_string(predicate) + ") is already used in "
                 "\"concepts\"; a predicate cannot be both a concept and "
                 "a role");
        }

        // The two constants, exactly as written.
        const arg_type first =
            read_constant(entry[1], "the first constant of the " + where);
        const arg_type second =
            read_constant(entry[2], "the second constant of the " + where);

        // Rule 5: each constant must occur at least once in the concepts
        // (under any concept predicate). all_constants is sorted, so a
        // binary search answers that.
        if (!std::binary_search(all_constants.begin(), all_constants.end(),
                                first)) {
            fail("the first constant of the " + where + " (" +
                 std::to_string(first) +
                 ") does not appear in \"concepts\"");
        }
        if (!std::binary_search(all_constants.begin(), all_constants.end(),
                                second)) {
            fail("the second constant of the " + where + " (" +
                 std::to_string(second) +
                 ") does not appear in \"concepts\"");
        }

        // A repeated role fact is dropped, exactly like a repeated concept.
        const auto result = roles_seen.emplace(
            std::array<std::uint32_t, 3>{predicate, first, second},
            entry_index);
        if (!result.second) {
            record_duplicate(role_duplicates, predicate, entry_index,
                             result.first->second,
                             {first, second});
            continue;  // do not store this occurrence
        }

        // Append the two constants to the predicate's flat vector. After
        // this the fact just added occupies the last two slots. (The order
        // of the facts carries no meaning.)
        arg_vector& args = staged_args[predicate];
        args.push_back(first);
        args.push_back(second);
    }

    // One summary line per role predicate that had duplicates.
    for (const auto& item : role_duplicates) {
        log_duplicates("roles", item.first, item.second);
    }

    // ---------------------------------------------------------------
    // 4. Build role_data (flat args + subject/object index) per predicate
    // ---------------------------------------------------------------
    for (auto& item : staged_args) {
        const predicate_type predicate = item.first;

        role_data data;
        // Take over the staged vector without copying it.
        data.args = std::move(item.second);

        // The index stores slot numbers as 32-bit values (see index_type in
        // state.hpp), so the flat vector may hold at most 2^32 slots: the
        // largest slot number, size - 1, must fit. Checked before any index
        // memory is allocated. (args is not empty here, since a predicate
        // only appears in staged_args after a fact was appended, so
        // size - 1 cannot underflow.)
        constexpr std::uint64_t kMaxIndex =
            (std::numeric_limits<index_type>::max)();
        if (static_cast<std::uint64_t>(data.args.size()) - 1 > kMaxIndex) {
            fail("role predicate " + std::to_string(predicate) +
                 " has too many facts (" +
                 std::to_string(data.args.size()) +
                 " values in total); at most 4294967296 are supported per "
                 "predicate");
        }

        // Each index vector receives exactly one entry per fact, so the
        // final size is known and can be reserved to avoid reallocations.
        const std::size_t fact_count = data.args.size() / 2;
        data.subject_index.reserve(fact_count);
        data.object_index.reserve(fact_count);

        // Walk over the flat vector one fact at a time. Fact k has its
        // subject at slot k * 2 and its object at slot k * 2 + 1, so `slot`
        // (stepping by 2) is the subject's slot and `slot + 1` the object's.
        // Record "value args[s] is at index s" in the matching index vector.
        // The index holds the constants exactly as args does, so lookups
        // probe with the plain value.
        // The slots are narrowed to the 32-bit index_type; the size check
        // above guarantees they fit.
        for (std::size_t slot = 0; slot < data.args.size(); slot += 2) {
            data.subject_index.push_back(indexed_arg{
                data.args[slot], static_cast<index_type>(slot)});
            data.object_index.push_back(indexed_arg{
                data.args[slot + 1], static_cast<index_type>(slot + 1)});
        }

        // Sort both vectors by (arg, index) using indexed_arg::operator<.
        // Every (arg, index) pair is unique because the slot is unique, so
        // no duplicates can arise. One sort per vector: O(n log n) in the
        // number of facts.
        std::sort(data.subject_index.begin(), data.subject_index.end());
        std::sort(data.object_index.begin(), data.object_index.end());

        // Every value in `data` (args, subject_index and object_index) is a
        // constant, exactly as written in the JSON.
        // Store the finished record. std::move hands the vectors over
        // without copying them. The key cannot already exist (staged_args
        // has one entry per predicate), so emplace() really adds a new one.
        roles_.emplace(predicate, std::move(data));
    }
}

} // namespace equinox
