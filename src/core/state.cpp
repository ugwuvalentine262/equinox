// =========================================================================
// state.cpp
// =========================================================================
//
// Implementation of equinox::state.
// See state.hpp for the public description, the JSON format, the data
// layout of predicate_data and the error handling policy (every constructor
// catches everything, clears its members and reports the reason through
// std::clog).
//
// Layout of this file
// -------------------
//   1. Internal helpers (anonymous namespace)  - not visible to other files
//   2. state::fnv1a                            - the hash function
//   3. state                                   - constructors and validation
// =========================================================================

// ---- the header this file implements ---------------------------------
#include <state.hpp>

// ---- equinox containers used directly by the implementation ------------
#include <map.hpp>   // (also pulled in by state.hpp; listed for clarity)
#include <set.hpp>   // equinox::set : builds the per-position index

// ---- standard library --------------------------------------------------
#include <cstddef>   // std::size_t
#include <cstdint>   // std::uint64_t, std::int64_t
#include <iomanip>   // std::setw, std::setfill (hex formatting)
#include <iostream>  // std::clog
#include <limits>    // std::numeric_limits
#include <map>       // std::map           : scratch table of tuples already seen
#include <sstream>   // std::ostringstream
#include <string>    // std::string, std::to_string
#include <unordered_map>  // std::unordered_map : scratch hash -> name table
#include <unordered_set>  // std::unordered_set : scratch sets of JSON keys
#include <utility>   // std::move, std::forward
#include <vector>    // std::vector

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
//  * Data that LIVES ON inside a state (the hash -> predicate_data map and
//    the per-position index) uses equinox::map / equinox::set: they are
//    built once, then only read, and contiguous sorted storage makes reading
//    (binary search, range scans) fast.
//  * SCRATCH data that is thrown away when construction ends (keys seen so
//    far, tuples seen so far, the hash -> name table used for error
//    messages) uses the std containers: they are filled with many
//    insertions, which is exactly where a sorted vector is slow (every
//    insert shifts elements), and nobody reads them afterwards.

// The two constants of the 64-bit FNV-1a hash, taken from the FNV
// specification. `ULL` makes the literals unsigned long long so they are not
// truncated or treated as signed.
constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;  // start value
constexpr std::uint64_t kFnvPrime       = 1099511628211ULL;         // multiplier

// Throws a validation_error carrying `message`.
// [[noreturn]] tells the compiler that control never comes back from this
// function. That silences "control reaches end of non-void function"
// warnings and lets the optimiser treat the call as a dead end.
[[noreturn]] void fail(const std::string& message) {
    throw state::validation_error(message);
}

// Formats a hash as "0x" followed by exactly 16 hexadecimal digits, for
// example 0x00000000deadbeef. Used in the hash-collision message so the
// user can see the value the two names share.
std::string to_hex(state::hash_type value) {
    // An output string stream is a "file" that writes into memory.
    std::ostringstream out;
    // std::hex   : print integers in base 16.
    // std::setw  : minimum field width (16 digits = 64 bits).
    // std::setfill('0') : pad on the left with zeros instead of spaces.
    out << "0x" << std::hex << std::setw(16) << std::setfill('0') << value;
    // Copy the accumulated text out of the stream.
    return out.str();
}

// Builds the message used when two DIFFERENT predicate names have the same
// 64-bit hash. Both names are put into the message so the user can locate
// the offending predicates.
std::string collision_message(const std::string& first,
                              const std::string& second,
                              state::hash_type value) {
    return "hash collision in the state: predicates \"" + first +
           "\" and \"" + second + "\" have the same 64-bit FNV-1a hash " +
           to_hex(value) + "; rename one of them";
}

// Reads `value` as an integer >= 1 and returns it as std::uint64_t.
//
// Rejects (by throwing validation_error whose message mentions `what`):
//   * decimals such as 2.0 or 2.5 (nlohmann stores them as floating point),
//   * anything that is not a number (string, bool, null, array, object),
//   * zero and negative integers.
// It does NOT check an upper limit; the caller checks that the value is at
// most state::max_arg (0x3fffffff, i.e. it fits in 30 bits).
std::uint64_t positive_integer(const nlohmann::json& value,
                               const std::string& what) {
    // nlohmann holds a number as a double when it is written with a
    // fraction or exponent (2.0, 2.5, 1e3) AND when it is an integer too big
    // for 64 bits (e.g. 18446744073709551616). All of these are rejected, so
    // the message names both possible causes and shows the offending number
    // (dump() renders it back as JSON text) instead of calling it just a
    // "decimal".
    if (value.is_number_float()) {
        fail(what + " must be an integer between 1 and 18446744073709551615 "
             "written without a fraction or exponent, but " + value.dump() +
             " was given");
    }

    // At this point the value is either an integer or not a number at all.
    // (Booleans are NOT integers for nlohmann, so `true` is caught here.)
    if (!value.is_number_integer()) {
        fail(what + " must be a positive integer, but a JSON " +
             value.type_name() + " was given");
    }

    // nlohmann stores non-negative integers parsed from text as "unsigned"
    // and negative ones as "signed", so both representations are handled.
    if (value.is_number_unsigned()) {
        // Read it as a 64-bit unsigned number; no information is lost.
        const std::uint64_t u = value.get<std::uint64_t>();
        // Unsigned values can only be 0 or positive; 0 is not allowed.
        if (u < 1) {
            fail(what + " must be at least 1, but 0 was given");
        }
        return u;
    }

    // Signed branch: only negative numbers normally end up here.
    const std::int64_t s = value.get<std::int64_t>();
    if (s < 1) {
        fail(what + " must be at least 1, but " + std::to_string(s) +
             " was given");
    }
    // s >= 1 here, so converting to unsigned preserves the value.
    return static_cast<std::uint64_t>(s);
}

// Parses JSON from `input` (a std::istream& or a std::string) and, while
// doing so, refuses any object that contains the same key twice.
//
// Why this is needed: nlohmann::json silently keeps only the LAST value of
// a repeated key, so once parsing is over the duplicate is undetectable.
// We therefore watch the parse as it happens, using the parser-callback API.
// The library calls our function for every structural event:
//   * object_start -> a "{" was read: open a fresh set of keys for it,
//   * key          -> a key was read: if it is already in the current set
//                     the object has a duplicate key, so fail; otherwise
//                     remember it,
//   * object_end   -> a "}" was read: close that object's set again.
// A stack (vector) of sets is needed because objects can nest, and every
// object must only be compared against its OWN keys. The sets are scratch
// data, so std::unordered_set is used (average O(1) insert, order is
// irrelevant here).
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

    // The stack of per-object key sets (innermost object = back()).
    std::vector<std::unordered_set<std::string>> scopes;

    // A lambda capturing `scopes` BY REFERENCE ([&scopes]). It must refer to
    // the one real stack: the parser stores its callback inside a
    // std::function which may copy it, and a copy of the stack would
    // diverge from the original.
    // Parameters: nesting depth (unused), the event kind, and the value
    // concerned by the event.
    auto callback = [&scopes](int /*depth*/, json::parse_event_t event,
                              json& parsed) -> bool {
        switch (event) {
        case json::parse_event_t::object_start:
            // A new object begins: push an empty key set for it.
            scopes.emplace_back();
            break;

        case json::parse_event_t::object_end:
            // The object is complete: discard its key set.
            scopes.pop_back();
            break;

        case json::parse_event_t::key: {
            // For a "key" event `parsed` holds the key as a JSON string;
            // copy it out as a std::string.
            const std::string key = parsed.get<std::string>();
            // std::unordered_set::insert returns a pair whose .second is
            // false if the key was already present, i.e. this object has
            // the same key twice.
            if (!scopes.back().insert(key).second) {
                fail("duplicate key \"" + key + "\" in a JSON object");
            }
            break;
        }

        default:
            // Arrays and plain values need no attention.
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

// Reads ONE tuple (one occurrence of a predicate), validates it and returns
// its values, ALREADY TAGGED AS CONSTANTS: every returned value is the
// original number with state::constant_flag (bit 30) set. Bit 31 (the
// variable flag) is never set, because the validated numbers are at most
// 0x3fffffff and so cannot reach it.
//   tuple          : the JSON value; it must be an array of integers in
//                    (0, 0x3fffffff],
//   name           : the predicate name (only used in messages),
//   index          : 0-based position of the tuple in the predicate's list
//                    (only used in messages),
//   expected_arity : the number of entries every tuple of this predicate
//                    must have, as fixed by the predicate's FIRST tuple;
//                    0 means "not known yet" (this IS the first tuple), in
//                    which case any non-zero length is accepted.
std::vector<state::arg_type> read_tuple(const nlohmann::json& tuple,
                                        const std::string& name,
                                        std::size_t index,
                                        std::size_t expected_arity) {
    // A phrase identifying this tuple, reused in every error message below.
    const std::string where = "tuple at index " + std::to_string(index) +
                              " of predicate \"" + name + "\"";

    // The tuple itself must be a JSON array, e.g. [1, 2].
    if (!tuple.is_array()) {
        fail(where + " must be an array of positive integers, but a JSON " +
             tuple.type_name() + " was given");
    }

    // Predicates must have arguments, so an empty tuple [] is never valid.
    if (tuple.empty()) {
        fail(where + " is empty; the arguments of a predicate cannot be empty");
    }

    // Consistency rule: once the first tuple has fixed the number of
    // arguments, every other tuple of the predicate must match it.
    if (expected_arity != 0 && tuple.size() != expected_arity) {
        fail(where + " has " + std::to_string(tuple.size()) +
             " entries, but the first tuple of this predicate has " +
             std::to_string(expected_arity) +
             "; all tuples of a predicate must have the same number of "
             "arguments");
    }

    // Collect the validated values here.
    std::vector<state::arg_type> values;
    // The JSON array already holds this many elements in memory, so
    // reserving the same amount cannot be abused to force a huge allocation.
    values.reserve(tuple.size());

    // 0-based position of the argument being examined (for messages).
    std::size_t position = 0;
    for (const auto& element : tuple) {
        // A phrase identifying this single argument.
        const std::string what =
            "argument " + std::to_string(position) + " of " + where;

        // Must be an integer >= 1 (decimals, 0, negatives, non-numbers are
        // rejected inside positive_integer).
        const std::uint64_t v = positive_integer(element, what);

        // Valid arguments lie in (0, 0x3fffffff]: only 30 bits are available
        // for the value, because bit 30 is the constant flag and bit 31 the
        // variable flag. A larger number would overlap the flag bits (it
        // could even look like a variable), so it is rejected instead of
        // being silently truncated or corrupted. (Zero and negatives were
        // already rejected by positive_integer.)
        // `(std::numeric_limits<T>::max)()` is written with extra
        // parentheses on purpose: on Windows <windows.h> defines a function-
        // like macro called `max`, and the parentheses stop the macro from
        // expanding there. It is harmless everywhere else.
        constexpr std::uint64_t kMaxArg = state::max_arg;  // 0x3fffffff
        if (v > kMaxArg) {
            fail(what + " is too large: " + std::to_string(v) +
                 " exceeds the maximum of " + std::to_string(kMaxArg));
        }

        // Safe narrowing: v is known to fit in 30 bits, so bits 30 and 31 of
        // the 32-bit result are 0 before the tag is added. Then bit 30 is
        // set to mark the argument as a constant; bit 31 (variable) stays
        // clear, as it must for a state.
        values.push_back(state::make_constant(static_cast<state::arg_type>(v)));
        ++position;
    }
    return values;
}

} // anonymous namespace

// ===================================================================
// 2. state::fnv1a
// ===================================================================

// 64-bit FNV-1a:
//     hash = offset_basis
//     for every byte b of the text:   hash = (hash XOR b) * prime
// (The older FNV-1 multiplies first and xors afterwards; FNV-1a xors first,
// which mixes the bits slightly better.)
state::hash_type state::fnv1a(const std::string& text) noexcept {
    // Start from the standard offset basis.
    hash_type h = kFnvOffsetBasis;

    // Walk over the text one byte at a time. The loop variable is declared
    // `unsigned char` so that bytes >= 128 (e.g. UTF-8 continuation bytes)
    // are not sign-extended into a huge negative number before the xor.
    for (unsigned char byte : text) {
        h ^= byte;       // mix the byte into the low bits of the hash
        h *= kFnvPrime;  // spread the change across all 64 bits;
                         // unsigned overflow wraps around, which is intended
    }
    return h;
}

// ===================================================================
// 3. state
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

        // Parse the stream (rejecting duplicate keys), then validate it and
        // build the internal structures.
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

// Delegates to the std::string constructor above. A null pointer would be
// undefined behaviour for std::string, so it is replaced by an empty text,
// which then fails to parse and is reported like any other bad input.
state::state(const char* text)
    : state(std::string(text != nullptr ? text : "")) {}

// --- lookup --------------------------------------------------------

const state::predicate_data* state::find(hash_type predicate_hash) const {
    // Binary search in the sorted vector inside equinox::map.
    const auto it = predicates_.search(predicate_hash);
    // Return the address of the stored record, or nullptr when absent.
    // The address stays valid because the state is never modified after
    // construction.
    return it == predicates_.end() ? nullptr : &it->second;
}

// --- loading and validation ----------------------------------------

void state::load_(const nlohmann::json& json) {
    // 1. The root must be {"predicate": [[...], ...], ...}.
    if (!json.is_object()) {
        fail(std::string("the state must be a JSON object mapping predicate "
                         "names to lists of argument tuples, but a JSON ") +
             json.type_name() + " was given");
    }

    // Temporary hash -> name table for the collision check (discarded when
    // this function returns; the state never keeps predicate names). Scratch
    // data, hence a std::unordered_map.
    std::unordered_map<hash_type, std::string> names_seen;

    // Visit every "predicate": [...] pair of the state JSON. items() yields
    // (key, value) pairs of a JSON object.
    for (const auto& item : json.items()) {
        const std::string&    name = item.key();    // predicate name
        const nlohmann::json& list = item.value();  // its list of tuples

        // 2. An empty predicate name makes no sense; reject it.
        if (name.empty()) {
            fail("the state contains a predicate with an empty name");
        }

        // 3. Hash collision between two predicate names of this state. The
        //    state is keyed by the hash alone, so two different names with
        //    the same hash would silently be merged. JSON object keys are
        //    unique (duplicates were rejected while parsing), so seeing the
        //    same hash twice can only mean two DIFFERENT names collide.
        //    Checked for EVERY predicate, even ones whose list is empty.
        const hash_type h = fnv1a(name);
        const auto previous = names_seen.find(h);
        if (previous != names_seen.end()) {
            // previous->second is the name seen earlier with this hash.
            fail(collision_message(previous->second, name, h));
        }
        names_seen.emplace(h, name);

        // 4. Its value must be a list of tuples: [[...], [...]].
        if (!list.is_array()) {
            fail("predicate \"" + name +
                 "\" must map to an array of argument tuples, but a JSON " +
                 list.type_name() + " was given");
        }

        // 5. An empty list is valid and simply ignored: no map entry is
        //    created, so such a predicate behaves as if it were absent.
        if (list.empty()) {
            continue;
        }

        // 6. Read every tuple. The occurrences are appended to one flat
        //    vector, `arity` slots each (see predicate_data in state.hpp).
        //    data.arity stays 0 ("unknown") until the first tuple has been
        //    read; that tuple then fixes the arity for all the others.
        predicate_data data;

        // (The tuples handled below hold TAGGED values, i.e. with
        // state::constant_flag set. Two tuples are equal exactly when their
        // plain values are equal, because every value carries the same tag.)
        //
        // Tuples already seen for THIS predicate, each mapped to the JSON
        // list index at which it FIRST appeared. Used only to detect
        // duplicates (and to say where the original is in the log message)
        // and discarded afterwards; the output is stored in JSON order,
        // never sorted. It is scratch data filled with many inserts, so a
        // std::map (balanced tree, O(log n) insert) is used instead of
        // equinox::map (whose insert is O(n)). std::map compares the vector
        // keys with operator<, which is all it needs to recognise equal
        // tuples.
        std::map<std::vector<arg_type>, std::size_t> tuples_seen;

        // Duplicate bookkeeping for the single summary line logged after
        // this predicate's tuples have been read (instead of one log line
        // per duplicate, which could flood std::clog on big inputs).
        std::size_t duplicate_count = 0;         // how many were dropped
        std::vector<arg_type> first_duplicate;   // the first dropped tuple
        std::size_t first_duplicate_index = 0;   // its list index (the repeat)
        std::size_t first_original_index  = 0;   // list index of the kept copy

        // Position of the tuple in the JSON list (for messages).
        std::size_t index = 0;
        for (const auto& tuple_json : list) {
            // Validate the tuple and convert it to integers. Throws on any
            // problem (empty, wrong length, 0, negative, decimal, too
            // large, ...). While data.arity is still 0 any non-empty length
            // is accepted.
            std::vector<arg_type> tuple =
                read_tuple(tuple_json, name, index, data.arity);
            // Remember this tuple's own list index, then advance the counter
            // for the next iteration (post-increment returns the old value).
            const std::size_t tuple_index = index++;

            // The FIRST tuple of the predicate decides its arity; every
            // later tuple was just checked against it by read_tuple().
            if (data.arity == 0) {
                data.arity = tuple.size();
            }

            // A state is a conjunction of facts, so repeating the same fact
            // adds nothing: only the first copy is kept. Here we just COUNT
            // the repeats (and remember where the first one is, as an
            // example); the summary is logged once, after the loop.
            // emplace() returns {iterator, bool}: the bool is false when an
            // equal tuple was already in the table, and the iterator then
            // points at that existing entry (whose value is the list index
            // of the original).
            const auto result = tuples_seen.emplace(tuple, tuple_index);
            if (!result.second) {
                if (duplicate_count == 0) {
                    first_duplicate       = tuple;
                    first_duplicate_index = tuple_index;
                    first_original_index  = result.first->second;
                }
                ++duplicate_count;
                continue;  // do not store this occurrence
            }

            // Append the tuple's values to the flat vector (they are already
            // tagged with the constant flag by read_tuple). After this the
            // occurrence just added occupies the last `arity` slots.
            data.args.insert(data.args.end(), tuple.begin(), tuple.end());
        }

        // One summary line per predicate that had duplicates, e.g.
        //   [equinox::state] predicate "father": 37 duplicate tuple(s)
        //   ignored (first one: father(1, 2) at list index 5, same as list
        //   index 0)
        // The indices are 0-based positions in the predicate's JSON list, so
        // both copies can be found in the input. The tuple is printed as it
        // was written in the JSON: the constant flag is removed again with
        // state::value_of().
        if (duplicate_count > 0) {
            std::clog << "[equinox::state] predicate \"" << name << "\": "
                      << duplicate_count << " duplicate tuple(s) ignored "
                      << "(first one: " << name << '(';
            for (std::size_t i = 0; i < first_duplicate.size(); ++i) {
                // Separator before every value except the first.
                std::clog << (i == 0 ? "" : ", ")
                          << value_of(first_duplicate[i]);
            }
            std::clog << ") at list index " << first_duplicate_index
                      << ", same as list index " << first_original_index
                      << ")\n";
        }

        // From here on data.arity >= 1: the list was not empty and every
        // tuple was non-empty, so the first tuple set the arity.
        const std::size_t arity = data.arity;

        // The per-position index stores slot numbers as 32-bit values (see
        // index_type in state.hpp), so the flat vector may hold at most
        // 2^32 slots: the largest slot number, size - 1, must fit. Checked
        // before any index memory is allocated. (args is not empty here, so
        // size - 1 cannot underflow.)
        constexpr std::uint64_t kMaxIndex = (std::numeric_limits<index_type>::max)();
        if (static_cast<std::uint64_t>(data.args.size()) - 1 > kMaxIndex) {
            fail("predicate \"" + name + "\" has too many arguments in "
                 "total (" + std::to_string(data.args.size()) +
                 " values); at most 4294967296 are supported per predicate");
        }

        // 7. Build the per-position index (see predicate_data::position_index
        //    in state.hpp).
        //
        //    It is built AFTER all tuples were validated, so `arity` is a
        //    real, verified number (every tuple really had that many
        //    entries).
        //
        //    Strategy: first COLLECT the entries of every argument position
        //    in plain vectors (cheap push_backs, any order), then turn each
        //    vector into a set with equinox::set's bulk constructor, which
        //    sorts once (O(n log n)). Inserting the entries into the sets
        //    one by one would cost O(n^2) because every equinox::set insert
        //    shifts elements.
        //
        //    staging[p] will hold the entries of argument position p.
        std::vector<std::vector<indexed_arg>> staging(arity);

        // Each position receives exactly one entry per occurrence, so the
        // final size is known and can be reserved to avoid reallocations.
        const std::size_t occurrence_count = data.args.size() / arity;
        for (auto& entries : staging) {
            entries.reserve(occurrence_count);
        }

        // Walk over EVERY slot of the flat vector. Slot `slot` belongs to
        // occurrence slot / arity, at argument position slot % arity.
        for (std::size_t slot = 0; slot < data.args.size(); ++slot) {
            // Record "value args[slot] is at index `slot`" for the set that
            // belongs to this argument position. args[slot] is the TAGGED
            // value (constant_flag set), so the index holds tagged values
            // too; lookups must probe with state::make_constant(v).
            // `slot` is narrowed to the 32-bit index_type; the size check
            // above guarantees it fits.
            staging[slot % arity].push_back(
                indexed_arg{data.args[slot], static_cast<index_type>(slot)});
        }

        // Convert every staged vector into a sorted set. Every (arg, index)
        // pair is unique because `slot` is unique, so the bulk constructor's
        // duplicate removal never removes anything here.
        data.position_index.reserve(arity);
        for (auto& entries : staging) {
            // emplace_back forwards to set(std::vector<indexed_arg>), which
            // is `explicit`; std::move hands the staged vector over without
            // copying it.
            data.position_index.emplace_back(std::move(entries));
        }

        // Every value in `data` (args and position_index) now has bit 30
        // set and bit 31 clear: the state contains constants only.
        // 8. Store the finished record. Both arguments are rvalues so the
        //    map's move overload is chosen and the vectors are not copied
        //    (the sets inside position_index are movable too). The key
        //    cannot already exist here (collisions were rejected in step
        //    3), so insert() really adds a new entry.
        hash_type key = h;  // a non-const copy that can be moved from
        predicates_.insert(std::move(key), std::move(data));
    }
}

} // namespace equinox
