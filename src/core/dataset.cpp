// ============================================================================
//  dataset.cpp
// ============================================================================
//
//  Implements parsing and dataset-wide validation for equinox::dataset.
//
//  Division of labour:
//    * equinox::state validates everything INSIDE one state (predicate
//      kinds, tuple shapes, constant ranges, duplicate facts, ...).
//    * this file validates the dataset wrapper (goal id/arity, samples,
//      certainty), the goal tuple of every sample (length, range, membership
//      in the sample's own state) and the relationships BETWEEN samples (a
//      predicate keeps the same kind everywhere).
//
//  The JSON format and the complete list of rules are documented at the top
//  of dataset.hpp; this file refers to them by number.
//
//  Duplicate keys
//  --------------
//  nlohmann::json silently keeps only the LAST value of a repeated key, so
//  once parsing is over a duplicate can no longer be seen.  The dataset
//  constructor therefore watches the parse while it happens (see
//  parse_without_duplicate_keys below) and fails on a repeated key at every
//  place where this loader reads one (rule 9).
//
// ============================================================================

#include <dataset.hpp>

#include <algorithm>  // std::binary_search
#include <cmath>      // std::isfinite
#include <cstdint>    // std::uint32_t, std::uint64_t
#include <iostream>   // std::clog
#include <map>        // std::map (scratch table of predicate kinds)
#include <string>     // std::string, std::to_string
#include <utility>    // std::forward, std::move
#include <vector>     // std::vector (stack of open JSON containers)

#include <nlohmann/json.hpp>

namespace equinox {

namespace {

// Largest value of a 32-bit unsigned integer, as a 64-bit number so it can be
// compared with what nlohmann returns without any narrowing.
constexpr std::uint64_t max_u32 = 0xffffffffull;

// ----------------------------------------------------------------------------
// Small helpers
// ----------------------------------------------------------------------------

// Returns the member called `key` of the JSON object `object`, or throws a
// validation_error that says where it was expected.  `where` is a human
// readable description of the object, such as "dataset" or
// "sample at index 3", and is only used in the message.
//
// find() is used instead of operator[] on purpose: operator[] on a non-const
// json object silently CREATES a null member when the key is missing, which
// would hide the error.
const nlohmann::json& require_member(const nlohmann::json& object,
                                     const char* key,
                                     const std::string& where) {
    const auto it = object.find(key);
    if (it == object.end()) {
        throw dataset::validation_error(
            where + " is missing the \"" + key + "\" field");
    }
    return *it;
}

// Checks that `value` is a JSON object and throws otherwise.  `what`
// describes the value ("dataset root", "sample at index 3 field \"state\"",
// ...) and is only used in the message.
void require_object(const nlohmann::json& value, const std::string& what) {
    if (!value.is_object()) {
        throw dataset::validation_error(
            what + " must be a JSON object, but a JSON " +
            std::string(value.type_name()) + " was given");
    }
}

// Reads an unsigned JSON integer and checks that it lies in [lo, hi].
//
// nlohmann stores a non-negative integer literal such as 5 as "number
// unsigned", a negative one such as -5 as "number integer" and anything with
// a fraction or exponent such as 5.0 or 5e0 as "number float".  Requiring
// is_number_unsigned() therefore rejects negative numbers, floating-point
// numbers (even those with an integral value), booleans, strings and null in
// one test, so no value is ever silently converted.
//
// The value is read as std::uint64_t so the range check can be written
// against the true value without any narrowing; callers narrow to 32 bits
// afterwards, when the range has already been proven.
std::uint64_t read_unsigned(const nlohmann::json& value, std::uint64_t lo,
                            std::uint64_t hi, const std::string& what) {
    if (!value.is_number_unsigned()) {
        throw dataset::validation_error(
            what + " must be an unsigned integer literal (no sign, fraction "
                   "or exponent), but a JSON " +
            std::string(value.type_name()) + " was given");
    }
    const std::uint64_t number = value.get<std::uint64_t>();
    if (number < lo || number > hi) {
        throw dataset::validation_error(
            what + " must be in the range " + std::to_string(lo) + " ... " +
            std::to_string(hi) + ", but " + std::to_string(number) +
            " was given");
    }
    return number;
}

// Which kind of predicate a predicate number is.  Concept predicates take one
// argument and role predicates take two, so remembering the kind also fixes
// the arity.
enum class predicate_kind : unsigned char { concept_, role };

// Human readable name of a kind, for the error messages.
const char* kind_name(predicate_kind kind) noexcept {
    return kind == predicate_kind::concept_ ? "concept" : "role";
}

// Records that `predicate` is of kind `kind` in the sample at `index`, and
// throws if an EARLIER sample already used the same predicate number with a
// different kind (rule 8).
//
// `kinds` is scratch state of one dataset load: it maps a predicate number to
// the kind of its first appearance.  std::map is the right container here
// (as opposed to a sorted vector) because it is filled incrementally with
// interleaved lookups and inserts, and it is thrown away when the load ends.
void note_kind(std::map<state::predicate_type, predicate_kind>& kinds,
               state::predicate_type predicate, predicate_kind kind,
               std::size_t index) {
    // emplace() inserts only if the key is new.  Either way `result.first`
    // points at the entry that now exists, holding the FIRST kind seen.
    const auto result = kinds.emplace(predicate, kind);
    if (!result.second && result.first->second != kind) {
        throw dataset::validation_error(
            "sample at index " + std::to_string(index) + " uses predicate " +
            std::to_string(predicate) + " as a " + kind_name(kind) +
            " predicate, but earlier samples use it as a " +
            kind_name(result.first->second) + " predicate");
    }
}

// True when the constant `term` is one of the constants of `st`.
//
// A valid state requires every constant that occurs in its roles to also
// occur in its concepts, so the set of all constants of the state is exactly
// the union of its concept vectors.  Each concept vector is sorted ascending
// and duplicate-free, so one binary search per vector answers the question.
// The cost is O(number of concept predicates * log(vector size)) and no
// temporary union of the vectors has to be built.
bool state_has_constant(const state& st, state::arg_type term) {
    for (const auto& entry : st.concepts()) {
        const state::arg_vector& constants = entry.second;
        if (std::binary_search(constants.begin(), constants.end(), term)) {
            return true;
        }
    }
    return false;
}

// Parses and validates the goal array of one sample (rules 5 and 6) and
// returns it as a vector of constants, unchanged, in the written order.
//
// `st` is the already loaded state of the same sample, `arity` the arity from
// the dataset root and `index` the sample number (for the messages only).
dataset::goal_vector load_goal(const nlohmann::json& encoded,
                               const state& st,
                               dataset::goal_arity_type arity,
                               std::size_t index) {
    const std::string where = "sample at index " + std::to_string(index);

    if (!encoded.is_array()) {
        throw dataset::validation_error(
            where + " field \"goal\" must be a JSON array, but a JSON " +
            std::string(encoded.type_name()) + " was given");
    }

    // The sizes are compared as std::uint64_t so that neither side is
    // narrowed: `arity` is 32 bits and size() is std::size_t (which may be
    // 32 or 64 bits).
    if (static_cast<std::uint64_t>(encoded.size()) !=
        static_cast<std::uint64_t>(arity)) {
        throw dataset::validation_error(
            where + " field \"goal\" has " + std::to_string(encoded.size()) +
            " term(s), but the goal arity is " + std::to_string(arity));
    }

    dataset::goal_vector goal;
    // The size is known and has just been proven equal to the arity, so one
    // allocation is enough.  (A huge arity paired with a huge array simply
    // fails here with std::bad_alloc, which the constructor catches.)
    goal.reserve(encoded.size());

    std::size_t position = 0;
    for (const nlohmann::json& term_json : encoded) {
        const std::string term_where =
            where + " goal term " + std::to_string(position);

        // The value must be an unsigned integer in the full constant range,
        // 0 ... 0xffffffff (max_u32).  It is kept exactly as written, so it
        // is directly comparable with the state's own constants below.
        const state::arg_type term = static_cast<state::arg_type>(
            read_unsigned(term_json, 0, max_u32, term_where));

        // Rule 6: the term has to be a constant that the sample's state
        // actually defines.  A goal about an unknown constant could never be
        // derived from this state, so it is a data error and not an
        // unlearnable example.
        if (!state_has_constant(st, term)) {
            throw dataset::validation_error(
                term_where + " is the constant " + std::to_string(term) +
                ", which does not occur in the state of that sample");
        }

        // push_back keeps the written order; nothing is sorted and repeated
        // terms are kept, because both order and repetition are meaningful.
        goal.push_back(term);
        ++position;
    }

    return goal;
}

// Parses and validates one complete sample record (rules 3 to 7).
//
// The wrapper is validated here, the nested "state" object is delegated to
// equinox::state (the sole authority on what a state is), and the goal is
// then checked against that state.
dataset::sample load_sample(const nlohmann::json& encoded,
                            dataset::goal_arity_type arity,
                            std::size_t index) {
    const std::string where = "sample at index " + std::to_string(index);

    require_object(encoded, where);

    // ---- state -----------------------------------------------------------
    const nlohmann::json& state_json = require_member(encoded, "state", where);
    require_object(state_json, where + " field \"state\"");

    // The constructor taking a nlohmann::json never throws: on any failure
    // it logs the reason itself and yields an EMPTY state, which is detected
    // right below.  Passing the already parsed json avoids serialising and
    // parsing the state text a second time.
    //
    // A repeated "concepts"/"roles" key inside the state cannot be seen on
    // this path (the json object has already merged duplicates), but that
    // case is covered earlier: parse_without_duplicate_keys() watches the
    // keys of every sample state while the whole document is parsed.
    state st(state_json);
    if (!st) {
        throw dataset::validation_error(
            where + " has an invalid state (the reason was logged just "
                    "above); every sample must contain a valid state with "
                    "at least one concept fact");
    }

    // ---- goal ------------------------------------------------------------
    dataset::goal_vector goal =
        load_goal(require_member(encoded, "goal", where), st, arity, index);

    // ---- certainty ---------------------------------------------------------
    const nlohmann::json& certainty_json =
        require_member(encoded, "certainty", where);

    // JSON has separate integer and floating-point number categories.  The
    // format deliberately requires a floating-point literal, so 0.5 and 1.0
    // are accepted while 1, strings, booleans and null are rejected rather
    // than silently converted.  Range and finiteness are checked next.
    if (!certainty_json.is_number_float()) {
        throw dataset::validation_error(
            where + " field \"certainty\" must be a floating-point JSON "
                    "number");
    }

    const double certainty = certainty_json.get<double>();

    // The comparisons are written so that a NaN fails them too, but
    // isfinite() is tested first anyway to make the intent obvious.  Zero is
    // excluded (a sample with no certainty carries no information) and one is
    // included.
    if (!std::isfinite(certainty) || certainty <= 0.0 || certainty > 1.0) {
        throw dataset::validation_error(
            where + " field \"certainty\" must be finite and in the interval "
                    "(0, 1]");
    }

    // Aggregate initialisation in declaration order: state, goal, certainty.
    // The state and the goal are moved so no vector is copied.
    return dataset::sample{std::move(st), std::move(goal), certainty};
}

// ----------------------------------------------------------------------------
// Duplicate-key detection (rule 9)
// ----------------------------------------------------------------------------
//
// The loader reads these keys, and a repeat of any of them is an error:
//
//     dataset root        "goal", "samples"
//     the goal object     "id", "arity"
//     every sample        "state", "goal", "certainty"
//     every sample state  "concepts", "roles"      (read by equinox::state)
//
// Any other key is ignored by the loader, so repeating it is harmless and is
// not checked.  To know which of the lists above a key belongs to, the parse
// is followed with a stack: one frame per JSON object/array that is currently
// open, each remembering what kind of place it is.

// The kinds of place the watcher distinguishes.  `other` is everything the
// loader does not read keys from (arrays inside a state, unknown members, ...).
enum class scope : unsigned char {
    other,           // nothing to watch here
    root,            // the top-level object
    goal_descriptor, // the object under the root key "goal"
    samples_array,   // the array under the root key "samples"
    sample,          // one object inside the samples array
    sample_state     // the object under the key "state" of a sample
};

// Position of `key` in the list of watched keys of `kind` (the lists in the
// comment above, in that order), or -1 if the key is not watched there.  The
// position doubles as the bit number in frame::seen.
int watched_index(scope kind, const std::string& key) noexcept {
    switch (kind) {
    case scope::root:
        if (key == "goal")      return 0;
        if (key == "samples")   return 1;
        break;
    case scope::goal_descriptor:
        if (key == "id")        return 0;
        if (key == "arity")     return 1;
        break;
    case scope::sample:
        if (key == "state")     return 0;
        if (key == "goal")      return 1;
        if (key == "certainty") return 2;
        break;
    case scope::sample_state:
        if (key == "concepts")  return 0;
        if (key == "roles")     return 1;
        break;
    default:
        break;
    }
    return -1;
}

// One open JSON object or array.
struct frame {
    scope kind = scope::other;

    // Bit i is set once the watched key number i has been read in THIS
    // object.  Reading it again is the duplicate.
    unsigned seen = 0;

    // Watched index of the key read most recently in this object (-1 if it
    // was not watched).  When a container opens, this is the key of the
    // value that is starting, which is how the child's scope is recognised
    // (for example the object after "goal" in the root is the descriptor).
    int last = -1;

    // For `sample` and `sample_state`: the position of the sample in the
    // samples array, for the messages.  For `samples_array`: how many
    // samples have been started so far (the next sample's position).
    std::size_t index = 0;
};

// Describes the place of `where` for an error message.
std::string describe(const frame& where) {
    switch (where.kind) {
    case scope::root:
        return "the dataset root object";
    case scope::goal_descriptor:
        return "the \"goal\" object of the dataset";
    case scope::sample:
        return "the sample at index " + std::to_string(where.index);
    case scope::sample_state:
        return "the state of the sample at index " +
               std::to_string(where.index);
    default:
        return "a JSON object";
    }
}

// Parses JSON from `input` (a std::istream& or a std::string) and, while
// doing so, throws validation_error if any watched key is repeated inside the
// same object.
//
// The parser calls our function for every structural event:
//   * object_start / array_start -> a container opened: push a frame whose
//                                   scope is derived from its parent frame
//                                   and the key that led to it,
//   * object_end   / array_end   -> the container closed: pop its frame,
//   * key                        -> a key was read: if the current frame
//                                   watches it, fail when it was already
//                                   seen, else remember it.
// Plain values need no attention.  The callback always returns true, which
// means "keep this value", so the document that is returned is the ordinary
// parse result.  Syntax errors raised by the library itself are not touched.
//
// It is a template so one body serves every input type that
// nlohmann::json::parse accepts; `Input&&` is a forwarding reference.
template <typename Input>
nlohmann::json parse_without_duplicate_keys(Input&& input) {
    using json = nlohmann::json;

    // The currently open containers, outermost first.  The lambda captures it
    // BY REFERENCE: the parser stores the callback in a std::function that may
    // copy it, and a copy of the stack would diverge from the original.
    std::vector<frame> stack;

    auto callback = [&stack](int /*depth*/, json::parse_event_t event,
                             json& parsed) -> bool {
        switch (event) {
        case json::parse_event_t::object_start:
        case json::parse_event_t::array_start: {
            const bool is_object = event == json::parse_event_t::object_start;

            // Work out what the new container is from where it sits.
            frame child;
            if (stack.empty()) {
                // The outermost value.  Only an object can be the root; if it
                // is an array, load_() reports that later.
                if (is_object) {
                    child.kind = scope::root;
                }
            } else {
                frame& parent = stack.back();
                switch (parent.kind) {
                case scope::root:
                    // Root key 0 is "goal", root key 1 is "samples".
                    if (is_object && parent.last == 0) {
                        child.kind = scope::goal_descriptor;
                    } else if (!is_object && parent.last == 1) {
                        child.kind = scope::samples_array;
                    }
                    break;
                case scope::samples_array:
                    // Every object element of the samples array is a sample.
                    if (is_object) {
                        child.kind = scope::sample;
                        child.index = parent.index++;
                    }
                    break;
                case scope::sample:
                    // Sample key 0 is "state".
                    if (is_object && parent.last == 0) {
                        child.kind = scope::sample_state;
                        child.index = parent.index;
                    }
                    break;
                default:
                    break;
                }
            }
            stack.push_back(child);
            break;
        }

        case json::parse_event_t::object_end:
        case json::parse_event_t::array_end:
            stack.pop_back();
            break;

        case json::parse_event_t::key: {
            // A key event only happens inside an open object, so the stack
            // is not empty.  For this event `parsed` holds the key as a JSON
            // string; get_ref reads it without copying.
            frame& top = stack.back();
            const std::string& key = parsed.get_ref<const std::string&>();

            const int index = watched_index(top.kind, key);
            top.last = index;
            if (index >= 0) {
                const unsigned bit = 1u << index;
                if ((top.seen & bit) != 0) {
                    throw dataset::validation_error(
                        "duplicate key \"" + key + "\" in " + describe(top));
                }
                top.seen |= bit;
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

    // Run the real parse with our callback attached.  An exception thrown from
    // inside the callback (our validation_error) propagates out of parse().
    // std::forward keeps the value category of the caller's argument.
    return json::parse(std::forward<Input>(input), callback);
}

} // namespace

// ----------------------------------------------------------------------------
// dataset::dataset(std::istream&)
// ----------------------------------------------------------------------------
//
// The constructor owns the error boundary.  Parsing may throw a
// nlohmann::json::exception, and the validation deliberately throws
// dataset::validation_error for semantic errors.  Every such path ends in
// clear_(), a useful log line and a normally returned, invalid object.
dataset::dataset(std::istream& in) {
    try {
        // Refuse an already failed stream before asking nlohmann to read it.
        // This distinguishes an I/O failure from an empty or malformed JSON
        // document and prevents a stale stream state from being ignored.
        if (!in) {
            throw validation_error(
                "input stream is not in a good state (failbit or badbit is "
                "set)");
        }

        // Parse the whole document, failing on a repeated key (rule 9).
        // Malformed syntax (or empty input) is reported by the library
        // through nlohmann::json::exception, and a repeated key through
        // validation_error; the catch blocks below log either with its
        // original message.
        const nlohmann::json document = parse_without_duplicate_keys(in);

        load_(document);
    } catch (const std::exception& error) {
        clear_();
        std::clog << "dataset construction failed: " << error.what() << '\n';
    } catch (...) {
        clear_();
        std::clog << "dataset construction failed: unknown error\n";
    }
}

// ----------------------------------------------------------------------------
// dataset::load_(const nlohmann::json&)
// ----------------------------------------------------------------------------
//
// Validates the whole document and fills goal_id_, goal_arity_ and samples_.
// It may throw; if it does, the caller clears everything, so it does not have
// to leave the members consistent on the way out.
void dataset::load_(const nlohmann::json& document) {
    // ---- rule 1: the root -------------------------------------------------
    require_object(document, "dataset root");

    // ---- rule 2: the goal descriptor -------------------------------------
    // `where` is a named std::string (not a temporary) so the references
    // returned by require_member() can never outlive the text they were
    // given.
    const std::string where = "dataset";
    const std::string goal_where = "dataset field \"goal\"";

    const nlohmann::json& goal_json =
        require_member(document, "goal", where);
    require_object(goal_json, goal_where);

    // The id is just a label of the learning problem: the only constraint is
    // that it is an unsigned integer that fits in 32 bits.
    goal_id_ = static_cast<goal_id_type>(
        read_unsigned(require_member(goal_json, "id", goal_where), 0, max_u32,
                      "dataset field \"goal.id\""));

    // The arity must be at least one: a goal tuple with no terms would say
    // nothing.  There is no upper limit besides the 32-bit range.
    goal_arity_ = static_cast<goal_arity_type>(read_unsigned(
        require_member(goal_json, "arity", goal_where), 1, max_u32,
        "dataset field \"goal.arity\""));

    // ---- rule 3: the samples array ----------------------------------------
    const nlohmann::json& samples_json =
        require_member(document, "samples", where);
    if (!samples_json.is_array()) {
        throw validation_error(
            "dataset field \"samples\" must be an array, but a JSON " +
            std::string(samples_json.type_name()) + " was given");
    }
    if (samples_json.empty()) {
        throw validation_error(
            "dataset field \"samples\" is empty; a dataset must contain at "
            "least one sample");
    }

    // ---- the samples (rules 3 to 8) ---------------------------------------

    // Scratch table for rule 8: predicate number -> the kind of its first
    // appearance.  It lives only for this call.
    std::map<state::predicate_type, predicate_kind> kinds;

    samples_.reserve(samples_json.size());

    std::size_t index = 0;
    for (const nlohmann::json& encoded : samples_json) {
        // Rules 3 to 7 concern one sample in isolation (the state is checked
        // by equinox::state, the goal against that state).
        sample current = load_sample(encoded, goal_arity_, index);

        // Rule 8 relates this sample to the earlier ones.  Both tables of a
        // state are std::maps keyed by predicate, so the loops visit every
        // predicate of the sample exactly once.
        for (const auto& entry : current.state.concepts()) {
            note_kind(kinds, entry.first, predicate_kind::concept_, index);
        }
        for (const auto& entry : current.state.roles()) {
            note_kind(kinds, entry.first, predicate_kind::role, index);
        }

        samples_.push_back(std::move(current));
        ++index;
    }

    // Reaching this point means the samples array was non-empty and every
    // sample passed all the checks above.  Therefore operator bool() is true
    // for every successful construction; every failed input has been cleared
    // by the catch handlers of the constructor.
}

} // namespace equinox
