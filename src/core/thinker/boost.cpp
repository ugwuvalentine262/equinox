// ============================================================================
//  thinker/boost.cpp
// ============================================================================
//
//  Implements equinox::thinker::boost, declared in <thinker/boost.hpp>. That
//  header describes WHAT each function promises; the comments here explain HOW
//  it is done and WHY.
//
//  Not to be confused with the model's boost.cpp, which implements
//  boost::write() and boost::read(). Both files are called boost.cpp, so the
//  build must give their object files different paths (CMake does this by
//  itself; a hand-written Makefile that puts every .o in one folder does not).
//
//  THE IDEA
//
//      tree 0 --think--> result 0 --+
//      tree 1 --think--> result 1 --+-- operator+= --> total (returned)
//      tree 2 --think--> result 2 --+
//
//  All the real work is done elsewhere:
//    * equinox::thinker::tree generates the predictions of ONE tree;
//    * equinox::thinker::tree::result::operator+= merges predictions.
//  This file decides which trees take part and in what order, and loads the
//  boost thinker's settings from JSON.
//
// ============================================================================

#include <thinker/boost.hpp>  // the class implemented here; it also brings in
                              // equinox::boost and the tree thinker

#include <cstddef>            // std::size_t
#include <cstdint>            // std::uint32_t, std::uint64_t
#include <initializer_list>   // the lists of allowed JSON keys
#include <iostream>           // std::clog
#include <limits>             // std::numeric_limits
#include <string>             // std::string, std::to_string
#include <utility>            // std::move

#include <nlohmann/json.hpp>  // nlohmann::json

namespace equinox::thinker {

// ----------------------------------------------------------------------------
// Helpers for load(). Private to this file (unnamed namespace). Each one
// checks one kind of JSON value and throws validation_error when it is wrong.
// `where` says which part of the document is being read, for the message.
// ----------------------------------------------------------------------------
namespace {

// Short names for the two types the helpers use all the time.
using json = nlohmann::json;
using validation_error = boost::hyperparams::validation_error;

// Throws unless `value` is an object whose keys are all among `allowed`.
// It does not require any of them to be present.
void check_object(const json& value,
                  std::initializer_list<const char*> allowed,
                  const std::string& where) {
    // The type must be checked first: items() below is only meaningful for an
    // object.
    if (!value.is_object()) {
        throw validation_error(where + " must be an object");
    }
    // Compare every key of the document with every allowed name. The lists are
    // tiny (four names at most), so a simple double loop is enough.
    // Refusing unknown keys catches typos such as "goalid", which would
    // otherwise be ignored and silently leave the default in place.
    for (const auto& item : value.items()) {
        bool known = false;
        for (const char* key : allowed) {
            if (item.key() == key) {
                known = true;
                break;
            }
        }
        // Stop at the first unknown key; one error message per load is enough.
        if (!known) {
            // dump() escapes control characters, so the message stays on one
            // line; `replace` stops it throwing on invalid UTF-8.
            throw validation_error(
                where + " has an unknown key " +
                json(item.key()).dump(-1, ' ', false,
                                      json::error_handler_t::replace));
        }
    }
}

// An integer from 0 to 2^32 - 1. Booleans, strings and fractions are refused.
std::uint32_t read_uint32(const json& value, const std::string& where) {
    // The limit is held as a 64-bit number so that values above it can be
    // compared before they are narrowed (which would silently wrap them).
    constexpr std::uint64_t largest =
        std::numeric_limits<std::uint32_t>::max();

    // The parser stores a non-negative integer as "unsigned", but a document
    // built in C++ from an int stores it as "signed", so both are accepted.
    // The signed case is checked for a negative value BEFORE the conversion.
    const bool non_negative_integer =
        value.is_number_unsigned() ||
        (value.is_number_integer() && value.get<std::int64_t>() >= 0);

    // `||` stops early, so get<std::uint64_t>() is never called on a value that
    // is not a non-negative integer.
    if (!non_negative_integer || value.get<std::uint64_t>() > largest) {
        throw validation_error(where +
                               " must be an integer from 0 to 4294967295");
    }
    // Safe to narrow: the range was checked above.
    return value.get<std::uint32_t>();
}

// The value of "max_tree_prediction": an integer from 0 to
// boost::hyperparams::limits::max_tree_prediction (10000, itself allowed).
//
// It does not use read_uint32(), so that every bad value, however large, is
// reported with the range that really applies to this key. A value above the
// limit is refused, never clamped.
std::size_t read_max_tree_prediction(const json& value) {
    // Held as a 64-bit number, so the comparison below happens BEFORE any
    // narrowing and no large value can be truncated into range.
    constexpr std::uint64_t largest =
        boost::hyperparams::limits::max_tree_prediction;

    // The same test as in read_uint32(): an unsigned number, or a signed one
    // that is not negative. Booleans, strings and fractions fail it.
    const bool non_negative_integer =
        value.is_number_unsigned() ||
        (value.is_number_integer() && value.get<std::int64_t>() >= 0);

    // Not a whole number at all. The value is not printed, because it could be
    // a very long string or array.
    if (!non_negative_integer) {
        throw validation_error(
            "\"max_tree_prediction\" must be a whole number from 0 to " +
            std::to_string(largest));
    }

    // A whole number, but too large: say which number was received.
    const std::uint64_t number = value.get<std::uint64_t>();
    if (number > largest) {
        throw validation_error(
            "\"max_tree_prediction\" is " + std::to_string(number) +
            "; it must be a whole number from 0 to " +
            std::to_string(largest));
    }
    // Safe to convert: the range was checked above.
    return static_cast<std::size_t>(number);
}

// {"index": i, "constant": c}, both required.
binding read_binding(const json& value, const std::string& where) {
    // Refuses a non-object and any third key.
    check_object(value, {"index", "constant"}, where);
    // check_object() only limits which keys may appear, so their presence is
    // checked here. Neither has a sensible default.
    if (!value.contains("index") || !value.contains("constant")) {
        throw validation_error(where + " needs both \"index\" and \"constant\"");
    }
    // Zero-initialise, then fill both members. read_uint32() throws if either
    // value is bad, so a half-filled binding is never returned.
    binding result{};
    result.index = read_uint32(value.at("index"), where + ".index");
    result.constant = read_uint32(value.at("constant"), where + ".constant");
    return result;
}

// {"bindings": [...], "reject": bool}; "reject" is optional.
pattern read_pattern(const json& value, const std::string& where) {
    check_object(value, {"bindings", "reject"}, where);

    // "bindings" is required. An EMPTY array is allowed: it is the pattern that
    // matches every tuple.
    const auto bindings = value.find("bindings");
    if (bindings == value.end() || !bindings->is_array()) {
        throw validation_error(where + ".bindings must be an array");
    }

    // Starts with no bindings and reject == false, the default.
    pattern result{};
    std::set<std::uint32_t> indices;  // to find a position used twice
    // Read the bindings one by one. The index `i` is only needed to say where
    // an error is.
    for (std::size_t i = 0; i < bindings->size(); ++i) {
        const std::string here = where + ".bindings[" + std::to_string(i) + "]";
        const binding next = read_binding((*bindings)[i], here);
        // insert() reports false in `.second` when the position was already there.
        // Even an identical repeat is refused.
        if (!indices.insert(next.index).second) {
            throw validation_error(here + ".index appears twice in the pattern");
        }
        result.bindings.insert(next);
    }

    // "reject" is optional. When present it must be a real boolean: 0, 1 and
    // "true" are refused, because a mistake here flips the meaning of the
    // pattern.
    const auto reject = value.find("reject");
    if (reject != value.end()) {
        if (!reject->is_boolean()) {
            throw validation_error(where + ".reject must be a boolean");
        }
        result.reject = reject->get<bool>();
    }
    return result;
}

// An array of at least one pattern. Contradictions are NOT looked for.
filters read_filters(const json& value) {
    // Three checks, from the outside in: it is an array, it is not empty, and
    // every element is a valid pattern (checked by read_pattern()).
    if (!value.is_array()) {
        throw validation_error("\"filters\" must be an array");
    }
    // An empty set would accept nothing, which is never what a document should
    // ask for. This case has its own message so the user knows what happened.
    if (value.empty()) {
        throw validation_error(
            "\"filters\" is empty; using the default, which accepts everything");
    }
    // std::set keeps the patterns in its own order and drops exact duplicates.
    // The same bindings with different `reject` values are both kept.
    filters result;
    for (std::size_t i = 0; i < value.size(); ++i) {
        result.insert(
            read_pattern(value[i], "filters[" + std::to_string(i) + "]"));
    }
    return result;
}

} // namespace

// ----------------------------------------------------------------------------
// hyperparams::load
//
// Everything is read into local variables, which start at the DEFAULTS, so a
// missing key gets its default. The members are assigned only at the end.
// The one exception: bad filters reset the filters member to its default.
// ----------------------------------------------------------------------------
bool boost::hyperparams::load(const nlohmann::json& document) {
    // This try block surrounds the whole load: every validation_error thrown
    // below, directly or by a helper, ends up in the handler at the bottom.
    try {
        if (!document.is_object()) {
            throw validation_error("the document must be an object");
        }

        // ---- The filters, before any other check ----
        // thinker::filters is qualified: `filters` alone is the member here.
        // The starting value is the default, one empty pattern, so a missing
        // "filters" key needs no extra code.
        thinker::filters new_filters{pattern{}};
        const auto found = document.find("filters");
        if (found != document.end()) {
            // An inner try block, so that errors in the filters can be told apart
            // from errors elsewhere.
            try {
                new_filters = read_filters(*found);
            } catch (const validation_error&) {
                // Fall back to accepting everything, then let the outer
                // handler log the message and return false.
                filters = thinker::filters{pattern{}};
                // `throw;` passes the SAME error on, keeping its message.
                throw;
            }
        }

        // ---- Unknown keys ----
        // Done after the filters, so that bad filters are reset even when the
        // document also has a misspelt key.
        check_object(document,
                     {"filters", "max_tree_prediction",
                      "max_total_prediction", "goal_id"},
                     "the document");

        // ---- The numbers ----
        // Each number follows the same pattern: start at the default, overwrite it
        // if the key is present. A bad value throws, and then NO member has been
        // assigned yet.
        std::size_t new_max_tree = defaults::max_tree_prediction;
        if (document.contains("max_tree_prediction")) {
            // Has its own upper limit; see the helper above.
            new_max_tree = read_max_tree_prediction(
                document.at("max_tree_prediction"));
        }
        std::size_t new_max_total = defaults::max_total_prediction;
        if (document.contains("max_total_prediction")) {
            new_max_total = read_uint32(document.at("max_total_prediction"),
                                        "max_total_prediction");
        }
        std::uint32_t new_goal_id = defaults::goal_id;
        if (document.contains("goal_id")) {
            new_goal_id = read_uint32(document.at("goal_id"), "goal_id");
        }

        // ---- All valid: assign ----
        // Nothing below can throw a validation_error, so the object is never left
        // partly loaded. The set is moved, not copied.
        filters = std::move(new_filters);
        max_tree_prediction = new_max_tree;
        max_total_prediction = new_max_total;
        goal_id = new_goal_id;
        return true;
    } catch (const validation_error& error) {
        // Only our own error is caught; std::bad_alloc goes to the caller.
        std::clog << "thinker::boost::hyperparams::load: " << error.what()
                  << '\n';
        return false;
    }
}

// ----------------------------------------------------------------------------
// Constructors
//
// The model is kept by reference. The settings are moved into the thinker and
// are not checked.
// ----------------------------------------------------------------------------
// Main constructor. `settings` was passed by value, so it can be moved into
// the member. Members are initialised in the order they are declared.
boost::boost(const equinox::boost& model, hyperparams settings)
    : model_(model),
      hyperparams_(std::move(settings))
{
}

// Default settings: delegate, so the initialisation is written only once.
boost::boost(const equinox::boost& model)
    : boost(model, hyperparams{})
{
}

// ----------------------------------------------------------------------------
// think
//
// No try block: the only expected failure is std::bad_alloc, which is passed
// on to the caller. Everything built here is local.
//
// The return type is written boost::output because it comes before the
// function's name, where the class's own names are not yet visible.
// ----------------------------------------------------------------------------
boost::output boost::think(const input& state) const {
    const std::size_t limit = hyperparams_.max_tree_prediction;  // per tree

    // ---- Step 1: the accumulator ----
    // `limit` sizes its histogram. max_total_prediction only limits what
    // to_json() writes; merging keeps that value.
    output total(hyperparams_.goal_id, limit,
                 hyperparams_.max_total_prediction);

    // ---- Step 2: a limit of 0 ----
    // No tree could add anything, so skip the work of visiting them.
    if (limit == 0) {
        return total;
    }

    // The tree thinker's own hyperparams, the same for every tree, so they
    // are built once here. Each tree thinker takes a copy.
    const equinox::thinker::tree::hyperparams settings(
        hyperparams_.filters, limit, hyperparams_.goal_id);

    // ---- Step 3: the trees, in ensemble order ----
    // The fixed order makes the floating-point sums reproducible to the bit.
    for (const auto& member : model_.ensemble_) {
        // An invalid (empty) tree has nothing to say. Tested first, because an
        // empty tree has goal id 0, which is also a legal goal id.
        if (!member) {
            continue;
        }

        // A tree for another goal: skip it without evaluating it.
        if (member.goal_id() != hyperparams_.goal_id) {
            continue;
        }

        // ---- Step 4: let this tree think ----
        const equinox::thinker::tree tree_thinker(member, settings);

        // ---- Step 5: merge ----
        // Votes and scores are added, and so are the histograms.
        // The partial result is a temporary; += reads it and it is then destroyed.
        total += tree_thinker.think(state);
    }

    // ---- Step 6: done ----
    return total;
}

} // namespace equinox::thinker
