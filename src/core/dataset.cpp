// ============================================================================
//  dataset.cpp
// ============================================================================
//
//  Implements parsing and dataset-wide validation for equinox::dataset.
//  state validates the contents of one sample; this file validates the
//  relationships between samples.
//
// ============================================================================

#include <dataset.hpp>

#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <utility>

#include <nlohmann/json.hpp>

namespace equinox {

namespace {

// Converts a JSON value into a state using the two input forms promised by the
// dataset format.  An object is already parsed state JSON and can be handed to
// state(const nlohmann::json&).  A string is JSON text for one state and must
// use state(const std::string&) so that the string is parsed as a document,
// rather than being mistaken for the state object itself.
state load_sample(const nlohmann::json& encoded, std::size_t index) {
    if (encoded.is_string()) {
        return state(encoded.get<std::string>());
    }
    if (encoded.is_object()) {
        return state(encoded);
    }

    throw dataset::validation_error(
        "sample at index " + std::to_string(index) +
        " must be a state JSON object or a string containing state JSON, but " +
        std::string("a JSON ") + encoded.type_name() + " was given");
}

} // namespace

// ----------------------------------------------------------------------------
// dataset::dataset(std::istream&)
// ----------------------------------------------------------------------------
//
// The constructor owns the error boundary.  Parsing nlohmann::json may throw,
// and the validation below deliberately throws dataset::validation_error for
// semantic errors.  Every such path ends in clear_(), a useful log line, and a
// normally returned invalid object.
dataset::dataset(std::istream& in) {
    try {
        // Refuse an already failed stream before asking nlohmann to read it.
        // This distinguishes an I/O failure from an empty or malformed JSON
        // document and prevents a stale stream state from being ignored.
        if (!in) {
            throw validation_error(
                "input stream is not in a good state (failbit or badbit is set)");
        }

        // parse() consumes the dataset JSON document and reports malformed
        // syntax through nlohmann::json::exception.  That exception is caught
        // by the outer catch block below and logged with its original message.
        const nlohmann::json document = nlohmann::json::parse(in);

        if (!document.is_object()) {
            throw validation_error(
                "dataset root must be a JSON object, but a JSON " +
                std::string(document.type_name()) + " was given");
        }

        // Use find() instead of operator[] so a missing field is reported as
        // a dataset-format error rather than silently creating a null value.
        const auto goal_it = document.find("goal_predicate");
        if (goal_it == document.end()) {
            throw validation_error(
                "dataset is missing the \"goal_predicate\" field");
        }
        if (!goal_it->is_string()) {
            throw validation_error(
                "dataset field \"goal_predicate\" must be a string, but a JSON " +
                std::string(goal_it->type_name()) + " was given");
        }

        const std::string goal_name = goal_it->get<std::string>();
        if (goal_name.empty()) {
            throw validation_error(
                "dataset field \"goal_predicate\" cannot be empty");
        }

        const auto samples_it = document.find("samples");
        if (samples_it == document.end()) {
            throw validation_error("dataset is missing the \"samples\" field");
        }
        if (!samples_it->is_array()) {
            throw validation_error(
                "dataset field \"samples\" must be an array, but a JSON " +
                std::string(samples_it->type_name()) + " was given");
        }
        if (samples_it->empty()) {
            throw validation_error(
                "dataset field \"samples\" is empty; a dataset must contain "
                "at least one sample");
        }

        // Compute the goal identity once.  All state lookup APIs use hashes,
        // so retaining the original spelling would add no runtime value.
        goal_hash_ = state::fnv1a(goal_name);

        // This map is deliberately local scratch state.  It records the first
        // observed arity for each predicate hash and allows later samples to
        // be compared against it in O(log n) time.  std::map is appropriate
        // here because this table is built by incremental validation and is
        // discarded after construction.
        std::map<hash_type, std::size_t> arities;

        samples_.reserve(samples_it->size());

        std::size_t sample_index = 0;
        for (const nlohmann::json& encoded : *samples_it) {
            sample current = load_sample(encoded, sample_index);

            // A state is valid exactly when it is non-empty.  This rejects
            // both a state that failed its own validation and an explicitly
            // empty state, while attaching the dataset index to the useful
            // diagnostic boundary so callers can locate the bad entry.
            if (!current) {
                throw validation_error(
                    "sample at index " + std::to_string(sample_index) +
                    " is empty and invalid; every sample must contain at least "
                    "one predicate occurrence");
            }

            // The goal is a property of every sample, not merely of the
            // dataset's first sample.  find() returns nullptr for absence;
            // occurrences() distinguishes one occurrence from duplicates.
            const state::predicate_data* goal = current.find(goal_hash_);
            if (goal == nullptr) {
                throw validation_error(
                    "sample at index " + std::to_string(sample_index) +
                    " does not contain the goal predicate \"" + goal_name +
                    "\"");
            }
            if (goal->occurrences() != 1) {
                throw validation_error(
                    "sample at index " + std::to_string(sample_index) +
                    " contains goal predicate \"" + goal_name + "\" " +
                    std::to_string(goal->occurrences()) +
                    " times; it must occur exactly once");
            }

            // Compare every predicate present in this state with the arity
            // established by earlier states.  A predicate absent from a state
            // imposes no new constraint; if it appears later, its first
            // appearance establishes the shared arity.
            for (const auto& entry : current) {
                const hash_type predicate_hash = entry.first;
                const std::size_t arity = entry.second.arity;
                const auto result = arities.emplace(predicate_hash, arity);
                if (!result.second && result.first->second != arity) {
                    throw validation_error(
                        "sample at index " + std::to_string(sample_index) +
                        " gives predicate hash " +
                        std::to_string(predicate_hash) + " arity " +
                        std::to_string(arity) + ", but earlier samples use " +
                        std::to_string(result.first->second));
                }
            }

            samples_.push_back(std::move(current));
            ++sample_index;
        }

        // Reaching this point means the samples array was non-empty and every
        // sample passed state validation, goal-cardinality validation, and
        // cross-sample arity validation.  Therefore operator bool() is true
        // for every successful construction; all failed or empty inputs have
        // already been cleared by one of the catch handlers.
    } catch (const std::exception& error) {
        clear_();
        std::clog << "dataset construction failed: " << error.what() << '\n';
    } catch (...) {
        clear_();
        std::clog << "dataset construction failed: unknown error\n";
    }
}

} // namespace equinox
