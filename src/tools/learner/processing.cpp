// ============================================================================
//  learner/processing.cpp
// ============================================================================
//
//  Training, evaluation, reporting and offline mode.
//
// ============================================================================

#include "processing.hpp"

#include <charconv>
#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <type_traits>
#include <utility>

#include <json_utils.hpp>      // equinox::parse_no_duplicates
#include <thinker/boost.hpp>   // equinox::thinker::boost (predicts with a whole model)
#include <thinker/tree.hpp>    // equinox::thinker::tree::result (a set of predictions)

namespace equinox::learner {

// Helpers used only inside this file.
namespace {

// Loads one dataset file (a trainset or a testset).
//
// Two steps: parse the text (refusing duplicate keys), then let the dataset
// class validate the document. `result` is valid only when true is returned.
bool load_dataset_file(const std::string& path, dataset& result) {
    json document;
    std::string error;
    if (!load_json_file(path, "dataset", document, error)) {
        std::cerr << error << '\n';
        return false;
    }

    // The constructor never throws: on a problem it logs the reason to
    // std::clog and leaves an empty dataset, which converts to false.
    result = dataset(document);
    if (!result) {
        std::cerr << "dataset file is invalid: " << path << '\n';
        return false;
    }
    return true;
}

// Saves a model to a file. A model file holds ONLY the serialized model.
bool write_model_file(const std::string& path, const model_type& model) {
    // Binary mode so no bytes are altered; `trunc` empties any old content.
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file || !model.write(file) || !file) {
        std::cerr << "failed to write model file: " << path << '\n';
        return false;
    }
    return true;
}

// Loads a model from a file, for test-only runs. read() returns false for a
// corrupted or incompatible file.
bool read_model_file(const std::string& path, model_type& model) {
    std::ifstream file(path, std::ios::binary);
    if (!file || !model.read(file)) {
        std::cerr << "model file is invalid or incompatible: " << path << '\n';
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
//  Evaluating a model on a testset
// ----------------------------------------------------------------------------

// Measures the whole model on a dataset, using the same definitions of
// "classified" and "correct" as the learner, so that training and test figures
// can be compared directly.
//
// The model keeps its trees private, so predictions are made by its friend,
// equinox::thinker::boost.
//
// A state whose goal id differs from the model's simply gets no predictions,
// so such a testset scores zero. That needs no special handling.
metric evaluate_model(const model_type& model, const dataset& samples) {
    double total_certainty = 0.0;       // every sample
    double classified_certainty = 0.0;  // samples with at least one prediction
    double correct_certainty = 0.0;     // samples predicted correctly
    metric result;                      // starts as all zeros

    // A model does not say which goal it predicts, so the thinker is told:
    // the testset's goal id. Trees trained for another goal are skipped.
    // The thinker keeps a reference to `model`, which outlives this function.
    // Every other setting keeps the thinker's default.
    equinox::thinker::boost::hyperparams settings;
    settings.goal_id = samples.goal_id();
    const equinox::thinker::boost thinker(model, settings);

    for (const dataset::sample& sample : samples) {
        // The merged votes and scores of all the trees for this state.
        const auto combined = thinker.think(sample.state);

        total_certainty += sample.certainty;

        // No prediction at all: counts against accuracy, not precision.
        if (combined.prediction_count() == 0) {
            continue;
        }
        classified_certainty += sample.certainty;

        // Ties for the top score count as correct.
        if (combined.is_top({sample.goal})) {
            correct_certainty += sample.certainty;
            ++result.correct;
        }
    }

    // Guard both divisions: the value stays 0 when there is nothing to divide by.
    if (total_certainty > 0.0) {
        result.accuracy = correct_certainty / total_certainty;
    }
    if (classified_certainty > 0.0) {
        result.precision = correct_certainty / classified_certainty;
    }
    return result;
}

// Shortest text that reads back as the same number, for its OWN type: a float
// 0.1 prints as 0.1 and not as 0.10000000149.
template <typename Number>
std::string number(Number value) {
    // JSON has no NaN or infinity, so write null for them.
    if constexpr (std::is_floating_point_v<Number>) {
        if (!std::isfinite(value)) {
            return "null";
        }
    }
    char buffer[64];  // far more than any number needs
    const auto end = std::to_chars(buffer, buffer + sizeof buffer, value);
    return std::string(buffer, end.ptr);
}

// Formats elapsed training time as nonzero whole units only.
std::string elapsed_duration(std::uint64_t milliseconds) {
    constexpr std::uint64_t week = 7 * 24 * 60 * 60 * 1000;
    constexpr std::uint64_t day = 24 * 60 * 60 * 1000;
    constexpr std::uint64_t hour = 60 * 60 * 1000;
    constexpr std::uint64_t minute = 60 * 1000;
    constexpr std::uint64_t second = 1000;
    const std::pair<const char*, std::uint64_t> units[] = {
        {"weeks", week}, {"days", day}, {"hours", hour},
        {"minutes", minute}, {"seconds", second}, {"milliseconds", 1}};

    std::string result = "{";
    bool first = true;
    for (const auto& [name, unit] : units) {
        const std::uint64_t value = milliseconds / unit;
        milliseconds %= unit;
        if (value == 0) {
            continue;
        }
        if (!first) {
            result += ", ";
        }
        first = false;
        result += "\"";
        result += name;
        result += "\": " + number(value);
    }
    result += "}";
    return result;
}

// Writes a JSON array with one entry per line, or [] when it is empty.
//   out    : where to write
//   items  : the things to list
//   indent : spaces in front of the line that holds the key (entries get 4 more)
//   entry  : turns one item into its one-line text
template <typename Items, typename Entry>
void write_list(std::ostringstream& out, const Items& items, std::size_t indent,
                Entry entry) {
    if (items.empty()) {
        out << "[]";
        return;
    }
    out << "[\n";
    bool first = true;  // commas go BETWEEN entries, never after the last
    for (const auto& item : items) {
        if (!first) {
            out << ",\n";
        }
        first = false;
        out << std::string(indent + 4, ' ') << entry(item);
    }
    out << '\n' << std::string(indent, ' ') << ']';
}

// Writes the report to its explicitly configured file.
// Returns false if it could not be written.
bool emit_report(const std::string& report, const std::string& path) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        std::cerr << "cannot open report file: " << path << '\n';
        return false;
    }
    file << report << std::flush;  // flush now so a write error is noticed
    return static_cast<bool>(file);
}

}  // namespace

// Builds the complete report text (no newline after the final brace).
//
// `training` is a null pointer when nothing was trained (test-only run).
std::string format_report(const learner_type::report* training,
                          const std::vector<test_report>& testing) {
    std::ostringstream out;
    out << "{\n    \"training\": ";

    if (training == nullptr) {
        out << "null";
    } else {
        // The settings the learner actually used ("default" already resolved).
        const hyperparameters& p = training->params;

        out << "{\n"
            << "        \"dataset_size\": " << number(training->dataset_size) << ",\n"
            << "        \"hyperparameter\": {\n"
            << "            \"test_budgets\": [";

        // The budgets stay on one line, separated by ", ".
        const char* separator = "";
        for (const auto& budget : p.test_budgets) {
            out << separator << "{\"complexity\": " << number(budget.complexity)
                << ", \"attempts\": " << number(budget.attempts) << '}';
            separator = ", ";
        }

        // The goal concepts also stay on one line. The separator starts
        // empty again, so there is no comma before the first one. Close the
        // budget array first, then print the goal-matching controls.
        out << "],\n"
            << "            \"bound_table_max_exponent\": "
            << number(p.bound_table_max_exponent) << ",\n"
            << "            \"time_limit_ms\": " << number(p.time_limit_ms)
            << ",\n"
            << "            \"max_derived_concepts_for_matching\": "
            << number(p.max_derived_concepts_for_matching) << ",\n"
            << "            \"max_tree_prediction\": "
            << number(p.max_tree_prediction) << ",\n"
            << "            \"goal_concepts\": [";
        separator = "";
        for (const auto concept_id : p.goal_concepts) {
            out << separator << number(concept_id);
            separator = ", ";
        }

        // One setting per line, in the documented order.
        out << "],\n"
            << "            \"min_samples_leaf\": " << number(p.min_samples_leaf) << ",\n"
            << "            \"min_samples_split\": " << number(p.min_samples_split) << ",\n"
            << "            \"learning_rate\": " << number(p.learning_rate) << ",\n"
            << "            \"max_population\": " << number(p.max_population) << ",\n"
            << "            \"min_accuracy\": " << number(p.min_accuracy) << ",\n"
            << "            \"min_precision\": " << number(p.min_precision) << ",\n"
            << "            \"min_correct\": " << number(p.min_correct) << ",\n"
            << "            \"max_retries\": " << number(p.max_retries) << ",\n"
            << "            \"max_similarity\": " << number(p.max_similarity) << "\n"
            << "        },\n"
            // The population is the number of accepted trees.
            << "        \"population\": " << number(training->tree_reports.size()) << ",\n"
            << "        \"termination_reason\": \""
            << training->termination_reason << "\",\n"
            << "        \"elapsed\": "
            << elapsed_duration(training->elapsed_milliseconds) << ",\n"
            // Trees the learner discarded during the whole run.
            << "        \"rejections\": " << number(training->rejections) << ",\n"
            << "        \"goal_matching_timeouts\": "
            << number(training->goal_matching_timeouts) << ",\n"
            << "        \"goal_matching_buffer_limit_exceeded\": "
            << number(training->goal_matching_buffer_limit_exceeded) << ",\n"
            << "        \"total_test_count\": "
            << number(training->total_test_count) << ",\n"
            << "        \"total_duplicate_test_count\": "
            << number(training->total_duplicate_test_count) << ",\n"
            << "        \"total_failed_test_count\": "
            << number(training->total_failed_test_count) << ",\n"
            << "        \"successful_test_complexities\": ";

        write_list(out, training->successful_test_complexities, 8,
                   [](const auto& entry) {
                       return "{\"complexity\": " + number(entry.first) +
                              ", \"successes\": " + number(entry.second) +
                              "}";
                   });

        out << ",\n        \"metrics\": ";

        // No space after these commas: that is what the format shows.
        write_list(out, training->metrics, 8, [](const metric& m) {
            return "{\"accuracy\": " + number(m.accuracy) +
                   ",\"precision\": " + number(m.precision) +
                   ",\"correct\": " + number(m.correct) + "}";
        });

        out << ",\n        \"tree_reports\": ";

        // Here the format DOES have a space after each comma.
        write_list(out, training->tree_reports, 8, [](const auto& t) {
            return "{\"nodes\": " + number(t.node_count) +
                   ", \"leafs\": " + number(t.leaf_count) +
                   ", \"correct\": " + number(t.correct_count) + "}";
        });

        out << "\n    }";
    }

    out << ",\n    \"testing\": ";
    write_list(out, testing, 4, [](const test_report& t) {
        // json(...).dump() adds the quotes and escapes the file name.
        return "{\"dataset_file\": " + json(t.dataset_file).dump() +
               ",\"dataset_size\": " + number(t.dataset_size) +
               ",\"accuracy\": " + number(t.result.accuracy) +
               ",\"precision\": " + number(t.result.precision) +
               ",\"correct\": " + number(t.result.correct) + "}";
    });
    out << "\n}";
    return out.str();
}

// Trains a model and fills `report`. Returns false (after logging) when the
// goal concept list does not match the goal arity, a requested goal concept
// predicate is absent from any training sample, or the learner produced an
// empty model.
//
// Both offline and online training come through here, so the arity check
// covers both modes.
//
// The slow part is learn(): once started it cannot be stopped from outside.
// The learner keeps CONST REFERENCES to `samples` and `parameters` and copies
// neither, so both must outlive the learner and must not change during learn().
// The learner is local to this function, so the caller's objects satisfy this.
bool train_model(const dataset& samples, const hyperparameters& parameters,
                 model_type& model, learner_type::report& report) {
    // There must be exactly one goal concept per goal argument. Neither
    // load() can check this alone: the settings and the dataset are read
    // separately, and this is the first place that has both.
    //
    // An empty dataset has no arity (goal_arity() is 0), so it is skipped
    // here and left for the learner to refuse below.
    if (samples && parameters.goal_concepts.size() !=
                       static_cast<std::size_t>(samples.goal_arity())) {
        std::cerr << "goal_concepts has " << parameters.goal_concepts.size()
                  << " entries, but the dataset's goal arity is "
                  << samples.goal_arity() << '\n';
        return false;
    }

    // Every configured goal concept must be available in every training
    // sample. The tree learner uses these predicates to construct each
    // argument's candidate values; silently absent predicates would otherwise
    // make those goal positions unbindable for the affected samples.
    if (samples) {
        for (std::size_t sample_index = 0; sample_index < samples.size();
             ++sample_index) {
            for (std::size_t goal_index = 0;
                 goal_index < parameters.goal_concepts.size(); ++goal_index) {
                const std::uint32_t predicate =
                    parameters.goal_concepts[goal_index];
                if (samples[sample_index].state.find_concept(predicate) == nullptr) {
                    std::cerr << "goal_concepts[" << goal_index << "] (predicate "
                              << predicate << ") is missing from training sample "
                              << sample_index << '\n';
                    return false;
                }
            }
        }
    }

    learner_type learner(samples, parameters);  // binds by const reference
    model = learner.learn(report);

    // An empty model converts to false: no tree was worth keeping.
    if (!model) {
        std::cerr << "learner produced an empty model (" << report.rejections
                  << " trees rejected)\n";
        return false;
    }
    return true;
}

// Decodes one message from subjects.subscriptions.trainset:
//
//     {"hyperparameters": {...}, "trainset": {<dataset>}}
//
// On success `parameters` and `samples` are filled and true is returned.
// Otherwise the reason is logged and false is returned.
bool load_training_request(const std::string& payload, hyperparameters& parameters,
                           dataset& samples) {
    try {
        // One parse for the whole message. Duplicate keys at ANY depth (in the
        // settings or deep inside a sample) make it throw.
        const json document = equinox::parse_no_duplicates(payload);

        // Both members are required.
        if (!document.is_object() || !document.contains("hyperparameters") ||
            !document.contains("trainset")) {
            std::cerr << "message must be an object with 'hyperparameters' and 'trainset'\n";
            return false;
        }

        // The learner validates its own settings and logs what is wrong.
        if (!parameters.load(document.at("hyperparameters"))) {
            std::cerr << "message has invalid hyperparameters\n";
            return false;
        }

        // The dataset validates itself and logs what is wrong.
        samples = dataset(document.at("trainset"));
        if (!samples) {
            std::cerr << "message has an invalid trainset\n";
            return false;
        }
        return true;
    } catch (const std::exception& exception) {
        std::cerr << "message could not be loaded: " << exception.what() << '\n';
        return false;
    }
}

// Trains and saves a model (or loads one), then evaluates it on each testset in
// turn and writes the report. Returns the process exit status.
int run_offline(const runtime_config& settings) {
    model_type model;                // trained or loaded
    learner_type::report training;   // filled only when we train
    const bool trained = settings.trainset_file.has_value();
    int status = 0;                  // becomes 1 if any testset fails

    // ---- Step 1: obtain a model -------------------------------------------
    if (trained) {
        dataset trainset;  // only needed inside this block, freed afterwards
        if (!load_dataset_file(*settings.trainset_file, trainset)) {
            return 1;
        }
        std::clog << "training on " << trainset.size() << " samples from "
                  << *settings.trainset_file << '\n';
        if (!train_model(trainset, settings.parameters, model, training)) {
            // A run can finish without an accepted tree after exhausting its
            // retries. Preserve its termination reason in the configured JSON
            // report even though there is no model to write or test.
            if (settings.report_file) {
                const std::string report = format_report(&training, {});
                if (!emit_report(report, *settings.report_file)) {
                    return 1;
                }
            }
            return 1;
        }
        if (!write_model_file(settings.model_file, model)) {
            return 1;
        }
    } else {
        std::clog << "no trainset supplied; loading model from "
                  << settings.model_file << '\n';
        if (!read_model_file(settings.model_file, model)) {
            return 1;
        }
    }

    // ---- Step 2: test, one file at a time ---------------------------------
    std::vector<test_report> testing;
    for (const std::string& path : settings.testset_files) {
        dataset testset;  // destroyed at the end of each round, saving memory
        if (!load_dataset_file(path, testset)) {
            status = 1;   // remember the failure, but carry on with the others
            continue;
        }

        const metric result = evaluate_model(model, testset);
        testing.push_back({path, testset.size(), result});
        std::clog << "tested " << path << ": accuracy=" << result.accuracy
                  << ", precision=" << result.precision
                  << ", correct=" << result.correct << '/' << testset.size() << '\n';
    }

    // ---- Step 3: optional report ------------------------------------------
    // No report path means no report document is built or written. In
    // particular, an omitted or null config value does not fall back to stdout.
    if (settings.report_file) {
        const std::string report =
            format_report(trained ? &training : nullptr, testing);
        if (!emit_report(report, *settings.report_file)) {
            return 1;
        }
    }
    return status;
}

}  // namespace equinox::learner
