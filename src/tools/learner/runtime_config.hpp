// ============================================================================
//  learner/runtime_config.hpp
// ============================================================================
//
//  The settings read from the JSON file given with -c / --config.
//
//  THE JSON INPUTS
//  ---------------
//  1. The RUNTIME configuration: tells THIS PROGRAM what to do (mode, file
//     names, NATS address, ...). Its templates are at the end of this comment.
//  2. A DATASET: the labelled examples (see <dataset.hpp>). There is no
//     separate schema or data configuration: the dataset describes itself.
//  3. Online mode only: the MESSAGE received on subjects.subscriptions.trainset, which
//     wraps the hyperparameters and a dataset in one object.
//
//  DUPLICATE KEYS: every JSON text this program parses goes through
//  equinox::parse_no_duplicates() (<json_utils.hpp>). The plain JSON library
//  would silently keep only the last of two equal keys, hiding typos, so a
//  repeated key at any depth makes the whole document invalid. The dataset and
//  hyperparameter loaders receive already-parsed JSON and cannot check this
//  themselves, which is why it MUST happen here.
//
//
//  HYPERPARAMETERS
//  ---------------
//  The tuning knobs of the learning algorithm. They are parsed and validated
//  entirely by equinox::learner::boost::hyperparams::load(); this file never
//  looks inside them and never repeats a default value. All FIFTEEN fields are
//  required, unknown fields are refused, and each value is a literal or the
//  string "default", except "goal_concepts", which has no "default":
//
//      "hyperparameters": {
//          "learning_rate":     number  | "default",
//          "min_accuracy":      number  | "default",
//          "min_precision":     number  | "default",
//          "min_samples_split": integer | "default",
//          "min_samples_leaf":  integer | "default",
//          "max_population":    integer | "default",
//          "min_correct":       integer | "default",
//          "max_retries":       integer | "default",
//          "max_similarity":    number  | "default",
//          "test_budgets":      [{"complexity": n, "attempts": n}, ...]
//                               | "default",
//          "bound_table_max_exponent": integer | "default",
//          "time_limit_ms":    integer | "default",
//          "max_derived_concepts_for_matching": integer | "default",
//          "max_tree_prediction": integer | "default",
//          "goal_concepts":     [n, ...]   (non-empty, one per goal argument)
//      }
//
//  Where they come from:
//    * offline: the runtime configuration (only needed when training);
//    * online:  each message on subjects.subscriptions.trainset, so every training run can
//               use different settings.
//
//
//  JSON TEMPLATES
//  --------------
//  OFFLINE RUNTIME CONFIGURATION:
//
//  {
//    "mode": "offline",
//    "trainset": "trainset.json",
//    "testset": ["test1.json", "test2.json"],
//    "model": "model.bin",
//    "hyperparameters": {
//      "learning_rate": "default",     "min_accuracy": "default",
//      "min_precision": "default",     "min_samples_split": "default",
//      "min_samples_leaf": "default",  "max_population": "default",
//      "min_correct": "default",       "max_retries": "default",
//      "max_similarity": "default",    "test_budgets": "default",
//      "bound_table_max_exponent": "default", "time_limit_ms": "default",
//      "max_derived_concepts_for_matching": "default",
//      "goal_concepts": [0, 1]
//    },
//    "log": null,
//    "report": null
//  }
//
//  ONLINE RUNTIME CONFIGURATION (no hyperparameters here):
//
//  {
//    "mode": "online",
//    "nats": {"address": "127.0.0.1", "port": 4222},
//    "subjects": {
//      "subscriptions": {
//        "trainset": "equinox.trainset",
//        "shutdown": "equinox.shutdown"
//      },
//      "publications": {
//        "model": "equinox.model"
//      }
//    },
//    "retry": {"delay_ms": 1000, "attempts": 5},
//    "limits": {
//      "max_trainset_bytes": "default",
//      "max_model_bytes": "default",
//      "trainset_pending_bytes": 16777216
//    },
//    "log": null
//  }
//
//  A JSON null may be written instead of the optional runtime fields
//  "trainset", "testset", "log" or "report"; null means "feature off", exactly
//  like leaving the field out. An empty "testset" array means the same.
//
//
// ============================================================================

#ifndef EQUINOX_LEARNER_RUNTIME_CONFIG_HPP
#define EQUINOX_LEARNER_RUNTIME_CONFIG_HPP

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include <learner/boost.hpp>   // equinox::learner::boost, the learner

namespace equinox::learner {

using json = nlohmann::json;                   // shorter name for the JSON type
using hyperparameters = boost::hyperparams;    // the learner's settings

// `enum class` is a type whose value is exactly one of the listed names. Using
// it means that, after the JSON has been validated, the rest of the program
// can never hold some random mode string.
enum class mode {
    offline,
    online
};

// Plain bundle of the validated values read from the runtime JSON file. After
// parsing, the rest of the program uses this structure instead of looking at
// raw JSON again.
struct runtime_config {
    // Which mode was asked for.
    mode selected_mode{};

    // Offline training only. Online runs get theirs from each message.
    // A default-constructed object holds the learner's own defaults.
    hyperparameters parameters;

    // Offline-only settings.
    std::string model_file;                         // where the model is saved or loaded
    std::optional<std::string> trainset_file;       // empty = no training
    std::vector<std::string> testset_files;         // empty = no testing
    std::optional<std::string> report_file;         // empty = do not write a report

    // Online-only settings.
    // "nats://address:port"; the build-time EQUINOX_ENABLE_ENCRYPTION option
    // separately decides whether the client requires TLS on this connection.
    std::string nats_url;
    std::string trainset_subject;   // where training requests arrive
    std::string model_subject;      // where trained models are published
    std::string shutdown_subject;   // where the stop signal arrives
    std::uint64_t retry_delay_ms = 0;   // pause between connection attempts
    std::uint64_t retry_attempts = 0;   // total number of connection attempts

    // The "limits" object, already resolved: a "default" in the JSON has been
    // replaced by the built-in value, so these always hold real byte counts.
    // The 0 written here is only a placeholder until the configuration has
    // been read. The "default" value of each is 16 MiB (16,777,216 bytes),
    // defined at the top of runtime_config.cpp.

    // Largest trainset payload accepted, counted after all its chunks have
    // been joined. JSON key: limits.max_trainset_bytes.
    std::uint64_t max_trainset_bytes = 0;

    // Largest trained model we publish; a bigger one is logged and dropped.
    // JSON key: limits.max_model_bytes.
    std::uint64_t max_model_bytes = 0;

    // Most bytes NATS may queue for the trainset subscription. It is an `int`
    // because the NATS library function takes an `int`.
    // JSON key: limits.trainset_pending_bytes.
    int trainset_pending_bytes = 0;

    // Used by both modes.
    std::optional<std::string> log_file;    // stderr redirect path, if any
};

// Reads a whole file and parses it as JSON, refusing duplicate keys.
bool load_json_file(const std::string& path, const char* what, json& result,
                    std::string& error);

// Reads and validates the runtime JSON file.
bool read_runtime_config(const std::string& path, runtime_config& result,
                         std::string& error);

}  // namespace equinox::learner

#endif  // EQUINOX_LEARNER_RUNTIME_CONFIG_HPP
