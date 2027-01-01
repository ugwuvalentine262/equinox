// ============================================================================
//  learner/command_line.cpp
// ============================================================================
//
//  Command-line parsing and the help text.
//
// ============================================================================

#include "command_line.hpp"

#include <iostream>

namespace equinox::learner {

// The version printed by -v / --version. CMakeLists.txt passes the three
// numbers of `project(EquinoxLearner VERSION ...)` in as macros, so bumping
// the version there is all that is needed. PX_STR turns a macro's VALUE into
// text (the two-step form is the standard trick that makes this work).
#define PX_STR_(x) #x
#define PX_STR(x)  PX_STR_(x)
#if defined(EQUINOX_LEARNER_VERSION_MAJOR) && \
    defined(EQUINOX_LEARNER_VERSION_MINOR) && \
    defined(EQUINOX_LEARNER_VERSION_PATCH)
const char* const kVersion =
    PX_STR(EQUINOX_LEARNER_VERSION_MAJOR) "."
    PX_STR(EQUINOX_LEARNER_VERSION_MINOR) "."
    PX_STR(EQUINOX_LEARNER_VERSION_PATCH);
#else
const char* const kVersion = "unknown";   // built without CMake's version macros
#endif

// Reads the command-line arguments into `result`.
//
// Returns true when every argument is understood. Otherwise it returns false
// and `error` explains the first problem. Nothing is printed here, and the
// configuration file is NOT opened here: this function only looks at the words
// the user typed.
//
// Accepted forms of the configuration option:  -c FILE   --config FILE
// and --config=FILE. Anything that is not an option (a "stray" word) is
// refused; since the file name used to be given on its own, the message says
// that -c / --config is now needed.
bool parse_command_line(int argc, char* argv[], command_line& result,
                        std::string& error) {
    // Stores the file name after checking the option was not repeated and
    // that the name is not empty. `option` is only used in error messages.
    auto set_config = [&](const std::string& option, const std::string& value) {
        if (result.config_path.has_value()) {
            error = "the configuration file was given more than once";
            return false;
        }
        if (value.empty()) {
            error = "option '" + option + "' needs a non-empty JSON file name";
            return false;
        }
        result.config_path = value;
        return true;
    };

    // argv[0] is the program name, so the real arguments start at index 1.
    for (int i = 1; i < argc; ++i) {
        const std::string argument = argv[i];

        if (argument == "-h" || argument == "--help") {
            result.show_help = true;
        } else if (argument == "-v" || argument == "--version") {
            result.show_version = true;
        } else if (argument == "-a" || argument == "--author") {
            result.show_author = true;
        } else if (argument == "-c" || argument == "--config") {
            // The file name is the NEXT argument. A missing one, or one that
            // looks like another option (for example "-c -h"), is a mistake.
            if (i + 1 >= argc || argv[i + 1][0] == '-') {
                error = "option '" + argument + "' needs a JSON file name after it";
                return false;
            }
            ++i;   // step over the file name we just consumed
            if (!set_config(argument, argv[i])) {
                return false;
            }
        } else if (argument.rfind("--config=", 0) == 0) {
            // `rfind(text, 0) == 0` is the usual way to ask "does the string
            // START with this text?".
            if (!set_config("--config", argument.substr(9))) {
                return false;
            }
        } else if (argument.size() > 1 && argument[0] == '-') {
            error = "unknown option '" + argument + "'";
            return false;
        } else {
            error = "unexpected argument '" + argument +
                    "' (the configuration file must be given with -c or --config)";
            return false;
        }
    }
    return true;
}

// Prints the complete user manual to std::cout. It is written as several
// raw string literals (R"HELP( ... )HELP": everything between the markers is
// taken exactly as typed, with no escaping needed for quotes or backslashes).
// If you change the runtime JSON format, update this text, the templates in
// runtime_config.hpp, and read_runtime_config() together.
void print_help() {
    std::cout << kProgramName << ' ' << kVersion
              << " - trains Equinox boosting models, offline (files) or online (NATS)\n";

    std::cout << R"HELP(
USAGE
  )HELP" << kProgramName << R"HELP( -c <runtime-config.json>
  )HELP" << kProgramName << R"HELP( --config <runtime-config.json>
  )HELP" << kProgramName << R"HELP( -h | -v | -a

OPTIONS
  -c, --config <file>   JSON runtime configuration file. REQUIRED to run the
                        program. The form --config=<file> is accepted as well.
  -h, --help            Print this help text and exit.
  -v, --version         Print the program version and exit.
  -a, --author          Print the name of the program's author and exit.

  -h, -v and -a never read the configuration file and exit with status 0.
  Running the program with no arguments only prints a reminder to use -h.

MODES
  The runtime configuration has a string field "mode" that is either
  "offline" or "online". Everything else in the file depends on the mode.

  offline  Files in, files out.
             - trainset given: trains a model and WRITES it to "model".
             - no trainset:    LOADS the model from "model".
             - testset files are then opened and evaluated one by one.
           When "report" names a file, it writes one JSON report with
           "training" (null for a test-only run) and "testing" (one entry per
           testset). If "report" is omitted or null, no report is written.
           Accuracy and precision are weighted by sample certainty. A bad
           testset is left out of the report, the others still run, and the
           exit status is 1.

  online   A service that listens on NATS.
             - TLS is required when Equinox was built with
               EQUINOX_ENABLE_ENCRYPTION=ON; otherwise the connection is plain.
             - subscriptions.trainset  subject we LISTEN on. Each chunked
                   message is {"hyperparameters": {...}, "trainset": {...}}
             - publications.model      subject we PUBLISH the serialized
                   model on.
             - subscriptions.shutdown  any message stops the program with
                   exit status 0.
           Datasets are handled one at a time; one arriving while another is
           being processed is discarded.

RUNTIME CONFIGURATION: OFFLINE TEMPLATE
  {
    "mode": "offline",
    "trainset": "trainset.json",
    "testset": ["test1.json", "test2.json"],
    "model": "model.bin",
    "hyperparameters": {
      "learning_rate": "default",     "min_accuracy": "default",
      "min_precision": "default",     "min_samples_split": "default",
      "min_samples_leaf": "default",  "max_population": "default",
      "min_correct": "default",       "max_retries": "default",
      "max_similarity": "default",    "test_budgets": "default",
      "bound_table_max_exponent": "default", "time_limit_ms": "default",
      "max_derived_concepts_for_matching": "default",
      "max_tree_prediction": "default",
      "goal_concepts": [0, 1]
    },
    "log": null,
    "report": null
  }

  "model"            required: written when training, read when only testing.
  "trainset"         optional, path of the training dataset.
  "testset"          optional, ARRAY of test dataset paths.
                     A trainset or a non-empty testset array is required.
  "hyperparameters"  required when "trainset" is given.
  "log", "report"    optional file names; report is disabled if omitted/null.

RUNTIME CONFIGURATION: ONLINE TEMPLATE
  {
    "mode": "online",
    "nats": {"address": "127.0.0.1", "port": 4222},
    "subjects": {
      "subscriptions": {
        "trainset": "equinox.trainset",
        "shutdown": "equinox.shutdown"
      },
      "publications": {
        "model": "equinox.model"
      }
    },
    "retry": {"delay_ms": 1000, "attempts": 5},
    "limits": {
      "max_trainset_bytes": "default",
      "max_model_bytes": "default",
      "trainset_pending_bytes": 16777216
    },
    "log": null
  }

  "nats"     "address" (text) and "port" (1 to 65535).
  "retry"    "attempts" = TOTAL connection attempts (1 or more) and
             "delay_ms" = pause between them (capped at one hour).
  "limits"   all three required: bytes (1 or more) or "default" (16 MiB).
             trainset_pending_bytes is at most 2147483647.

HYPERPARAMETERS
  All fifteen are required; each is a value or "default", except
  goal_concepts, which has no "default".
    learning_rate                                       number > 0
    min_accuracy, min_precision, max_similarity         number in (0, 1]
    max_population, min_correct, min_samples_leaf       integer > 0
    min_samples_split                                   integer >= 2
    max_retries                                         integer >= 0
    test_budgets   non-empty array of {"complexity": n, "attempts": n}
    bound_table_max_exponent                            integer in [0, 32]
      upper-bound table cap is 2^value; oversized suffix tables use a global
      maxima layer if it fits, or disable pruning otherwise (default 20)
    time_limit_ms                                       integer > 0, default 500
      matching returns its best complete assignment at deadline, if available
    max_derived_concepts_for_matching                   integer > goal arity
      maximum matching rows (default 50)
    max_tree_prediction                                 integer >= 0, default 50
      maximum accepted goal tuples emitted by one tree's leaf expansion;
      zero disables per-tree tuple output. Rejected filter candidates do not
      consume this limit.
    goal_concepts  non-empty array of integers >= 0, one concept per goal
                   argument

DUPLICATE KEYS
  Every JSON file and message is refused if any object repeats a key.

LOGGING
  Errors go to std::cerr and informational messages to std::clog. If "log"
  names a file, error output is appended to that file instead of the console.
  Problems found while reading the runtime JSON itself are still printed on
  the console, because the file name is only known after reading it.

EXIT STATUSES
  0   offline: the run finished and any configured report was written.
      online:  a message arrived on the shutdown subject.
      Also: -h, -v or -a was given and its text was printed.
  1   anything else: bad runtime JSON, unreadable or invalid files, a failed
      training run, no NATS connection after all attempts, a lost connection,
      a failed publish (other than "model too big") or an unexpected error.
  2   wrong command-line usage (no arguments, an unknown option, a missing
      option value, -c/--config repeated or missing).

EXAMPLES
  )HELP" << kProgramName << R"HELP( -c runtime-config.json
  )HELP" << kProgramName << R"HELP( --config runtime-config.json
  )HELP" << kProgramName << R"HELP( --version
)HELP";
}

}  // namespace equinox::learner
