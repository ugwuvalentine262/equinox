// ============================================================================
//  thinker/command_line.cpp
// ============================================================================
//
//  Implementation of <command_line.hpp>.
// ============================================================================

#include "command_line.hpp"

#include <iostream>            // std::cerr and std::clog (error/log streams)

namespace equinox::thinker {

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
// If you change the runtime JSON format, update this text, the template in
// the comment in runtime_config.hpp, and read_runtime_config() together.
void print_help() {
    std::cout << kProgramName << ' ' << kVersion
              << " - a NATS prediction service for Equinox boosting models\n";

    std::cout << R"HELP(
WHAT IT DOES
  Listens on NATS (a lightweight messaging system: programs publish to named
  "subjects" and others subscribe to them) for serialized boost models and for
  JSON state messages, answers every state message with a JSON
  prediction result, and keeps running until it receives a shutdown message.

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

RUNTIME CONFIGURATION TEMPLATE
  The program has no hidden defaults: every required value must be written
  out (the four "limits" may be the word "default"). A key repeated within
  one object stops the program at startup.

  {
    "nats": {"address": "127.0.0.1", "port": 4222},
    "subjects": {
      "subscriptions": {
        "state": "equinox.state",
        "model": "equinox.model",
        "shutdown": "equinox.shutdown"
      },
      "publications": {
        "predictions": "equinox.predictions"
      }
    },
    "retry": {"delay_ms": 1000, "attempts": 5},
    "limits": {
      "max_model_bytes": "default",
      "max_state_bytes": 16777216,
      "model_pending_bytes": "default",
      "state_pending_bytes": "default"
    },
    "model": "/path/to/startup-model.bin",
    "log": "/path/to/equinox-thinker.log"
  }

REQUIRED VALUES (twelve)
  nats.address          text, not empty. With nats.port it forms the NATS URL
                        nats://address:port
                        The build-time EQUINOX_ENABLE_ENCRYPTION=ON setting
                        requires TLS for this connection; OFF uses plain NATS.
  nats.port             whole number from 1 to 65535.
  subjects.subscriptions.state
                        subject on which JSON state messages arrive.
  subjects.subscriptions.model
                        subject on which models arrive.
  subjects.publications.predictions
                        subject on which predictions are published.
  subjects.subscriptions.shutdown
                        subject on which the stop signal arrives.
                        The four subjects must not be empty; they are used
                        exactly as written.
  retry.attempts        TOTAL number of connection attempts, 1 or more (the
                        first try counts as attempt 1).
  retry.delay_ms        pause between attempts in milliseconds, 0 or more (0 =
                        try again at once). More than one hour is capped at
                        one hour, with a warning in the log.
  limits.max_model_bytes
  limits.max_state_bytes
  limits.model_pending_bytes
  limits.state_pending_bytes
                        sizes in BYTES: each is a whole number of bytes (1 or
                        more) or the string "default". See LIMITS.

  A missing member, null, a wrong type, a negative or fractional number, or a
  zero where 1 or more is needed stops the program at startup with exit
  status 1 and an explanation.

LIMITS
  max_model_bytes       Largest model payload accepted; a transfer announcing
                        more is refused. Default: 16777216 (16 MiB).
  max_state_bytes       Largest state payload accepted, same effect.
                        Default: 16777216 (16 MiB).
  model_pending_bytes   How many bytes NATS may queue for the MODEL
                        subscription while we are busy. When the queue is full
                        NATS silently drops messages ("slow consumer"), and a
                        dropped chunk ruins the whole transfer, so keep it
                        comfortably larger than the burst a sender can
                        produce. At most 2147483647 (NATS takes an int).
                        Default: 16777216 (16 MiB).
  state_pending_bytes   The same queue limit for the STATE subscription (same
                        maximum). Default: 16777216 (16 MiB).

  "default" means the built-in value of THIS program, not of the NATS
  library. A higher pending limit can use more memory, so lower it if memory
  is tight.

OPTIONAL VALUES (at the JSON root; leave out or write null to switch off)
  model   Path of a file holding a model to load BEFORE the service starts
          listening. It has the same layout as a model message (see MESSAGES).
          If it is missing or cannot be loaded, a message is logged and the
          service carries on WITHOUT a model; a model message can supply one
          later.
  log     Path of a text file that receives everything the program writes to
          its error stream (std::cerr / std::clog). New text is appended, so
          restarts never erase old logs. If the file cannot be opened, a
          warning is printed on the console and the service carries on. Errors
          found while reading the runtime JSON itself still go to the console,
          because the file name is only known after reading it.

CHUNKED TRANSFERS
  A NATS server refuses single messages bigger than its max_payload (1 MB
  unless configured otherwise), so the model, state and output subjects carry
  their payloads as numbered CHUNKS, each starting with a small header, with a
  CRC-32 checksum. Whoever publishes on subjects.subscriptions.model or
  subjects.subscriptions.state, and whoever reads
  subjects.publications.predictions, MUST use the same framing (see
  chunk_transfer.hpp), even for a tiny payload (one chunk). An incomplete,
  out-of-order or corrupted transfer is logged and dropped; NATS never
  redelivers, so the sender must send it again. Exactly ONE program should
  publish on each of the model and state subjects. The shutdown subject is NOT
  chunked.

MESSAGES (payload = the reassembled bytes)
  Model (subjects.subscriptions.model):
                             only the serialized boost model. A model with
                             zero trees is valid and gives empty results.
  State message (subjects.subscriptions.state):
                             JSON text, both members required:
                             {"hyperparameters": {
                                "filters": [{"bindings":
                                    [{"index": 0, "constant": 5}],
                                    "reject": false}],
                                "max_tree_prediction": 50,
                                "max_total_prediction": 10,
                                "goal_id": 7},
                              "state": {"concepts": [[10, 1]], "roles": []}}
      state                     the facts to predict from.
      hyperparameters           the settings; every key inside is optional,
                                unknown keys are refused, and each number is
                                a whole number from 0 to 4294967295.
        filters                 at least one pattern; default: one empty
                                pattern, which accepts everything.
        max_tree_prediction    accepted tuples per tree; default 50.
                                Zero means no tree emits a tuple.
        max_total_prediction    most predictions listed; default 50.
        goal_id                 selects the trees used; default 0.
                             A repeated key in any object rejects the state message.
  Output (subjects.publications.predictions):
                             JSON text: goal_id, total_prediction_count,
                             prediction_count, predictions (score, votes,
                             tuple; best first) and prediction_histogram.
                             An invalid state message gets no answer (it is logged).
  Shutdown (subjects.subscriptions.shutdown):
                             any message at all, even an empty one.

BEHAVIOUR
  - State messages that arrive while there is no usable model are queued, not
    answered and not thrown away; they are answered once a model has loaded.
  - Every complete model message replaces the current model (the startup model
    included). The old model is dropped the moment the new message is taken,
    so no state message is ever answered by a replaced model. A newer model message
    overrides one that is still loading. A corrupt model is logged and the
    service keeps running without a model until a good one arrives.
  - A model or shutdown message that arrives while a state message is being
    processed abandons that state message (its result is not published); the
    thinking call itself, once started, runs to completion.
  - Connecting is retried as set by "retry". Once connected the program does
    not reconnect: losing the connection for good is fatal.

EXIT STATUSES
  0   a message arrived on subjects.subscriptions.shutdown, or -h, -v or -a was given and
      its text was printed.
  1   anything else: bad runtime JSON, no connection and subscriptions after
      all attempts, a lost NATS connection, or a failed publish.
  2   wrong command-line usage (no arguments, an unknown option, a missing
      option value, -c/--config repeated or missing).

EXAMPLES
  )HELP" << kProgramName << R"HELP( -c runtime-config.json
  )HELP" << kProgramName << R"HELP( --config runtime-config.json
  )HELP" << kProgramName << R"HELP( --version
)HELP";
}

}  // namespace equinox::thinker
