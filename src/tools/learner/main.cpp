// ============================================================================
//  PhantomX-learner
// ============================================================================
//
//  WHAT THIS PROGRAM IS
//  --------------------
//  A command-line "trainer" for the PhantomX boosting algorithm. It takes
//  datasets, trains a model on them, and hands the model back, either through
//  files (offline mode) or through a message system called NATS (online mode).
//  It is the training-side twin of the PhantomX-thinker program, which is the
//  one that later loads these models and uses them to make predictions.
//
//  The program has NO built-in defaults for where things live. To do any real
//  work it must be started with -c (or --config) followed by the path of a
//  JSON "runtime configuration" file:
//
//      phantomx-learner -c runtime-config.json
//
//  COMMAND LINE
//  ------------
//      -c, --config <file>   the JSON runtime configuration file (required to
//                            run; --config=<file> is accepted too)
//      -h, --help            print the full user manual (usage, modes and the
//                            runtime JSON templates) to std::cout, then exit 0
//      -v, --version         print the program version, then exit 0
//      -a, --author          print the author's name, then exit 0
//
//  Started with no arguments at all, the program only tells the user to run it
//  with -h or --help. The version printed by -v comes from CMakeLists.txt (see
//  the PHANTOMX_LEARNER_VERSION_* macros). The help text is print_help() near
//  the end of this file: keep it in step with the templates in this comment.
//
//  The runtime configuration has a field called "mode" that must be either
//  "offline" or "online". Everything else in that file depends on the mode.
//
//  (NATS is a lightweight messaging system: programs publish messages to named
//  "subjects" and other programs subscribe to those subjects. Think of a
//  subject as a mailbox name. This program never talks to other programs
//  directly; it only reads from and writes to subjects.)
//
//  TWO DIFFERENT JSON FILES (do not mix them up!)
//  ----------------------------------------------
//  1. The RUNTIME configuration: tells THIS PROGRAM what to do (mode, file
//     names, NATS address, hyperparameters, ...). Its templates are below.
//  2. The DATA configuration: describes the DATA (which columns are features,
//     which are labels, ...). It is read by the PhantomX `config` class, not by
//     the code in this file. It must contain x, y, args and goal_id. This
//     program never invents a goal number: goal_id always comes from the data
//     configuration and travels with the model when one is published online.
//
//  HYPERPARAMETERS
//  ---------------
//  "Hyperparameters" are the tuning knobs of the learning algorithm. The
//  A training run must contain an object called "hyperparameters" holding ALL
//  six keys below. Test-only offline runs may omit this object because they
//  load an existing model instead of training one. Each value is either a
//  number or the string "default":
//
//      "hyperparameters": {
//          "max_features":      number | "default",   (whole number)
//          "min_samples_leaf":  number | "default",   (whole number)
//          "min_samples_split": number | "default",   (whole number)
//          "growth_rate":       number | "default",
//          "max_population":    number | "default",   (whole number)
//          "min_accuracy":      number | "default"
//      }
//
//  "default" means "do not touch this knob": the learner keeps the default that
//  is built into it. Numbers are checked when the program starts: whole-number
//  knobs must really be whole numbers that fit in an `int`, and the others must
//  be finite numbers that fit in a `float`. The learner's own setters then
//  check that the VALUE makes sense (for example max_population must be > 0);
//  that check can only happen once a learner exists, i.e. when training starts.
//
//  OFFLINE MODE (files in, files out)
//  ----------------------------------
//  Required: "schema" (static dataset schema file) and "model" (model file).
//  Optional: "trainset" and "testset" (dataset files), "log" and "report".
//  At least one of trainset and testset must be given; both may be given.
//
//    * trainset given  -> train a model, then WRITE it to the "model" file.
//    * testset given   -> test the model on it (the model that was just
//                         trained, or, when there is no trainset, the model
//                         LOADED from the "model" file).
//
//  Afterwards one JSON "report" is produced with exactly two top-level fields:
//  "training" and "testing". The training section comes from boost::learner;
//  the testing section contains dataset_size, accuracy and
//  misclassified_samples, or null values when no testset was supplied.
//  The report is printed to std::cout, unless the runtime JSON has a "report"
//  field holding a file name, in which case it is written to that file.
//
//  An offline model file contains ONLY the serialized boost model (the data
//  configuration lives in its own file).
//
//  ONLINE MODE (a service that listens on NATS)
//  --------------------------------------------
//  Required: "nats" (address and port), "subjects" (dataset_host,
//  model_host, shutdown), "retry" (attempts and delay_ms) and "limits" (three
//  sizes in bytes, see below). Optional: "log".
//
//    * dataset_host: the subject we LISTEN on. A payload there holds
//          [schema JSON][samples JSON]
//      glued together. The first JSON document initializes the config, the
//      second one is the dataset. The payload arrives as a chunked transfer
//      (see CHUNKED TRANSFERS below).
//    * model_host: the subject we PUBLISH on. After training we send
//          [schema JSON][serialized boost model]
//      which is exactly the layout the PhantomX-thinker expects. It is sent
//      as a chunked transfer (see CHUNKED TRANSFERS below).
//    * shutdown: a message with ANY payload (even an empty one) stops the
//      program with exit status 0. It is the only way to get status 0.
//
//  Connecting: if the NATS server cannot be reached, we wait retry.delay_ms
//  milliseconds and try again, up to retry.attempts attempts IN TOTAL (the
//  first try counts as attempt 1). If every attempt fails the program gives up
//  with exit status 1. A delay longer than one hour is capped at one hour, and
//  a warning saying so is logged.
//
//  Size limits: the REQUIRED "limits" object holds three sizes in BYTES. Each
//  is EITHER a whole number of bytes (1 or more) OR the string "default",
//  which selects this program's built-in value (listed below). All three
//  members must be present. A missing member, null, zero, a negative or
//  fractional number, a number that is too large, or any other string makes
//  the program stop at startup with exit status 1 and an explanation.
//
//      "limits": {
//          "max_dataset_bytes":     number | "default",
//          "max_model_bytes":       number | "default",
//          "dataset_pending_bytes": number | "default"
//      }
//
//    max_dataset_bytes      Largest dataset payload we accept. A dataset
//                           transfer announcing more is refused, which also
//                           protects us from corrupt chunk headers.
//                           Built-in default: 1073741824 (1 GiB).
//
//    max_model_bytes        Largest trained model we publish; a bigger one is
//                           logged and dropped instead of being sent. Keep it
//                           equal to the PhantomX-thinker's
//                           limits.max_model_bytes, because the thinker
//                           refuses anything bigger than ITS limit.
//                           Built-in default: 1073741824 (1 GiB).
//
//    dataset_pending_bytes  How many bytes NATS may hold in the queue of the
//                           DATASET subscription while our callback is still
//                           busy with earlier messages. When the queue is
//                           full NATS silently drops new messages ("slow
//                           consumer"), and a dropped chunk ruins the whole
//                           transfer. A big dataset is a burst of many
//                           chunks, so this should be comfortably larger than
//                           the burst the sender can produce before our
//                           callback catches up. NATS takes this value as a
//                           plain `int`, so it can be at most 2147483647.
//                           Built-in default: 1073741824 (1 GiB).
//
//  "default" always means the built-in value of THIS program, not the default
//  of the NATS library. A higher pending limit can use more memory (the queue
//  only fills when the callback falls behind), so lower it if memory is tight.
//
//  One dataset at a time: the program can only train while it is sitting idle.
//  A dataset that arrives while another one is being processed (or is already
//  waiting its turn) is simply DISCARDED; the unfinished work carries on. (A
//  dataset counts as "arrived" once ALL its chunks have been received.)
//
//  HOW SHUTDOWN WORKS IN ONLINE MODE
//  ---------------------------------
//  The call to boost::learner::learn() is the slow part and cannot be stopped
//  from outside: once it has started, it always runs to completion. Everywhere
//  else the program looks for a shutdown message and stops at once:
//
//    * right after a dataset has been decoded, before training starts;
//    * right after learn() returns (the freshly trained model is thrown away,
//      NOT published);
//    * after the model has been serialized, right before it is published.
//
//  So after a shutdown message the program exits as soon as it is no longer
//  inside learn(). A lost NATS connection is checked at the same places.
//
//  CHUNKED TRANSFERS (how big payloads travel over NATS)
//  -----------------------------------------------------
//  A NATS server refuses any single message bigger than its "max_payload"
//  setting (1 MB unless the server was configured otherwise), and datasets and
//  models are often bigger than that. So neither the dataset subject nor the
//  model subject carries a payload in one message. Instead:
//
//    * the sender cuts the payload into numbered CHUNKS and publishes every
//      chunk as its own NATS message, each starting with a small header;
//    * the receiver collects the chunks, checks them (order, size, CRC-32
//      checksum) and glues them back into the original payload.
//
//  The header layout, the sender (PhantomX::Chunks::publish) and the receiver
//  (PhantomX::Chunks::receiver) live in <chunk_transfer.hpp>; read the comment
//  at the top of that file for the exact byte layout.
//
//  What this means:
//
//    * The program that publishes datasets MUST use the same chunk framing,
//      even for a tiny dataset (a transfer of one chunk). The PhantomX-thinker
//      uses the same framing to receive our models.
//    * Exactly ONE program publishes on each subject (one publisher of
//      datasets, and this program as the only publisher of models), so the
//      dataset receiver tracks only ONE transfer at a time. If the first chunk
//      of a new transfer arrives while an older one is unfinished, the
//      unfinished one is abandoned (the newer wins) and a line is logged.
//    * An incomplete, out-of-order or corrupted transfer is logged and dropped
//      as a whole. Plain NATS never redelivers, so the sender must send it
//      again.
//    * Limits (the "limits" object of the runtime JSON): a dataset announcing
//      more than limits.max_dataset_bytes is refused (a corrupt header cannot
//      make us allocate absurd amounts of memory). A trained model bigger than
//      limits.max_model_bytes is not published (the thinker would refuse it
//      anyway): we log an error naming the size, DROP that model and keep
//      listening for the next dataset. A real connection failure while
//      publishing is different: it is fatal and ends the program with status 1.
//    * The "busy" rule still applies to whole datasets: chunks of a dataset
//      that arrives while we are training are reassembled by the NATS thread
//      and the finished dataset is then discarded.
//
//  WHAT HAPPENS WHEN SOMETHING THROWS
//  ----------------------------------
//  C++ libraries report some problems by "throwing exceptions". A throw that
//  nobody catches kills the program instantly. Here every exception is caught:
//  in online mode a throw while handling ONE dataset is logged and that
//  dataset is dropped, while the service keeps running. In offline mode a
//  throw is logged and the program exits with status 1.
//
//  LOGGING
//  -------
//  Errors go to std::cerr, informational messages to std::clog. If the runtime
//  JSON has a "log" field holding a file name, everything that would go to the
//  error stream is appended to that file instead of the console. Output sent
//  before the log file is opened (runtime JSON problems) still goes to the
//  console, because the file name is only known after the JSON was read.
//
//  EXIT STATUSES
//  -------------
//      0   offline: the run finished and the report was written.
//          online:  a message arrived on subjects.shutdown.
//          also:    -h, -v or -a was given and its text was printed.
//      1   anything else: bad runtime JSON, unreadable or invalid files, a
//          failed training run (offline), no NATS connection after all
//          attempts, a lost NATS connection, a failed publish (other than
//          "too big"), or an unexpected exception.
//      2   wrong command-line usage (no arguments, an unknown option, a missing
//          option value, or -c/--config repeated or missing).
//
//  THREADS AND SHARED STATE (for readers new to this)
//  --------------------------------------------------
//  In online mode the NATS library calls our "callback" functions on ITS OWN
//  background threads whenever a message arrives. (A callback is a function
//  we hand to a library so that the library can call us back later.) The main
//  thread does the real work (decoding, training, publishing). The dataset
//  callback also reassembles the chunks of a dataset, so the main thread only
//  ever sees complete payloads. The two sides
//  never touch each other's data directly. Instead they meet in one object,
//  `online_state`, whose data is protected by a mutex (a lock that lets only
//  one thread in at a time). The callbacks drop things into it, and the main
//  thread sleeps on a condition variable (a "wake me when something happens"
//  bell) until a callback rings it. Nothing busy-waits or polls.
//
//  JSON TEMPLATES
//  --------------
//  These are templates only. They live in this comment so that this one file
//  documents the complete command-line contract.
//
//  OFFLINE RUNTIME CONFIGURATION:
//
//  {
//    "mode": "offline",
//    "schema": "schema.json",
//    "trainset": "trainset.json",
//    "testset": "testset.json",
//    "model": "model.bin",
//    "hyperparameters": {
//      "max_features": "default",
//      "min_samples_leaf": "default",
//      "min_samples_split": "default",
//      "growth_rate": "default",
//      "max_population": "default",
//      "min_accuracy": "default"
//    },
//    "log": null,
//    "report": null
//  }
//
//  ONLINE RUNTIME CONFIGURATION:
//
//  {
//    "mode": "online",
//    "nats": {"address": "127.0.0.1", "port": 4222},
//    "subjects": {
//      "dataset_host": "phantomx.dataset",
//      "model_host": "phantomx.model",
//      "shutdown": "phantomx.shutdown"
//    },
//    "retry": {"delay_ms": 1000, "attempts": 5},
//    "limits": {
//      "max_dataset_bytes": "default",
//      "max_model_bytes": "default",
//      "dataset_pending_bytes": 536870912
//    },
//    "hyperparameters": {
//      "max_features": "default",
//      "min_samples_leaf": "default",
//      "min_samples_split": "default",
//      "growth_rate": "default",
//      "max_population": 20,
//      "min_accuracy": 0.95
//    },
//    "log": null
//  }
//
//  DATASET SCHEMA (offline "schema" file, and the first half of every
//  online dataset message):
//
//  {
//    "goal_id": 0,
//    "x": {"feature_group": [0]},
//    "y": {"label_group": [0]},
//    "args": [["label_group"]]
//  }
//
//  A JSON null may be written instead of the optional runtime fields
//  "trainset", "testset", "log" or "report"; null means "feature off", exactly
//  like leaving the field out.
//
// ============================================================================

// ---- Headers: each #include pastes in the declarations we rely on ----------

#include <nats/nats.h>  // the NATS C client library (natsConnection, natsMsg, ...)

#include <algorithm>           // std::min (capping the pause between connection attempts)
#include <chrono>              // std::chrono::milliseconds (pause between connection attempts)
#include <cmath>               // std::isfinite, std::fabs (checking decimal numbers)
#include <condition_variable>  // std::condition_variable (the "bell")
#include <cstddef>             // std::size_t
#include <cstdint>             // fixed-size integers such as std::uint64_t
#include <cstdio>              // std::fopen, std::freopen, stderr (C file API)
#include <exception>           // std::exception (the base of most thrown errors)
#include <fstream>             // std::ifstream / std::ofstream (files)
#include <iostream>            // std::cerr, std::clog and std::cout
#include <limits>              // std::numeric_limits (largest/smallest int and float)
#include <memory>              // std::unique_ptr, std::make_unique
#include <mutex>               // std::mutex, std::lock_guard, std::unique_lock
#include <optional>            // std::optional ("a value that may be absent")
#include <sstream>             // std::istringstream/ostringstream (in-memory streams)
#include <string>              // std::string
#include <thread>              // std::this_thread::sleep_for (waiting between retries)
#include <utility>             // std::move, std::pair

#include <nlohmann/json.hpp>   // JSON parsing library

#include <chunk_transfer.hpp>  // PhantomX::Chunks::publish / ::receiver: splitting big payloads
                               // into NATS-sized chunks and reassembling them (see the big
                               // comment at the top of that header for the wire format)

#include <boost.hpp>           // the boosting MODEL: the trained model and its binary read/write API
                               // (<angle brackets> = searched for on the compiler's include paths)
#include <dataset.hpp>         // PhantomX::Dataset::schema and ::samples

#include <learner/boost.hpp>   // a DIFFERENT file with the same name: the boosting LEARNING ALGORITHM
                               // (the training side).

// Everything below lives in an anonymous namespace. That keeps these helpers
// private to this file: no other source file can see or collide with them.
namespace {

using json = nlohmann::json;      // shorter name for the JSON type
using PhantomX::boost;            // lets us write `boost` for PhantomX::boost (the boosting MODEL)
using PhantomX::Dataset::schema;  // static feature/label mapping and goal_id
using PhantomX::Dataset::samples; // validated dynamic sample records
using config = schema;             // local compatibility name for schema helpers
using dataset = samples;            // local compatibility name for sample helpers

// ----------------------------------------------------------------------------
//  Runtime configuration (the JSON file given on the command line)
// ----------------------------------------------------------------------------

// `enum class` is a type whose value is exactly one of the listed names. Using
// it means that, after the JSON has been validated, the rest of the program
// can never hold some random mode string.
enum class mode {
    offline,
    online
};

// The six tuning knobs. std::optional<T> holds either a T or "nothing".
// An EMPTY optional means the JSON said "default": the learner keeps its own
// built-in value. A FULL optional means "call the matching setter with this".
struct hyperparameters {
    std::optional<int> max_features;
    std::optional<int> min_samples_leaf;
    std::optional<int> min_samples_split;
    std::optional<float> growth_rate;
    std::optional<int> max_population;
    std::optional<float> min_accuracy;
};

// Built-in default values for the three members of the "limits" object (online
// mode). A member written as the string "default" in the runtime JSON receives
// the matching value below. (See the "limits" description at the top of this
// file for what each number controls.)
constexpr std::uint64_t kDefaultMaxDatasetBytes = std::uint64_t{1} << 30;      // 1 GiB
constexpr std::uint64_t kDefaultMaxModelBytes = std::uint64_t{1} << 30;        // 1 GiB
constexpr std::uint64_t kDefaultDatasetPendingBytes = std::uint64_t{1} << 30;  // 1 GiB

// Plain bundle of the validated values read from the runtime JSON file. After
// parsing, the rest of the program uses this structure instead of looking at
// raw JSON again.
struct runtime_config {
    // Which mode was asked for.
    mode selected_mode{};

    // The tuning knobs (used by both modes).
    hyperparameters parameters;

    // Offline-only settings.
    std::string configuration_file;                 // static dataset schema file
    std::string model_file;                         // where the model is saved or loaded
    std::optional<std::string> trainset_file;       // empty = no training
    std::optional<std::string> testset_file;        // empty = no testing
    std::optional<std::string> report_file;         // empty = report goes to std::cout

    // Online-only settings.
    std::string nats_url;           // "nats://address:port"
    std::string dataset_subject;    // where datasets arrive
    std::string model_subject;      // where trained models are published
    std::string shutdown_subject;   // where the stop signal arrives
    std::uint64_t retry_delay_ms = 0;   // pause between connection attempts
    std::uint64_t retry_attempts = 0;   // total number of connection attempts

    // The "limits" object, already resolved: a "default" in the JSON has been
    // replaced by the built-in value, so these always hold real byte counts.
    std::uint64_t max_dataset_bytes = 0;  // largest dataset payload accepted
    std::uint64_t max_model_bytes = 0;    // largest trained model we publish
    int dataset_pending_bytes = 0;        // NATS queue limit, dataset subscription

    // Used by both modes.
    std::optional<std::string> log_file;    // stderr redirect path, if any
};

// Reads a REQUIRED non-empty string member of a JSON object.
//
// On success the text is stored in `result` and true is returned. On failure
// false is returned and `error` explains the mistake.
//
// `const json&` is a "reference to a JSON value that we promise not to change":
// no copy is made, and the function cannot modify the caller's JSON.
bool read_required_string(const json& object, const char* name,
                          std::string& result, std::string& error) {
    // The key must exist at all.
    if (!object.contains(name)) {
        error = std::string("required string '") + name + "' is missing";
        return false;
    }

    // Look at the value itself.
    const json& value = object.at(name);

    // It must be a JSON string (not a number, object, null, ...).
    if (!value.is_string()) {
        error = std::string("'") + name + "' must be a string";
        return false;
    }

    // Copy the text out, and refuse an empty one: an empty path or subject
    // name can never be valid.
    result = value.get<std::string>();
    if (result.empty()) {
        error = std::string("'") + name + "' must not be empty";
        return false;
    }
    return true;
}

// Reads an OPTIONAL string member of a JSON object.
//
//   * Member absent or null  -> `result` stays empty and true is returned
//                               (the feature is switched off).
//   * Member is a string     -> `result` receives it and true is returned.
//   * Member is anything else, or an empty string -> false is returned and
//     `error` explains the mistake. That is a typo in the file, not a request
//     to switch the feature off.
bool read_optional_string(const json& object, const char* name,
                          std::optional<std::string>& result,
                          std::string& error) {
    // Absent: nothing to do.
    if (!object.contains(name)) {
        return true;
    }

    // Explicit null means "feature off", same as leaving the key out.
    const json& value = object.at(name);
    if (value.is_null()) {
        return true;
    }

    // Anything that is neither null nor a string is a configuration mistake.
    if (!value.is_string()) {
        error = std::string("'") + name + "' must be a string or null";
        return false;
    }

    // Good type. An empty string is still not a usable path.
    result = value.get<std::string>();
    if (result->empty()) {
        error = std::string("'") + name + "' must not be empty";
        return false;
    }
    return true;
}

// Reads a required whole number that must not be negative.
//
// JSON integers come in two flavours inside the library (signed and unsigned),
// so both are handled explicitly. That way a negative number such as -1 can
// never wrap around into a gigantic unsigned number like 18446744073709551615.
// `must_be_positive` additionally rejects zero (used for the port and for the
// number of connection attempts).
bool read_uint64(const json& object, const char* name, std::uint64_t& result,
                 std::string& error, bool must_be_positive = false) {
    // The key must exist and hold a whole number.
    if (!object.contains(name) || !object.at(name).is_number_integer()) {
        error = std::string("'") + name + "' must be an integer";
        return false;
    }
    const json& value = object.at(name);

    if (value.is_number_unsigned()) {
        // Already non-negative: take it as it is.
        result = value.get<std::uint64_t>();
    } else {
        // Stored as a signed number: reject negatives before converting.
        const std::int64_t signed_value = value.get<std::int64_t>();
        if (signed_value < 0) {
            error = std::string("'") + name + "' must not be negative";
            return false;
        }
        result = static_cast<std::uint64_t>(signed_value);
    }

    if (must_be_positive && result == 0) {
        error = std::string("'") + name + "' must be greater than zero";
        return false;
    }
    return true;
}

// Reads one REQUIRED size limit (in bytes) from the "limits" object.
//
//   * the string "default"  -> `result` receives `default_value`, the built-in
//                              value of this program.
//   * a whole number >= 1   -> `result` receives it, but only if it is not
//                              bigger than `largest`.
//   * anything else (missing key, null, zero, negative, fractional, another
//     string, ...)          -> false and an explanation in `error`.
//
// `largest` exists because NATS takes the pending-bytes limit as a plain
// `int`: a bigger number would silently wrap around into a different one.
//
// nlohmann's `is_number_unsigned()` is true for every non-negative whole
// number written in the JSON, so negative numbers (and 1.5 or 1e3) fall
// through to the final error instead of being converted.
bool read_limit(const json& limits, const char* name, std::uint64_t default_value,
                std::uint64_t largest, std::uint64_t& result, std::string& error) {
    const std::string full_name = std::string("limits.") + name;

    // The member must exist: there is no silent fallback for a missing one.
    if (!limits.contains(name)) {
        error = "'" + full_name + "' is missing (write a size in bytes or \"default\")";
        return false;
    }
    const json& value = limits.at(name);

    if (value.is_string()) {
        // The only string allowed is exactly "default".
        if (value.get<std::string>() == "default") {
            result = default_value;
            return true;
        }
    } else if (value.is_number_unsigned()) {
        const std::uint64_t bytes = value.get<std::uint64_t>();
        if (bytes >= 1 && bytes <= largest) {
            result = bytes;
            return true;
        }
        error = "'" + full_name + "' must be between 1 and " + std::to_string(largest) +
                " bytes";
        return false;
    }

    error = "'" + full_name +
            "' must be a whole number of bytes (1 or more) or the string \"default\"";
    return false;
}

// Reads one WHOLE-NUMBER hyperparameter from the "hyperparameters" object.
//
//   * the string "default"  -> `result` is left empty (use the learner's own).
//   * a whole number        -> `result` receives it, but only if it fits in an
//                              `int`; otherwise it would silently wrap around
//                              into a completely different number.
//   * anything else         -> false and an explanation in `error`.
bool read_integer_hyperparameter(const json& values, const char* name,
                                 std::optional<int>& result, std::string& error) {
    // Every one of the six keys must be present.
    if (!values.contains(name)) {
        error = std::string("hyperparameter '") + name + "' is missing";
        return false;
    }
    const json& value = values.at(name);

    // A string is only allowed when it is exactly "default".
    if (value.is_string()) {
        if (value.get<std::string>() == "default") {
            result.reset();   // make sure the optional is empty
            return true;
        }
        error = std::string("hyperparameter '") + name +
                "' must be a whole number or the string 'default'";
        return false;
    }

    // Otherwise it must be a whole number. 3.0 is rejected on purpose: a
    // decimal point means the author wrote a decimal number.
    if (!value.is_number_integer()) {
        error = std::string("hyperparameter '") + name +
                "' must be a whole number or the string 'default'";
        return false;
    }

    // The largest and smallest values an `int` can hold on this machine, as
    // 64-bit numbers so they can be compared with anything the JSON holds.
    const std::int64_t lowest = std::numeric_limits<int>::lowest();
    const std::int64_t highest = std::numeric_limits<int>::max();

    if (value.is_number_unsigned()) {
        // Non-negative numbers can be bigger than any signed type, so they are
        // compared as unsigned numbers.
        const std::uint64_t unsigned_value = value.get<std::uint64_t>();
        if (unsigned_value > static_cast<std::uint64_t>(highest)) {
            error = std::string("hyperparameter '") + name + "' is too large for an int";
            return false;
        }
        result = static_cast<int>(unsigned_value);
        return true;
    }

    // Negative (or signed) numbers: compare against both ends of the range.
    const std::int64_t signed_value = value.get<std::int64_t>();
    if (signed_value < lowest || signed_value > highest) {
        error = std::string("hyperparameter '") + name + "' is outside the range of an int";
        return false;
    }
    result = static_cast<int>(signed_value);
    return true;
}

// Reads one DECIMAL hyperparameter. Same idea as above, but the number must be
// a finite value that fits in a `float` (the type the learner's setters take).
bool read_real_hyperparameter(const json& values, const char* name,
                              std::optional<float>& result, std::string& error) {
    if (!values.contains(name)) {
        error = std::string("hyperparameter '") + name + "' is missing";
        return false;
    }
    const json& value = values.at(name);

    if (value.is_string()) {
        if (value.get<std::string>() == "default") {
            result.reset();
            return true;
        }
        error = std::string("hyperparameter '") + name +
                "' must be a number or the string 'default'";
        return false;
    }

    if (!value.is_number()) {
        error = std::string("hyperparameter '") + name +
                "' must be a number or the string 'default'";
        return false;
    }

    // Read it as a double (more precise than float) and check the size by
    // hand, because converting a too-big double to float does not complain:
    // it quietly produces "infinity".
    const double wide = value.get<double>();
    const double float_limit = static_cast<double>(std::numeric_limits<float>::max());
    if (!std::isfinite(wide) || std::fabs(wide) > float_limit) {
        error = std::string("hyperparameter '") + name + "' is outside the range of a float";
        return false;
    }
    result = static_cast<float>(wide);
    return true;
}

// Reads and validates the executable's required runtime JSON file. It does not
// touch datasets, models or the network; keeping validation separate from
// those side effects makes startup errors easy to understand.
//
// Returns true on success. On failure it returns false and puts a
// human-readable explanation into `error`.
bool read_runtime_config(const std::string& path, runtime_config& result,
                         std::string& error) {
    // Open the file for reading. `!file` is true when opening failed (missing
    // file, no permission, ...).
    std::ifstream file(path);
    if (!file) {
        error = "cannot open runtime configuration file: " + path;
        return false;
    }

    // Parsing throws an exception on malformed JSON, so the whole body is
    // wrapped in try/catch. The catch block at the bottom turns any exception
    // into a normal "return false".
    try {
        // Parse the whole file into a JSON tree.
        const json root = json::parse(file);

        // The top level must be an object with a string member "mode".
        if (!root.is_object() || !root.contains("mode") || !root.at("mode").is_string()) {
            error = "runtime configuration requires string field 'mode'";
            return false;
        }

        // Turn the mode text into our enum, refusing anything unknown.
        const std::string mode_name = root.at("mode").get<std::string>();
        if (mode_name == "offline") {
            result.selected_mode = mode::offline;
        } else if (mode_name == "online") {
            result.selected_mode = mode::online;
        } else {
            error = "'mode' must be either 'offline' or 'online'";
            return false;
        }

        // The optional log file is allowed in both modes.
        if (!read_optional_string(root, "log", result.log_file, error)) {
            return false;
        }

        // ---------------------------- offline ----------------------------
        if (result.selected_mode == mode::offline) {
            // "schema" and "model" are always needed. The three others are
            // optional, but at least one of trainset/testset must exist, or
            // there would be nothing useful to do.
            if (!read_required_string(root, "schema", result.configuration_file, error) ||
                !read_required_string(root, "model", result.model_file, error) ||
                !read_optional_string(root, "trainset", result.trainset_file, error) ||
                !read_optional_string(root, "testset", result.testset_file, error) ||
                !read_optional_string(root, "report", result.report_file, error)) {
                return false;
            }
            if (!result.trainset_file && !result.testset_file) {
                error = "offline configuration requires 'trainset' or 'testset'";
                return false;
            }

            // Hyperparameters are needed only when this invocation will train
            // a model. Test-only mode loads an existing model and therefore
            // must not require an otherwise unused hyperparameters object.
            if (result.trainset_file) {
                if (!root.contains("hyperparameters") ||
                    !root.at("hyperparameters").is_object()) {
                    error = "'hyperparameters' must be an object when 'trainset' is supplied";
                    return false;
                }
                const json& values = root.at("hyperparameters");
                hyperparameters& parameters = result.parameters;
                if (!read_integer_hyperparameter(values, "max_features", parameters.max_features, error) ||
                    !read_integer_hyperparameter(values, "min_samples_leaf", parameters.min_samples_leaf, error) ||
                    !read_integer_hyperparameter(values, "min_samples_split", parameters.min_samples_split, error) ||
                    !read_real_hyperparameter(values, "growth_rate", parameters.growth_rate, error) ||
                    !read_integer_hyperparameter(values, "max_population", parameters.max_population, error) ||
                    !read_real_hyperparameter(values, "min_accuracy", parameters.min_accuracy, error)) {
                    return false;
                }
            }
            return true;
        }

        // ----------------------------- online ----------------------------
        // Online mode has no data-configuration or model file names: every
        // dataset message carries its own configuration, and every
        // successfully trained model is published on NATS.
        if (!root.contains("nats") || !root.at("nats").is_object() ||
            !root.contains("subjects") || !root.at("subjects").is_object() ||
            !root.contains("retry") || !root.at("retry").is_object() ||
            !root.contains("limits") || !root.at("limits").is_object()) {
            error = "online configuration requires 'nats', 'subjects', 'retry', and 'limits' objects";
            return false;
        }

        // Short names for the four sub-objects (references, so nothing is copied).
        const json& nats = root.at("nats");
        const json& subjects = root.at("subjects");
        const json& retry = root.at("retry");
        const json& limits = root.at("limits");

        // Online mode trains every accepted dataset, so all six
        // hyperparameters remain required here.
        if (!root.contains("hyperparameters") ||
            !root.at("hyperparameters").is_object()) {
            error = "'hyperparameters' must be an object";
            return false;
        }
        const json& values = root.at("hyperparameters");
        hyperparameters& parameters = result.parameters;
        if (!read_integer_hyperparameter(values, "max_features", parameters.max_features, error) ||
            !read_integer_hyperparameter(values, "min_samples_leaf", parameters.min_samples_leaf, error) ||
            !read_integer_hyperparameter(values, "min_samples_split", parameters.min_samples_split, error) ||
            !read_real_hyperparameter(values, "growth_rate", parameters.growth_rate, error) ||
            !read_integer_hyperparameter(values, "max_population", parameters.max_population, error) ||
            !read_real_hyperparameter(values, "min_accuracy", parameters.min_accuracy, error)) {
            return false;
        }

        std::string address;
        std::uint64_t port = 0;
        if (!read_required_string(nats, "address", address, error) ||
            !read_uint64(nats, "port", port, error, true) ||
            !read_required_string(subjects, "dataset_host", result.dataset_subject, error) ||
            !read_required_string(subjects, "model_host", result.model_subject, error) ||
            !read_required_string(subjects, "shutdown", result.shutdown_subject, error) ||
            !read_uint64(retry, "delay_ms", result.retry_delay_ms, error) ||
            !read_uint64(retry, "attempts", result.retry_attempts, error, true)) {
            return false;
        }

        // A TCP port is a number from 1 to 65535 (zero was already rejected).
        if (port > 65535) {
            error = "nats.port must be between 1 and 65535";
            return false;
        }

        // The three size limits: each member is REQUIRED and is a byte count
        // or the string "default". The pending limit must also fit an `int`,
        // because that is what the NATS library takes.
        constexpr std::uint64_t largest_int = std::numeric_limits<int>::max();
        constexpr std::uint64_t largest_size = std::numeric_limits<std::uint64_t>::max();
        std::uint64_t dataset_pending = 0;
        if (!read_limit(limits, "max_dataset_bytes", kDefaultMaxDatasetBytes, largest_size,
                        result.max_dataset_bytes, error) ||
            !read_limit(limits, "max_model_bytes", kDefaultMaxModelBytes, largest_size,
                        result.max_model_bytes, error) ||
            !read_limit(limits, "dataset_pending_bytes", kDefaultDatasetPendingBytes,
                        largest_int, dataset_pending, error)) {
            return false;
        }
        // Safe: the value was checked to be at most the largest int.
        result.dataset_pending_bytes = static_cast<int>(dataset_pending);

        // The address and port form the NATS URL.
        result.nats_url = "nats://" + address + ":" + std::to_string(port);
        return true;
    } catch (const std::exception& exception) {
        // json::parse throws for syntax errors; `what()` describes the problem.
        error = std::string("invalid runtime configuration: ") + exception.what();
        return false;
    }
}

// Sends the program's error stream into a file instead of the console.
//
// On success, everything written to std::cerr / std::clog / stderr from now on
// is appended to the file. On failure it returns false with a reason in
// `error`, and the error stream is left as it was (still the console).
bool redirect_stderr(const std::string& path, std::string& error) {
    // Step 1: probe. std::freopen CLOSES the old stream before it tries the
    // new file, so if the file could not be opened we would be left with no
    // error stream at all. Opening the file once ourselves first lets us
    // detect that problem while the console is still intact. Mode "a" means
    // "append": create the file if needed, always write at the end, so
    // restarts never erase old logs.
    std::FILE* probe = std::fopen(path.c_str(), "a");
    if (probe == nullptr) {
        error = "cannot open log file: " + path;
        return false;
    }
    std::fclose(probe);  // the probe has done its job

    // Step 2: re-attach the C error stream (`stderr`) to the file. std::cerr
    // and std::clog are wired to stderr by default, so they follow it.
    if (std::freopen(path.c_str(), "a", stderr) == nullptr) {
        error = "cannot redirect stderr to log file: " + path;
        return false;
    }

    // Step 3: error output is normally unbuffered (every message appears
    // immediately). Make sure that is still true for the file, so a crash
    // cannot swallow the last log lines.
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    return true;
}

// ----------------------------------------------------------------------------
//  Applying hyperparameters to a learner
// ----------------------------------------------------------------------------

// Hands every explicit (non-"default") hyperparameter to a learner through its
// setter functions. A setter returns false when the number is unacceptable to
// the learner (for example zero max_population); in that case this function
// stops, puts an explanation into `error` and returns false.
//
// Knobs left as "default" are NOT touched, so the only place that knows the
// default values is the learner itself; this file never guesses them.
bool apply_hyperparameters(const hyperparameters& values,
                           boost::learner& learner, std::string& error) {
    // `has_value()` asks "does this optional hold a number?" and `*` reads it.
    if (values.max_features.has_value() &&
        !learner.set_max_features(*values.max_features)) {
        error = "learner rejected max_features = " + std::to_string(*values.max_features);
        return false;
    }
    if (values.min_samples_leaf.has_value() &&
        !learner.set_min_samples_leaf(*values.min_samples_leaf)) {
        error = "learner rejected min_samples_leaf = " + std::to_string(*values.min_samples_leaf);
        return false;
    }
    if (values.min_samples_split.has_value() &&
        !learner.set_min_samples_split(*values.min_samples_split)) {
        error = "learner rejected min_samples_split = " + std::to_string(*values.min_samples_split);
        return false;
    }
    if (values.growth_rate.has_value() &&
        !learner.set_growth_rate(*values.growth_rate)) {
        error = "learner rejected growth_rate = " + std::to_string(*values.growth_rate);
        return false;
    }
    if (values.max_population.has_value() &&
        !learner.set_max_population(*values.max_population)) {
        error = "learner rejected max_population = " + std::to_string(*values.max_population);
        return false;
    }
    if (values.min_accuracy.has_value() &&
        !learner.set_min_accuracy(*values.min_accuracy)) {
        error = "learner rejected min_accuracy = " + std::to_string(*values.min_accuracy);
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
//  Loading and saving files (used by offline mode)
// ----------------------------------------------------------------------------

// std::unique_ptr<T> is a smart pointer: it owns a heap object and deletes it
// automatically when the unique_ptr itself disappears, so we never write
// `delete` by hand and cannot leak memory. A null unique_ptr is how the
// functions below say "that failed".

// Loads the static dataset schema from a file. The `schema` constructor reports
// detailed structural problems itself and leaves an invalid object behind;
// this wrapper adds the file name to the picture.
std::unique_ptr<config> load_config_file(const std::string& path) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "cannot open configuration file: " << path << '\n';
        return nullptr;
    }
    auto result = std::make_unique<config>(file);
    if (!*result) {   // `!*result` asks the config "are you invalid?"
        std::cerr << "configuration file is invalid: " << path << '\n';
        return nullptr;
    }
    return result;
}

// Loads a dataset file. The dataset turns label text into compact ids using
// the configuration it is given, so that configuration must stay alive for as
// long as the returned dataset is used.
std::unique_ptr<dataset> load_dataset_file(const std::string& path,
                                           const config& configuration) {
    std::ifstream file(path);
    if (!file) {
        std::cerr << "cannot open dataset file: " << path << '\n';
        return nullptr;
    }
    auto result = std::make_unique<dataset>(file, configuration);
    if (!*result) {
        std::cerr << "dataset file is invalid: " << path << '\n';
        return nullptr;
    }
    return result;
}

// Saves a model to a file. Offline model files contain ONLY the serialized
// boost; the dataset schema stays in its own file and remains the source
// of goal_id and the feature/label mapping.
bool write_model_file(const std::string& path, const boost& model) {
    // Binary mode so no bytes are altered; `trunc` empties any old content.
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file || !model.write(file) || !file) {
        std::cerr << "failed to write model file: " << path << '\n';
        return false;
    }
    return true;
}

// Loads a model from a file. boost::read() checks that the file really is a
// compatible model and returns false for a corrupted or incompatible one.
bool read_model_file(const std::string& path, boost& model) {
    std::ifstream file(path, std::ios::binary);
    if (!file || !model.read(file)) {
        std::cerr << "model file is invalid or incompatible: " << path << '\n';
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
//  The JSON report
// ----------------------------------------------------------------------------

// Ensures the report has the two and only two sections shared by training and
// testing. boost::learner creates this shape for training runs; the test-only
// offline path creates it here because no learner is called in that case.
void ensure_report_shape(json& report) {
    // Preserve only the two contractually supported sections. This prevents a
    // future learner implementation from accidentally leaking additional
    // top-level fields into the public report format.
    json training = report.is_object() && report.contains("training")
        ? std::move(report["training"])
        : json(nullptr);
    json testing = report.is_object() && report.contains("testing")
        ? std::move(report["testing"])
        : json(nullptr);
    report = json::object();
    report["training"] = std::move(training);
    report["testing"] = std::move(testing);
}

// Populates the testing section with its three stable fields.
//
// `evaluation` is a pointer to the result of testing, or a null pointer when
// there was no testset. JSON null (rather than 0) is written in that case so
// "not tested" can be told apart from "tested and got 0".
void update_test_report(json& report, const boost::eval* evaluation,
                        std::size_t testset_size) {
    ensure_report_shape(report);
    report["testing"] = json::object();
    if (evaluation == nullptr) {
        report["testing"]["dataset_size"] = nullptr;
        report["testing"]["accuracy"] = nullptr;
        report["testing"]["misclassified_samples"] = nullptr;
    } else {
        report["testing"]["dataset_size"] = testset_size;
        report["testing"]["accuracy"] = evaluation->accuracy;
        report["testing"]["misclassified_samples"] = evaluation->misclassified.size();
    }
}

// Writes the finished report. Without a report path it goes to std::cout; with
// one, the same JSON goes to that file instead (which keeps std::cout free for
// other tools). Returns false if the file could not be written.
bool emit_report(const json& report, const std::optional<std::string>& path) {
    // `dump(2)` turns the JSON into text, indented by 2 spaces per level.
    if (!path.has_value()) {
        std::cout << report.dump(2) << '\n';
        return true;
    }

    std::ofstream file(*path, std::ios::trunc);
    if (!file) {
        std::cerr << "cannot open report file: " << *path << '\n';
        return false;
    }
    file << report.dump(2) << '\n';
    return static_cast<bool>(file);
}

// ----------------------------------------------------------------------------
//  Training (used by both modes)
// ----------------------------------------------------------------------------

// Creates one learner, configures it, runs it, and stores the resulting model.
// `report` receives the learner's two-section report. The learner populates
// `training`; this function leaves `testing` for the offline orchestration
// layer, or leaves it null for online use.
//
// Returns false (after logging why) when the hyperparameters were rejected or
// the learner produced an empty model. The slow part is the single call to
// learner.learn(): once it has started it cannot be stopped from outside.
//
// The learner keeps references to `samples` and `configuration`, so both must
// stay alive until this function has returned.
bool train_model(const dataset& samples, const config& configuration,
                 const hyperparameters& parameters, boost& model, json& report) {
    boost::learner learner(samples, configuration);

    // Hand over the explicit hyperparameters; "default" ones stay untouched.
    std::string error;
    if (!apply_hyperparameters(parameters, learner, error)) {
        std::cerr << error << '\n';
        return false;
    }

    // The slow step. boost::learner constructs the complete report shape and
    // fills the training section, including the resolved hyperparameter values.
    model = learner.learn(report);

    // Keep the top-level contract explicit even if the learner implementation
    // is replaced or returns an unexpected value.
    ensure_report_shape(report);

    // A population of 0 means the learner found nothing worth keeping. We only
    // judge when the learner actually reported a numeric "population"; when it
    // did not, we cannot tell and carry on.
    if (report["training"].is_object() &&
        report["training"].contains("population") &&
        report["training"]["population"].is_number() &&
        report["training"]["population"].get<double>() == 0.0) {
        std::cerr << "learner produced an empty model\n";
        return false;
    }
    return true;
}

// ----------------------------------------------------------------------------
//  Offline mode
// ----------------------------------------------------------------------------

// Offline workflow: load the configuration and whichever datasets exist, then
// either train a model (and save it) or load one, optionally test it, and
// finally emit one JSON report. Returns the process exit status.
int run_offline(const runtime_config& settings) {
    // The configuration comes first because every dataset needs it.
    auto configuration = load_config_file(settings.configuration_file);
    if (!configuration) {
        return 1;
    }

    // Load BOTH datasets before training anything. A broken testset is then
    // found before a new model is written, so the run cannot end up looking
    // half successful.
    std::unique_ptr<dataset> trainset;
    if (settings.trainset_file.has_value()) {
        trainset = load_dataset_file(*settings.trainset_file, *configuration);
        if (!trainset) {
            return 1;
        }
    }
    std::unique_ptr<dataset> testset;
    if (settings.testset_file.has_value()) {
        testset = load_dataset_file(*settings.testset_file, *configuration);
        if (!testset) {
            return 1;
        }
    }

    boost model;    // the model we train or load
    json report;    // the report we will print or save

    if (trainset) {
        // Training case: train, then save the model to the model file.
        std::clog << "training model from " << *settings.trainset_file << '\n';
        if (!train_model(*trainset, *configuration, settings.parameters, model, report)) {
            return 1;
        }
        if (!write_model_file(settings.model_file, model)) {
            return 1;
        }
    } else {
        // No trainset: the model must already exist on disk. There is no
        // training report because no learner has run, but the top-level report
        // still has the same two sections as a training run.
        std::clog << "no trainset supplied; loading model from " << settings.model_file << '\n';
        if (!read_model_file(settings.model_file, model)) {
            return 1;
        }
        report = json{{"training", nullptr}, {"testing", nullptr}};
    }

    if (testset) {
        // Test the model (fresh or loaded) on the testset.
        const boost::eval evaluation = model.evaluate(*testset, *configuration);
        update_test_report(report, &evaluation, testset->size());
        std::clog << "tested " << testset->size() << " samples; accuracy="
                  << evaluation.accuracy << ", misclassified="
                  << evaluation.misclassified.size() << '\n';
    } else {
        // No testset: the testing section remains present with null fields.
        update_test_report(report, nullptr, 0);
    }

    // Success only if the report could actually be delivered.
    return emit_report(report, settings.report_file) ? 0 : 1;
}

// ----------------------------------------------------------------------------
//  Online mode: shared state between the NATS threads and the main thread
// ----------------------------------------------------------------------------

// All data shared between the NATS callback threads and the main thread.
//
// Every member FUNCTION takes the mutex itself, so callers never need to lock
// anything. The data members are only ever touched while the mutex is held.
struct online_state {
    std::mutex mutex;               // protects every member below
    std::condition_variable wake;   // the "something happened" bell
    std::optional<std::string> pending_dataset;  // one waiting dataset message, if any
    bool busy = false;              // true while the main thread handles a dataset
    bool shutdown = false;          // a shutdown message arrived (sticky)
    bool connection_closed = false; // the NATS connection is gone for good (sticky)

    // The one connection we are currently relying on (null while none is).
    // "Connection closed" notices about ANY OTHER connection, such as one from
    // an earlier failed connection attempt that we closed ourselves, are
    // ignored. Without this, a notice about an abandoned connection would set
    // `connection_closed` and make the program quit even though a later
    // attempt had connected successfully.
    natsConnection* live_connection = nullptr;

    // What the main thread learns when it wakes up.
    enum class event {
        dataset,          // a dataset message to process
        shutdown,         // stop with status 0
        connection_lost   // stop with status 1
    };

    // --- Called by NATS callback threads (they only DROP things off) -------

    // Stores a dataset message for the main thread, or throws it away.
    //
    // It is thrown away when the learner is busy, or when another dataset is
    // already waiting for its turn. This is the "we can only train while idle"
    // rule: unfinished business always goes first.
    void post_dataset(std::string payload) {
        // lock_guard locks the mutex now and unlocks it automatically when the
        // function ends, even if an exception happens.
        std::lock_guard<std::mutex> lock(mutex);

        if (busy || pending_dataset.has_value()) {
            std::clog << "discarded dataset received while learner was busy or already queued\n";
            return;
        }

        pending_dataset = std::move(payload);  // `std::move` hands the text over without copying it
        wake.notify_one();                     // ring the bell: the main thread has work
    }

    // Records that a shutdown message arrived. Once set, it never goes away.
    void post_shutdown() {
        std::lock_guard<std::mutex> lock(mutex);
        shutdown = true;
        wake.notify_one();
    }

    // Records that a NATS connection was closed for good. Without this the
    // main thread could sleep forever on a dead connection.
    //
    // `closed` says WHICH connection the notice is about. Only a notice about
    // the connection we are currently relying on counts; all others are
    // leftovers from connections we already gave up on and are ignored.
    void post_connection_closed(natsConnection* closed) {
        std::lock_guard<std::mutex> lock(mutex);
        if (closed != live_connection) {
            return;
        }
        connection_closed = true;
        wake.notify_one();
    }

    // Called by the main thread right after a connection was established: from
    // now on, a close notice about THIS connection is a real problem.
    void track_connection(natsConnection* connection) {
        std::lock_guard<std::mutex> lock(mutex);
        live_connection = connection;
    }

    // Called by the main thread BEFORE it closes a connection of its own
    // accord (a failed connection attempt). It stops tracking that connection,
    // so the close notice this causes is ignored, and it clears any notice
    // that already arrived, so the next attempt starts from a clean slate.
    void forget_connection() {
        std::lock_guard<std::mutex> lock(mutex);
        live_connection = nullptr;
        connection_closed = false;
    }

    // --- Called by the main thread -----------------------------------------

    // Sleeps until there is something to do, then returns it together with the
    // dataset payload (empty for the other kinds of event).
    //
    // When several things are waiting, the order of importance is
    //     shutdown  >  connection lost  >  dataset
    // so a stop request is never stuck behind a dataset.
    //
    // When a dataset is handed out, `busy` becomes true in the SAME locked
    // step. That closes the tiny gap in which a second dataset could slip into
    // the empty mailbox while the first one is being picked up.
    std::pair<event, std::string> wait_for_work() {
        // unique_lock is like lock_guard but can be released temporarily,
        // which condition_variable::wait needs to do while sleeping.
        std::unique_lock<std::mutex> lock(mutex);

        // Sleep until the lambda (a small unnamed function) returns true.
        // While asleep the mutex is released so callbacks can add work; on
        // every wake-up the lambda is re-checked, which also protects against
        // "spurious" wake-ups (the OS waking us for no reason).
        wake.wait(lock, [&] {
            return shutdown || connection_closed || pending_dataset.has_value();
        });

        if (shutdown) {
            return {event::shutdown, {}};
        }
        if (connection_closed) {
            return {event::connection_lost, {}};
        }

        // Otherwise a dataset is waiting: take it out of the mailbox.
        busy = true;
        std::string payload = std::move(*pending_dataset);
        pending_dataset.reset();
        return {event::dataset, std::move(payload)};
    }

    // Called by the main thread when it has finished with a dataset, whether
    // it worked or not, so the callbacks may accept the next one.
    void finish_dataset() {
        std::lock_guard<std::mutex> lock(mutex);
        busy = false;
    }

    // True if the program has been told to stop: a shutdown message arrived,
    // or the NATS connection is gone. The main thread asks this between the
    // steps of handling a dataset so it can give up early. It removes nothing;
    // wait_for_work() reports the event afterwards.
    bool interrupted() {
        std::lock_guard<std::mutex> lock(mutex);
        return shutdown || connection_closed;
    }
};

// ----------------------------------------------------------------------------
//  NATS callbacks (run on NATS library threads, so they must stay tiny)
// ----------------------------------------------------------------------------

// How many unfinished transfers the dataset receiver tracks at once. The
// dataset subject has exactly ONE publisher, which sends one transfer after
// another, so one is enough. When a new transfer starts while the previous one
// is unfinished (say the publisher crashed halfway and restarted), the old one
// is abandoned. Raise this only if a second program ever publishes datasets.
constexpr std::size_t kMaxOpenTransfers = 1;

// Everything the dataset callback needs: where to deliver finished payloads
// (`state`) and the receiver that glues chunks together. The receiver is only
// ever touched by the dataset subscription's callback, which NATS runs on one
// thread at a time, so it needs no mutex.
struct chunk_inbox {
    online_state* state;
    PhantomX::Chunks::receiver chunks;

    chunk_inbox(online_state& shared, std::uint64_t max_payload_bytes)
        : state(&shared), chunks(max_payload_bytes, kMaxOpenTransfers) {}
};

// Called by NATS for every message on the dataset subject. `closure` is the
// pointer we gave NATS when subscribing: here it is our chunk_inbox. The
// unnamed parameters (connection, subscription) are ones we do not need.
//
// Each message is ONE CHUNK of a dataset payload. Only when the last chunk has
// arrived and the checksum matches does the callback hand the whole payload to
// the main thread; until then nothing happens.
void on_dataset(natsConnection*, natsSubscription*, natsMsg* message, void* closure) {
    auto* inbox = static_cast<chunk_inbox*>(closure);
    // An exception must never escape into the NATS C library's thread (that
    // would terminate the whole program), so everything is caught here.
    try {
        auto whole = inbox->chunks.add(natsMsg_GetData(message),
                                       natsMsg_GetDataLength(message));
        if (whole) {
            inbox->state->post_dataset(std::move(*whole));
        }
    } catch (const std::exception& exception) {
        std::cerr << "dataset chunk handling failed: " << exception.what() << '\n';
    }
    natsMsg_Destroy(message);  // we are done with it; free it
}

// Called by NATS for every message on the shutdown subject.
void on_shutdown(natsConnection*, natsSubscription*, natsMsg* message, void* closure) {
    // The payload is deliberately ignored: any message at all is enough.
    static_cast<online_state*>(closure)->post_shutdown();
    natsMsg_Destroy(message);
}

// Called by NATS once a connection is closed for good (for example after it
// ran out of reconnection attempts). NATS tells us which connection it was, and
// online_state uses that to ignore notices about abandoned connections.
void on_connection_closed(natsConnection* connection, void* closure) {
    static_cast<online_state*>(closure)->post_connection_closed(connection);
}

// ----------------------------------------------------------------------------
//  NATS setup
// ----------------------------------------------------------------------------

// Owns the NATS objects so that EVERY way out of the program (early error or
// normal shutdown) cleans them up automatically in the destructor (the
// special function C++ runs when an object goes out of scope). Destroying a
// null pointer is harmless in the NATS API, so half-built sets are fine.
struct nats_resources {
    natsConnection* connection = nullptr;
    natsSubscription* dataset = nullptr;
    natsSubscription* shutdown = nullptr;

    nats_resources() = default;

    // Copying would lead to double cleanup, so copying is forbidden.
    nats_resources(const nats_resources&) = delete;
    nats_resources& operator=(const nats_resources&) = delete;

    ~nats_resources() {
        // Close first so no more callbacks can start, then free everything.
        if (connection != nullptr) {
            natsConnection_Close(connection);
        }
        natsSubscription_Destroy(dataset);
        natsSubscription_Destroy(shutdown);
        natsConnection_Destroy(connection);
    }
};

// Connects to NATS and subscribes to the dataset and shutdown subjects,
// retrying as configured.
//
// Each attempt builds a completely fresh connection and subscriptions. A
// failed attempt is cleaned up BEFORE the pause, so retrying never leaks
// sockets or leaves callbacks attached to an abandoned connection.
//
// Returns true when connected and subscribed, false when all attempts failed.
bool connect_online(const runtime_config& settings, online_state& state,
                    chunk_inbox& dataset_inbox, nats_resources& resources) {
    // The pause between attempts is capped at one hour. Without a cap, a huge
    // number in the JSON would wrap around into a negative duration (and the
    // program would not pause at all) or overflow inside the clock code.
    constexpr std::uint64_t max_retry_delay_ms = 3'600'000;
    const std::uint64_t delay_ms = std::min(settings.retry_delay_ms, max_retry_delay_ms);
    if (delay_ms != settings.retry_delay_ms) {
        std::clog << "warning: retry.delay_ms " << settings.retry_delay_ms
                  << " is too large; using " << delay_ms << " ms instead\n";
    }

    for (std::uint64_t attempt = 1; attempt <= settings.retry_attempts; ++attempt) {
        // Connection options let us register the "connection closed"
        // callback. Each step runs only if the previous one succeeded (the
        // status is still NATS_OK).
        natsOptions* options = nullptr;
        natsStatus status = natsOptions_Create(&options);
        if (status == NATS_OK) {
            status = natsOptions_SetURL(options, settings.nats_url.c_str());
        }
        if (status == NATS_OK) {
            status = natsOptions_SetClosedCB(options, on_connection_closed, &state);
        }
        if (status == NATS_OK) {
            status = natsConnection_Connect(&resources.connection, options);
            if (status == NATS_OK) {
                // Tell the shared state which connection we now rely on, so a
                // close notice about it is treated as a real problem.
                state.track_connection(resources.connection);
            }
        }
        natsOptions_Destroy(options);  // the options object is no longer needed

        // Subscribe to the two incoming subjects. The pointer given here
        // becomes the `closure` argument the callbacks receive later: the
        // dataset callback gets its chunk_inbox, the shutdown callback gets
        // the shared state.
        if (status == NATS_OK) {
            status = natsConnection_Subscribe(&resources.dataset, resources.connection,
                                              settings.dataset_subject.c_str(),
                                              on_dataset, &dataset_inbox);
        }
        if (status == NATS_OK) {
            // Allow a big burst of chunks to queue up (the byte limit comes
            // from limits.dataset_pending_bytes). -1 removes the limit on the
            // NUMBER of queued messages.
            status = natsSubscription_SetPendingLimits(resources.dataset, -1,
                                                       settings.dataset_pending_bytes);
        }
        if (status == NATS_OK) {
            status = natsConnection_Subscribe(&resources.shutdown, resources.connection,
                                              settings.shutdown_subject.c_str(),
                                              on_shutdown, &state);
        }

        if (status == NATS_OK) {
            std::clog << "connected to NATS on attempt " << attempt << '\n';
            return true;
        }

        // This attempt failed: say why, then tear down whatever got built.
        std::cerr << "NATS attempt " << attempt << " of " << settings.retry_attempts
                  << " failed: " << natsStatus_GetText(status) << '\n';
        if (resources.connection != nullptr) {
            // Stop tracking it FIRST. Closing it makes NATS send a "connection
            // closed" notice, and that notice must not be mistaken for a lost
            // connection. This also clears any notice that already arrived.
            state.forget_connection();
            natsConnection_Close(resources.connection);
            natsConnection_Destroy(resources.connection);
            resources.connection = nullptr;
        }
        natsSubscription_Destroy(resources.dataset);
        natsSubscription_Destroy(resources.shutdown);
        resources.dataset = nullptr;
        resources.shutdown = nullptr;

        // Pause before the next attempt (but not after the last one).
        if (attempt < settings.retry_attempts) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
    }
    return false;
}

// ----------------------------------------------------------------------------
//  Online mode: decoding datasets and publishing models
// ----------------------------------------------------------------------------

// Decodes one dataset message. The payload is two JSON documents glued
// together: [schema][samples].
//
// On success `configuration_json` holds the configuration text as JSON (we
// need it again when publishing), `configuration` is the built config object
// and `samples` the dataset. Returns false (after logging) on any problem.
bool load_online_dataset(const std::string& payload,
                         std::unique_ptr<config>& configuration,
                         std::unique_ptr<dataset>& samples,
                         json& configuration_json) {
    try {
        // Wrap the payload in a stream so we can read it piece by piece.
        std::istringstream stream(payload, std::ios::in | std::ios::binary);

        // `>>` reads exactly ONE JSON document (the configuration) and leaves
        // the stream positioned right after it, at the start of the dataset.
        stream >> configuration_json;
        if (stream.fail() || !configuration_json.is_object()) {
            std::cerr << "received dataset has an invalid schema JSON prefix\n";
            return false;
        }

        // Build the config object from a copy of that JSON text, so the
        // original stream stays untouched for the dataset to read next.
        std::istringstream config_stream(configuration_json.dump());
        configuration = std::make_unique<config>(config_stream);
        if (!*configuration) {
            std::cerr << "received dataset has an invalid configuration\n";
            return false;
        }

        // The dataset reads everything that follows the configuration.
        samples = std::make_unique<dataset>(stream, *configuration);
        if (!*samples) {
            std::cerr << "received dataset is invalid\n";
            return false;
        }
        return true;
    } catch (const std::exception& exception) {
        std::cerr << "received dataset could not be loaded: " << exception.what() << '\n';
        return false;
    }
}

// How an attempt to publish a model ended.
enum class publish_result {
    published,   // the server has the message
    too_large,   // the message exceeds the server's size limit; NOT fatal
    failed       // a real connection problem; fatal
};

// Publishes one finished message on `subject`, as a chunked transfer (see
// <chunk_transfer.hpp>), and waits until the NATS server has really received
// every chunk.
//
// A model bigger than `max_model_bytes` (limits.max_model_bytes in the runtime
// JSON) is reported as `too_large` without sending anything, so the caller can drop that one model and keep running.
// Every other failure (a real connection problem) is reported as `failed`.
publish_result publish_model(natsConnection* connection, const std::string& subject,
                             const std::string& message, std::uint64_t max_model_bytes) {
    if (message.size() > max_model_bytes) {
        std::cerr << "trained model message is " << message.size()
                  << " bytes but at most " << max_model_bytes
                  << " bytes are allowed; the model was NOT published\n";
        return publish_result::too_large;
    }

    // publish() cuts the message into chunks that fit the server's max_payload
    // and flushes, so failures show up here and not later.
    const natsStatus status = PhantomX::Chunks::publish(connection, subject, message);
    if (status != NATS_OK) {
        std::cerr << "failed to publish trained model: " << natsStatus_GetText(status) << '\n';
        return publish_result::failed;
    }
    return publish_result::published;
}

// What happened to one dataset.
enum class dataset_outcome {
    finished,   // trained and published
    dropped,    // given up on (bad data, rejected settings, too big, or a stop request); keep running
    fatal       // a problem the service cannot recover from; exit with status 1
};

// Handles ONE dataset message from start to finish: decode it, train, build
// the outgoing message and publish it. It never throws: every exception is
// caught, logged, and turns into `dropped`, so one bad dataset can never take
// the service down.
//
// Between the steps it asks whether a shutdown (or a lost connection) has
// arrived. The training call itself cannot be interrupted, but the moment it
// returns (or the moment any other step ends) a pending stop is honoured and
// the work is thrown away.
dataset_outcome handle_dataset(const std::string& payload,
                               const runtime_config& settings,
                               online_state& state, natsConnection* connection) {
    try {
        // Step 1: decode the message into a configuration and a dataset.
        std::unique_ptr<config> configuration;
        std::unique_ptr<dataset> samples;
        json configuration_json;
        if (!load_online_dataset(payload, configuration, samples, configuration_json)) {
            return dataset_outcome::dropped;
        }

        // Checkpoint: do not even start the slow training if we are stopping.
        if (state.interrupted()) {
            std::clog << "dropped a dataset before training: shutdown or lost connection\n";
            return dataset_outcome::dropped;
        }

        // Step 2: train. Nothing can interrupt this call once it has begun.
        std::clog << "training on " << samples->size() << " samples\n";
        boost model;
        json report;
        if (!train_model(*samples, *configuration, settings.parameters, model, report)) {
            std::cerr << "received dataset could not be trained\n";
            return dataset_outcome::dropped;
        }

        // Checkpoint: learn() has returned, so this is the first moment a stop
        // request that came in during training can be honoured. The freshly
        // trained model is not published.
        if (state.interrupted()) {
            std::clog << "discarded a trained model: shutdown or lost connection\n";
            return dataset_outcome::dropped;
        }

        // Step 3: serialize the model into bytes held in memory.
        std::ostringstream model_stream(std::ios::out | std::ios::binary);
        if (!model.write(model_stream)) {
            std::cerr << "trained model could not be serialized\n";
            return dataset_outcome::dropped;
        }

        // Step 4: the outgoing message is [schema JSON][model bytes],
        // the layout the PhantomX-thinker reads. The configuration is sent
        // back as received, so goal_id travels with the model.
        const std::string message = configuration_json.dump() + model_stream.str();

        // Checkpoint: last chance to stop before talking to the network.
        if (state.interrupted()) {
            std::clog << "discarded a trained model: shutdown or lost connection\n";
            return dataset_outcome::dropped;
        }

        // Step 5: publish.
        switch (publish_model(connection, settings.model_subject, message,
                                  settings.max_model_bytes)) {
            case publish_result::published:
                break;
            case publish_result::too_large:
                return dataset_outcome::dropped;   // logged already; keep serving
            case publish_result::failed:
                return dataset_outcome::fatal;     // logged already
        }

        std::clog << "trained and published model for " << samples->size()
                  << " samples; report=" << report.dump() << '\n';
        return dataset_outcome::finished;
    } catch (const std::exception& exception) {
        std::cerr << "dropped a dataset because of an unexpected error: "
                  << exception.what() << '\n';
        return dataset_outcome::dropped;
    } catch (...) {
        // `...` catches anything at all, even things that are not std::exception.
        std::cerr << "dropped a dataset because of an unknown error\n";
        return dataset_outcome::dropped;
    }
}

// ----------------------------------------------------------------------------
//  Online mode: the main loop
// ----------------------------------------------------------------------------

// Connects, then serves datasets until told to stop. Returns the process exit
// status (see the header comment). Only this thread trains and publishes; the
// NATS callbacks merely fill `online_state` and ring the bell.
int run_online(const runtime_config& settings) {
    // Declaration order matters: locals are destroyed in reverse order, so
    // `resources` (which stops all callbacks) is cleaned up BEFORE `state` and
    // the chunk inbox, which the callbacks use. That way no callback can touch
    // a destroyed object.
    online_state state;
    // The size limit comes from the "limits" object of the runtime JSON.
    chunk_inbox dataset_inbox(state, settings.max_dataset_bytes);  // reassembles dataset chunks
    nats_resources resources;

    if (!connect_online(settings, state, dataset_inbox, resources)) {
        std::cerr << "unable to connect to NATS after " << settings.retry_attempts
                  << " attempts\n";
        return 1;
    }

    // Loop forever; the only ways out are the `return` statements below.
    for (;;) {
        // Sleep until a dataset, a shutdown or a lost connection shows up.
        auto [kind, payload] = state.wait_for_work();

        if (kind == online_state::event::shutdown) {
            std::clog << "shutdown requested\n";
            return 0;   // the one and only exit with status 0
        }
        if (kind == online_state::event::connection_lost) {
            std::cerr << "NATS connection was closed\n";
            return 1;
        }

        // A dataset: do all the work, then declare ourselves idle again so
        // the next dataset is accepted.
        const dataset_outcome outcome =
            handle_dataset(payload, settings, state, resources.connection);
        state.finish_dataset();

        if (outcome == dataset_outcome::fatal) {
            return 1;
        }
        // finished or dropped: back to the top. If a stop request interrupted
        // the work, wait_for_work() returns it immediately.
    }
}

// ----------------------------------------------------------------------------
//  Command line (options, version, author and the help text)
// ----------------------------------------------------------------------------

// The name the program calls itself in messages (it matches the executable
// that CMakeLists.txt builds).
constexpr const char* kProgramName = "phantomx-learner";

// The author/designer printed by -a / --author.
constexpr const char* kAuthor = "Ugwu Valentine .N";

// The version printed by -v / --version. CMakeLists.txt passes the three
// numbers of `project(PhantomXLearner VERSION ...)` in as macros, so bumping
// the version there is all that is needed. PX_STR turns a macro's VALUE into
// text (the two-step form is the standard trick that makes this work).
#define PX_STR_(x) #x
#define PX_STR(x)  PX_STR_(x)
#if defined(PHANTOMX_LEARNER_VERSION_MAJOR) && \
    defined(PHANTOMX_LEARNER_VERSION_MINOR) && \
    defined(PHANTOMX_LEARNER_VERSION_PATCH)
constexpr const char* kVersion =
    PX_STR(PHANTOMX_LEARNER_VERSION_MAJOR) "."
    PX_STR(PHANTOMX_LEARNER_VERSION_MINOR) "."
    PX_STR(PHANTOMX_LEARNER_VERSION_PATCH);
#else
constexpr const char* kVersion = "unknown";   // built without CMake's version macros
#endif

// What the command line asked for.
struct command_line {
    bool show_help = false;                    // -h / --help
    bool show_version = false;                 // -v / --version
    bool show_author = false;                  // -a / --author
    std::optional<std::string> config_path;    // -c / --config <file>
};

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
// the big comment at the top of this file, and read_runtime_config() together.
void print_help() {
    std::cout << kProgramName << ' ' << kVersion
              << " - trains PhantomX boosting models, offline (files) or online (NATS)\n";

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

  offline  Files in, files out. The program loads a dataset schema and a
           trainset and/or a testset, then:
             - trainset given: trains a model and WRITES it to "model".
             - testset given:  tests the model on it (the model just trained,
                               or, when there is no trainset, the model
                               LOADED from "model").
           It finishes by producing ONE JSON report with the two fields
           "training" and "testing" (testing holds dataset_size, accuracy and
           misclassified_samples, or nulls when there was no testset). The
           report is printed to std::cout, or written to the file named by
           "report". Exit status 0 means the run finished and the report was
           delivered.

  online   A service that listens on NATS (a lightweight messaging system:
           programs publish to named "subjects" and others subscribe to them).
             - dataset_host  subject we LISTEN on. Each dataset arrives as a
                             chunked transfer whose payload is
                             [schema JSON][samples JSON].
             - model_host    subject we PUBLISH on. After training we send
                             [schema JSON][serialized model] (also chunked),
                             the layout the PhantomX-thinker expects.
             - shutdown      a message with ANY payload (even an empty one)
                             stops the program with exit status 0.
           Datasets are handled one at a time; a dataset arriving while
           another is being processed is discarded. If the NATS server cannot
           be reached the program retries as configured, then exits with
           status 1.

RUNTIME CONFIGURATION: OFFLINE TEMPLATE
  {
    "mode": "offline",
    "schema": "schema.json",
    "trainset": "trainset.json",
    "testset": "testset.json",
    "model": "model.bin",
    "hyperparameters": {
      "max_features": "default",
      "min_samples_leaf": "default",
      "min_samples_split": "default",
      "growth_rate": "default",
      "max_population": "default",
      "min_accuracy": "default"
    },
    "log": null,
    "report": null
  }

  "mode"             required, "offline".
  "schema"           required, path of the dataset schema file (see DATASET
                     SCHEMA below).
  "model"            required, path of the model file: written when training,
                     read when only testing.
  "trainset"         optional, path of the training dataset.
  "testset"          optional, path of the test dataset.
                     At least one of "trainset" and "testset" must be given.
  "hyperparameters"  required when "trainset" is given (all six keys, see
                     HYPERPARAMETERS); may be left out for a test-only run.
  "log"              optional, file name for error output (see LOGGING).
  "report"           optional, file name for the JSON report; without it the
                     report goes to std::cout.

RUNTIME CONFIGURATION: ONLINE TEMPLATE
  {
    "mode": "online",
    "nats": {"address": "127.0.0.1", "port": 4222},
    "subjects": {
      "dataset_host": "phantomx.dataset",
      "model_host": "phantomx.model",
      "shutdown": "phantomx.shutdown"
    },
    "retry": {"delay_ms": 1000, "attempts": 5},
    "limits": {
      "max_dataset_bytes": "default",
      "max_model_bytes": "default",
      "dataset_pending_bytes": 536870912
    },
    "hyperparameters": {
      "max_features": "default",
      "min_samples_leaf": "default",
      "min_samples_split": "default",
      "growth_rate": "default",
      "max_population": 20,
      "min_accuracy": 0.95
    },
    "log": null
  }

  "mode"             required, "online".
  "nats"             required: "address" (text) and "port" (1 to 65535).
  "subjects"         required: "dataset_host", "model_host" and "shutdown"
                     (non-empty subject names).
  "retry"            required: "attempts" = TOTAL connection attempts (1 or
                     more; the first try counts) and "delay_ms" = pause between
                     attempts (capped at one hour).
  "limits"           required, all three members present, each a whole number
                     of bytes (1 or more) or "default" (1 GiB, 1073741824):
                       max_dataset_bytes      largest dataset payload accepted.
                       max_model_bytes        largest trained model published;
                                              a bigger one is logged and
                                              dropped. Keep it equal to the
                                              thinker's limits.max_model_bytes.
                       dataset_pending_bytes  NATS queue size for the dataset
                                              subscription (at most
                                              2147483647). Too small a queue
                                              can drop chunks of big datasets.
  "hyperparameters"  required, all six keys (see HYPERPARAMETERS).
  "log"              optional, file name for error output (see LOGGING).

HYPERPARAMETERS
  The six tuning knobs of the learning algorithm. Every key must be present;
  each value is a number or the string "default" (keep the learner's own
  built-in value):
    max_features, min_samples_leaf, min_samples_split, max_population
        whole numbers that fit in a C++ int (write 3, not 3.0)
    growth_rate, min_accuracy
        finite decimal numbers that fit in a C++ float
  The learner itself rejects values that make no sense (for example
  max_population must be greater than 0) when training starts.

DATASET SCHEMA (the offline "schema" file, and the first half of every
online dataset message)
  This is NOT the runtime configuration: it describes the data. It must hold
  x, y, args and goal_id; the program never invents a goal_id, it comes from
  this file and travels with the model.
  {
    "goal_id": 0,
    "x": {"feature_group": [0]},
    "y": {"label_group": [0]},
    "args": [["label_group"]]
  }

OPTIONAL FIELDS
  A JSON null may be written instead of "trainset", "testset", "log" or
  "report"; null means "feature off", exactly like leaving the field out.
  An empty string is an error, not a way to switch a field off.

LOGGING
  Errors go to std::cerr and informational messages to std::clog. If "log"
  names a file, error output is appended to that file instead of the console.
  Problems found while reading the runtime JSON itself are still printed on
  the console, because the file name is only known after reading it.

EXIT STATUSES
  0   offline: the run finished and the report was delivered.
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

}  // namespace

int main(int argc, char* argv[]) {
    // Run with nothing at all: point the user at the help text.
    if (argc < 2) {
        std::cerr << "no arguments given; run '" << kProgramName
                  << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 1: understand the command line.
    command_line options;
    std::string error;
    if (!parse_command_line(argc, argv, options, error)) {
        std::cerr << error << "\nrun '" << kProgramName
                  << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 2: the information options. They need no configuration file, so
    // they are answered before anything is read. Help wins over the others.
    if (options.show_help) {
        print_help();
        return 0;
    }
    if (options.show_version || options.show_author) {
        if (options.show_version) {
            std::cout << kProgramName << " version " << kVersion << '\n';
        }
        if (options.show_author) {
            std::cout << "Author: " << kAuthor << '\n';
        }
        return 0;
    }

    // Deployment-specific settings must come from the supplied JSON file, so
    // -c / --config is mandatory for real work.
    if (!options.config_path.has_value()) {
        std::cerr << "missing required option -c/--config <runtime-config.json>\n"
                     "run '" << kProgramName << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 3: read and validate the runtime JSON. Errors here still go to the
    // normal console because the log file name is not known yet.
    runtime_config settings;
    if (!read_runtime_config(*options.config_path, settings, error)) {
        std::cerr << error << '\n';
        return 1;
    }

    // Step 4: optional log redirect. A failure is only a warning: the
    // redirect leaves stderr untouched when it fails, so the warning is still
    // visible on the console.
    if (settings.log_file.has_value()) {
        std::string log_error;
        if (!redirect_stderr(*settings.log_file, log_error)) {
            std::cerr << "warning: " << log_error
                      << "; continuing with the normal error output\n";
        }
    }

    // Step 5: run the selected mode. The try/catch is the last safety net: any
    // exception that escaped the code above is logged here, and the program
    // ends with a clean status 1 instead of crashing.
    try {
        return settings.selected_mode == mode::offline ? run_offline(settings)
                                                       : run_online(settings);
    } catch (const std::exception& exception) {
        std::cerr << "fatal error: " << exception.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "fatal error: unknown exception\n";
        return 1;
    }
}
