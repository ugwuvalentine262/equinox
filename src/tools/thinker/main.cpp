// ============================================================================
//  PhantomX-thinker
// ============================================================================
//
//  This executable is a NATS prediction service. It listens for serialized
//  models, converts binary feature-index samples into binary prediction
//  messages, and keeps running until it is told to shut down.
//
//  (NATS is a lightweight messaging system: programs publish messages to named
//  "subjects" and other programs subscribe to those subjects. Think of a
//  subject as a mailbox name. This program never talks to other programs
//  directly; it only reads from and writes to subjects.)
//
//  The process has no hidden runtime defaults. To run, it requires a JSON
//  file given with -c (or --config), and every value in it must be written out
//  (the four size limits may be the word "default", which explicitly selects a
//  built-in value):
//
//      phantomx-thinker -c runtime-config.json
//
//  Command line
//  ------------
//      -c, --config <file>   the JSON runtime configuration file (required to
//                            run; --config=<file> is accepted too)
//      -h, --help            print the full user manual (usage, the runtime
//                            JSON template and its requirements) to
//                            std::cout, then exit 0
//      -v, --version         print the program version, then exit 0
//      -a, --author          print the author's name, then exit 0
//
//  Started with no arguments at all, the program only tells the user to run it
//  with -h or --help. The version printed by -v comes from CMakeLists.txt (see
//  the PHANTOMX_THINKER_VERSION_* macros). The help text is print_help() near
//  the end of this file: keep it in step with the template below.
//
//  Runtime configuration:
//
//      {
//        "nats": {"address": "127.0.0.1", "port": 4222},
//        "subjects": {
//          "input": "phantomx.input",
//          "model": "phantomx.model",
//          "output": "phantomx.predictions",
//          "shutdown": "phantomx.shutdown"
//        },
//        "retry": {"delay_ms": 1000, "attempts": 5},
//        "limits": {
//          "max_model_bytes": "default",
//          "max_input_bytes": 67108864,
//          "model_pending_bytes": "default",
//          "input_pending_bytes": "default"
//        },
//        "model": "/path/to/startup-model.bin",
//        "log": "/path/to/phantomx-thinker.log"
//      }
//
//  REQUIRED values (twelve): nats.address, nats.port, subjects.input,
//  subjects.model, subjects.output, subjects.shutdown, retry.delay_ms,
//  retry.attempts, limits.max_model_bytes, limits.max_input_bytes,
//  limits.model_pending_bytes and limits.input_pending_bytes. The address and
//  port form the NATS URL `nats://address:port`; subjects are used exactly as
//  supplied.
//
//  Connecting (the "retry" object, both members required)
//  ------------------------------------------------------
//  If the NATS server cannot be reached, we wait retry.delay_ms milliseconds
//  and try again, up to retry.attempts attempts IN TOTAL (the first try counts
//  as attempt 1). retry.delay_ms is a whole number of milliseconds (0 means
//  "try again immediately"); retry.attempts is a whole number of 1 or more. A
//  missing member, null, a negative or fractional number, a zero attempts
//  count or any other type stops the program at startup with exit status 1 and
//  an explanation. If every attempt fails, the program gives up with exit
//  status 1. A delay longer than one hour is capped at one hour, and a warning
//  saying so is logged. An attempt fails if the connection cannot be made OR
//  if one of the three subscriptions cannot be created; a failed attempt is
//  cleaned up completely before the pause, so retrying never leaks sockets.
//  Once connected, the program does not reconnect on its own: losing an
//  established connection for good is fatal (exit status 1).
//
//  THE "limits" OBJECT (all four members are required)
//  ---------------------------------------------------
//  The four members are sizes in BYTES that control how big the chunked
//  payloads (see CHUNKED TRANSFERS below) may be and how much data NATS may
//  queue for us. Each member is EITHER a whole number of bytes (1 or more)
//  OR the string "default", which selects this program's built-in value
//  (listed below). A missing member, null, zero, a negative or fractional
//  number, a number that is too large, or any other string makes the program
//  stop at startup with exit status 1 and an explanation.
//
//    "max_model_bytes"      Largest model payload accepted. A model transfer
//                           announcing more than this is refused, which also
//                           protects us from corrupt chunk headers.
//                           Built-in default: 1073741824 (1 GiB).
//
//    "max_input_bytes"      Largest input payload accepted, with the same
//                           protective effect.
//                           Built-in default: 67108864 (64 MiB).
//
//    "model_pending_bytes"  How many bytes NATS may hold in the queue of the
//                           MODEL subscription while our callback is still
//                           busy with earlier messages. When the queue is
//                           full NATS silently drops new messages ("slow
//                           consumer"), and a dropped chunk ruins the whole
//                           transfer. A big transfer is a burst of many
//                           chunks, so this should be comfortably larger than
//                           the burst the sender can produce before our
//                           callback catches up. NATS takes this value as a
//                           plain `int`, so it can be at most 2147483647.
//                           Built-in default: 1073741824 (1 GiB).
//
//    "input_pending_bytes"  The same queue limit for the INPUT subscription
//                           (same maximum).
//                           Built-in default: 134217728 (128 MiB).
//
//  "default" always means the built-in value of THIS program, not the default
//  of the NATS library. A higher pending limit can use more memory (the queue
//  only fills when the callback falls behind), so lower it if memory is tight.
//
//  OPTIONAL values (both live directly at the JSON root, next to "nats" and
//  "subjects"). Leaving one out, or writing it as null, simply switches the
//  feature off:
//
//    "model"  Path of a file holding a model to load BEFORE the service starts
//             listening for work. The file uses exactly the same layout as a
//             model message (see below). If the file is missing or cannot be
//             loaded, a message is written to the log (std::cerr) and the
//             service carries on WITHOUT a model, exactly as if "model" had
//             not been given; a model signal can still supply one later.
//
//    "log"    Path of a text file that receives everything the program writes
//             to its error stream (std::cerr / std::clog / stderr). If the file
//             can be opened, error output goes there (new text is appended to
//             the end, so restarts never erase old logs). If it cannot be
//             opened, a warning is printed on the normal error stream and the
//             service carries on, still writing to the console.
//
//  Chunked transfers (how payloads travel)
//  ---------------------------------------
//
//  A NATS server refuses any single message bigger than its max_payload
//  (1 MB unless the server was configured otherwise), and models, input
//  samples and prediction lists can be bigger than that. So the model, input
//  and output subjects do NOT carry a payload in one message. Instead:
//
//    * the sender cuts the payload into numbered CHUNKS and publishes every
//      chunk as its own NATS message, each starting with a small header;
//    * the receiver collects the chunks, checks them (order, size, CRC-32
//      checksum) and glues them back into the original payload.
//
//  The header layout, the sender (PhantomX::Chunks::publish) and the receiver
//  (PhantomX::Chunks::receiver) all live in <chunk_transfer.hpp>; read the
//  comment at the top of that file for the exact byte layout.
//
//  What this means for everyone who talks to this service:
//
//    * Whoever publishes on subjects.model or subjects.input, and whoever
//      reads subjects.output, MUST use the same chunk framing, even for a
//      tiny payload (which is simply a transfer of one chunk).
//    * The shutdown subject is NOT chunked; any message stops the service.
//    * In the descriptions below, "payload" means the REASSEMBLED bytes, not
//      one NATS message.
//    * An incomplete, out-of-order or corrupted transfer is logged and
//      dropped as a whole. Plain NATS never redelivers, so the sender has to
//      send the payload again.
//    * Exactly ONE program publishes on each of these subjects (the model
//      subject has one publisher, the input subject has one publisher, and
//      this service is the only publisher on the output subject). Therefore
//      the receivers only ever track ONE transfer at a time: if the first
//      chunk of a new transfer arrives while an older one is unfinished, the
//      unfinished one is abandoned (the newer transfer wins) and a line is
//      written to the log.
//    * A transfer announcing more than limits.max_model_bytes (model) or
//      limits.max_input_bytes (input) is refused, so a corrupt header cannot
//      make the service allocate absurd amounts of memory.
//
//  Messages the service RECEIVES
//  -----------------------------
//
//  * Model payloads (subjects.model) have this exact layout:
//
//        [JSON configuration][serialized boost model]
//
//    Configuration parsing consumes only the first JSON document, leaving the
//    stream positioned at the first byte of the serialized boost model. The
//    optional "model" file in the runtime configuration has this same layout.
//
//  * Input payloads (subjects.input) contain:
//
//        uint64_t count
//        int32_t  indexes[count]
//
//  * Shutdown messages (subjects.shutdown) are plain, unchunked NATS messages
//    that may have any body, even an empty one. Receiving one is the ONLY way to stop the service with exit
//    status 0.
//
//  Messages the service SENDS
//  --------------------------
//
//  * Output payloads (subjects.output) contain:
//
//        uint64_t count
//        repeated count times: uint64_t label.args[8], double weight
//
//    Predictions are sorted by descending weight. Equal-weight predictions
//    use the deterministic label ordering as their tie-breaker.
//
//  How the service behaves
//  -----------------------
//
//  1. Parse the runtime JSON file. Problems found here are reported on the
//     normal error stream and end the program with status 1.
//
//  2. If "log" was given, redirect the error stream into that file. This can
//     only happen after step 1 because the file name comes from the JSON.
//
//  3. Connect to NATS and subscribe to the model, input and shutdown subjects,
//     retrying as configured by the "retry" object (see "Connecting" above).
//
//  4. If "model" was given, try to load that file. Success means the service
//     starts with a model. Failure is logged and is NOT fatal.
//
//  5. Without a startup model the service starts with "no model" and simply
//     waits. Input samples that arrive while there is no usable model are kept
//     in a queue; they are NOT answered and NOT thrown away. They are answered
//     later, as soon as a model has been loaded successfully.
//
//  6. Every COMPLETE model payload on the model subject (a "model signal")
//     triggers a load. (Half-received transfers do not count as a signal.)
//     Models can be replaced any number of times while the service runs. The
//     moment a model signal is taken, the old model is dropped (a model from
//     the startup file included), so no input is ever answered by a model that
//     has been replaced. Inputs wait until the new model has loaded
//     successfully.
//
//  7. If a model signal arrives while an earlier model is still loading, the
//     newer signal OVERRIDES the older one: the older model is discarded as
//     soon as its load step finishes, and the newer model is loaded instead.
//     If a load fails (corrupt message), the service logs the problem, keeps
//     running without a model, and keeps queueing inputs until a good model
//     arrives.
//
//  8. If a model signal (or a shutdown signal) arrives while an input is
//     being processed, the input is abandoned as soon as possible. The code
//     looks for such signals right BEFORE and right AFTER the call to
//     predict(). The prediction call itself runs to completion once it has
//     started, because the predictor offers no way to stop it halfway. An
//     abandoned input is dropped: its result is never published, because it
//     would come from an outdated model or from a service that is stopping.
//
//  9. Exit statuses:
//         0  a message arrived on subjects.shutdown (the only way to stop the
//            running service with 0); also -h, -v or -a printed its text
//         1  anything else: bad runtime JSON, no connection and subscriptions
//            after all retry.attempts attempts, the NATS connection was
//            lost, or publishing a prediction failed
//         2  wrong command-line usage (no arguments, an unknown option, a
//            missing option value, or -c/--config repeated or missing)
//
//  Threads and shared state (for readers new to this)
//  --------------------------------------------------
//
//  The NATS library calls our "callback" functions on ITS OWN background
//  threads whenever a message arrives. The callbacks of the model and input
//  subjects also do the chunk reassembly, so the main thread only ever sees
//  complete payloads. (A callback is a function we hand to a
//  library so that the library can call us back later.) The main thread does
//  the real work (loading models, predicting). The two sides never touch each
//  other's data directly. Instead they meet in one object, `shared_state`,
//  whose data is protected by a mutex (a lock that lets only one thread in at
//  a time). The callbacks drop things into it, and the main thread sleeps on a
//  condition variable (a "wake me when something happens" bell) until a
//  callback rings it. Nothing in the main loop busy-waits or polls.
//
// ============================================================================

// ---- Headers: each #include pastes in the declarations we rely on ----------

#include <nats/nats.h>  // the NATS C client library (natsConnection, natsMsg, ...)

#include <algorithm>           // std::sort, std::min (capping the pause between connection attempts)
#include <chrono>              // std::chrono::milliseconds (pause between connection attempts)
#include <condition_variable>  // std::condition_variable (the "bell")
#include <cstddef>             // std::size_t
#include <cstdint>             // fixed-size integers such as std::uint64_t
#include <cstdio>              // std::fopen, std::freopen, stderr (C file API)
#include <deque>               // std::deque (queue we can pop from the front)
#include <fstream>             // std::ifstream (reading files)
#include <iostream>            // std::cerr and std::clog (error/log streams)
#include <limits>              // std::numeric_limits (largest int / 64-bit number)
#include <memory>              // std::unique_ptr, std::make_unique
#include <mutex>               // std::mutex, std::lock_guard, std::unique_lock
#include <optional>            // std::optional ("a value that may be absent")
#include <sstream>             // std::istringstream/ostringstream (in-memory streams)
#include <string>              // std::string
#include <thread>              // std::this_thread::sleep_for (pause between connection attempts)
#include <utility>             // std::move, std::pair
#include <vector>              // std::vector

#include <nlohmann/json.hpp>   // JSON parsing library

#include <chunk_transfer.hpp>  // PhantomX::Chunks::publish / ::receiver: splitting big payloads
                               // into NATS-sized chunks and reassembling them (see the big
                               // comment at the top of that header for the wire format)

#include <boost.hpp>           // the boosting MODEL: the class we read a serialized model into and predict with
                               // (<angle brackets> = searched for on the compiler's include paths)
#include <dataset.hpp>         // PhantomX::Dataset::schema

#include <thinker/boost.hpp>   // a DIFFERENT file with the same name: the boosting PREDICTION ALGORITHM.

// Everything below lives in an anonymous namespace. That keeps these helpers
// private to this file: no other source file can see or collide with them.
namespace {

using json = nlohmann::json;      // shorter name for the JSON type
using PhantomX::boost;            // lets us write `boost` for PhantomX::boost (the boosting MODEL)
using PhantomX::Dataset::schema;  // static feature/label mapping
using config = schema;             // local name for the loaded static schema
using PhantomX::indexes;          // the sorted feature-index vector type

// ----------------------------------------------------------------------------
//  Runtime configuration (the JSON file given on the command line)
// ----------------------------------------------------------------------------

// Built-in default values for the four members of the "limits" object. A
// member written as the string "default" in the runtime JSON receives the
// matching value below. (See the "limits" description at the top of this file
// for what each number controls.)
constexpr std::uint64_t kDefaultMaxModelBytes = std::uint64_t{1} << 30;   // 1 GiB
constexpr std::uint64_t kDefaultMaxInputBytes = std::uint64_t{64} << 20;  // 64 MiB
constexpr std::uint64_t kDefaultModelPendingBytes = std::uint64_t{1} << 30;    // 1 GiB
constexpr std::uint64_t kDefaultInputPendingBytes = std::uint64_t{128} << 20;  // 128 MiB

// Plain bundle of the validated values read from the runtime JSON file.
struct runtime_config {
    std::string url;               // "nats://address:port"
    std::string input_subject;     // where input samples arrive
    std::string model_subject;     // where model messages arrive
    std::string output_subject;    // where predictions are published
    std::string shutdown_subject;  // where the stop signal arrives

    // The "retry" object: how hard we try to reach the NATS server at startup.
    std::uint64_t retry_delay_ms = 0;   // pause between connection attempts
    std::uint64_t retry_attempts = 0;   // total number of connection attempts (1 or more)

    // The "limits" object, already resolved: a "default" in the JSON has been
    // replaced by the built-in value, so these always hold real byte counts.
    std::uint64_t max_model_bytes = 0;   // largest model payload accepted
    std::uint64_t max_input_bytes = 0;   // largest input payload accepted
    int model_pending_bytes = 0;         // NATS queue limit, model subscription
    int input_pending_bytes = 0;         // NATS queue limit, input subscription

    // std::optional<T> holds either a T or "nothing". An empty optional means
    // the JSON did not ask for that feature (field absent or null).
    std::optional<std::string> model_file;  // startup model path, if any
    std::optional<std::string> log_file;    // stderr redirect path, if any
};

// Reads an OPTIONAL string member that sits directly at the JSON root.
//
//   * Member absent or null  -> `result` stays empty and true is returned.
//   * Member is a string     -> `result` receives it and true is returned.
//   * Member is anything else (a number, an object, ...) -> false is returned
//     and `error` explains the mistake, because that is a typo in the file
//     rather than a request to switch the feature off.
bool read_optional_path(const json& root, const char* name,
                        std::optional<std::string>& result,
                        std::string& error) {
    // Absent: nothing to do. (`contains` tells us whether the key exists.)
    if (!root.contains(name)) return true;

    // Present: look at the value itself.
    const json& value = root.at(name);

    // Explicit null means "feature off", same as leaving the key out.
    if (value.is_null()) return true;

    // Anything that is neither null nor a string is a configuration mistake.
    if (!value.is_string()) {
        error = std::string("runtime configuration member '") + name +
                "' must be a string or null";
        return false;
    }

    // Good value: remember the path.
    result = value.get<std::string>();
    return true;
}

// Reads one REQUIRED whole number from a sub-object such as "retry".
//
// `section` and `name` only serve the error message, which then names the full
// member, for example 'retry.delay_ms'.
//
// JSON integers come in two flavours inside the library (signed and unsigned),
// so both are handled explicitly. That way a negative number such as -1 can
// never wrap around into a gigantic unsigned number like 18446744073709551615.
// `must_be_positive` additionally rejects zero (used for the number of
// connection attempts).
bool read_uint64(const json& object, const char* section, const char* name,
                 std::uint64_t& result, std::string& error,
                 bool must_be_positive = false) {
    const std::string full_name = std::string(section) + "." + name;

    // The key must exist and hold a whole number.
    if (!object.contains(name) || !object.at(name).is_number_integer()) {
        error = "runtime configuration member '" + full_name + "' must be an integer";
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
            error = "runtime configuration member '" + full_name + "' must not be negative";
            return false;
        }
        result = static_cast<std::uint64_t>(signed_value);
    }

    if (must_be_positive && result == 0) {
        error = "runtime configuration member '" + full_name + "' must be greater than zero";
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
// `largest` exists because NATS takes the pending-bytes limits as a plain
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
        error = "runtime configuration member '" + full_name +
                "' is missing (write a size in bytes or \"default\")";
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
        error = "runtime configuration member '" + full_name +
                "' must be between 1 and " + std::to_string(largest) + " bytes";
        return false;
    }

    error = "runtime configuration member '" + full_name +
            "' must be a whole number of bytes (1 or more) or the string \"default\"";
    return false;
}

// Reads and validates the executable's required runtime JSON file. This does
// not connect to NATS; separating validation from networking makes startup
// errors easier to understand.
//
// Returns true on success. On failure it returns false and puts a
// human-readable explanation into `error`.
bool read_runtime_config(const std::string& path,
                         runtime_config& result,
                         std::string& error) {
    // Open the file for reading. `if (!file)` is true when opening failed
    // (missing file, no permission, ...).
    std::ifstream file(path);
    if (!file) {
        error = "cannot open runtime configuration file: " + path;
        return false;
    }

    // Parsing can throw an exception on malformed JSON, so the whole body is
    // wrapped in try/catch. The catch block at the bottom turns any exception
    // into a normal "return false".
    try {
        // Parse the whole file into a JSON tree.
        const json root = json::parse(file);

        // The top level must be an object holding "nats" and "subjects",
        // and both of those must be objects as well.
        if (!root.is_object() || !root.contains("nats") ||
            !root.contains("subjects") || !root.at("nats").is_object() ||
            !root.at("subjects").is_object()) {
            error = "runtime configuration must contain object members 'nats' and 'subjects'";
            return false;
        }

        // Short names for the two sub-objects (references, so nothing is copied).
        const json& nats = root.at("nats");
        const json& subjects = root.at("subjects");

        // Every required member must exist AND have the right JSON type.
        if (!nats.contains("address") || !nats.at("address").is_string() ||
            !nats.contains("port") || !nats.at("port").is_number_integer() ||
            !subjects.contains("input") || !subjects.at("input").is_string() ||
            !subjects.contains("model") || !subjects.at("model").is_string() ||
            !subjects.contains("output") || !subjects.at("output").is_string() ||
            !subjects.contains("shutdown") || !subjects.at("shutdown").is_string()) {
            error = "runtime configuration requires nats.address, nats.port, "
                    "subjects.input, subjects.model, subjects.output, "
                    "and subjects.shutdown";
            return false;
        }

        // A TCP port is a number from 1 to 65535. Read it as a wide integer
        // first so absurd values like 99999999999 are caught, not wrapped.
        const auto port = nats.at("port").get<std::int64_t>();
        if (port < 1 || port > 65535) {
            error = "nats.port must be between 1 and 65535";
            return false;
        }

        // The address must contain something.
        const std::string address = nats.at("address").get<std::string>();
        if (address.empty()) {
            error = "nats.address must not be empty";
            return false;
        }

        // Everything checked: copy the values into the result bundle.
        result.url = "nats://" + address + ":" + std::to_string(port);
        result.input_subject = subjects.at("input").get<std::string>();
        result.model_subject = subjects.at("model").get<std::string>();
        result.output_subject = subjects.at("output").get<std::string>();
        result.shutdown_subject = subjects.at("shutdown").get<std::string>();

        // An empty subject name would make NATS reject the subscription later;
        // catching it here gives a clearer message.
        if (result.input_subject.empty() || result.model_subject.empty() ||
            result.output_subject.empty() || result.shutdown_subject.empty()) {
            error = "NATS subjects must not be empty";
            return false;
        }

        // The "retry" object is REQUIRED, and so are both of its members.
        // delay_ms may be zero ("try again at once"); attempts must be at
        // least 1, otherwise we would never even try to connect.
        if (!root.contains("retry") || !root.at("retry").is_object()) {
            error = "runtime configuration must contain an object member 'retry'";
            return false;
        }
        const json& retry = root.at("retry");
        if (!read_uint64(retry, "retry", "delay_ms", result.retry_delay_ms, error) ||
            !read_uint64(retry, "retry", "attempts", result.retry_attempts, error, true)) {
            return false;
        }

        // The "limits" object is REQUIRED, and so is each of its four
        // members (each is a byte count or the string "default").
        if (!root.contains("limits") || !root.at("limits").is_object()) {
            error = "runtime configuration must contain an object member 'limits'";
            return false;
        }
        const json& limits = root.at("limits");

        // Largest value an `int` can hold: the NATS library takes the
        // pending-bytes limits as an int. The two payload limits have no such
        // restriction, so they may be as large as a 64-bit number.
        constexpr std::uint64_t largest_int = std::numeric_limits<int>::max();
        constexpr std::uint64_t largest_size = std::numeric_limits<std::uint64_t>::max();

        std::uint64_t model_pending = 0;
        std::uint64_t input_pending = 0;
        if (!read_limit(limits, "max_model_bytes", kDefaultMaxModelBytes, largest_size,
                        result.max_model_bytes, error) ||
            !read_limit(limits, "max_input_bytes", kDefaultMaxInputBytes, largest_size,
                        result.max_input_bytes, error) ||
            !read_limit(limits, "model_pending_bytes", kDefaultModelPendingBytes, largest_int,
                        model_pending, error) ||
            !read_limit(limits, "input_pending_bytes", kDefaultInputPendingBytes, largest_int,
                        input_pending, error)) {
            return false;
        }
        // Safe: both values were checked to be at most the largest int.
        result.model_pending_bytes = static_cast<int>(model_pending);
        result.input_pending_bytes = static_cast<int>(input_pending);

        // The two optional root members. Note the names: "model" here is the
        // root-level startup file, not subjects.model (the NATS subject).
        if (!read_optional_path(root, "model", result.model_file, error)) return false;
        if (!read_optional_path(root, "log", result.log_file, error)) return false;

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
// `error`, and the error stream is left exactly as it was (still the console).
bool redirect_stderr(const std::string& path, std::string& error) {
    // Step 1: probe. std::freopen CLOSES the old stream before it tries the
    // new file, so if the file could not be opened we would be left with no
    // error stream at all. Opening the file once ourselves first lets us
    // detect that problem while the console is still intact. Mode "a" means
    // "append": create the file if needed, always write at the end.
    std::FILE* probe = std::fopen(path.c_str(), "a");
    if (probe == nullptr) {
        error = "cannot open log file: " + path;
        return false;
    }
    std::fclose(probe);  // the probe has done its job

    // Step 2: re-attach the C error stream (`stderr`) to the file. std::cerr
    // and std::clog are wired to stderr by default, so they follow it.
    if (std::freopen(path.c_str(), "a", stderr) == nullptr) {
        error = "cannot redirect error output to log file: " + path;
        return false;
    }

    // Step 3: error output is normally unbuffered (every message appears
    // immediately). Make sure that is still true for the file, so a crash
    // cannot swallow the last log lines.
    std::setvbuf(stderr, nullptr, _IONBF, 0);
    return true;
}

// ----------------------------------------------------------------------------
//  Binary helpers (wire formats)
// ----------------------------------------------------------------------------

// Reads one trivially-copyable value (an int, a double, ...) from a binary
// stream. `template <typename T>` means "this works for any type T"; the
// compiler writes a separate copy for each type we use it with.
template <typename T>
bool read_binary(std::istream& stream, T& value) {
    // Copy sizeof(T) raw bytes from the stream straight into the variable.
    stream.read(reinterpret_cast<char*>(&value), sizeof(value));
    // A stream converts to false if the read failed (e.g. not enough bytes).
    return static_cast<bool>(stream);
}

// Appends the raw bytes of one trivially-copyable value to an outgoing payload.
template <typename T>
void append_binary(std::string& output, const T& value) {
    output.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

// Decodes one NATS input payload into the sorted feature-index vector expected
// by boost::thinker. The declared count is checked and trailing bytes are
// rejected so malformed messages cannot be silently accepted.
bool decode_input(const std::string& payload, indexes& sample) {
    // Wrap the payload in a stream so we can read it field by field.
    std::istringstream stream(payload, std::ios::in | std::ios::binary);

    // The first field declares how many int32 indexes follow. The upper limit
    // stops a corrupt count from making us reserve gigabytes of memory.
    std::uint64_t count = 0;
    if (!read_binary(stream, count) || count > 10'000'000) return false;

    // Start from an empty vector and reserve room once, up front.
    sample.clear();
    sample.reserve(static_cast<std::size_t>(count));

    // Read exactly `count` indexes.
    for (std::uint64_t i = 0; i < count; ++i) {
        std::int32_t value = 0;
        // A truncated payload or a negative index is invalid.
        if (!read_binary(stream, value) || value < 0) return false;
        // The prediction engine treats indexes as a sorted set. Reject an
        // unsorted or repeated index here rather than passing an invalid set
        // to the two-pointer intersection code.
        if (!sample.empty() && value <= sample.back()) return false;
        sample.push_back(static_cast<int>(value));
    }

    // A valid payload must contain exactly the declared vector: after the last
    // index the stream must be at its end, with no leftover bytes.
    return stream.peek() == std::char_traits<char>::eof();
}

// Copies the result map into a vector, sorts it by descending score, and
// serializes the sorted labels and weights into the output wire format.
std::string encode_predictions(
    const PhantomX::decision_tree::thinker::result& result) {
    // One prediction is a (label, weight) pair.
    using prediction = std::pair<PhantomX::decision_tree::thinker::label, double>;

    // A map cannot be sorted by value, so copy its entries into a vector.
    std::vector<prediction> predictions;
    predictions.reserve(result.predictions().size());
    for (const auto& entry : result.predictions()) predictions.push_back(entry);

    // Sort with a custom rule (a "lambda", i.e. a small unnamed function):
    // bigger weight first; when weights are equal, smaller label first, which
    // makes the output order fully deterministic.
    std::sort(predictions.begin(), predictions.end(),
              [](const prediction& left, const prediction& right) {
                  if (left.second != right.second) {
                      return left.second > right.second;
                  }
                  return left.first < right.first;
              });

    // Build the output bytes: first the number of predictions...
    std::string output;
    append_binary(output, static_cast<std::uint64_t>(predictions.size()));

    // ...then for each prediction its label arguments followed by its weight.
    // `[label, weight]` unpacks the pair into two named variables.
    for (const auto& [label, weight] : predictions) {
        for (std::uint64_t argument : label.args) append_binary(output, argument);
        append_binary(output, weight);
    }
    return output;
}

// ----------------------------------------------------------------------------
//  The loaded model
// ----------------------------------------------------------------------------

// Everything needed to answer inputs, bundled so it can be created, replaced
// and destroyed as ONE unit.
//
// std::unique_ptr<T> is a smart pointer: it owns a heap object and deletes it
// automatically when the unique_ptr itself disappears, so we never write
// `delete` by hand and cannot leak memory.
//
// The thinker stores non-owning references to the model and the configuration,
// so those two must outlive it. C++ destroys members in the reverse order of
// declaration, which is why `predictor` is declared last: it is destroyed
// first, before the objects it points at.
struct loaded_model {
    std::unique_ptr<config> configuration;
    std::unique_ptr<boost> model;
    std::unique_ptr<PhantomX::boost::thinker> predictor;
};

// Builds a brand-new loaded_model from one payload in the layout
// [JSON configuration][serialized boost model]. The payload may come from a
// NATS model message or from the startup model file. Returns nullptr on
// failure.
//
// Everything is built from scratch instead of being loaded "on top of" the
// previous model, so a corrupt payload can never leave behind a half-updated
// model.
std::unique_ptr<loaded_model> load_model(const std::string& payload) {
    // Loading may throw exceptions (corrupt data, out of memory...). A
    // throwing load must not crash a long-running service, so catch them all.
    try {
        // Wrap the payload in a stream so the parsers can read from it.
        std::istringstream stream(payload, std::ios::in | std::ios::binary);

        // Create the empty bundle that we will fill in step by step.
        auto result = std::make_unique<loaded_model>();

        // The configuration parser consumes only the JSON prefix, leaving the
        // stream at the first byte of the serialized model. The configuration
        // has no default constructor, so it is created straight from the
        // stream. `!*ptr` asks the config whether it is invalid.
        result->configuration = std::make_unique<config>(stream);
        if (!*result->configuration) return nullptr;

        // boost::read() then consumes the remaining serialized model bytes.
        result->model = std::make_unique<boost>();
        if (!result->model->read(stream)) return nullptr;

        // A model payload is exactly [JSON configuration][serialized model].
        // Do not silently accept bytes appended after the authenticated model.
        if (stream.peek() != std::char_traits<char>::eof()) return nullptr;

        // Finally create the predictor that will answer inputs. It keeps
        // references to the model and configuration created above.
        result->predictor = std::make_unique<PhantomX::boost::thinker>(
            *result->model, *result->configuration);
        return result;
    } catch (const std::exception& exception) {
        std::cerr << "model loading threw an exception: " << exception.what() << '\n';
        return nullptr;
    }
}

// Loads the optional startup model from a file. The file has the same layout
// as a model message. This function never ends the program: on any problem it
// writes the reason to std::cerr and returns nullptr, and the caller carries
// on without a model.
std::unique_ptr<loaded_model> load_model_file(const std::string& path) {
    // Open in binary mode so no bytes are altered (matters on Windows).
    std::ifstream file(path, std::ios::in | std::ios::binary);
    if (!file) {
        std::cerr << "startup model file cannot be opened: " << path
                  << "; continuing without a model\n";
        return nullptr;
    }

    // Slurp the entire file into one string: copy everything the file's
    // internal buffer holds into an in-memory stream, then take its text.
    std::ostringstream contents;
    contents << file.rdbuf();

    // Reuse the very same loader that model messages use.
    std::unique_ptr<loaded_model> loaded = load_model(contents.str());
    if (!loaded) {
        std::cerr << "startup model file could not be loaded: " << path
                  << "; continuing without a model\n";
        return nullptr;
    }

    // std::clog is the "informational log" stream; like std::cerr it goes to
    // the error stream and therefore into the log file when one is configured.
    std::clog << "loaded startup model from " << path << '\n';
    return loaded;
}

// ----------------------------------------------------------------------------
//  Shared state: the meeting point between NATS threads and the main thread
// ----------------------------------------------------------------------------

// What the main thread learns when it wakes up. `enum class` is a type whose
// value is exactly one of the listed names.
enum class event_kind {
    shutdown,         // a message arrived on the shutdown subject
    connection_lost,  // the NATS connection was closed for good
    new_model,        // a model signal: `payload` holds the model message
    input             // an input sample: `payload` holds the input message
};

// One thing for the main thread to do.
struct event {
    event_kind kind;
    std::string payload;  // only used by new_model and input
};

// All data shared between the NATS callback threads and the main thread.
// Every member function takes the mutex, so callers never need to lock.
class shared_state {
public:
    // --- Called by NATS callback threads (they only DROP things off) -------

    // Stores a model message. If an older model message is still waiting to be
    // picked up, it is overwritten: the newest signal always wins.
    void post_model(std::string payload) {
        {
            // lock_guard locks the mutex now and unlocks it automatically when
            // the surrounding braces end, even if an exception happens.
            std::lock_guard<std::mutex> lock(mutex_);
            pending_model_ = std::move(payload);  // replaces any older one
        }
        // Ring the bell AFTER unlocking so the woken thread can grab the lock
        // right away.
        wake_.notify_one();
    }

    // Queues an input sample (oldest first).
    void post_input(std::string payload) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            inputs_.push_back(std::move(payload));  // goes to the back of the line
        }
        wake_.notify_one();
    }

    // Records that a shutdown was requested.
    void post_shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            shutdown_ = true;
        }
        wake_.notify_one();
    }

    // Records that the NATS connection `closed` is gone for good. Notices
    // about any connection other than the one we currently rely on (see
    // track_connection) are ignored: a connection abandoned after a failed
    // connection attempt also produces a "closed" notice, and that must never
    // be mistaken for losing the live connection.
    void post_connection_closed(natsConnection* closed) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (closed != live_connection_) return;
            connection_closed_ = true;
        }
        wake_.notify_one();
    }

    // Tells the shared state which connection we now rely on. Called by the
    // main thread right after a connection has been established.
    void track_connection(natsConnection* connection) {
        std::lock_guard<std::mutex> lock(mutex_);
        live_connection_ = connection;
    }

    // Stops relying on any connection and clears a "closed" notice that may
    // already have arrived. Called before a failed attempt's connection is
    // closed on purpose.
    void forget_connection() {
        std::lock_guard<std::mutex> lock(mutex_);
        live_connection_ = nullptr;
        connection_closed_ = false;
    }

    // --- Called by the main thread -----------------------------------------

    // Sleeps until there is something to do, then returns it.
    //
    // `model_ready` says whether a usable model exists right now. Inputs are
    // only handed out when it is true; otherwise they stay queued, which is
    // exactly how "inputs wait for the model" is implemented.
    //
    // When several things are waiting, the order of importance is:
    //   shutdown  >  connection lost  >  new model  >  input
    // so urgent signals are never stuck behind a long queue of inputs.
    event wait_for_event(bool model_ready) {
        // unique_lock is like lock_guard but can be released temporarily,
        // which condition_variable::wait needs to do while sleeping.
        std::unique_lock<std::mutex> lock(mutex_);

        // Sleep until the lambda returns true. While asleep the mutex is
        // released so callbacks can add work; on every wake-up the lambda is
        // re-checked (this also protects against "spurious" wake-ups).
        wake_.wait(lock, [&] {
            return shutdown_ || connection_closed_ || pending_model_.has_value() ||
                   (model_ready && !inputs_.empty());
        });

        // Something is ready. Hand out the most important thing first.
        if (shutdown_) return {event_kind::shutdown, {}};
        if (connection_closed_) return {event_kind::connection_lost, {}};
        if (pending_model_.has_value()) {
            // Move the payload out (cheap, no copy) and mark nothing pending.
            event result{event_kind::new_model, std::move(*pending_model_)};
            pending_model_.reset();
            return result;
        }
        // Otherwise the wake-up was caused by a queued input: take the oldest.
        event result{event_kind::input, std::move(inputs_.front())};
        inputs_.pop_front();
        return result;
    }

    // True if something more important than the current work has shown up:
    // a shutdown, a lost connection, or a NEWER model signal. The main thread
    // asks this before and after the slow steps so it can abandon work early.
    // It does not remove anything; wait_for_event() does that afterwards.
    bool interrupted() {
        std::lock_guard<std::mutex> lock(mutex_);
        return shutdown_ || connection_closed_ || pending_model_.has_value();
    }

private:
    std::mutex mutex_;                          // protects every member below
    std::condition_variable wake_;              // the "something happened" bell
    std::optional<std::string> pending_model_;  // newest unprocessed model message
    std::deque<std::string> inputs_;            // input samples waiting their turn
    bool shutdown_ = false;                     // shutdown message seen?
    bool connection_closed_ = false;            // connection permanently lost?
    natsConnection* live_connection_ = nullptr; // the connection we rely on (see track_connection)
};

// ----------------------------------------------------------------------------
//  NATS callbacks (run on NATS library threads, so they must stay tiny)
// ----------------------------------------------------------------------------

// How many unfinished transfers a receiver tracks at once. Each chunked
// subject has exactly ONE publisher, which sends one transfer after another,
// so one is enough. When a new transfer starts while the previous one is
// still unfinished (say the publisher crashed halfway and restarted), the old
// one is abandoned. Raise this number only if a second program ever starts
// publishing on the same subject.
constexpr std::size_t kMaxOpenTransfers = 1;

// Everything a chunked subject's callback needs: where to deliver finished
// payloads (`state`) and the receiver that glues chunks together. The receiver
// is only ever touched by that subscription's callback, which NATS runs on one
// thread at a time, so it needs no mutex.
struct chunk_inbox {
    shared_state* state;
    PhantomX::Chunks::receiver chunks;

    chunk_inbox(shared_state& shared, std::uint64_t max_payload_bytes)
        : state(&shared), chunks(max_payload_bytes, kMaxOpenTransfers) {}
};

// Called by NATS for every message on the model subject. `closure` is the
// pointer we handed to NATS when subscribing: here it is our chunk_inbox. The
// unnamed parameters (connection, subscription) are ones we do not need.
//
// Each message is ONE CHUNK of a model payload. Only when the last chunk has
// arrived and the checksum matches does the callback hand the whole payload to
// the main thread (a "model signal"); until then nothing happens.
void on_model_message(natsConnection*, natsSubscription*, natsMsg* message, void* closure) {
    auto* inbox = static_cast<chunk_inbox*>(closure);
    // An exception must never escape into the NATS C library's thread (that
    // would terminate the whole program), so everything is caught here.
    try {
        auto whole = inbox->chunks.add(natsMsg_GetData(message),
                                       natsMsg_GetDataLength(message));
        if (whole) inbox->state->post_model(std::move(*whole));
    } catch (const std::exception& exception) {
        std::cerr << "model chunk handling failed: " << exception.what() << '\n';
    }
    natsMsg_Destroy(message);  // we own the message now; free it when done
}

// Called by NATS for every message on the input subject. Same idea as the
// model callback: one message is one chunk; a finished payload is queued as
// one input sample.
void on_input_message(natsConnection*, natsSubscription*, natsMsg* message, void* closure) {
    auto* inbox = static_cast<chunk_inbox*>(closure);
    try {
        auto whole = inbox->chunks.add(natsMsg_GetData(message),
                                       natsMsg_GetDataLength(message));
        if (whole) inbox->state->post_input(std::move(*whole));
    } catch (const std::exception& exception) {
        std::cerr << "input chunk handling failed: " << exception.what() << '\n';
    }
    natsMsg_Destroy(message);
}

// Called by NATS for every message on the shutdown subject.
void on_shutdown_message(natsConnection*, natsSubscription*, natsMsg* message, void* closure) {
    static_cast<shared_state*>(closure)->post_shutdown();  // payload is ignored
    natsMsg_Destroy(message);
}

// Called by NATS once the connection is closed for good (for example after it
// ran out of reconnection attempts). Without this, the main thread would sleep
// forever on a dead connection.
void on_connection_closed(natsConnection* connection, void* closure) {
    static_cast<shared_state*>(closure)->post_connection_closed(connection);
}

// ----------------------------------------------------------------------------
//  NATS setup
// ----------------------------------------------------------------------------

// Owns the NATS objects so that EVERY way out of the program (early error or
// normal shutdown) cleans them up automatically in the destructor (the special
// function C++ runs when an object goes out of scope). Destroying a null
// pointer is harmless in the NATS API, so half-built sets are fine.
struct nats_resources {
    natsConnection* connection = nullptr;
    natsSubscription* model = nullptr;
    natsSubscription* input = nullptr;
    natsSubscription* shutdown = nullptr;

    // Copying would lead to double cleanup, so copying is forbidden.
    nats_resources() = default;
    nats_resources(const nats_resources&) = delete;
    nats_resources& operator=(const nats_resources&) = delete;

    ~nats_resources() {
        // Close first so no more callbacks can start, then free everything.
        if (connection != nullptr) natsConnection_Close(connection);
        natsSubscription_Destroy(model);
        natsSubscription_Destroy(input);
        natsSubscription_Destroy(shutdown);
        natsConnection_Destroy(connection);
    }
};

// Creates one callback subscription: "call `handler` for every message on
// `subject`". Returns false (after printing why) on failure.
//
//   closure       any pointer; NATS hands it back to `handler` on every call
//                 (the model/input subjects pass their chunk_inbox, the
//                 shutdown subject passes the shared_state).
//   pending_bytes how many bytes NATS may queue for this subscription before
//                 dropping messages. 0 keeps the library default; a positive
//                 value raises the byte limit and removes the message-count
//                 limit (-1 means "unlimited" to NATS).
bool subscribe(natsConnection* connection, natsSubscription*& subscription,
               const std::string& subject, natsMsgHandler handler,
               void* closure, int pending_bytes, const char* what) {
    natsStatus status = natsConnection_Subscribe(
        &subscription, connection, subject.c_str(), handler, closure);
    if (status == NATS_OK && pending_bytes > 0) {
        status = natsSubscription_SetPendingLimits(subscription, -1, pending_bytes);
    }
    if (status != NATS_OK) {
        std::cerr << what << " subscription failed: " << natsStatus_GetText(status) << '\n';
        return false;
    }
    return true;
}

// Connects to NATS and subscribes to the three incoming subjects, retrying as
// configured by the "retry" object of the runtime JSON. Only call this after
// the whole runtime configuration has been checked.
//
// Each attempt builds a completely fresh connection and fresh subscriptions. A
// failed attempt (the connection failed, or one of the three subscriptions
// did) is cleaned up BEFORE the pause, so retrying never leaks sockets or
// leaves callbacks attached to an abandoned connection.
//
// `model_inbox` and `input_inbox` are the chunk reassemblers of the model and
// input subjects. NATS keeps raw pointers to them, so the caller must keep
// them alive longer than `nats` (see main()).
//
// Returns true when connected and subscribed, false when all attempts failed.
bool connect_and_subscribe(const runtime_config& settings, shared_state& state,
                           chunk_inbox& model_inbox, chunk_inbox& input_inbox,
                           nats_resources& nats) {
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
        // callback. Each step runs only if the previous one succeeded (status
        // still NATS_OK).
        natsOptions* options = nullptr;
        natsStatus status = natsOptions_Create(&options);
        if (status == NATS_OK) status = natsOptions_SetURL(options, settings.url.c_str());
        if (status == NATS_OK) status = natsOptions_SetClosedCB(options, on_connection_closed, &state);
        if (status == NATS_OK) {
            status = natsConnection_Connect(&nats.connection, options);
            if (status == NATS_OK) {
                // Tell the shared state which connection we now rely on, so a
                // close notice about it is treated as a real problem.
                state.track_connection(nats.connection);
            }
        }
        natsOptions_Destroy(options);  // the options object is no longer needed

        bool attempt_succeeded = false;
        if (status != NATS_OK) {
            std::cerr << "NATS attempt " << attempt << " of " << settings.retry_attempts
                      << " failed: " << natsStatus_GetText(status) << '\n';
        } else {
            // `&&` stops at the first failure, so we never subscribe after an
            // error. subscribe() has already printed the reason on failure.
            attempt_succeeded =
                subscribe(nats.connection, nats.model, settings.model_subject,
                          on_model_message, &model_inbox, settings.model_pending_bytes, "model") &&
                subscribe(nats.connection, nats.input, settings.input_subject,
                          on_input_message, &input_inbox, settings.input_pending_bytes, "input") &&
                subscribe(nats.connection, nats.shutdown, settings.shutdown_subject,
                          on_shutdown_message, &state, 0, "shutdown");
            if (!attempt_succeeded) {
                std::cerr << "NATS attempt " << attempt << " of " << settings.retry_attempts
                          << " failed while subscribing\n";
            }
        }

        if (attempt_succeeded) {
            std::clog << "connected to NATS on attempt " << attempt << '\n';
            return true;
        }

        // This attempt failed: tear down whatever got built.
        if (nats.connection != nullptr) {
            // Stop tracking it FIRST. Closing it makes NATS send a "connection
            // closed" notice, and that notice must not be mistaken for a lost
            // connection. This also clears any notice that already arrived.
            state.forget_connection();
            natsConnection_Close(nats.connection);
            natsConnection_Destroy(nats.connection);
            nats.connection = nullptr;
        }
        natsSubscription_Destroy(nats.model);
        natsSubscription_Destroy(nats.input);
        natsSubscription_Destroy(nats.shutdown);
        nats.model = nullptr;
        nats.input = nullptr;
        nats.shutdown = nullptr;

        // Pause before the next attempt (but not after the last one).
        if (attempt < settings.retry_attempts) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
    }
    return false;
}

// ----------------------------------------------------------------------------
//  Processing
// ----------------------------------------------------------------------------

// Answers ONE input sample with the given model.
//
// Returns false only when publishing failed, which is fatal for the service.
// It returns true when the sample was answered, was malformed, or was
// abandoned because a newer signal arrived; none of those stop the service.
bool process_input(const std::string& payload, loaded_model& active,
                   shared_state& state, natsConnection* connection,
                   const std::string& output_subject) {
    // Reject malformed input without invoking the predictor or publishing
    // a partial result. The service keeps running.
    indexes sample;
    if (!decode_input(payload, sample)) {
        std::cerr << "discarded malformed input sample\n";
        return true;
    }

    // Interruption point 1 (BEFORE predict): do not even start if a model
    // signal or shutdown is already waiting.
    if (state.interrupted()) {
        std::cerr << "abandoned an input before predicting: newer signal arrived\n";
        return true;
    }

    // The slow step. Once it starts it cannot be stopped from outside.
    const auto predictions = active.predictor->predict(sample);

    // Interruption point 2 (AFTER predict): a signal that arrived while we
    // were thinking means this result is outdated (or we are shutting down),
    // so it is dropped instead of being encoded and published.
    if (state.interrupted()) {
        std::cerr << "abandoned an input after predicting: newer signal arrived\n";
        return true;
    }

    // Turn the result into bytes. Keep `output` alive through Publish and
    // Flush because it is the complete message body sent to NATS.
    const std::string output = encode_predictions(predictions);

    // The result may be bigger than one NATS message can hold, so it is sent
    // as a chunked transfer (see <chunk_transfer.hpp>). publish() cuts it into
    // chunks and waits until the NATS server has really received all of them,
    // so failures show up here and not later. A result that fits into one chunk
    // is simply a transfer of one chunk.
    const natsStatus status = PhantomX::Chunks::publish(connection, output_subject, output);
    if (status != NATS_OK) {
        std::cerr << "failed to publish prediction: " << natsStatus_GetText(status) << '\n';
        return false;
    }
    return true;
}

// The main loop. Returns the process exit status (see the header comment).
// `initial` is the model preloaded from the optional startup file, or an empty
// pointer when there is none.
int serve(const runtime_config& settings, shared_state& state,
          natsConnection* connection, std::unique_ptr<loaded_model> initial) {
    // The model currently in use. Starts as the startup model (or nothing).
    // Ownership moves from `initial` into `current`.
    //
    // If a model signal arrived while the startup file was loading, nothing
    // special is needed: wait_for_event() always hands out a pending model
    // BEFORE any input, so the loop below drops this startup model and loads
    // the newer one before a single input is answered.
    std::unique_ptr<loaded_model> current = std::move(initial);

    // Loop forever; the only ways out are the `return` statements below.
    for (;;) {
        // Sleep until something needs doing. Inputs are only handed out while
        // a model exists (`current != nullptr`); otherwise they simply wait in
        // the queue.
        event next = state.wait_for_event(current != nullptr);

        switch (next.kind) {
            case event_kind::shutdown:
                return 0;  // the one and only exit with status 0

            case event_kind::connection_lost:
                std::cerr << "NATS connection was closed\n";
                return 1;

            case event_kind::new_model: {
                // Drop the old model immediately. From now on inputs wait,
                // even if this load fails.
                current.reset();

                // Do the (slow, uninterruptible) load.
                std::unique_ptr<loaded_model> candidate = load_model(next.payload);
                if (!candidate) {
                    std::cerr << "received model could not be loaded; waiting for another\n";
                    break;  // leave the switch; `current` stays empty
                }

                // Loading cannot be interrupted halfway, so check afterwards:
                // if a newer model signal (or shutdown) came in meanwhile,
                // this model is already outdated. Throw it away; the next trip
                // around the loop picks up the newer signal.
                if (state.interrupted()) {
                    std::cerr << "discarded a freshly loaded model: newer signal arrived\n";
                    break;
                }

                // The load succeeded and nothing newer is waiting: use it.
                current = std::move(candidate);
                break;
            }

            case event_kind::input:
                // `*current` is safe here because wait_for_event() only
                // returns an input when a model exists.
                if (!process_input(next.payload, *current, state, connection,
                                   settings.output_subject)) {
                    return 1;  // publishing failed: fatal
                }
                break;
        }
    }
}

// ----------------------------------------------------------------------------
//  Command line (options, version, author and the help text)
// ----------------------------------------------------------------------------

// The name the program calls itself in messages (it matches the executable
// that CMakeLists.txt builds).
constexpr const char* kProgramName = "phantomx-thinker";

// The author/designer printed by -a / --author.
constexpr const char* kAuthor = "Ugwu Valentine .N";

// The version printed by -v / --version. CMakeLists.txt passes the three
// numbers of `project(PhantomXThinker VERSION ...)` in as macros, so bumping
// the version there is all that is needed. PX_STR turns a macro's VALUE into
// text (the two-step form is the standard trick that makes this work).
#define PX_STR_(x) #x
#define PX_STR(x)  PX_STR_(x)
#if defined(PHANTOMX_THINKER_VERSION_MAJOR) && \
    defined(PHANTOMX_THINKER_VERSION_MINOR) && \
    defined(PHANTOMX_THINKER_VERSION_PATCH)
constexpr const char* kVersion =
    PX_STR(PHANTOMX_THINKER_VERSION_MAJOR) "."
    PX_STR(PHANTOMX_THINKER_VERSION_MINOR) "."
    PX_STR(PHANTOMX_THINKER_VERSION_PATCH);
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
// If you change the runtime JSON format, update this text, the template in
// the big comment at the top of this file, and read_runtime_config() together.
void print_help() {
    std::cout << kProgramName << ' ' << kVersion
              << " - a NATS prediction service for PhantomX boosting models\n";

    std::cout << R"HELP(
WHAT IT DOES
  Listens on NATS (a lightweight messaging system: programs publish to named
  "subjects" and others subscribe to them) for serialized models and for input
  samples, answers every input with a list of weighted predictions, and keeps
  running until it receives a shutdown message.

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
  out (the four "limits" may be the word "default").

  {
    "nats": {"address": "127.0.0.1", "port": 4222},
    "subjects": {
      "input": "phantomx.input",
      "model": "phantomx.model",
      "output": "phantomx.predictions",
      "shutdown": "phantomx.shutdown"
    },
    "retry": {"delay_ms": 1000, "attempts": 5},
    "limits": {
      "max_model_bytes": "default",
      "max_input_bytes": 67108864,
      "model_pending_bytes": "default",
      "input_pending_bytes": "default"
    },
    "model": "/path/to/startup-model.bin",
    "log": "/path/to/phantomx-thinker.log"
  }

REQUIRED VALUES (twelve)
  nats.address          text, not empty. With nats.port it forms the NATS URL
                        nats://address:port
  nats.port             whole number from 1 to 65535.
  subjects.input        subject on which input samples arrive.
  subjects.model        subject on which models arrive.
  subjects.output       subject on which predictions are published.
  subjects.shutdown     subject on which the stop signal arrives.
                        The four subjects must not be empty; they are used
                        exactly as written.
  retry.attempts        TOTAL number of connection attempts, 1 or more (the
                        first try counts as attempt 1).
  retry.delay_ms        pause between attempts in milliseconds, 0 or more (0 =
                        try again at once). More than one hour is capped at
                        one hour, with a warning in the log.
  limits.max_model_bytes
  limits.max_input_bytes
  limits.model_pending_bytes
  limits.input_pending_bytes
                        sizes in BYTES: each is a whole number of bytes (1 or
                        more) or the string "default". See LIMITS.

  A missing member, null, a wrong type, a negative or fractional number, or a
  zero where 1 or more is needed stops the program at startup with exit
  status 1 and an explanation.

LIMITS
  max_model_bytes       Largest model payload accepted; a transfer announcing
                        more is refused. Default: 1073741824 (1 GiB).
  max_input_bytes       Largest input payload accepted, same effect.
                        Default: 67108864 (64 MiB).
  model_pending_bytes   How many bytes NATS may queue for the MODEL
                        subscription while we are busy. When the queue is full
                        NATS silently drops messages ("slow consumer"), and a
                        dropped chunk ruins the whole transfer, so keep it
                        comfortably larger than the burst a sender can
                        produce. At most 2147483647 (NATS takes an int).
                        Default: 1073741824 (1 GiB).
  input_pending_bytes   The same queue limit for the INPUT subscription (same
                        maximum). Default: 134217728 (128 MiB).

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
  unless configured otherwise), so the model, input and output subjects carry
  their payloads as numbered CHUNKS, each starting with a small header, with a
  CRC-32 checksum. Whoever publishes on subjects.model or subjects.input, and
  whoever reads subjects.output, MUST use the same framing (see
  chunk_transfer.hpp), even for a tiny payload (one chunk). An incomplete,
  out-of-order or corrupted transfer is logged and dropped; NATS never
  redelivers, so the sender must send it again. Exactly ONE program should
  publish on each of the model and input subjects. The shutdown subject is NOT
  chunked.

MESSAGES (payload = the reassembled bytes)
  Model (subjects.model):    [JSON configuration][serialized boost model]
  Input (subjects.input):    uint64_t count, then int32_t indexes[count]
  Output (subjects.output):  uint64_t count, then count times:
                             uint64_t label.args[8], double weight
                             sorted by descending weight (ties: label order)
  Shutdown (subjects.shutdown): any message at all, even an empty one.

BEHAVIOUR
  - Inputs that arrive while there is no usable model are queued, not
    answered and not thrown away; they are answered once a model has loaded.
  - Every complete model message replaces the current model (the startup model
    included). The old model is dropped the moment the new message is taken,
    so no input is ever answered by a replaced model. A newer model message
    overrides one that is still loading. A corrupt model is logged and the
    service keeps running without a model until a good one arrives.
  - A model or shutdown message that arrives while an input is being
    processed abandons that input (its result is not published); the
    prediction call itself, once started, runs to completion.
  - Connecting is retried as set by "retry". Once connected the program does
    not reconnect: losing the connection for good is fatal.

EXIT STATUSES
  0   a message arrived on subjects.shutdown, or -h, -v or -a was given and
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

} // namespace

int main(int argc, char* argv[]) {
    // Run with nothing at all: point the user at the help text.
    if (argc < 2) {
        std::cerr << "no arguments given; run '" << kProgramName
                  << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 0: understand the command line.
    command_line options;
    std::string error;
    if (!parse_command_line(argc, argv, options, error)) {
        std::cerr << error << "\nrun '" << kProgramName
                  << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // The information options need no configuration file, so they are
    // answered before anything is read. Help wins over the others.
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

    // Deployment-specific addresses and subjects must come from the supplied
    // JSON file, so -c / --config is mandatory for real work.
    if (!options.config_path.has_value()) {
        std::cerr << "missing required option -c/--config <runtime-config.json>\n"
                     "run '" << kProgramName << " -h' or '" << kProgramName
                  << " --help' for more information\n";
        return 2;
    }

    // Step 1: read and validate the runtime JSON. Errors here still go to the
    // normal console because the log file name is not known yet.
    runtime_config settings;
    if (!read_runtime_config(*options.config_path, settings, error)) {
        std::cerr << error << '\n';
        return 1;
    }

    // Step 2: optional log redirect. A failure is only a warning; because the
    // redirect leaves stderr untouched when it fails, the warning is still
    // visible on the console.
    if (settings.log_file) {
        std::string log_error;
        if (!redirect_stderr(*settings.log_file, log_error)) {
            std::cerr << "warning: " << log_error
                      << "; continuing with the normal error output\n";
        }
    }

    // Declaration order matters: locals are destroyed in reverse order, so
    // `nats` (which stops all callbacks) is cleaned up BEFORE `state` and the
    // two chunk inboxes, which the callbacks use. That way no callback can
    // touch a destroyed object.
    shared_state state;
    // The size limits come from the "limits" object of the runtime JSON.
    chunk_inbox model_inbox(state, settings.max_model_bytes);  // reassembles model chunks
    chunk_inbox input_inbox(state, settings.max_input_bytes);  // reassembles input chunks
    nats_resources nats;

    // Step 3: connect (retrying as configured by the "retry" object) only after
    // the complete runtime configuration has been checked. Connecting BEFORE the startup model is loaded means inputs that
    // arrive during a slow load are queued instead of being lost.
    if (!connect_and_subscribe(settings, state, model_inbox, input_inbox, nats)) {
        std::cerr << "unable to connect to NATS after " << settings.retry_attempts
                  << " attempts\n";
        return 1;
    }

    // Step 4: optional startup model. Failure is logged inside
    // load_model_file() and leaves `initial` empty; it never stops the program.
    std::unique_ptr<loaded_model> initial;
    if (settings.model_file) initial = load_model_file(*settings.model_file);

    // Step 5: run until a shutdown message (status 0) or a fatal error
    // (status 1). Returning from main destroys `nats`, the chunk inboxes and
    // `state` as described above.
    return serve(settings, state, nats.connection, std::move(initial));
}
