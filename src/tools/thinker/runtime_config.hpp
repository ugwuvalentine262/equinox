// ============================================================================
//  thinker/runtime_config.hpp
// ============================================================================
//
//  The runtime JSON file given with -c / --config, and the log redirect.
//
//  Runtime configuration (a key repeated within one object is an error):
//
//      {
//        "nats": {"address": "127.0.0.1", "port": 4222},
//        "subjects": {
//          "subscriptions": {
//            "state": "equinox.state",
//            "model": "equinox.model",
//            "shutdown": "equinox.shutdown"
//          },
//          "publications": {
//            "predictions": "equinox.predictions"
//          }
//        },
//        "retry": {"delay_ms": 1000, "attempts": 5},
//        "limits": {
//          "max_model_bytes": "default",
//          "max_state_bytes": 16777216,
//          "model_pending_bytes": "default",
//          "state_pending_bytes": "default"
//        },
//        "model": "/path/to/startup-model.bin",
//        "log": "/path/to/equinox-thinker.log"
//      }
//
//  REQUIRED values (twelve): nats.address, nats.port,
//  subjects.subscriptions.state, subjects.subscriptions.model,
//  subjects.subscriptions.shutdown, subjects.publications.predictions, retry.delay_ms,
//  retry.attempts, limits.max_model_bytes, limits.max_state_bytes,
//  limits.model_pending_bytes and limits.state_pending_bytes. The address and
//  port form the NATS URL `nats://address:port`; subjects are used exactly as
//  supplied. TLS is selected at build time with EQUINOX_ENABLE_ENCRYPTION,
//  rather than through another runtime JSON field. When enabled, the client
//  requires the NATS server to negotiate TLS even though the URL scheme stays
//  `nats://`.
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
//  payloads (see CHUNKED TRANSFERS in nats_service.hpp) may be and how much data NATS may
//  queue for us. Each member is EITHER a whole number of bytes (1 or more)
//  OR the string "default", which selects this program's built-in value
//  (listed below). A missing member, null, zero, a negative or fractional
//  number, a number that is too large, or any other string makes the program
//  stop at startup with exit status 1 and an explanation.
//
//    "max_model_bytes"      Largest model payload accepted. A model transfer
//                           announcing more than this is refused, which also
//                           protects us from corrupt chunk headers.
//                           Built-in default: 16777216 (16 MiB).
//
//    "max_state_bytes"      Largest state payload accepted, with the same
//                           protective effect.
//                           Built-in default: 16777216 (16 MiB).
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
//                           Built-in default: 16777216 (16 MiB).
//
//    "state_pending_bytes"  The same queue limit for the STATE subscription
//                           (same maximum).
//                           Built-in default: 16777216 (16 MiB).
//
//  SIZING NOTE: every built-in default is 16 MiB. A model or state larger than
//  that is refused unless the matching max_* value is raised. A pending limit
//  should leave room above the largest transfer, since chunk headers and any
//  backlog of earlier messages also occupy the queue.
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
//             model message (see processing.hpp). If the file is missing or cannot be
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
// ============================================================================

#ifndef EQUINOX_THINKER_RUNTIME_CONFIG_HPP
#define EQUINOX_THINKER_RUNTIME_CONFIG_HPP

#include <cstdint>             // fixed-size integers such as std::uint64_t
#include <optional>            // std::optional ("a value that may be absent")
#include <string>              // std::string

namespace equinox::thinker {

// Plain bundle of the validated values read from the runtime JSON file.
struct runtime_config {
    // "nats://address:port"; TLS is required when the binary was built with
    // EQUINOX_ENABLE_ENCRYPTION=ON.
    std::string url;
    std::string state_subject;        // where state samples arrive
    std::string model_subject;        // where model messages arrive
    std::string predictions_subject;  // where predictions are published
    std::string shutdown_subject;     // where the stop signal arrives

    // The "retry" object: how hard we try to reach the NATS server at startup.
    std::uint64_t retry_delay_ms = 0;   // pause between connection attempts
    std::uint64_t retry_attempts = 0;   // total number of connection attempts (1 or more)

    // The "limits" object, already resolved: a "default" in the JSON has been
    // replaced by the built-in value, so these always hold real byte counts.
    std::uint64_t max_model_bytes = 0;   // largest reassembled model, in bytes
    std::uint64_t max_state_bytes = 0;   // largest reassembled state, in bytes
    int model_pending_bytes = 0;         // NATS queue limit in bytes, model subscription
    int state_pending_bytes = 0;         // NATS queue limit in bytes, state subscription

    // std::optional<T> holds either a T or "nothing". An empty optional means
    // the JSON did not ask for that feature (field absent or null).
    std::optional<std::string> model_file;  // startup model path, if any
    std::optional<std::string> log_file;    // stderr redirect path, if any
};

// Reads and validates the runtime JSON file. False (with `error` set) on failure.
bool read_runtime_config(const std::string& path, runtime_config& result,
                         std::string& error);

// Appends everything written to stderr to the file at `path`. False (with
// `error` set, and stderr unchanged) on failure.
bool redirect_stderr(const std::string& path, std::string& error);

}  // namespace equinox::thinker

#endif  // EQUINOX_THINKER_RUNTIME_CONFIG_HPP
