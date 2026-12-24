// ============================================================================
//  learner/runtime_config.cpp
// ============================================================================
//
//  Loading and validating the runtime configuration.
//
// ============================================================================

#include "runtime_config.hpp"

#include <exception>
#include <fstream>
#include <limits>
#include <sstream>

#include <json_utils.hpp>      // equinox::parse_no_duplicates (the ONLY way we parse JSON)

namespace equinox::learner {

// Helpers used only inside this file.
namespace {

// Built-in default values for the three members of the "limits" object (online
// mode). A member written as the string "default" in the runtime JSON receives
// the matching value below. A member written as a number uses that number
// instead, so these constants never cap what the user may ask for.
//
// All three are 16 MiB = 16 * 1024 * 1024 = 16,777,216 bytes.
//
// How the expression works: `<< 24` shifts the number 1 left by 24 binary
// places, which gives 2 to the power 24 = 16,777,216. The 1 is made a 64-bit
// unsigned integer first, so the type matches what read_limit() expects.
// `constexpr` means the value is fixed when the program is compiled.

// Largest trainset message the learner accepts. A chunked transfer that
// announces a bigger total size is refused.
constexpr std::uint64_t kDefaultMaxTrainsetBytes = std::uint64_t{1} << 24;      // 16 MiB

// Largest trained model the learner publishes. A bigger model is logged and
// dropped, and the learner keeps running.
constexpr std::uint64_t kDefaultMaxModelBytes = std::uint64_t{1} << 24;         // 16 MiB

// How many bytes NATS may hold in the trainset subscription's queue while our
// callback is still busy with an earlier chunk. Messages beyond this are
// dropped by NATS, which spoils the whole transfer. This value also has to fit
// in an `int` (at most 2147483647), and 16 MiB easily does.
constexpr std::uint64_t kDefaultTrainsetPendingBytes = std::uint64_t{1} << 24;  // 16 MiB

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

// Reads the OPTIONAL "testset" member: an array of file names. Absent, null
// and [] all mean "no testing". Anything else that is not an array of
// non-empty strings is a mistake.
bool read_testset_list(const json& root, std::vector<std::string>& result,
                       std::string& error) {
    if (!root.contains("testset") || root.at("testset").is_null()) {
        return true;
    }
    const json& list = root.at("testset");
    if (!list.is_array()) {
        error = "'testset' must be an array of file names";
        return false;
    }
    // Keep the order: the report lists the testsets in the same order.
    for (const json& entry : list) {
        if (!entry.is_string() || entry.get<std::string>().empty()) {
            error = "every 'testset' entry must be a non-empty string";
            return false;
        }
        result.push_back(entry.get<std::string>());
    }
    return true;
}

}  // namespace

// Reads a whole file and parses it as JSON, REFUSING duplicate keys. Every
// file this program parses (runtime configuration, trainset, testsets) comes
// through here. `what` names the kind of file for the error message.
//
// Returns true on success; otherwise false with an explanation in `error`.
bool load_json_file(const std::string& path, const char* what, json& result,
                    std::string& error) {
    // Binary mode: hand the parser the bytes exactly as stored.
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = std::string("cannot open ") + what + " file: " + path;
        return false;
    }

    try {
        // The duplicate checker works on text, so slurp the file first.
        std::ostringstream text;
        text << file.rdbuf();
        result = equinox::parse_no_duplicates(text.str());
        return true;
    } catch (const std::exception& exception) {
        // Syntax error, duplicate key, or out of memory.
        error = std::string("invalid ") + what + " file " + path + ": " + exception.what();
        return false;
    }
}

// Reads and validates the executable's required runtime JSON file. It does not
// touch datasets, models or the network; keeping validation separate from
// those side effects makes startup errors easy to understand.
//
// Returns true on success. On failure it returns false and puts a
// human-readable explanation into `error`.
bool read_runtime_config(const std::string& path, runtime_config& result,
                         std::string& error) {
    // Parse the file (duplicate keys are refused here).
    json root;
    if (!load_json_file(path, "runtime configuration", root, error)) {
        return false;
    }

    // The checks below can still throw (for example on out of memory), so the
    // catch block at the bottom turns any exception into "return false".
    try {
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
            // "model" is always needed. The others are optional, but there
            // must be something to train or something to test.
            if (!read_required_string(root, "model", result.model_file, error) ||
                !read_optional_string(root, "trainset", result.trainset_file, error) ||
                !read_testset_list(root, result.testset_files, error) ||
                !read_optional_string(root, "report", result.report_file, error)) {
                return false;
            }
            if (!result.trainset_file && result.testset_files.empty()) {
                error = "offline configuration requires 'trainset' or a non-empty 'testset'";
                return false;
            }

            // Hyperparameters matter only when we are going to train.
            if (result.trainset_file) {
                if (!root.contains("hyperparameters")) {
                    error = "'hyperparameters' is required when 'trainset' is supplied";
                    return false;
                }
                // The learner does all the validation and logs the reason.
                if (!result.parameters.load(root.at("hyperparameters"))) {
                    error = "invalid 'hyperparameters' (see the message above)";
                    return false;
                }
            }
            return true;
        }

        // ----------------------------- online ----------------------------
        // Online mode has no file names and no hyperparameters: each message
        // brings its own settings and data, and every successfully trained
        // model is published on NATS.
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

        // "subjects" is split by direction: what we SUBSCRIBE to (listen on)
        // and what we PUBLISH on. Both groups are required objects. This must
        // be checked before at() below, which throws on a missing key.
        if (!subjects.contains("subscriptions") || !subjects.at("subscriptions").is_object() ||
            !subjects.contains("publications") || !subjects.at("publications").is_object()) {
            error = "'subjects' requires 'subscriptions' and 'publications' objects";
            return false;
        }
        const json& subscriptions = subjects.at("subscriptions");  // incoming subjects
        const json& publications = subjects.at("publications");    // outgoing subjects

        std::string address;
        std::uint64_t port = 0;
        if (!read_required_string(nats, "address", address, error) ||
            !read_uint64(nats, "port", port, error, true) ||
            !read_required_string(subscriptions, "trainset", result.trainset_subject, error) ||
            !read_required_string(publications, "model", result.model_subject, error) ||
            !read_required_string(subscriptions, "shutdown", result.shutdown_subject, error) ||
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
        // or the string "default" (which means 16 MiB for each of them):
        //
        //   max_trainset_bytes      largest trainset message accepted
        //   max_model_bytes         largest trained model published
        //   trainset_pending_bytes  NATS queue size for the trainset subject
        //
        // The pending limit must also fit an `int`, because that is what the
        // NATS library takes. So it is checked against `largest_int`, while
        // the other two may be anything a 64-bit unsigned number can hold.
        constexpr std::uint64_t largest_int = std::numeric_limits<int>::max();
        constexpr std::uint64_t largest_size = std::numeric_limits<std::uint64_t>::max();
        // read_limit() always writes a 64-bit number, but the config stores
        // the pending limit as an `int`. Read into this temporary first, then
        // convert it once it is known to be in range.
        std::uint64_t trainset_pending = 0;

        // `||` stops at the first failing read, so `error` describes the first
        // bad member.
        if (!read_limit(limits, "max_trainset_bytes", kDefaultMaxTrainsetBytes, largest_size,
                        result.max_trainset_bytes, error) ||
            !read_limit(limits, "max_model_bytes", kDefaultMaxModelBytes, largest_size,
                        result.max_model_bytes, error) ||
            !read_limit(limits, "trainset_pending_bytes", kDefaultTrainsetPendingBytes,
                        largest_int, trainset_pending, error)) {
            return false;
        }
        // Safe: the value was checked to be at most the largest int, so the
        // conversion cannot wrap around into a different number.
        result.trainset_pending_bytes = static_cast<int>(trainset_pending);

        // The address and port form the NATS URL.
        result.nats_url = "nats://" + address + ":" + std::to_string(port);
        return true;
    } catch (const std::exception& exception) {
        // json::parse throws for syntax errors; `what()` describes the problem.
        error = std::string("invalid runtime configuration: ") + exception.what();
        return false;
    }
}

}  // namespace equinox::learner
