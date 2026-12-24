// ============================================================================
//  thinker/runtime_config.cpp
// ============================================================================
//
//  Implementation of <runtime_config.hpp>.
// ============================================================================

#include "runtime_config.hpp"

#include <json_utils.hpp>      // equinox::parse_no_duplicates (the common folder)

#include <cstdio>              // std::fopen, std::freopen, stderr (C file API)
#include <fstream>             // std::ifstream (reading files)
#include <limits>              // std::numeric_limits (largest int / 64-bit number)
#include <sstream>             // std::istringstream/ostringstream (in-memory streams)

namespace equinox::thinker {

using json = nlohmann::json;         // shorter name for the JSON type

// Helpers used only inside this file. The anonymous namespace keeps other
// files from seeing them (or colliding with them).
namespace {

// Built-in default values for the four members of the "limits" object. A
// member written as the string "default" in the runtime JSON receives the
// matching value below. (See the "limits" description in runtime_config.hpp
// for what each number controls.)
//
// All four are 16 MiB (16 * 1024 * 1024 = 16777216 bytes). `16 << 20` means
// "16 shifted left by 20 bits", which is 16 * 2^20. The std::uint64_t{...}
// makes the shift happen in 64-bit arithmetic.
//
// The four values happen to be equal, but they stay separate constants because
// they control different things and can be tuned independently.

// Largest reassembled MODEL payload accepted. A bigger model is refused, so
// deployments with bigger models must set limits.max_model_bytes explicitly.
constexpr std::uint64_t kDefaultMaxModelBytes = std::uint64_t{16} << 20;  // 16 MiB

// Largest reassembled STATE payload (the JSON request) accepted.
constexpr std::uint64_t kDefaultMaxStateBytes = std::uint64_t{16} << 20;  // 16 MiB

// Most message data NATS may queue for the MODEL subscription while our
// callback is busy. Messages beyond this are dropped ("slow consumer"). The
// queued chunks include their headers, so a model close to max_model_bytes
// may need a larger pending limit if it arrives faster than we process it.
constexpr std::uint64_t kDefaultModelPendingBytes = std::uint64_t{16} << 20;  // 16 MiB

// The same queue limit for the STATE subscription. It is shared by every
// chunk still waiting, including those of several states sent back to back.
constexpr std::uint64_t kDefaultStatePendingBytes = std::uint64_t{16} << 20;  // 16 MiB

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

}  // namespace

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
        // Copy the whole file into one string, then parse that text into a
        // JSON tree. A repeated key in ANY object is refused: otherwise the
        // later value would silently win (say, a second "port").
        std::ostringstream contents;
        contents << file.rdbuf();
        const json root = parse_no_duplicates(contents.str());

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

        // "subjects" is split by direction, and both halves must be objects:
        //   "subscriptions"  subjects this service LISTENS on
        //   "publications"   subjects this service SENDS to
        // This is checked first, because at() below would throw on a missing key.
        if (!subjects.contains("subscriptions") || !subjects.at("subscriptions").is_object() ||
            !subjects.contains("publications") || !subjects.at("publications").is_object()) {
            error = "runtime configuration requires object members "
                    "subjects.subscriptions and subjects.publications";
            return false;
        }

        // Short names for the two halves (references, so nothing is copied).
        const json& subscriptions = subjects.at("subscriptions");
        const json& publications = subjects.at("publications");

        // Every required member must exist AND have the right JSON type.
        if (!nats.contains("address") || !nats.at("address").is_string() ||
            !nats.contains("port") || !nats.at("port").is_number_integer() ||
            !subscriptions.contains("state") || !subscriptions.at("state").is_string() ||
            !subscriptions.contains("model") || !subscriptions.at("model").is_string() ||
            !subscriptions.contains("shutdown") || !subscriptions.at("shutdown").is_string() ||
            !publications.contains("predictions") || !publications.at("predictions").is_string()) {
            error = "runtime configuration requires nats.address, nats.port, "
                    "subjects.subscriptions.state, subjects.subscriptions.model, "
                    "subjects.subscriptions.shutdown, and subjects.publications.predictions";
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
        result.state_subject = subscriptions.at("state").get<std::string>();
        result.model_subject = subscriptions.at("model").get<std::string>();
        result.predictions_subject = publications.at("predictions").get<std::string>();
        result.shutdown_subject = subscriptions.at("shutdown").get<std::string>();

        // An empty subject name would make NATS reject the subscription later;
        // catching it here gives a clearer message.
        if (result.state_subject.empty() || result.model_subject.empty() ||
            result.predictions_subject.empty() || result.shutdown_subject.empty()) {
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

        // Read all four limits. The || chain stops at the first failure, and
        // `error` then describes that member.
        //
        // The two max_* values go straight into `result`. The two *_pending
        // values are read into 64-bit temporaries first, because `result`
        // stores them as `int` and they must be range-checked beforehand.
        std::uint64_t model_pending = 0;
        std::uint64_t state_pending = 0;
        if (!read_limit(limits, "max_model_bytes", kDefaultMaxModelBytes, largest_size,
                        result.max_model_bytes, error) ||
            !read_limit(limits, "max_state_bytes", kDefaultMaxStateBytes, largest_size,
                        result.max_state_bytes, error) ||
            !read_limit(limits, "model_pending_bytes", kDefaultModelPendingBytes, largest_int,
                        model_pending, error) ||
            !read_limit(limits, "state_pending_bytes", kDefaultStatePendingBytes, largest_int,
                        state_pending, error)) {
            return false;
        }
        // Safe: both values were checked to be at most the largest int.
        result.model_pending_bytes = static_cast<int>(model_pending);
        result.state_pending_bytes = static_cast<int>(state_pending);

        // The two optional root members. Note the names: "model" here is the
        // root-level startup file, not subjects.subscriptions.model (the NATS subject).
        if (!read_optional_path(root, "model", result.model_file, error)) return false;
        if (!read_optional_path(root, "log", result.log_file, error)) return false;

        return true;
    } catch (const std::exception& exception) {
        // Thrown for syntax errors and repeated keys; `what()` says which.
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

}  // namespace equinox::thinker
