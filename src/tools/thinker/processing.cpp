// ============================================================================
//  thinker/processing.cpp
// ============================================================================
//
//  Implementation of <processing.hpp>.
// ============================================================================

#include "processing.hpp"

#include <json_utils.hpp>      // equinox::parse_no_duplicates (the common folder)

#include <fstream>             // std::ifstream (reading files)
#include <iostream>            // std::cerr and std::clog (error/log streams)
#include <sstream>             // std::istringstream/ostringstream (in-memory streams)
#include <utility>             // std::move, std::pair

#include <chunk_transfer.hpp>  // equinox::chunks::publish / ::receiver: splitting big payloads
#include <state.hpp>           // equinox::state: the facts one state message asks us to predict from
#include <thinker/boost.hpp>   // equinox::thinker::boost, the PREDICTION side

namespace equinox::thinker {

using json = nlohmann::json;         // shorter name for the JSON type

// Helpers used only inside this file. The anonymous namespace keeps other
// files from seeing them (or colliding with them).
namespace {

// ----------------------------------------------------------------------------
//  State message decoding
// ----------------------------------------------------------------------------
//
// A state message is one JSON object with two required members:
//
//     {
//       "hyperparameters": { ... },   -> thinker::boost::hyperparams::load()
//       "state":           { ... }    -> equinox::state constructor
//     }
//
// This file does NOT check the contents of either member itself. Each one is
// handed to the class that owns its format, so the rules live in one place.
// That includes the upper limit on "max_tree_prediction" (10000), which
// hyperparams::load() enforces.

// One state message after it has been checked and converted.
struct request {
    // The settings for the thinker. Default-constructed here, then filled by
    // load() from the member "hyperparameters".
    equinox::thinker::boost::hyperparams settings;

    // The facts to predict from, built from the member "state".
    equinox::state facts;
};

// Turns the text of one state message into a `request`. Returns false with a
// reason in `error` if anything is wrong. Other top-level members are ignored.
//
// A repeated key in any object, however deeply nested, is an error.
bool decode_state_message(const std::string& payload, request& result, std::string& error) {
    try {
        // Throws on a repeated key or malformed JSON, including trailing
        // text after the object.
        const json root = parse_no_duplicates(payload);

        // Both members must be present before either one is looked at.
        if (!root.is_object() || !root.contains("hyperparameters") ||
            !root.contains("state")) {
            error = "state message must be a JSON object with the members "
                    "'hyperparameters' and 'state'";
            return false;
        }

        // Hyperparameters first: they are cheap to check, the state is not.
        //
        // The return value MUST be tested. When the filters are bad, load()
        // resets them to "accept everything" before returning false, so
        // carrying on would answer with tuples the client wanted filtered
        // out. load() has already logged the exact reason to std::clog.
        if (!result.settings.load(root.at("hyperparameters"))) {
            error = "member 'hyperparameters' is not valid";
            return false;
        }

        // The state constructor never throws. On a rule violation it logs the
        // details to std::clog and leaves the object empty, which the boolean
        // conversion reports.
        result.facts = equinox::state(root.at("state"));
        if (!result.facts) {
            error = "member 'state' is not a valid state";
            return false;
        }
        return true;
    } catch (const std::exception& exception) {
        // Parse errors, and anything load() lets through (std::bad_alloc).
        error = exception.what();
        return false;
    }
}

// Builds a brand-new model from one payload holding ONLY the serialized boost
// model. The payload may come from a NATS model message or from the startup
// model file. Returns nullptr on failure.
//
// A model with zero trees is a success: it answers with empty results. That is
// why the model's own boolean conversion is deliberately NOT tested here.
model_ptr load_model(const std::string& payload) {
    // A throwing load (corrupt data, out of memory...) must not crash a
    // long-running service, so catch everything.
    try {
        // Wrap the payload in a stream so the model can read from it.
        std::istringstream stream(payload, std::ios::in | std::ios::binary);

        model_ptr model = std::make_unique<equinox::boost>();
        if (!model->read(stream)) return nullptr;

        // read() stops right after the model's end marker. Anything left over
        // means this is not the payload we expect.
        if (stream.peek() != std::char_traits<char>::eof()) return nullptr;
        return model;
    } catch (const std::exception& exception) {
        std::cerr << "model loading threw an exception: " << exception.what() << '\n';
        return nullptr;
    }
}

// ----------------------------------------------------------------------------
//  Processing
// ----------------------------------------------------------------------------

// Answers ONE state message with the given model.
//
// Returns false only when publishing failed, which is fatal for the service.
// It returns true when the state message was answered, was rejected, or was abandoned
// because a newer signal arrived; none of those stop the service.
bool process_state(const std::string& payload, const equinox::boost& model,
                   shared_state& shared, natsConnection* connection,
                   const std::string& predictions_subject) {
    // Reject a bad state message without thinking or publishing anything.
    request decoded;
    std::string error;
    if (!decode_state_message(payload, decoded, error)) {
        std::cerr << "discarded invalid state message: " << error << '\n';
        return true;
    }

    // Interruption point 1 (BEFORE think): do not even start if a model signal
    // or shutdown is already waiting.
    if (shared.interrupted()) {
        std::cerr << "abandoned a state message before thinking: newer signal arrived\n";
        return true;
    }

    // The JSON text that will be published.
    std::string output;

    // Thinking and exporting allocate memory, so they may throw. One greedy
    // state message must not take the whole service down.
    try {
        // A light object for this state message. It copies nothing: it keeps a
        // const reference to `model` and to `decoded.settings`, which both
        // outlive it. (Passing a temporary or std::move()d settings would not
        // compile.)
        const equinox::thinker::boost thinker(model, decoded.settings);

        // The slow step. The goal id, the filters and both limits all come
        // from the settings above. Once started it cannot be stopped.
        const equinox::thinker::tree::result prediction = thinker.think(decoded.facts);

        // Interruption point 2 (AFTER think): a signal that arrived meanwhile
        // means this result is outdated (or we are shutting down).
        if (shared.interrupted()) {
            std::cerr << "abandoned a state message after thinking: newer signal arrived\n";
            return true;
        }

        // to_json() replaces the content of `output`. The result already
        // knows how many predictions to list ("max_total_prediction", given
        // to it by think()), so no count is passed here. It returns false
        // when the result cannot be written as valid JSON; nothing is sent
        // then.
        if (!prediction.to_json(output)) {
            std::cerr << "discarded a state message: its result cannot be written as JSON\n";
            return true;
        }
    } catch (const std::exception& exception) {
        std::cerr << "discarded a state message: prediction failed: " << exception.what() << '\n';
        return true;
    }

    // The answer may be bigger than one NATS message can hold, so it is sent
    // as a chunked transfer (see <chunk_transfer.hpp>). publish() waits until
    // the NATS server has received every chunk, so failures show up here.
    const natsStatus status = equinox::chunks::publish(connection, predictions_subject, output);
    if (status != NATS_OK) {
        std::cerr << "failed to publish prediction: " << natsStatus_GetText(status) << '\n';
        return false;
    }
    return true;
}

}  // namespace

// Loads the optional startup model from a file. The file has the same layout
// as a model message. This function never ends the program: on any problem it
// writes the reason to std::cerr and returns nullptr, and the caller carries
// on without a model.
model_ptr load_model_file(const std::string& path) {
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
    model_ptr loaded = load_model(contents.str());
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

// The main loop. Returns the process exit status (see processing.hpp).
// `initial` is the model preloaded from the optional startup file, or an empty
// pointer when there is none.
int serve(const runtime_config& settings, shared_state& shared,
          natsConnection* connection, model_ptr initial) {
    // The model currently in use. Starts as the startup model (or nothing).
    // Ownership moves from `initial` into `current`.
    //
    // If a model signal arrived while the startup file was loading, nothing
    // special is needed: wait_for_event() always hands out a pending model
    // BEFORE any state message, so the loop below drops this startup model and loads
    // the newer one before a single state message is answered.
    model_ptr current = std::move(initial);

    // Loop forever; the only ways out are the `return` statements below.
    for (;;) {
        // Sleep until something needs doing. State messages are only handed out while
        // a model exists (`current != nullptr`); otherwise they simply wait in
        // the queue.
        event next = shared.wait_for_event(current != nullptr);

        switch (next.kind) {
            case event_kind::shutdown:
                return 0;  // the one and only exit with status 0

            case event_kind::connection_lost:
                std::cerr << "NATS connection was closed\n";
                return 1;

            case event_kind::new_model: {
                // Drop the old model immediately. From now on state messages wait,
                // even if this load fails.
                current.reset();

                // Do the (slow, uninterruptible) load.
                model_ptr candidate = load_model(next.payload);
                if (!candidate) {
                    std::cerr << "received model could not be loaded; waiting for another\n";
                    break;  // leave the switch; `current` stays empty
                }

                // Loading cannot be interrupted halfway, so check afterwards:
                // if a newer model signal (or shutdown) came in meanwhile,
                // this model is already outdated. Throw it away; the next trip
                // around the loop picks up the newer signal.
                if (shared.interrupted()) {
                    std::cerr << "discarded a freshly loaded model: newer signal arrived\n";
                    break;
                }

                // The load succeeded and nothing newer is waiting: use it.
                current = std::move(candidate);
                break;
            }

            case event_kind::new_state:
                // `*current` is safe here because wait_for_event() only
                // returns a state message when a model exists.
                if (!process_state(next.payload, *current, shared, connection,
                                   settings.predictions_subject)) {
                    return 1;  // publishing failed: fatal
                }
                break;
        }
    }
}

}  // namespace equinox::thinker
