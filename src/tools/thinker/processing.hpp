// ============================================================================
//  thinker/processing.hpp
// ============================================================================
//
//  The real work: loading models, answering state messages and the main loop.
//
//  Messages the service RECEIVES
//  -----------------------------
//
//  * Model payloads (subjects.subscriptions.model) contain ONLY the serialized boost
//    model (equinox::boost::write()):
//
//        [serialized boost model]
//
//    There is no configuration in front of it. The boost reader consumes
//    consecutive self-delimiting tree records until clean EOF; any partial or
//    invalid trailing record is rejected, and no bytes or object may follow
//    the model in the same stream. An empty stream is a valid zero-tree model:
//    every state message is then answered with an empty result. The optional
//    "model" file in the runtime configuration has this same layout.
//
//  * State messages (subjects.subscriptions.state) are JSON TEXT, one object:
//
//        {
//          "hyperparameters": {
//            "filters": [
//              {"bindings": [{"index": 0, "constant": 5}], "reject": false}
//            ],
//            "max_tree_prediction": 50,
//            "max_total_prediction": 10,
//            "goal_id": 7
//          },
//          "state": {"concepts": [[10, 1]], "roles": []}
//        }
//
//    Both members are REQUIRED; other top-level members are ignored.
//
//      "hyperparameters"
//                 read by equinox::thinker::boost::hyperparams::load(); see
//                 <thinker/boost.hpp> for every rule. Each of its keys is
//                 optional (a missing one gets its default, so {} is legal
//                 and predicts goal 0), and unknown keys are refused.
//                 "max_tree_prediction" limits accepted tuples per tree
//                 (default 50); "max_total_prediction" limits exported
//                 ensemble predictions (default 50).
//      "state"    the facts to predict from, in the format described in
//                 <state.hpp>.
//
//    A key repeated within one object, here or anywhere inside, REJECTS the
//    state message.
//
//  * Shutdown messages (subjects.subscriptions.shutdown) are plain, unchunked NATS messages
//    that may have any body, even an empty one. Receiving one is the ONLY way to stop the service with exit
//    status 0.
//
//  Messages the service SENDS
//  --------------------------
//
//  * Output payloads (subjects.publications.predictions) are the JSON TEXT produced by
//    equinox::thinker::tree::result::to_json(). See that function in
//    <thinker/tree.hpp> for the exact format and the ordering. A rejected
//    state message (bad JSON, missing member, unusable state, ...) gets NO answer;
//    the reason is logged.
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
//  3. Connect to NATS and subscribe to the model, state and shutdown subjects,
//     retrying as configured by the "retry" object (see "Connecting" above).
//
//  4. If "model" was given, try to load that file. Success means the service
//     starts with a model. Failure is logged and is NOT fatal.
//
//  5. Without a startup model the service starts with "no model" and simply
//     waits. State messages that arrive while there is no usable model are kept
//     in a queue; they are NOT answered and NOT thrown away. They are answered
//     later, as soon as a model has been loaded successfully.
//
//  6. Every COMPLETE model payload on the model subject (a "model signal")
//     triggers a load. (Half-received transfers do not count as a signal.)
//     Models can be replaced any number of times while the service runs. The
//     moment a model signal is taken, the old model is dropped (a model from
//     the startup file included), so no state message is ever answered by a model that
//     has been replaced. State messages wait until the new model has loaded
//     successfully.
//
//  7. If a model signal arrives while an earlier model is still loading, the
//     newer signal OVERRIDES the older one: the older model is discarded as
//     soon as its load step finishes, and the newer model is loaded instead.
//     If a load fails (corrupt message), the service logs the problem, keeps
//     running without a model, and keeps queueing state messages until a good model
//     arrives.
//
//  8. If a model signal (or a shutdown signal) arrives while a state message is
//     being processed, the state message is abandoned as soon as possible. The code
//     looks for such signals right BEFORE and right AFTER the call to
//     think(). The thinking call itself runs to completion once it has
//     started, because the thinker offers no way to stop it halfway. An
//     abandoned state message is dropped: its result is never published, because it
//     would come from an outdated model or from a service that is stopping.
//
//  9. Exit statuses:
//         0  a message arrived on subjects.subscriptions.shutdown (the only way to stop the
//            running service with 0); also -h, -v or -a printed its text
//         1  anything else: bad runtime JSON, no connection and subscriptions
//            after all retry.attempts attempts, the NATS connection was
//            lost, or publishing a prediction failed
//         2  wrong command-line usage (no arguments, an unknown option, a
//            missing option value, or -c/--config repeated or missing)
//
// ============================================================================

#ifndef EQUINOX_THINKER_PROCESSING_HPP
#define EQUINOX_THINKER_PROCESSING_HPP

#include <nats/nats.h>  // the NATS C client library (natsConnection, natsMsg, ...)

#include <memory>              // std::unique_ptr, std::make_unique
#include <string>              // std::string

#include <boost.hpp>           // equinox::boost, the boosting MODEL: what we read from a payload

#include "nats_service.hpp"
#include "runtime_config.hpp"

namespace equinox::thinker {

// The model is the only thing that stays between state messages. A thinker is NOT
// stored with it: the settings (goal id included) come with each state message, and a
// thinker is cheap to build (it keeps const references to the model and the
// settings, and copies neither).
//
// std::unique_ptr<T> is a smart pointer: it owns a heap object and deletes it
// automatically, so we never write `delete` by hand.
using model_ptr = std::unique_ptr<equinox::boost>;

// Loads the startup model file. Returns nullptr (after logging why) on failure.
model_ptr load_model_file(const std::string& path);

// The main loop. Returns the process exit status.
int serve(const runtime_config& settings, shared_state& shared,
          natsConnection* connection, model_ptr initial);

}  // namespace equinox::thinker

#endif  // EQUINOX_THINKER_PROCESSING_HPP
