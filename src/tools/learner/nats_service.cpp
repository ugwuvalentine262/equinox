// ============================================================================
//  learner/nats_service.cpp
// ============================================================================
//
//  Shared state, callbacks, connection, publishing and the service loop.
//
// ============================================================================

#include "nats_service.hpp"

#include <nats/nats.h>  // the NATS C client library

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <iostream>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <thread>
#include <utility>

#include <chunk_transfer.hpp>  // equinox::chunks::publish / ::receiver

#include "processing.hpp"

namespace equinox::learner {

// Helpers used only inside this file.
namespace {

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
    equinox::chunks::receiver chunks;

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
#if EQUINOX_ENABLE_ENCRYPTION
        // This binary was configured for encrypted NATS traffic. Ask the
        // NATS C client to negotiate TLS for this connection; the nats.c
        // library used at build time must itself include TLS support.
        if (status == NATS_OK) {
            status = natsOptions_SetSecure(options, true);
        }
#endif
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
                                              settings.trainset_subject.c_str(),
                                              on_dataset, &dataset_inbox);
        }
        if (status == NATS_OK) {
            // Let a burst of chunks queue up while the callback is busy.
            // The arguments are:
            //   1. the trainset subscription;
            //   2. the most MESSAGES that may wait: -1 means no limit;
            //   3. the most BYTES that may wait: this comes from
            //      limits.trainset_pending_bytes (16 MiB if "default").
            // When the byte limit is reached NATS drops further messages.
            status = natsSubscription_SetPendingLimits(resources.dataset, -1,
                                                       settings.trainset_pending_bytes);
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
    if (static_cast<std::uint64_t>(message.size()) > max_model_bytes) {
        std::cerr << "trained model message is " << message.size()
                  << " bytes but at most " << max_model_bytes
                  << " bytes are allowed; the model was NOT published\n";
        return publish_result::too_large;
    }

    // publish() cuts the message into chunks that fit the server's max_payload
    // and flushes, so failures show up here and not later.
    const natsStatus status = equinox::chunks::publish(connection, subject, message);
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
        // Step 1: decode the message. Both objects are local, so every message
        // starts from a clean slate and nothing carries over between runs.
        hyperparameters parameters;
        dataset samples;
        if (!load_training_request(payload, parameters, samples)) {
            return dataset_outcome::dropped;
        }

        // Checkpoint: do not even start the slow training if we are stopping.
        if (state.interrupted()) {
            std::clog << "dropped a dataset before training: shutdown or lost connection\n";
            return dataset_outcome::dropped;
        }

        // Step 2: train. Nothing can interrupt this call once it has begun.
        std::clog << "training on " << samples.size() << " samples\n";
        model_type model;
        learner_type::report report;
        if (!train_model(samples, parameters, model, report)) {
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

        // Step 4: the outgoing message is the model bytes and nothing else.
        const std::string message = model_stream.str();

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

        std::clog << "trained and published model for " << samples.size()
                  << " samples; report=\n" << format_report(&report, {}) << '\n';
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

}  // namespace

// Connects, then serves datasets until told to stop. Returns the process exit
// status (see the header comment). Only this thread trains and publishes; the
// NATS callbacks merely fill `online_state` and ring the bell.
int run_online(const runtime_config& settings) {
    // Declaration order matters: locals are destroyed in reverse order, so
    // `resources` (which stops all callbacks) is cleaned up BEFORE `state` and
    // the chunk inbox, which the callbacks use. That way no callback can touch
    // a destroyed object.
    online_state state;
    // The size limit is limits.max_trainset_bytes from the runtime JSON
    // (16 MiB if it says "default"). The chunk receiver inside the inbox
    // refuses any transfer that announces a bigger total.
    chunk_inbox dataset_inbox(state, settings.max_trainset_bytes);  // reassembles dataset chunks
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

}  // namespace equinox::learner
