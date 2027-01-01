// ============================================================================
//  thinker/nats_service.cpp
// ============================================================================
//
//  The NATS callbacks and the connection setup.
// ============================================================================

#include "nats_service.hpp"

#include <algorithm>           // std::sort, std::min (capping the pause between connection attempts)
#include <chrono>              // std::chrono::milliseconds (pause between connection attempts)
#include <iostream>            // std::cerr and std::clog (error/log streams)
#include <thread>              // std::this_thread::sleep_for (pause between connection attempts)

namespace equinox::thinker {

// Helpers used only inside this file. The anonymous namespace keeps other
// files from seeing them (or colliding with them).
namespace {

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
        if (whole) inbox->shared->post_model(std::move(*whole));
    } catch (const std::exception& exception) {
        std::cerr << "model chunk handling failed: " << exception.what() << '\n';
    }
    natsMsg_Destroy(message);  // we own the message now; free it when done
}

// Called by NATS for every message on the state subject. Same idea as the
// model callback: one message is one chunk; a finished payload is queued as
// one state message.
//
// Two different "limits" settings protect this path:
//   * limits.max_state_bytes      largest reassembled payload; enforced by
//                                 inbox->chunks (see chunk_inbox).
//   * limits.state_pending_bytes  most data NATS may queue before this
//                                 function gets to it; set when subscribing.
void on_state_message(natsConnection*, natsSubscription*, natsMsg* message, void* closure) {
    auto* inbox = static_cast<chunk_inbox*>(closure);
    try {
        auto whole = inbox->chunks.add(natsMsg_GetData(message),
                                       natsMsg_GetDataLength(message));
        if (whole) inbox->shared->post_state(std::move(*whole));
    } catch (const std::exception& exception) {
        std::cerr << "state message chunk handling failed: " << exception.what() << '\n';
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

// Creates one callback subscription: "call `handler` for every message on
// `subject`". Returns false (after printing why) on failure.
//
//   closure       any pointer; NATS hands it back to `handler` on every call
//                 (the model/state subjects pass their chunk_inbox, the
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

}  // namespace

// Connects to NATS and subscribes to the three incoming subjects, retrying as
// configured by the "retry" object of the runtime JSON. Only call this after
// the whole runtime configuration has been checked.
//
// Each attempt builds a completely fresh connection and fresh subscriptions. A
// failed attempt (the connection failed, or one of the three subscriptions
// did) is cleaned up BEFORE the pause, so retrying never leaks sockets or
// leaves callbacks attached to an abandoned connection.
//
// `model_inbox` and `state_inbox` are the chunk reassemblers of the model and
// state subjects. NATS keeps raw pointers to them, so the caller must keep
// them alive longer than `nats` (see main()).
//
// Returns true when connected and subscribed, false when all attempts failed.
bool connect_and_subscribe(const runtime_config& settings, shared_state& shared,
                           chunk_inbox& model_inbox, chunk_inbox& state_inbox,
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
#if EQUINOX_ENABLE_ENCRYPTION
        // This binary was configured for encrypted NATS traffic. Ask the
        // NATS C client to negotiate TLS for this connection; the nats.c
        // library used at build time must itself include TLS support.
        if (status == NATS_OK) status = natsOptions_SetSecure(options, true);
#endif
        if (status == NATS_OK) status = natsOptions_SetClosedCB(options, on_connection_closed, &shared);
        if (status == NATS_OK) {
            status = natsConnection_Connect(&nats.connection, options);
            if (status == NATS_OK) {
                // Tell the shared state which connection we now rely on, so a
                // close notice about it is treated as a real problem.
                shared.track_connection(nats.connection);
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
                subscribe(nats.connection, nats.state, settings.state_subject,
                          on_state_message, &state_inbox, settings.state_pending_bytes, "state") &&
                subscribe(nats.connection, nats.shutdown, settings.shutdown_subject,
                          on_shutdown_message, &shared, 0, "shutdown");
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
            shared.forget_connection();
            natsConnection_Close(nats.connection);
            natsConnection_Destroy(nats.connection);
            nats.connection = nullptr;
        }
        natsSubscription_Destroy(nats.model);
        natsSubscription_Destroy(nats.state);
        natsSubscription_Destroy(nats.shutdown);
        nats.model = nullptr;
        nats.state = nullptr;
        nats.shutdown = nullptr;

        // Pause before the next attempt (but not after the last one).
        if (attempt < settings.retry_attempts) {
            std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
        }
    }
    return false;
}

}  // namespace equinox::thinker
