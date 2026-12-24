// ============================================================================
//  thinker/nats_service.hpp
// ============================================================================
//
//  Everything between NATS and the main thread: shared state, chunk inboxes,
//  connecting and subscribing.
//
//  Chunked transfers (how payloads travel)
//  ---------------------------------------
//
//  A NATS server refuses any single message bigger than its max_payload
//  (1 MB unless the server was configured otherwise), and models, state
//  samples and prediction lists can be bigger than that. So the model, state
//  and output subjects do NOT carry a payload in one message. Instead:
//
//    * the sender cuts the payload into numbered CHUNKS and publishes every
//      chunk as its own NATS message, each starting with a small header;
//    * the receiver collects the chunks, checks them (order, size, CRC-32
//      checksum) and glues them back into the original payload.
//
//  The header layout, the sender (equinox::chunks::publish) and the receiver
//  (equinox::chunks::receiver) all live in <chunk_transfer.hpp>; read the
//  comment at the top of that file for the exact byte layout.
//
//  What this means for everyone who talks to this service:
//
//    * Whoever publishes on subjects.subscriptions.model or
//      subjects.subscriptions.state, and whoever reads
//      subjects.publications.predictions, MUST use the same chunk framing, even for a
//      tiny payload (which is simply a transfer of one chunk).
//    * The shutdown subject is NOT chunked; any message stops the service.
//    * In the descriptions below, "payload" means the REASSEMBLED bytes, not
//      one NATS message.
//    * An incomplete, out-of-order or corrupted transfer is logged and
//      dropped as a whole. Plain NATS never redelivers, so the sender has to
//      send the payload again.
//    * Exactly ONE program publishes on each of these subjects (the model
//      subject has one publisher, the state subject has one publisher, and
//      this service is the only publisher on the output subject). Therefore
//      the receivers only ever track ONE transfer at a time: if the first
//      chunk of a new transfer arrives while an older one is unfinished, the
//      unfinished one is abandoned (the newer transfer wins) and a line is
//      written to the log.
//    * A transfer announcing more than limits.max_model_bytes (model) or
//      limits.max_state_bytes (state) is refused, so a corrupt header cannot
//      make the service allocate absurd amounts of memory.
//
//  Threads and shared state (for readers new to this)
//  --------------------------------------------------
//
//  The NATS library calls our "callback" functions on ITS OWN background
//  threads whenever a message arrives. The callbacks of the model and state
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

#ifndef EQUINOX_THINKER_NATS_SERVICE_HPP
#define EQUINOX_THINKER_NATS_SERVICE_HPP

#include <nats/nats.h>  // the NATS C client library (natsConnection, natsMsg, ...)

#include <condition_variable>  // std::condition_variable (the "bell")
#include <cstddef>             // std::size_t
#include <cstdint>             // fixed-size integers such as std::uint64_t
#include <deque>               // std::deque (queue we can pop from the front)
#include <mutex>               // std::mutex, std::lock_guard, std::unique_lock
#include <optional>            // std::optional ("a value that may be absent")
#include <string>              // std::string
#include <utility>             // std::move, std::pair

#include <chunk_transfer.hpp>  // equinox::chunks::publish / ::receiver: splitting big payloads

#include "runtime_config.hpp"

namespace equinox::thinker {

// ----------------------------------------------------------------------------
//  Shared state: the meeting point between NATS threads and the main thread
// ----------------------------------------------------------------------------

// What the main thread learns when it wakes up. `enum class` is a type whose
// value is exactly one of the listed names.
enum class event_kind {
    shutdown,         // a message arrived on the shutdown subject
    connection_lost,  // the NATS connection was closed for good
    new_model,        // a model signal: `payload` holds the model message
    new_state         // one state message: `payload` holds it
};

// One thing for the main thread to do.
struct event {
    event_kind kind;
    std::string payload;  // only used by new_model and new_state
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

    // Queues a state message (oldest first).
    void post_state(std::string payload) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pending_states_.push_back(std::move(payload));  // goes to the back of the line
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
    // `model_ready` says whether a usable model exists right now. State messages are
    // only handed out when it is true; otherwise they stay queued, which is
    // exactly how "state messages wait for the model" is implemented.
    //
    // When several things are waiting, the order of importance is:
    //   shutdown  >  connection lost  >  new model  >  state message
    // so urgent signals are never stuck behind a long queue of state messages.
    event wait_for_event(bool model_ready) {
        // unique_lock is like lock_guard but can be released temporarily,
        // which condition_variable::wait needs to do while sleeping.
        std::unique_lock<std::mutex> lock(mutex_);

        // Sleep until the lambda returns true. While asleep the mutex is
        // released so callbacks can add work; on every wake-up the lambda is
        // re-checked (this also protects against "spurious" wake-ups).
        wake_.wait(lock, [&] {
            return shutdown_ || connection_closed_ || pending_model_.has_value() ||
                   (model_ready && !pending_states_.empty());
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
        // Otherwise the wake-up was caused by a queued state message: take the oldest.
        event result{event_kind::new_state, std::move(pending_states_.front())};
        pending_states_.pop_front();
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
    std::deque<std::string> pending_states_;    // state messages waiting their turn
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
// payloads (`shared`) and the receiver that glues chunks together. The receiver
// is only ever touched by that subscription's callback, which NATS runs on one
// thread at a time, so it needs no mutex.
struct chunk_inbox {
    shared_state* shared;
    equinox::chunks::receiver chunks;

    chunk_inbox(shared_state& target, std::uint64_t max_payload_bytes)
        : shared(&target), chunks(max_payload_bytes, kMaxOpenTransfers) {}
};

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
    natsSubscription* state = nullptr;
    natsSubscription* shutdown = nullptr;

    // Copying would lead to double cleanup, so copying is forbidden.
    nats_resources() = default;
    nats_resources(const nats_resources&) = delete;
    nats_resources& operator=(const nats_resources&) = delete;

    ~nats_resources() {
        // Close first so no more callbacks can start, then free everything.
        if (connection != nullptr) natsConnection_Close(connection);
        natsSubscription_Destroy(model);
        natsSubscription_Destroy(state);
        natsSubscription_Destroy(shutdown);
        natsConnection_Destroy(connection);
    }
};

// Connects and subscribes, retrying as configured. False when every attempt
// failed. Details are in nats_service.cpp.
bool connect_and_subscribe(const runtime_config& settings, shared_state& shared,
                           chunk_inbox& model_inbox, chunk_inbox& state_inbox,
                           nats_resources& nats);

}  // namespace equinox::thinker

#endif  // EQUINOX_THINKER_NATS_SERVICE_HPP
