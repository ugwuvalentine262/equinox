// ============================================================================
//  learner/nats_service.hpp
// ============================================================================
//
//  Online mode: everything that talks to NATS.
//
//  ONLINE MODE (a service that listens on NATS)
//  --------------------------------------------
//  Required: "nats" (address and port), "subjects" (subscriptions.trainset,
//  subscriptions.shutdown, publications.model), "retry" (attempts and delay_ms) and "limits" (three sizes in
//  bytes, see below). Optional: "log".
//
//    * subscriptions.trainset: the subject we LISTEN on. Each payload is ONE JSON object:
//          {"hyperparameters": {...}, "trainset": {<dataset>}}
//      sent as a chunked transfer (see CHUNKED TRANSFERS below).
//    * publications.model: the subject we PUBLISH on. After training we send the
//      serialized model (the model bytes and nothing else), also chunked.
//    * subscriptions.shutdown: a message with ANY payload (even an empty one) stops the
//      program with exit status 0. It is the only way to get status 0.
//
//  Online mode writes no report file; the training report is logged.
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
//          "max_trainset_bytes":     number | "default",
//          "max_model_bytes":       number | "default",
//          "trainset_pending_bytes": number | "default"
//      }
//
//    max_trainset_bytes      Largest trainset message we accept, measured
//                            over the whole payload (all chunks together). A
//                            transfer announcing more is refused, which also
//                            protects us from corrupt chunk headers.
//                            Default: 16 MiB (16777216 bytes).
//
//    max_model_bytes         Largest trained model we publish; a bigger one
//                            is logged and dropped. Keep it equal to the
//                            Equinox-thinker's limit.
//                            Default: 16 MiB (16777216 bytes).
//
//    trainset_pending_bytes  How many bytes NATS may queue for the trainset
//                            subscription while our callback is busy. When
//                            the queue is full NATS drops messages, and one
//                            lost chunk ruins the transfer. NATS takes a
//                            plain `int`, so at most 2147483647. If you raise
//                            max_trainset_bytes, consider raising this too,
//                            because chunks can arrive in one fast burst.
//                            Default: 16 MiB (16777216 bytes).
//
//  One dataset at a time: the program can only train while it is sitting idle.
//  A dataset that arrives while another one is being processed (or is already
//  waiting its turn) is simply DISCARDED; the unfinished work carries on. (A
//  dataset counts as "arrived" once ALL its chunks have been received.)
//
//
//  HOW SHUTDOWN WORKS IN ONLINE MODE
//  ---------------------------------
//  The call to equinox::learner::boost::learn() is the slow part and cannot be
//  stopped from outside: once it has started, it always runs to completion.
//  Everywhere else the program looks for a shutdown message and stops at once:
//
//    * right after a message has been decoded, before training starts;
//    * right after learn() returns (the freshly trained model is thrown away,
//      NOT published);
//    * after the model has been serialized, right before it is published.
//
//  A lost NATS connection is checked at the same places.
//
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
//  The header layout, the sender (equinox::chunks::publish) and the receiver
//  (equinox::chunks::receiver) live in <chunk_transfer.hpp>; read the comment
//  at the top of that file for the exact byte layout.
//
//  What this means:
//
//    * The program that publishes datasets MUST use the same chunk framing,
//      even for a tiny dataset (a transfer of one chunk). The Equinox-thinker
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
//      more than limits.max_trainset_bytes is refused (a corrupt header cannot
//      make us allocate absurd amounts of memory). A trained model bigger than
//      limits.max_model_bytes is not published (the thinker would refuse it
//      anyway): we log an error naming the size, DROP that model and keep
//      listening for the next dataset. A real connection failure while
//      publishing is different: it is fatal and ends the program with status 1.
//    * The "busy" rule still applies to whole datasets: chunks of a dataset
//      that arrives while we are training are reassembled by the NATS thread
//      and the finished dataset is then discarded.
//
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
//
// ============================================================================

#ifndef EQUINOX_LEARNER_NATS_SERVICE_HPP
#define EQUINOX_LEARNER_NATS_SERVICE_HPP

#include "runtime_config.hpp"

namespace equinox::learner {

// Connects, then serves datasets until told to stop. Returns the process
// exit status.
int run_online(const runtime_config& settings);

}  // namespace equinox::learner

#endif  // EQUINOX_LEARNER_NATS_SERVICE_HPP
