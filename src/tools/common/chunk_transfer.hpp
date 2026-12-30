// ============================================================================
//  common/chunk_transfer.hpp : send / receive payloads bigger than NATS max_payload
// ============================================================================
//
//  WHY THIS FILE EXISTS
//  --------------------
//  A NATS server refuses any single message bigger than its "max_payload"
//  setting (1 MB unless the server was configured otherwise). Models, datasets
//  and prediction lists can be much bigger than that. The cure used here is
//  "chunking": cut the big payload into numbered pieces (chunks), publish each
//  piece as its own NATS message, and glue the pieces back together on the
//  receiving side.
//
//  THE WIRE FORMAT
//  ---------------
//  Every chunk message is:   [32-byte header][a slice of the payload]
//
//  The header (struct `header` below) holds:
//
//      transfer_id  8 bytes  identifies ONE payload; all its chunks share it.
//                            It is a process-local sequence number, so each
//                            later payload gets a larger id than an earlier
//                            one.
//      total_size   8 bytes  size in bytes of the WHOLE payload
//      magic        4 bytes  the letters "PXCH"; lets the receiver recognise
//                            and ignore messages that are not chunks
//      index        4 bytes  0-based position of this chunk (0, 1, 2, ...)
//      count        4 bytes  how many chunks the payload has in total
//      crc          4 bytes  CRC-32 checksum of the WHOLE payload, verified
//                            by the receiver once the last chunk has arrived
//
//  Even a tiny payload is sent this way (as a transfer of exactly one chunk),
//  so the receiver never has to guess whether a message is chunked.
//  Multi-byte numbers are written in the machine's native byte order, like the
//  other binary messages in this project, so both ends must share it.
//
//  RULES THE RECEIVER FOLLOWS
//  --------------------------
//    * Chunks of ONE transfer must arrive in order (0, 1, 2, ...). NATS keeps
//      the order of messages that one publisher sends on one subject.
//    * Several transfers MAY be in progress at once (for example two
//      publishers sending at the same moment). The receiver keeps one partly
//      built buffer per transfer_id and never mixes them up. How many it keeps
//      is the constructor's `max_open`; with a single publisher per subject,
//      `max_open = 1` is enough: a new transfer then simply replaces an
//      unfinished older one.
//    * A gap, a repeated chunk, a header that disagrees with the first chunk,
//      a payload that grows past total_size, a wrong final size or a wrong
//      checksum makes the receiver DROP that whole transfer and log why.
//      Plain ("core") NATS never redelivers anything, so the sender has to
//      send the whole payload again.
//    * Memory is bounded: at most `max_open` unfinished transfers are kept
//      (when a new one arrives and the table is full, the transfer that has
//      gone longest without a new chunk is thrown away), and no transfer may
//      announce more than `max_total` bytes.
//    * The receiver is NOT thread-safe. That is fine as long as ONE receiver
//      object serves ONE subscription: the NATS library runs a subscription's
//      callback on one thread at a time.
//
//  HOW TO USE IT
//  -------------
//    Sending:    natsStatus s = equinox::chunks::publish(connection, subject, bytes);
//    Receiving:  keep a equinox::chunks::receiver next to the subscription and,
//                inside the NATS callback, call
//                    auto whole = receiver.add(natsMsg_GetData(msg),
//                                              natsMsg_GetDataLength(msg));
//                `whole` holds a value only when a payload just completed.
//
//  Anything that talks to a chunked subject (the learner, test tools, ...) must
//  use this same format on that subject.
// ============================================================================
// Header guard: the first time this file is included, the macro below is not
// defined yet, so the contents are used and the macro gets defined. Any later
// #include of the same file in the same source file finds the macro already
// defined and skips everything up to the closing #endif, so nothing is
// declared twice.
#ifndef EQUINOX_CHUNK_TRANSFER_HPP
#define EQUINOX_CHUNK_TRANSFER_HPP

#include <nats/nats.h>  // natsConnection, natsStatus, natsConnection_Publish, ...

#include <algorithm>  // std::min
#include <array>      // std::array (the CRC lookup table)
#include <cstddef>    // std::size_t
#include <cstdint>    // fixed-size integers such as std::uint32_t
#include <cstring>    // std::memcpy, std::memcmp
#include <atomic>     // std::atomic (thread-safe transfer ID sequence)
#include <iostream>   // std::cerr (diagnostics)
#include <map>        // std::map (open transfers, keyed by transfer id)
#include <optional>   // std::optional ("a value that may be absent")
#include <string>     // std::string (used as a plain byte buffer)
#include <utility>    // std::move

namespace equinox::chunks {

// ---------------------------------------------------------------------------
//  The chunk header
// ---------------------------------------------------------------------------

// Fixed-size prefix of every chunk message. The members are ordered so that
// the compiler inserts NO padding bytes (checked by the static_assert), which
// makes the in-memory layout identical to the bytes on the wire.
struct header {
    std::uint64_t transfer_id;  // which payload this chunk belongs to
    std::uint64_t total_size;   // size of the whole payload in bytes
    char          magic[4];     // always "PXCH"
    std::uint32_t index;        // position of this chunk, starting at 0
    std::uint32_t count;        // number of chunks in the whole transfer
    std::uint32_t crc;          // CRC-32 of the whole payload
};
static_assert(sizeof(header) == 32, "chunk header must have no padding bytes");

// ---------------------------------------------------------------------------
//  Checksum
// ---------------------------------------------------------------------------

// CRC-32 (the same variant zlib and PNG use) of a byte string. A checksum is a
// short fingerprint of the data: if even one byte changes on the way, the
// fingerprint almost certainly changes too, so corruption is detected.
inline std::uint32_t crc32(const std::string& data) {
    // The lookup table is built once, the first time this function runs
    // (a function-local `static` is initialised exactly once, thread-safely).
    static const std::array<std::uint32_t, 256> table = [] {
        std::array<std::uint32_t, 256> t{};
        for (std::uint32_t i = 0; i < 256; ++i) {
            std::uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();

    std::uint32_t c = 0xFFFFFFFFu;
    for (unsigned char byte : data) c = table[(c ^ byte) & 0xFFu] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

// ---------------------------------------------------------------------------
//  Sending
// ---------------------------------------------------------------------------

// Publishes `payload` on `subject`, split into as many chunks as needed, and
// waits until the NATS server has received all of them.
//
// Returns NATS_OK on success, otherwise the first NATS error encountered
// (the remaining chunks are then NOT sent). This function blocks the calling
// thread for the duration of the transfer.
inline natsStatus publish(natsConnection* connection, const std::string& subject,
                          const std::string& payload) {
    // Ask the server how big one message may be. We subtract the 32-byte
    // header and a 1 KiB safety margin for the subject name and protocol
    // bookkeeping, and what remains is the payload bytes per chunk.
    const std::int64_t room = natsConnection_GetMaxPayload(connection) -
                              static_cast<std::int64_t>(sizeof(header)) - 1024;
    if (room <= 0) return NATS_INVALID_ARG;  // server limit absurdly small
    const std::size_t body = static_cast<std::size_t>(room);

    // Number of chunks = payload size divided by chunk size, rounded UP. An
    // empty payload still travels as one (empty) chunk, so the receiver sees it.
    const std::size_t count = payload.empty() ? 1 : (payload.size() + body - 1) / body;
    if (count > 0xFFFFFFFFu) return NATS_INVALID_ARG;  // index field is 32 bits

    // Everything in the header except `index` is the same for every chunk.
    // One sequence is shared by every call in this process. Atomicity matters
    // because callers may publish from multiple threads. IDs intentionally
    // reset when the process restarts; chunked subjects are documented to have
    // one publisher, and the receiver only needs IDs to distinguish transfers
    // that can overlap during the process lifetime.
    static std::atomic<std::uint64_t> next_transfer_id{1};

    header h{};
    h.transfer_id = next_transfer_id.fetch_add(1, std::memory_order_relaxed);
    h.total_size = payload.size();
    std::memcpy(h.magic, "PXCH", 4);
    h.count = static_cast<std::uint32_t>(count);
    h.crc = crc32(payload);

    std::string message;  // reused for every chunk to avoid reallocating
    for (std::size_t i = 0; i < count; ++i) {
        const std::size_t offset = i * body;
        const std::size_t length = std::min(body, payload.size() - offset);
        h.index = static_cast<std::uint32_t>(i);

        // Build [header][slice of the payload].
        message.assign(reinterpret_cast<const char*>(&h), sizeof h);
        message.append(payload, offset, length);

        // Publish only queues the message in the client's local send buffer.
        natsStatus status = natsConnection_Publish(
            connection, subject.c_str(), message.data(),
            static_cast<int>(message.size()));

        // Every 16 chunks, wait until the server has really received
        // everything so far. That stops an enormous backlog from piling up in
        // the local send buffer.
        if (status == NATS_OK && (i + 1) % 16 == 0) status = natsConnection_Flush(connection);
        if (status != NATS_OK) return status;
    }

    // Final flush: when this returns NATS_OK the server has all the chunks.
    return natsConnection_Flush(connection);
}

// ---------------------------------------------------------------------------
//  Receiving
// ---------------------------------------------------------------------------

class receiver {
public:
    // `max_total`: largest payload (in bytes) a transfer may announce. A
    //              corrupt or malicious header cannot make us allocate more.
    // `max_open` : how many unfinished transfers may exist at the same time.
    explicit receiver(std::uint64_t max_total = std::uint64_t{1} << 30,
                      std::size_t max_open = 8)
        : max_total_(max_total), max_open_(max_open) {}

    // Feed this the body of EVERY message that arrives on the subject.
    //
    // Returns the complete, verified payload when `data` was the last missing
    // chunk of a transfer. Returns an empty optional in every other case:
    // more chunks are still expected, or the message / transfer was bad (a
    // diagnostic line has then been written to std::cerr).
    //
    // May throw std::bad_alloc if memory runs out; the caller should catch it.
    std::optional<std::string> add(const char* data, int length) {
        // ---- 1. Parse and sanity-check the header --------------------------
        if (data == nullptr || length < static_cast<int>(sizeof(header))) {
            std::cerr << "chunk ignored: message shorter than a chunk header\n";
            return std::nullopt;
        }
        header h;
        std::memcpy(&h, data, sizeof h);  // memcpy avoids alignment problems
        if (std::memcmp(h.magic, "PXCH", 4) != 0 || h.count == 0 ||
            h.index >= h.count || h.total_size > max_total_) {
            std::cerr << "chunk ignored: invalid header\n";
            return std::nullopt;
        }
        const char* body = data + sizeof h;
        const std::size_t body_size = static_cast<std::size_t>(length) - sizeof h;

        // ---- 2. Find (or start) the transfer this chunk belongs to ---------
        ++clock_;  // logical time: used to find the least recently active transfer

        if (h.index == 0) {
            // Chunk 0 starts a transfer. If an entry with this id already
            // exists, the sender repeated chunk 0, so start over.
            open_.erase(h.transfer_id);

            // Table full? Make room by discarding the stalest transfer.
            if (open_.size() >= static_cast<std::size_t>(max_open_)) {
                evict_stalest();
            }

            transfer& fresh = open_[h.transfer_id];
            fresh.count = h.count;
            fresh.total_size = h.total_size;
            fresh.crc = h.crc;
            // Reserve memory up front, but never trust the header for more
            // than 64 MiB: the buffer simply grows if the data really arrives.
            fresh.buffer.reserve(static_cast<std::size_t>(
                std::min<std::uint64_t>(h.total_size, std::uint64_t{1} << 26)));
        }

        auto found = open_.find(h.transfer_id);
        if (found == open_.end()) {
            // A later chunk whose chunk 0 we never saw (or already dropped).
            // The leftover chunks of a transfer we just dropped are expected,
            // so stay silent for that one (otherwise a 1000-chunk transfer
            // would write 1000 log lines).
            if (h.transfer_id != last_dropped_) {
                std::cerr << "chunk ignored: it belongs to an unknown transfer\n";
            }
            return std::nullopt;
        }
        transfer& t = found->second;

        // ---- 3. Check this chunk really continues the transfer -------------
        // It must be the next index, agree with chunk 0 about the transfer's
        // shape, and not push the buffer past the announced size.
        if (h.index != t.next || h.count != t.count || h.total_size != t.total_size ||
            h.crc != t.crc || t.buffer.size() + body_size > t.total_size) {
            std::cerr << "transfer dropped: chunk missing, repeated, out of order or inconsistent\n";
            last_dropped_ = h.transfer_id;
            open_.erase(found);
            return std::nullopt;
        }

        // ---- 4. Accept the chunk -------------------------------------------
        t.buffer.append(body, body_size);
        ++t.next;
        t.last_active = clock_;
        if (t.next < t.count) return std::nullopt;  // more chunks to come

        // ---- 5. Last chunk arrived: verify and hand the payload over -------
        std::string whole = std::move(t.buffer);  // move = steal the buffer, no copy
        const std::uint32_t expected_crc = t.crc;
        open_.erase(found);                       // the transfer is finished
        if (static_cast<std::uint64_t>(whole.size()) != h.total_size ||
            crc32(whole) != expected_crc) {
            std::cerr << "transfer dropped: final size or checksum mismatch\n";
            return std::nullopt;
        }
        return whole;
    }

private:
    // Book-keeping for one transfer that is still being assembled.
    struct transfer {
        std::string   buffer;           // payload bytes received so far
        std::uint32_t next = 0;         // index the next chunk must have
        std::uint32_t count = 0;        // total chunks, as announced by chunk 0
        std::uint64_t total_size = 0;   // total bytes, as announced by chunk 0
        std::uint32_t crc = 0;          // checksum, as announced by chunk 0
        std::uint64_t last_active = 0;  // value of clock_ at the latest chunk
    };

    // Throws away the open transfer that has gone longest without a chunk.
    void evict_stalest() {
        auto stalest = open_.begin();
        for (auto it = open_.begin(); it != open_.end(); ++it) {
            if (it->second.last_active < stalest->second.last_active) stalest = it;
        }
        if (stalest != open_.end()) {
            std::cerr << "unfinished transfer abandoned: a newer transfer started "
                         "and the receiver holds no more open transfers\n";
            last_dropped_ = stalest->first;
            open_.erase(stalest);
        }
    }

    std::uint64_t max_total_;                  // largest payload we accept
    std::size_t   max_open_;                   // most unfinished transfers kept
    std::uint64_t clock_ = 0;                  // counts add() calls
    std::uint64_t last_dropped_ = 0;           // id of the transfer dropped last (log hygiene)
    std::map<std::uint64_t, transfer> open_;   // transfer_id -> partial payload
};

}  // namespace equinox::chunks

#endif  // EQUINOX_CHUNK_TRANSFER_HPP
