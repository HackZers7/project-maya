// Project Maya - qwen4moe
//
// The conversation state of the protocol loop (docs/qwen4moe/PROTOCOL.md section 7): what one backend sequence holds,
// the restore points taken over it, the conversations set aside, and the file they are kept in across starts.
//
//   LIVE. One backend sequence holds the last request's prompt and what it wrote (the last written token not read),
//   with its token history. A new prompt goes on from the longest of: the live sequence when it is a prefix of the
//   prompt and shorter than it; a restore point whose inputs are a prefix of it, shorter than it. Anything else reads
//   from 0.
//   RESTORE POINTS (checkpoints). Planned before a prompt is read (prepare), in this order of priority: len - 1; the
//   root (`shared=`, else where the prompt's second turn token is: the end of the system prompt); where its last turn
//   token is (a next turn that drops the reasoning leaves the prompt there); the server's `marks=` and `tail=`; every
//   `every` inputs (the latest first). Then one every `written_every` written tokens. At most points_max of them,
//   holding at most points_bytes together: room is made BEFORE a point is taken (backend::rp_bytes_at), so the budget
//   is never exceeded, not even during a read; the least recently used are given up first, a root point last.
//   KEPT CONVERSATIONS (backend::state_io). When a prompt continues a conversation set aside further than the live
//   one, the live one is set aside (as bytes: seq_write + rp_write of its points) and the other taken back (seq_read +
//   rp_read). A live conversation that a prompt would cut by keep_min tokens or more is set aside too (a copy). At
//   most keep_max are set aside, holding at most keep_bytes, the least recently used given up first. PAUSE keep pins
//   the live conversation: set aside, it is given up last, until a prompt takes it back.
//   THE FILE. save() writes the live and the kept conversations (the most recently used first, within file_bytes) to
//   `file` under a temporary name, then renames it; load() reads them back as kept ones. Its layout (STATE.md section
//   4): a header with the identity `key` (engine version, model file, K/V type, MTP), then one record per
//   conversation with its own CRC-32. A file or record that fails a check is skipped (said in the log), never trusted.
//
// One thread drives it (the engine's worker), as the backend.

#pragma once

#include "nc_backend.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace nc {

// The ordered (input offset, pixel digest) pairs of the pictures a prompt was read with.
using picture_signature = std::vector<std::pair<int64_t, uint64_t>>;

struct convo_options {
    int      points_max    = 8;           // restore points of the live conversation (0: none)
    uint64_t points_bytes  = UINT64_MAX;  // what they may hold together (0: none)
    int64_t  every         = 4096;        // a point every n prompt inputs (0: none)
    int64_t  written_every = 0;           // a point every n written tokens (0: none)
    int32_t  turn_id       = -1;          // the turn token (<|im_start|>); -1: none
    int      keep_max      = 0;           // conversations set aside besides the live one (0: none, PAUSE keep's one)
    uint64_t keep_bytes    = UINT64_MAX;  // what they may hold together in RAM
    int64_t  keep_min      = 1024;        // the shortest conversation set aside (inputs)
    std::string file;                     // the kept conversations' file ("" : none)
    std::string key;                      // the identity a file must carry
    uint64_t file_bytes    = UINT64_MAX;  // the most the file may hold
};

// The server's restore positions for one prompt (7.4); -1: none.
struct convo_marks {
    std::vector<int32_t> marks;
    int64_t              tail   = -1;  // the server's tail position (a position of the prompt, 7.4)
    int64_t              shared = -1;  // the end of what conversations share (the root)
};

class convo {
  public:
    using log_fn = std::function<void(const std::string &)>;

    convo(backend & be, const convo_options & o, log_fn log);
    ~convo();

    convo(const convo &)             = delete;
    convo & operator=(const convo &) = delete;

    // The live sequence (made on first use).
    int32_t seq();
    // The inputs the live sequence holds.
    const std::vector<int32_t> & live() const;

    // Before ids are read: brings the live sequence to the longest usable prefix of ids shorter than them (taking a
    // kept conversation back, setting the live one aside), takes the len - 1 point when the live state ends right
    // there, and plans the points to take while ids[reused..] is read (snap_at, room made for them). Returns reused.
    // A live or kept conversation is only reused when its picture signature (pics, the ordered (offset, pixel digest)
    // pairs it was read with) is a prefix of this prompt's; when this prompt adds a picture, reuse stops strictly
    // before that picture's input offset. An incompatible candidate is skipped without hiding compatible kept ones,
    // and a kept conversation read under a different steering key (set_steer) is never a candidate.
    // cold: reuse is off for this request (a cold measurement): nothing is restored and 0 is returned, while the
    // live conversation is still set aside (when keep is on, or pinned) and the prompt's points are planned as usual.
    int64_t prepare(const std::vector<int32_t> & ids, const convo_marks & m, std::vector<int64_t> & snap_at,
                    bool cold = false, const picture_signature & pics = {});
    // After the append of ids[from..]: n_done of them were read; the points it took.
    void read(const std::vector<int32_t> & ids, int64_t from, int64_t n_done, const std::vector<restore_point> & rps);
    // One written token was appended (the decode loop); takes the written_every point.
    void written(int32_t tok);
    // PAUSE keep: the live conversation is pinned until a prompt continues it or takes it back.
    void keep();
    // The steering setting (nc_backend.h: the control vector, the refusal direction) this conversation is read with;
    // 0 = none (bit 0: control vector, bit 1: refusal ablation). The live conversation and every kept one carry the
    // key they were read with, and prepare() only restores a kept conversation whose key matches. Changing the key
    // sets the live conversation aside under its old key (when the backend and keep budget allow) rather than
    // dropping it, so switching back resumes it; without room in the keep budget it is dropped as before.
    void set_steer(uint32_t key);
    // After a failure: nothing of the live conversation is trusted (the kept ones stay).
    void drop();

    // The file (no-ops without one or without backend::state_io). Never throw: a failure is a log line.
    void load();
    void save();

    // For the tests and the log.
    size_t                kept() const;
    uint64_t              kept_bytes() const;
    std::vector<int64_t>  point_positions() const;  // the live conversation's, ascending
    uint64_t              point_bytes() const;

    struct impl;

  private:
    std::unique_ptr<impl> p_;
};

// CRC-32 (IEEE 802.3, reflected, as zlib's crc32), for the file's records.
uint32_t crc32_of(const uint8_t * data, size_t n, uint32_t crc = 0);

}  // namespace nc
