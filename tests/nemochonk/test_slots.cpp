// Project Maya - nemochonk
//
// Kept conversation slot tests on CPU and CUDA (state_io + nc::convo):
//   - canonical NCRS v2 / NCRF v2 headers (magic, version, geometry, GGML KV type, MTP flag)
//   - exact rp_bytes_at() accounting
//   - seq_write / seq_read and rp_write / rp_read continuation parity vs an uninterrupted run
//   - CPU <-> GPU record portability for f32, f16 and q8 KV modes, with and without MTP
//   - deferred MTP catch-up flushed on seq_write; verify window and pending tokens cleared on seq_read
//   - full-record validation before mutation (truncated, corrupted, wrong geometry, trailing bytes)
//   - nc::convo A -> B -> A kept-slot resume, LRU eviction, per-steering-key isolation, and .ncslots v3 restart
//   - cross-configuration restore: 1 GPU <-> 2-GPU layer split <-> tensor parallelism (TP)

#include "nc_backend.h"
#include "nc_convo.h"
#include "nc_gguf.h"
#include "nc_model.h"

#if defined(NC_WITH_CUDA) || defined(NC_WITH_HIP) || defined(NC_WITH_SYCL)
#include "nc_cuda.h"
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

int g_fail = 0;

void check(bool cond, const std::string & msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++g_fail;
    }
}

void set_env(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) { setenv(k, v, 1); }
    else { unsetenv(k); }
#endif
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.size() != b.size()) { return 1e30f; }
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { return 1e30f; }
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

std::vector<float> forward_last(nc::backend & be, int32_t seq, const std::vector<int32_t> & toks) {
    std::vector<float> out;
    if (toks.empty()) { return out; }
    nc::seq_input in;
    in.n      = (int64_t) toks.size();
    in.tokens = toks.data();
    nc::append_options ao;
    ao.logits     = nc::logits_mode::last;
    ao.logits_out = &out;
    be.append(seq, in, ao);
    return out;
}

std::vector<int32_t> decode_from_row(nc::backend & be, int32_t seq, std::vector<float> row, int n_new) {
    std::vector<int32_t> out;
    for (int i = 0; i < n_new; ++i) {
        const int32_t tok = (int32_t) (std::max_element(row.begin(), row.end()) - row.begin());
        out.push_back(tok);
        row = forward_last(be, seq, {tok});
    }
    return out;
}

// Drives nc::convo through one prompt + greedy decode of n_new tokens.
std::vector<int32_t> convo_turn(nc::backend & be, nc::convo & cv, const std::vector<int32_t> & ids, int n_new,
                                int64_t * reused_out = nullptr, const nc::picture_signature & pics = {},
                                bool cold = false) {
    nc::append_options ao;
    ao.logits = nc::logits_mode::last;
    const int64_t reused = cv.prepare(ids, nc::convo_marks{}, ao.snap_at, cold, pics);
    if (reused_out) { *reused_out = reused; }
    check(reused >= 0 && reused < (int64_t) ids.size(), "convo_turn: reused prefix is shorter than the prompt");
    const int32_t seq = cv.seq();
    std::vector<float> logits;
    ao.logits_out = &logits;
    nc::seq_input in;
    in.n      = (int64_t) ids.size() - reused;
    in.tokens = ids.data() + reused;
    const nc::append_result ar = be.append(seq, in, ao);
    cv.read(ids, reused, ar.n_done, ar.snaps);
    check(ar.n_done == in.n, "convo_turn: full prompt appended");

    std::vector<int32_t> out;
    for (int i = 0; i < n_new; ++i) {
        const int32_t tok = (int32_t) (std::max_element(logits.begin(), logits.end()) - logits.begin());
        out.push_back(tok);
        cv.written(tok);
        logits = forward_last(be, seq, {tok});
    }
    return out;
}

uint32_t rd_u32(const std::vector<uint8_t> & b, size_t off) {
    uint32_t v = 0;
    std::memcpy(&v, b.data() + off, 4);
    return v;
}

uint64_t rd_u64(const std::vector<uint8_t> & b, size_t off) {
    uint64_t v = 0;
    std::memcpy(&v, b.data() + off, 8);
    return v;
}

void wr_u32(std::vector<uint8_t> & b, size_t off, uint32_t v) {
    std::memcpy(b.data() + off, &v, 4);
}

void wr_u64(std::vector<uint8_t> & b, size_t off, uint64_t v) {
    std::memcpy(b.data() + off, &v, 8);
}

uint32_t kv_ggml_of(const nc::backend & be) {
    return be.info().kv_type == "f32" ? 0u : be.info().kv_type == "f16" ? 1u : 8u;
}

void check_header(const std::vector<uint8_t> & b, uint32_t magic, uint32_t kv_ggml, uint32_t mtp_flag,
                  const std::string & label) {
    check(b.size() >= 104, label + ": record at least 104 header bytes");
    if (b.size() < 104) { return; }
    check(rd_u32(b, 0) == magic, label + ": magic");
    check(rd_u32(b, 4) == 2, label + ": version 2");
    check(rd_u32(b, 88) == kv_ggml, label + ": canonical GGML KV type");
    check(rd_u32(b, 92) == mtp_flag, label + ": MTP flag");
}

bool throws_nc(std::function<void()> fn) {
    try {
        fn();
    } catch (const nc::error &) {
        return true;
    }
    return false;
}

void test_roundtrip_and_validation(nc::backend & be, bool mtp, const std::string & label) {
    check(be.state_io(), label + ": state_io() is true");
    if (!be.state_io()) { return; }

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<int32_t> tail   = {13, 14, 15, 16};

    // Uninterrupted baseline: prompt -> rp_take -> tail -> greedy decode.
    const int32_t s0 = be.seq_new();
    forward_last(be, s0, prompt);
    const nc::restore_point rp0 = be.rp_take(s0);
    if (be.info().name != "cpu") {
        check(rp0.bytes == be.rp_bytes_at((int64_t) prompt.size()), label + ": rp_bytes_at matches rp_take");
        check(be.rp_bytes_at(1) == be.rp_bytes_at(999999), label + ": rp_bytes_at is length-independent");
    }
    const std::vector<float> row_tail0 = forward_last(be, s0, tail);
    const std::vector<int32_t> gen0 = decode_from_row(be, s0, row_tail0, 6);
    be.seq_free(s0);

    // seq_write at the prompt, read into a fresh sequence, continue identically.
    const int32_t s1 = be.seq_new();
    forward_last(be, s1, prompt);
    std::vector<uint8_t> rec;
    be.seq_write(s1, rec);
    check_header(rec, 0x5352434Eu, kv_ggml_of(be), mtp ? 1u : 0u, label + " NCRS");
    check(rd_u64(rec, 96) == prompt.size(), label + " NCRS length");

    const int32_t s2 = be.seq_new();
    be.seq_read(s2, rec.data(), rec.size());
    check(be.seq_len(s2) == (int64_t) prompt.size(), label + ": restored sequence length");
    const std::vector<float> row_tail2 = forward_last(be, s2, tail);
    check(max_abs_diff(row_tail0, row_tail2) == 0.0f, label + ": tail logits identical after seq_read");
    check(decode_from_row(be, s2, row_tail2, 6) == gen0, label + ": greedy tokens identical after seq_read");

    // rp_write / rp_read roundtrip.
    std::vector<uint8_t> rp_rec;
    be.rp_write(rp0.id, rp_rec);
    check_header(rp_rec, 0x4652434Eu, kv_ggml_of(be), mtp ? 1u : 0u, label + " NCRF");
    if (be.info().name != "cpu") {
        check(rp_rec.size() == be.rp_bytes_at((int64_t) prompt.size()), label + ": rp_write size == rp_bytes_at");
    }
    const nc::restore_point rp1 = be.rp_read(rp_rec.data(), rp_rec.size());
    check(rp1.pos == (int64_t) prompt.size(), label + ": rp_read position");
    be.seq_restore(s2, rp1.id);
    be.rp_free(rp1.id);
    const std::vector<float> row_tail_rp = forward_last(be, s2, tail);
    check(max_abs_diff(row_tail0, row_tail_rp) == 0.0f, label + ": tail logits identical after rp_read/restore");
    be.seq_free(s2);

    // Deferred MTP catch-up tokens must be flushed by seq_write so the restored draft matches.
    if (mtp && be.info().verify_window > 0) {
        const int32_t sd = be.seq_new();
        const std::vector<float> row_d = forward_last(be, sd, prompt);
        std::vector<float> drow0, drow1;
        float p0 = 0.0f, p1 = 0.0f;
        const int32_t last_tok = (int32_t) (std::max_element(row_d.begin(), row_d.end()) - row_d.begin());
        check(be.draft_row(sd, last_tok, true, drow0, p0), label + ": draft_row before seq_write");
        // Append two tokens in one verify-window call so deferred MTP catch-up tokens are pending.
        const std::vector<int32_t> drafts = {last_tok, 7};
        nc::seq_input vin;
        vin.n      = (int64_t) drafts.size();
        vin.tokens = drafts.data();
        nc::append_options vao;
        vao.logits        = nc::logits_mode::all;
        vao.verify_window = true;
        std::vector<float> vrows;
        vao.logits_out = &vrows;
        be.append(sd, vin, vao);
        // Rewind to len - 1 via window_keep so mtp_pend_toks stays populated for the accepted prefix.
        be.window_keep(sd, (int64_t) prompt.size() + 1);
        std::vector<uint8_t> rec_pend;
        be.seq_write(sd, rec_pend);
        check(be.draft_row(sd, 7, true, drow1, p1), label + ": draft_row after seq_write flush");
        const int32_t sr = be.seq_new();
        be.seq_read(sr, rec_pend.data(), rec_pend.size());
        std::vector<float> drow2;
        float p2 = 0.0f;
        check(be.draft_row(sr, 7, true, drow2, p2), label + ": draft_row after seq_read");
        check(max_abs_diff(drow1, drow2) == 0.0f, label + ": draft_row identical after pending-MTP save/restore");
        // And appending after a restore must not commit a stale verify window.
        check(throws_nc([&] { be.window_keep(sr, (int64_t) prompt.size()); }),
              label + ": seq_read cleared the active verify window");
        be.seq_free(sd);
        be.seq_free(sr);
    }

    // Validation before mutation: corrupted records throw and leave the live conversation untouched.
    const int32_t live = be.seq_new();
    const std::vector<float> live_before = forward_last(be, live, {5, 6, 7, 8});
    const int64_t live_len = be.seq_len(live);
    std::vector<std::pair<std::string, std::vector<uint8_t>>> bad;
    bad.push_back({"truncated-half", std::vector<uint8_t>(rec.begin(), rec.begin() + rec.size() / 2)});
    bad.push_back({"truncated-byte", std::vector<uint8_t>(rec.begin(), rec.end() - 1)});
    {
        std::vector<uint8_t> b = rec;
        b.push_back(0);
        bad.push_back({"trailing-byte", b});
    }
    {
        std::vector<uint8_t> b = rec;
        wr_u32(b, 0, 0x12345678u);
        bad.push_back({"bad-magic", b});
    }
    {
        std::vector<uint8_t> b = rec;
        wr_u32(b, 4, 3);
        bad.push_back({"bad-version", b});
    }
    {
        std::vector<uint8_t> b = rec;
        wr_u64(b, 8, rd_u64(b, 8) + 1);  // E_
        bad.push_back({"wrong-geometry", b});
    }
    {
        std::vector<uint8_t> b = rec;
        wr_u32(b, 88, rd_u32(b, 88) == 0u ? 1u : 0u);
        bad.push_back({"wrong-kv-type", b});
    }
    {
        std::vector<uint8_t> b = rec;
        wr_u32(b, 92, mtp ? 0u : 1u);
        bad.push_back({"wrong-mtp-flag", b});
    }
    {
        std::vector<uint8_t> b = rec;
        wr_u64(b, 96, 1000000);  // beyond n_ctx
        bad.push_back({"length-over-context", b});
    }
    {
        // First sparse layer's kv.n sits right after the GDP vectors:
        // header (104) + gdp_count * (8 + conv_n*4 + 8 + s_n*4).
        std::vector<uint8_t> b = rec;
        const uint64_t gdp_count = rd_u64(rec, 32);
        const uint64_t conv_n = rd_u64(rec, 104);
        const uint64_t s_n = rd_u64(rec, 112 + conv_n * 4);
        const size_t first_kv = 104 + (size_t) gdp_count * (16 + (size_t) (conv_n + s_n) * 4);
        check(rd_u64(b, first_kv) == prompt.size(), label + ": first KV layer offset");
        wr_u64(b, first_kv, prompt.size() - 1);
        bad.push_back({"kv-length-mismatch", b});
    }
    for (const auto & kv : bad) {
        check(throws_nc([&] { be.seq_read(live, kv.second.data(), kv.second.size()); }),
              label + ": seq_read rejects " + kv.first);
        check(be.seq_len(live) == live_len, label + ": live length untouched after " + kv.first);
    }
    const std::vector<float> live_after = forward_last(be, live, {9});
    const int32_t live_ref = be.seq_new();
    forward_last(be, live_ref, {5, 6, 7, 8});
    const std::vector<float> live_ref_after = forward_last(be, live_ref, {9});
    check(max_abs_diff(live_after, live_ref_after) == 0.0f, label + ": live logits untouched after bad reads");
    be.seq_free(live_ref);
    be.seq_free(live);

    // Corrupted restore points are rejected too.
    check(throws_nc([&] {
        std::vector<uint8_t> b = rp_rec;
        b.push_back(0);
        (void) be.rp_read(b.data(), b.size());
    }), label + ": rp_read rejects trailing bytes");
    check(throws_nc([&] {
        std::vector<uint8_t> b = rp_rec;
        b.resize(b.size() / 2);
        (void) be.rp_read(b.data(), b.size());
    }), label + ": rp_read rejects truncated record");
    check(throws_nc([&] {
        std::vector<uint8_t> b = rp_rec;
        wr_u32(b, 88, rd_u32(b, 88) == 8u ? 1u : 8u);
        (void) be.rp_read(b.data(), b.size());
    }), label + ": rp_read rejects wrong KV type");
    if (kv_ggml_of(be) == 8u && !rp_rec.empty()) {
        // A q8 NCRF record written with the internal mode index 2 instead of GGML T_Q8_0 (8) must be refused.
        std::vector<uint8_t> b = rp_rec;
        wr_u32(b, 88, 2u);
        check(throws_nc([&] { (void) be.rp_read(b.data(), b.size()); }),
              label + ": rp_read rejects legacy internal q8 mode id");
    }

    be.rp_free(rp0.id);
    be.seq_free(s1);
}

void test_cpu_gpu_parity(nc::model & m, nc::backend & gpu, const std::string & kv, bool mtp,
                         const std::string & label) {
    nc::cpu_backend_options copt;
    copt.n_ctx = 256;
    copt.kv    = kv;
    copt.mtp   = mtp;
    auto cpu = nc::make_cpu_backend(m, copt);

    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<int32_t> tail   = {13, 14, 15, 16};

    const int32_t cs = cpu->seq_new();
    forward_last(*cpu, cs, prompt);
    const nc::restore_point crp = cpu->rp_take(cs);
    std::vector<uint8_t> cpu_rec, cpu_rp;
    cpu->seq_write(cs, cpu_rec);
    cpu->rp_write(crp.id, cpu_rp);
    const std::vector<float> cpu_tail = forward_last(*cpu, cs, tail);
    const std::vector<int32_t> cpu_gen = decode_from_row(*cpu, cs, cpu_tail, 6);
    cpu->seq_free(cs);
    cpu->rp_free(crp.id);

    check_header(cpu_rec, 0x5352434Eu, kv == "f32" ? 0u : kv == "f16" ? 1u : 8u, mtp ? 1u : 0u, label + " CPU NCRS");
    check_header(cpu_rp, 0x4652434Eu, kv == "f32" ? 0u : kv == "f16" ? 1u : 8u, mtp ? 1u : 0u, label + " CPU NCRF");

    // CPU record -> GPU.
    const int32_t gs = gpu.seq_new();
    gpu.seq_read(gs, cpu_rec.data(), cpu_rec.size());
    const nc::restore_point grp = gpu.rp_read(cpu_rp.data(), cpu_rp.size());
    check(grp.pos == (int64_t) prompt.size(), label + ": GPU reads CPU restore point");
    gpu.seq_restore(gs, grp.id);
    gpu.rp_free(grp.id);
    const std::vector<float> gpu_tail = forward_last(gpu, gs, tail);
    const std::vector<int32_t> gpu_gen = decode_from_row(gpu, gs, gpu_tail, 6);
    const float tol = kv == "f32" ? 1e-2f : 3e-2f;
    check(max_abs_diff(cpu_tail, gpu_tail) < tol,
          label + " CPU->GPU tail logits (diff=" + std::to_string(max_abs_diff(cpu_tail, gpu_tail)) + ")");
    check(gpu_gen == cpu_gen, label + " CPU->GPU greedy tokens");

    gpu.seq_free(gs);

    // GPU record at the prompt boundary -> CPU.
    const int32_t gs2 = gpu.seq_new();
    gpu.seq_read(gs2, cpu_rec.data(), cpu_rec.size());
    const nc::restore_point grp2 = gpu.rp_take(gs2);
    std::vector<uint8_t> gpu_rec, gpu_rp;
    gpu.seq_write(gs2, gpu_rec);
    gpu.rp_write(grp2.id, gpu_rp);
    check_header(gpu_rec, 0x5352434Eu, kv == "f32" ? 0u : kv == "f16" ? 1u : 8u, mtp ? 1u : 0u, label + " GPU NCRS");
    check_header(gpu_rp, 0x4652434Eu, kv == "f32" ? 0u : kv == "f16" ? 1u : 8u, mtp ? 1u : 0u, label + " GPU NCRF");
    gpu.rp_free(grp2.id);
    gpu.seq_free(gs2);

    const int32_t cs2 = cpu->seq_new();
    cpu->seq_read(cs2, gpu_rec.data(), gpu_rec.size());
    const nc::restore_point crp2 = cpu->rp_read(gpu_rp.data(), gpu_rp.size());
    cpu->seq_restore(cs2, crp2.id);
    cpu->rp_free(crp2.id);
    const std::vector<float> cpu_tail2 = forward_last(*cpu, cs2, tail);
    check(cpu_tail2.size() == cpu_tail.size() && max_abs_diff(cpu_tail, cpu_tail2) < tol,
          label + " GPU->CPU tail logits");
    check(decode_from_row(*cpu, cs2, cpu_tail2, 6) == gpu_gen, label + " GPU->CPU greedy tokens");
    cpu->seq_free(cs2);
}

std::vector<int32_t> cat(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
    std::vector<int32_t> r = a;
    r.insert(r.end(), b.begin(), b.end());
    return r;
}

nc::convo_options slot_opts(const std::filesystem::path & file) {
    nc::convo_options o;
    o.points_max    = 4;
    o.points_bytes  = 64ull << 20;
    o.every         = 8;
    o.turn_id       = 4;
    o.keep_max      = 2;
    o.keep_bytes    = 512ull << 20;
    o.keep_min      = 1;
    o.file          = file.string();
    o.key           = "nc-test-slots-v1";
    o.file_bytes    = 512ull << 20;
    return o;
}

void test_convo_picture_slots(nc::backend & be, const std::filesystem::path & tmp, const std::string & label);
void test_convo_steered_slots(nc::model & m, nc::backend & be, const std::filesystem::path & tmp,
                              const std::string & label);

void test_convo_slots(nc::model & m, nc::backend & be, const std::filesystem::path & tmp,
                      const std::string & label) {
    if (!be.state_io()) { return; }
    const std::filesystem::path slot_file = tmp / (label + ".ncslots");
    const auto o = slot_opts(slot_file);
    const std::vector<int32_t> prompt_a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<int32_t> prompt_b = {20, 21, 4, 22, 23, 24, 25, 26, 27, 28, 29, 30};

    // Uninterrupted reference on the same backend for A's second turn.
    std::vector<int32_t> a_turn1_toks;
    std::vector<int32_t> a_turn2_toks;
    {
        nc::convo cv(be, o, nullptr);
        a_turn1_toks = convo_turn(be, cv, prompt_a, 4);
        const std::vector<int32_t> next_a = cat(cat(prompt_a, a_turn1_toks), {13, 14, 15});
        a_turn2_toks = convo_turn(be, cv, next_a, 4);
    }

    // Switching A -> B -> A: returning to A must reuse the whole saved prefix and produce identical tokens.
    {
        nc::convo cv(be, o, nullptr);
        int64_t reused = -1;
        check(convo_turn(be, cv, prompt_a, 4, &reused) == a_turn1_toks && reused == 0, label + ": convo turn A1");
        const std::vector<int32_t> b_toks = convo_turn(be, cv, prompt_b, 4, &reused);
        check(b_toks.size() == 4 && reused == 0, label + ": convo turn B reads from 0 and sets A aside");
        check(cv.kept() == 1 && cv.kept_bytes() > 0, label + ": A kept in RAM");

        const std::vector<int32_t> next_a = cat(cat(prompt_a, a_turn1_toks), {13, 14, 15});
        check(convo_turn(be, cv, next_a, 4, &reused) == a_turn2_toks, label + ": convo turn A2 tokens identical");
        check(reused == (int64_t) (prompt_a.size() + a_turn1_toks.size()),
              label + ": convo turn A2 resumes from kept slot");
        check(cv.point_bytes() <= o.points_bytes, label + ": restore points within budget");

        // Save to .ncslots and reload in a fresh nc::convo (simulated restart).
        cv.save();
        check(std::filesystem::exists(slot_file), label + ": .ncslots written");
    }
    {
        nc::convo cv2(be, o, [&](const std::string & s) { std::cerr << "  [" << label << "] " << s << "\n"; });
        cv2.load();
        const std::vector<int32_t> next_a = cat(cat(prompt_a, a_turn1_toks), {13, 14, 15, 16});
        int64_t reused = -1;
        const std::vector<int32_t> cont = convo_turn(be, cv2, next_a, 3, &reused);
        check(reused >= (int64_t) (prompt_a.size() + a_turn1_toks.size()),
              label + ": reload from .ncslots reuses saved prefix (got " + std::to_string(reused) + ")");
        check(cont.size() == 3, label + ": reload decodes after restore");
    }

    // LRU eviction: keep_max = 2 evicts the least recently used conversation first.
    {
        nc::convo cv(be, o, nullptr);
        convo_turn(be, cv, prompt_a, 2);
        convo_turn(be, cv, prompt_b, 2);
        const std::vector<int32_t> prompt_c = {31, 4, 30, 29, 28, 27, 26, 25, 24, 23};
        convo_turn(be, cv, prompt_c, 2);
        const std::vector<int32_t> prompt_d = {18, 4, 19, 17, 16, 15, 14, 13, 12, 11};
        convo_turn(be, cv, prompt_d, 2);  // C is set aside: A, B, C exceed keep_max = 2 -> evicts A
        check(cv.kept() == 2, label + ": LRU keeps at most keep_max conversations");
        int64_t reused = -1;
        convo_turn(be, cv, cat(prompt_a, {13}), 1, &reused);
        check(reused == 0, label + ": evicted conversation A reads from 0");
    }

    // Byte-budget LRU eviction: a budget holding only one kept conversation evicts the older one.
    {
        auto bo = slot_opts(tmp / (label + "-bytes.ncslots"));
        bo.keep_bytes = 1;
        // Measure one conversation's kept size first, then allow roughly 1.5x of it.
        nc::convo probe(be, bo, nullptr);
        convo_turn(be, probe, prompt_a, 1);
        convo_turn(be, probe, prompt_b, 1);
        const uint64_t one_bytes = probe.kept_bytes();
        bo.keep_bytes = one_bytes + one_bytes / 2;
        nc::convo cv(be, bo, nullptr);
        convo_turn(be, cv, prompt_a, 1);
        convo_turn(be, cv, prompt_b, 1);
        const std::vector<int32_t> prompt_c = {31, 4, 30, 29, 28, 27, 26, 25, 24, 23};
        convo_turn(be, cv, prompt_c, 1);  // sets B aside: A + B exceeds the byte budget -> evicts A
        check(cv.kept() == 1 && cv.kept_bytes() <= bo.keep_bytes,
              label + ": byte-budget LRU evicts the least recently used conversation");
        int64_t reused = -1;
        convo_turn(be, cv, cat(prompt_a, {13}), 1, &reused);
        check(reused == 0, label + ": byte-budget evicted A reads from 0");
    }

    test_convo_picture_slots(be, tmp, label);
    test_convo_steered_slots(m, be, tmp, label);
}

// Steered conversations carry their own steer_key: A (ablate) -> B (ablate) -> A resumes from a kept slot, while
// ablate=0 on the same token IDs never reuses ablated state (in RAM or from .ncslots v3), and vice versa.
void test_convo_steered_slots(nc::model & m, nc::backend & be, const std::filesystem::path & tmp,
                              const std::string & label) {
    if (!be.state_io()) { return; }
    const std::filesystem::path slot_file = tmp / (label + "-steered.ncslots");
    const auto o = slot_opts(slot_file);
    const std::vector<int32_t> prompt_a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<int32_t> prompt_b = {20, 21, 4, 22, 23, 24, 25, 26, 27, 28, 29, 30};

    nc::steer_table st;
    st.kind   = nc::steer_kind::ablation;
    st.n_embd = (int32_t) m.hp.n_embd;
    st.dir.assign((size_t) m.hp.n_layer * (size_t) m.hp.n_embd, 0.0f);
    st.scale.assign(m.hp.n_layer, 1.0f);
    for (int64_t l = 0; l < m.hp.n_layer; ++l) {
        float * row  = st.dir.data() + (size_t) (l * m.hp.n_embd);
        float   norm = 0.0f;
        for (int64_t d = 0; d < m.hp.n_embd; ++d) {
            row[d] = std::sin((float) (l * 31 + d + 1) * 0.37f);
            norm += row[d] * row[d];
        }
        norm = std::sqrt(norm);
        for (int64_t d = 0; d < m.hp.n_embd; ++d) { row[d] /= norm; }
    }
    be.set_steer(st);

    std::vector<int32_t> abl_a1, abl_a2, plain_a1, plain_next_a2;
    {
        nc::convo cv(be, o, nullptr);
        cv.set_steer(2);
        abl_a1 = convo_turn(be, cv, prompt_a, 4);
        abl_a2 = convo_turn(be, cv, cat(cat(prompt_a, abl_a1), {13, 14, 15}), 4);
    }
    {
        nc::convo cv(be, o, nullptr);
        cv.set_steer(0);
        plain_a1 = convo_turn(be, cv, prompt_a, 4);
        plain_next_a2 = convo_turn(be, cv, cat(cat(prompt_a, plain_a1), {13, 14}), 4);
    }

    // 1. Ablated A -> ablated B -> ablated A: resumes from the kept slot.
    {
        std::vector<std::string> logs;
        nc::convo cv(be, o, [&](const std::string & s) { logs.push_back(s); });
        int64_t reused = -1;
        cv.set_steer(2);
        check(convo_turn(be, cv, prompt_a, 4, &reused) == abl_a1 && reused == 0, label + ": ablated A1 reads from 0");
        convo_turn(be, cv, prompt_b, 4, &reused);
        check(reused == 0 && cv.kept() == 1, label + ": ablated A -> B sets A aside under key 2");
        const std::vector<int32_t> na = cat(cat(prompt_a, abl_a1), {13, 14, 15});
        check(convo_turn(be, cv, na, 4, &reused) == abl_a2 &&
                  reused == (int64_t) (prompt_a.size() + abl_a1.size()),
              label + ": ablated A2 resumes from kept slot (got " + std::to_string(reused) + ")");
        bool set_aside_log = false, took_back_log = false;
        for (const std::string & s : logs) {
            set_aside_log = set_aside_log || s.find("slots: set aside") != std::string::npos;
            took_back_log = took_back_log || s.find("slots: took back") != std::string::npos;
        }
        check(set_aside_log && took_back_log, label + ": steered kept slot logs set aside and took back");

        // 2. Same token IDs with steering off (key 0): never reuse the ablated live state.
        const std::filesystem::path mixed_file = tmp / (label + "-steered-mixed.ncslots");
        nc::convo cv_plain(be, slot_opts(mixed_file), nullptr);
        cv_plain.set_steer(2);
        convo_turn(be, cv_plain, prompt_a, 4);
        cv_plain.set_steer(0);
        check(convo_turn(be, cv_plain, prompt_a, 4, &reused) == plain_a1 && reused == 0,
              label + ": unablated request on ablated history reads from 0 in RAM");
        // Switching back to key 2 restores the ablated conversation that was set aside under key 2.
        cv_plain.set_steer(2);
        const std::vector<int32_t> got_back = convo_turn(be, cv_plain, na, 4, &reused);
        check(got_back == abl_a2 && reused == (int64_t) (prompt_a.size() + abl_a1.size()),
              label + ": switching back to key 2 restores the ablated kept slot (got " + std::to_string(reused) + ")");

        // A cold request under the other key also reuses nothing and leaves the kept slot intact.
        cv_plain.set_steer(0);
        const std::vector<int32_t> got_cold = convo_turn(be, cv_plain, prompt_a, 4, &reused, {}, true);
        check(got_cold == plain_a1 && reused == 0,
              label + ": cold unablated request reuses 0 (got " + std::to_string(reused) + ")");
        check(cv_plain.kept() >= 1, label + ": cold request leaves the ablated kept conversation aside");
        cv.save();
        check(std::filesystem::exists(slot_file), label + ": steered conversation is written to .ncslots");
        if (std::filesystem::exists(slot_file)) {
            std::ifstream f(slot_file, std::ios::binary);
            std::vector<uint8_t> head(8);
            f.read((char *) head.data(), 8);
            check(rd_u32(head, 4) == 3, label + ": .ncslots layout version is 3");
        }

        // 4. A mixed v3 file (key 0 live, key 2 kept) restores only the matching key's conversation.
        cv_plain.save();
        nc::convo cv_mix(be, slot_opts(mixed_file), nullptr);
        cv_mix.load();
        check(cv_mix.kept() >= 1, label + ": v3 .ncslots reloads kept steered conversations");
        cv_mix.set_steer(0);
        const std::vector<int32_t> np      = cat(cat(prompt_a, plain_a1), {13, 14});
        const std::vector<int32_t> got_np  = convo_turn(be, cv_mix, np, 4, &reused);
        check(got_np == plain_next_a2 && reused == (int64_t) (prompt_a.size() + plain_a1.size()),
              label + ": v3 .ncslots resumes the plain conversation under key 0 (got " + std::to_string(reused) + ")");
        cv_mix.set_steer(2);
        const std::vector<int32_t> got_na2 = convo_turn(be, cv_mix, na, 4, &reused);
        check(got_na2 == abl_a2 && reused >= (int64_t) (prompt_a.size() + abl_a1.size()),
              label + ": v3 .ncslots resumes the ablated conversation under key 2 after key 0 (got " +
                  std::to_string(reused) + ")");
    }

    // 3. Cross-key isolation across .ncslots save/load: a file holding only one key never serves the other key.
    {
        const auto na      = cat(cat(prompt_a, abl_a1), {13, 14, 15});
        const auto np_cont = cat(cat(cat(prompt_a, plain_a1), {13, 14}), {15, 16});
        std::vector<int32_t> abl_np_cont;
        {
            nc::convo ref(be, o, nullptr);
            ref.set_steer(2);
            abl_np_cont = convo_turn(be, ref, np_cont, 4);
        }
        for (uint32_t writer_key : {2u, 0u}) {
            const std::filesystem::path one_file = tmp / (label + "-one-key-" + std::to_string(writer_key) + ".ncslots");
            {
                nc::convo cv(be, slot_opts(one_file), nullptr);
                cv.set_steer(writer_key);
                convo_turn(be, cv, prompt_a, 4);
                cv.save();
            }
            nc::convo cv(be, slot_opts(one_file), nullptr);
            cv.load();
            int64_t reused = -1;
            if (writer_key == 2) {
                cv.set_steer(0);
                const std::vector<int32_t> got = convo_turn(be, cv, prompt_a, 4, &reused);
                check(got == plain_a1 && reused == 0,
                      label + ": .ncslots ablated-only state is never reused for key 0 (got " +
                          std::to_string(reused) + ")");
            } else {
                cv.set_steer(2);
                const std::vector<int32_t> got = convo_turn(be, cv, np_cont, 4, &reused);
                check(got == abl_np_cont && reused == 0,
                      label + ": .ncslots plain-only state is never reused for key 2 (got " + std::to_string(reused) +
                          ")");
            }
        }
        // And the ablated-only file still resumes under key 2 after a key-0 request set it aside.
        nc::convo cv(be, slot_opts(tmp / (label + "-one-key-2.ncslots")), nullptr);
        cv.load();
        int64_t reused = -1;
        cv.set_steer(0);
        convo_turn(be, cv, prompt_a, 4, &reused);
        cv.set_steer(2);
        const std::vector<int32_t> got = convo_turn(be, cv, na, 4, &reused);
        check(got == abl_a2 && reused == (int64_t) (prompt_a.size() + abl_a1.size()),
              label + ": .ncslots ablated state survives key-0 mismatch and resumes under key 2");
        be.clear_steer(nc::steer_kind::ablation);
    }
}

// Picture signatures travel with the live and every kept conversation (layout v2 of .ncslots).
void test_convo_picture_slots(nc::backend & be, const std::filesystem::path & tmp, const std::string & label) {
    if (!be.state_io()) { return; }
    const auto o = slot_opts(tmp / (label + "-pics.ncslots"));
    const std::vector<int32_t> prompt_a = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const std::vector<int32_t> prompt_b = {20, 21, 4, 22, 23, 24, 25, 26, 27, 28, 29, 30};
    const nc::picture_signature pics_a  = {{2, 111}};
    const nc::picture_signature pics_a2 = {{2, 111}, {17, 222}};  // after prompt_a (12) + 4 written + 1
    const nc::picture_signature pics_bad = {{2, 999}};

    std::vector<int32_t> a1;
    // A (with picture 1) -> B (text) -> A text follow-up -> B -> A + picture 2, all through kept slots.
    {
        nc::convo cv(be, o, nullptr);
        int64_t reused = -1;
        a1 = convo_turn(be, cv, prompt_a, 4, &reused, pics_a);
        check(reused == 0, label + ": pic turn A1 reads from 0");
        convo_turn(be, cv, prompt_b, 4, &reused, {});
        check(reused == 0 && cv.kept() == 1, label + ": pic turn B sets A aside");

        const std::vector<int32_t> next_a = cat(cat(prompt_a, a1), {13, 14, 15});
        convo_turn(be, cv, next_a, 4, &reused, pics_a);
        check(reused == (int64_t) (prompt_a.size() + a1.size()),
              label + ": pic A2 text follow-up reuses kept A (got " + std::to_string(reused) + ")");

        convo_turn(be, cv, cat(prompt_b, {13, 14}), 2, &reused, {});
        const std::vector<int32_t> next_a2 = cat(next_a, {15, 16});
        convo_turn(be, cv, next_a2, 2, &reused, pics_a2);
        check(reused >= 8 && reused <= 17,
              label + ": pic A3 with appended picture 2 reuses kept A before the new picture (got " +
                  std::to_string(reused) + ")");

        cv.save();
    }
    {
        nc::convo cv(be, o, nullptr);
        cv.load();
        int64_t reused = -1;
        const std::vector<int32_t> next_a2 = cat(cat(cat(prompt_a, a1), {13, 14, 15}), {15, 16, 17});
        convo_turn(be, cv, next_a2, 2, &reused, pics_a2);
        check(reused >= (int64_t) (prompt_a.size() + a1.size()),
              label + ": .ncslots v2 reload reuses picture conversation (got " + std::to_string(reused) + ")");
        const nc::picture_signature bad_a2 = {{2, 999}, {17, 222}};
        convo_turn(be, cv, cat(cat(prompt_a, a1), {13, 14, 15, 16}), 1, &reused, bad_a2);
        check(reused == 0, label + ": changed pixels after .ncslots reload read from 0");
    }

    // A client that dropped part of the reply puts the new picture inside the cached text: reuse stops
    // strictly before the new picture's placeholder tokens, even when they were cached as ordinary text.
    {
        nc::convo cv(be, o, nullptr);
        int64_t reused = -1;
        convo_turn(be, cv, prompt_a, 4, &reused, pics_a);
        const std::vector<int32_t> short_ids = cat(cat(prompt_a, {5}), {10, 10, 13, 4});
        convo_turn(be, cv, short_ids, 4, &reused, pics_a);  // placeholder tokens read as plain text
        const nc::picture_signature early_pic = {{2, 111}, {(int64_t) prompt_a.size() + 1, 222}};
        convo_turn(be, cv, short_ids, 4, &reused, early_pic);
        check(reused > 0 && reused <= (int64_t) prompt_a.size() + 1,
              label + ": new picture inside cached text caps reuse before its offset (got " +
                  std::to_string(reused) + ")");
    }

    // An incompatible live candidate does not poison a compatible kept candidate, and vice versa.
    {
        nc::convo cv(be, o, nullptr);
        int64_t reused = -1;
        convo_turn(be, cv, prompt_a, 4, &reused, pics_a);
        convo_turn(be, cv, prompt_b, 2, &reused, {});            // A (pic 1) kept
        convo_turn(be, cv, prompt_a, 2, &reused, pics_bad);      // live now has incompatible pixels
        const std::vector<int32_t> next_a = cat(cat(prompt_a, a1), {13, 14});
        convo_turn(be, cv, next_a, 2, &reused, pics_a);
        check(reused == (int64_t) (prompt_a.size() + a1.size()),
              label + ": incompatible live skipped in favour of compatible kept A (got " + std::to_string(reused) + ")");

        nc::convo cv2(be, o, nullptr);
        convo_turn(be, cv2, prompt_a, 2, &reused, pics_bad);
        const std::vector<int32_t> b1 = convo_turn(be, cv2, prompt_b, 2, &reused, pics_a);  // bad kept, live has pic 1
        const std::vector<int32_t> next_b = cat(cat(prompt_b, b1), {13, 14});
        convo_turn(be, cv2, next_b, 2, &reused, pics_a);
        check(reused == (int64_t) (prompt_b.size() + b1.size()),
              label + ": incompatible kept skipped in favour of compatible live (got " + std::to_string(reused) + ")");

        convo_turn(be, cv2, cat(prompt_b, {13}), 1, &reused, {});
        check(reused == 0, label + ": removing an earlier picture reads from 0");
    }

    // An older v1 .ncslots file (without picture signatures) is skipped with a clear log line, never misread.
    {
        const std::filesystem::path v1_file = tmp / (label + "-v1.ncslots");
        std::vector<uint8_t> head = {'Q', '4', 'C', 'V'};
        const auto o1 = slot_opts(v1_file);
        auto put32 = [](std::vector<uint8_t> & b, uint32_t v) {
            for (int i = 0; i < 4; ++i) { b.push_back((uint8_t) (v >> (8 * i))); }
        };
        put32(head, 1);
        put32(head, (uint32_t) o1.key.size());
        head.insert(head.end(), o1.key.begin(), o1.key.end());
        put32(head, 0);  // 0 records
        put32(head, nc::crc32_of(head.data(), head.size()));
        {
            std::ofstream f(v1_file, std::ios::binary | std::ios::trunc);
            f.write((const char *) head.data(), (std::streamsize) head.size());
        }
        std::vector<std::string> logs;
        nc::convo cv(be, o1, [&](const std::string & s) { logs.push_back(s); });
        cv.load();
        check(cv.kept() == 0, label + ": v1 .ncslots file loads no conversations");
        bool mentioned = false;
        for (const std::string & s : logs) {
            mentioned = mentioned || s.find("version 1") != std::string::npos;
        }
        check(mentioned, label + ": v1 .ncslots skip is logged clearly");
    }

    // A v2 .ncslots file (picture signatures, no per-conversation steer_key) is skipped cleanly too.
    {
        const std::filesystem::path v2_file = tmp / (label + "-v2.ncslots");
        std::vector<uint8_t> head = {'Q', '4', 'C', 'V'};
        const auto o2 = slot_opts(v2_file);
        auto put32 = [](std::vector<uint8_t> & b, uint32_t v) {
            for (int i = 0; i < 4; ++i) { b.push_back((uint8_t) (v >> (8 * i))); }
        };
        put32(head, 2);
        put32(head, (uint32_t) o2.key.size());
        head.insert(head.end(), o2.key.begin(), o2.key.end());
        put32(head, 0);  // 0 records
        put32(head, nc::crc32_of(head.data(), head.size()));
        {
            std::ofstream f(v2_file, std::ios::binary | std::ios::trunc);
            f.write((const char *) head.data(), (std::streamsize) head.size());
        }
        std::vector<std::string> logs;
        nc::convo cv(be, o2, [&](const std::string & s) { logs.push_back(s); });
        cv.load();
        check(cv.kept() == 0, label + ": v2 .ncslots file loads no conversations");
        bool mentioned = false;
        for (const std::string & s : logs) {
            mentioned = mentioned || s.find("version 2") != std::string::npos;
        }
        check(mentioned, label + ": v2 .ncslots skip is logged clearly");
    }
}

int run_all(int argc, char ** argv) {
    if (argc < 2) {
        std::cerr << "usage: nc_test_slots <model.gguf> [mtp.gguf] [--gpus 0,1]\n";
        return 2;
    }
    nc::model_load_options mopt;
    std::string gpu_list = "0";
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--gpus" && i + 1 < argc) {
            gpu_list = argv[++i];
        } else if (mopt.mtp_path.empty()) {
            mopt.mtp_path = arg;
        }
    }
    std::vector<int> gpus;
    {
        size_t pos = 0;
        while (pos <= gpu_list.size()) {
            const size_t comma = gpu_list.find(',', pos);
            gpus.push_back(std::stoi(gpu_list.substr(pos, comma == std::string::npos ? comma : comma - pos)));
            if (comma == std::string::npos) { break; }
            pos = comma + 1;
        }
    }

    std::unique_ptr<nc::model> m = nc::model::load(argv[1], mopt);
    const bool has_mtp = m->has_mtp();
    std::cerr << "nc_test_slots: model loaded, mtp=" << (has_mtp ? "yes" : "no") << ", gpus=" << gpu_list << "\n";

    std::error_code ec;
#if defined(_WIN32)
    const int pid = _getpid();
#else
    const int pid = (int) getpid();
#endif
    const std::filesystem::path tmp = std::filesystem::temp_directory_path(ec) /
                                      ("nc-test-slots-" + std::to_string(pid) + "-" +
                                       std::to_string((long long) std::time(nullptr)));
    std::filesystem::create_directories(tmp, ec);

    for (bool mtp : {false, true}) {
        if (mtp && !has_mtp) { continue; }
        const std::string suffix = mtp ? "+mtp" : "";
        nc::cpu_backend_options copt;
        copt.n_ctx = 256;
        copt.kv    = "f32";
        copt.mtp   = mtp;
        auto cpu = nc::make_cpu_backend(*m, copt);
        test_roundtrip_and_validation(*cpu, mtp, "cpu" + suffix);
        test_convo_slots(*m, *cpu, tmp, "cpu" + suffix);
        if (mtp) {
            copt.kv = "f16";
            auto cpu16 = nc::make_cpu_backend(*m, copt);
            test_roundtrip_and_validation(*cpu16, mtp, "cpu-f16" + suffix);
            copt.kv = "q8";
            auto cpu8 = nc::make_cpu_backend(*m, copt);
            test_roundtrip_and_validation(*cpu8, mtp, "cpu-q8" + suffix);
        }
    }

#if defined(NC_WITH_CUDA) || defined(NC_WITH_HIP) || defined(NC_WITH_SYCL)
    const char * gpu_name =
#if defined(NC_WITH_HIP)
        "hip";
#elif defined(NC_WITH_SYCL)
        "sycl";
#else
        "cuda";
#endif
    std::vector<std::pair<std::string, std::unique_ptr<nc::backend>>> configs;
    for (bool mtp : {false, true}) {
        if (mtp && !has_mtp) { continue; }
        for (const char * kv : {"f32", "f16", "q8"}) {
            nc::cuda_backend_options gopt;
            gopt.devices = {gpus[0]};
            gopt.n_ctx   = 256; gopt.n_seq_max = 4;
            gopt.kv      = kv;
            gopt.mtp     = mtp;
            auto be = nc::make_cuda_backend(*m, gopt);
            const std::string label = std::string(gpu_name) + "-" + kv + (mtp ? "+mtp" : "");
            std::cerr << "== " << label << " ==\n";
            test_roundtrip_and_validation(*be, mtp, label);
            test_cpu_gpu_parity(*m, *be, kv, mtp, label);
            test_convo_slots(*m, *be, tmp, label);
        }
    }

    if (gpus.size() >= 2) {
        for (bool mtp : {false, true}) {
            if (mtp && !has_mtp) { continue; }
            const std::string suffix = mtp ? "+mtp" : "";
            // 2-GPU layer split.
            {
                nc::cuda_backend_options gopt;
                gopt.devices = {gpus[0], gpus[1]};
                gopt.n_ctx   = 256; gopt.n_seq_max = 4;
                gopt.kv      = "f16";
                gopt.mtp     = mtp;
                auto be = nc::make_cuda_backend(*m, gopt);
                const std::string label = std::string(gpu_name) + "-split" + suffix;
                std::cerr << "== " << label << " ==\n";
                test_roundtrip_and_validation(*be, mtp, label);
                test_cpu_gpu_parity(*m, *be, "f16", mtp, label);
                test_convo_slots(*m, *be, tmp, label);
            }
            // Tensor parallelism.
            {
                set_env("MAYA_NC_TP", "1");
                nc::cuda_backend_options gopt;
                gopt.devices = {gpus[0], gpus[1]};
                gopt.n_ctx   = 256; gopt.n_seq_max = 4;
                gopt.kv      = "f16";
                gopt.mtp     = mtp;
                auto be = nc::make_cuda_backend(*m, gopt);
                set_env("MAYA_NC_TP", nullptr);
                const std::string label = std::string(gpu_name) + "-tp" + suffix;
                std::cerr << "== " << label << " ==\n";
                test_roundtrip_and_validation(*be, mtp, label);
                test_cpu_gpu_parity(*m, *be, "f16", mtp, label);
                test_convo_slots(*m, *be, tmp, label);
            }
            // Cross-configuration restore in both directions: 1 GPU <-> 2-GPU split <-> TP.
            for (int writer = 0; writer < 3; ++writer) {
                const auto make_be = [&](int mode) -> std::unique_ptr<nc::backend> {
                    if (mode == 2) { set_env("MAYA_NC_TP", "1"); }
                    nc::cuda_backend_options g;
                    g.devices = mode == 0 ? std::vector<int>{gpus[0]} : std::vector<int>{gpus[0], gpus[1]};
                    g.n_ctx   = 256; g.n_seq_max = 4;
                    g.kv      = "f16";
                    g.mtp     = mtp;
                    auto ptr = nc::make_cuda_backend(*m, g);
                    set_env("MAYA_NC_TP", nullptr);
                    return ptr;
                };
                const std::string wl = std::string(gpu_name) + (writer == 0 ? "-f16" : writer == 1 ? "-split" : "-tp") + suffix;
                {
                    auto bw = make_be(writer);
                    test_convo_slots(*m, *bw, tmp, wl);
                }
                for (int reader = 0; reader < 3; ++reader) {
                    if (reader == writer) { continue; }
                    auto br = make_be(reader);
                    const std::string rl = std::string(gpu_name) + (reader == 0 ? "-f16" : reader == 1 ? "-split" : "-tp") + suffix;
                    nc::convo cv(*br, slot_opts(tmp / (wl + ".ncslots")), nullptr);
                    cv.load();
                    const std::vector<int32_t> ids = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
                    int64_t reused = -1;
                    const auto toks = convo_turn(*br, cv, ids, 2, &reused);
                    check(reused >= 8, rl + ": cross-config load from " + wl + " .ncslots");
                    check(toks.size() == 2, rl + ": cross-config decode");
                }
            }
        }
    }
#endif

    std::filesystem::remove_all(tmp, ec);
    if (g_fail != 0) {
        std::cerr << "nc_test_slots: " << g_fail << " check(s) failed\n";
        return 1;
    }
    std::cout << "nc_test_slots: PASS\n";
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        return run_all(argc, argv);
    } catch (const std::exception & e) {
        std::cerr << "nc_test_slots: fatal: " << e.what() << "\n";
        return 1;
    }
}
