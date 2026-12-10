// Project Maya - qwen4moe
//
// Tests for the lora adapter (src/qwen4moe/q4_lora.h): the loader over a synthetic adapter GGUF (the format
// convert_lora_to_gguf.py writes: general.type "adapter", adapter.type "lora", the output.weight.lora_a/.lora_b
// pair) and the logits epilogue's numerics against an independent dot product.

#include "q4_lora.h"

#include "q4_gguf.h"  // q4::error

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                    \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
            ++g_fail;                                                                  \
        }                                                                              \
    } while (0)

// A minimal GGUF writer (little-endian hosts), like test_gguf.cpp's: one alignment (32), f32/str kvs, f32 tensors.
struct writer {
    std::vector<uint8_t> b;

    template <typename T> void put(T v) {
        const uint8_t * p = reinterpret_cast<const uint8_t *>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void str(const std::string & s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void kv_str(const std::string & k, const std::string & v) { str(k); put<uint32_t>(8); str(v); }
    void kv_f32(const std::string & k, float v) { str(k); put<uint32_t>(6); put<float>(v); }
};

struct tensor_def {
    std::string          name;
    std::vector<int64_t> ne;  // ggml order: ne[0] contiguous
    std::vector<float>   vals;
};

void save(const std::string & path, const std::vector<uint8_t> & b) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char *>(b.data()), (std::streamsize) b.size());
}

std::vector<uint8_t> build(const std::vector<std::pair<std::string, std::string>> & str_kvs,
                           const std::vector<std::pair<std::string, float>> & f32_kvs,
                           const std::vector<tensor_def> & tensors) {
    const uint32_t align = 32;
    writer       w;
    w.put<uint32_t>(0x46554747u);
    w.put<uint32_t>(3);
    w.put<uint64_t>(tensors.size());
    w.put<uint64_t>(str_kvs.size() + f32_kvs.size());
    for (const auto & kv : str_kvs) {
        w.kv_str(kv.first, kv.second);
    }
    for (const auto & kv : f32_kvs) {
        w.kv_f32(kv.first, kv.second);
    }
    uint64_t off = 0;
    for (const auto & t : tensors) {
        w.str(t.name);
        w.put<uint32_t>((uint32_t) t.ne.size());
        for (int64_t d : t.ne) {
            w.put<int64_t>(d);
        }
        w.put<uint32_t>(q4::T_F32);
        w.put<uint64_t>(off);
        off += (t.vals.size() * 4 + align - 1) / align * align;
    }
    while (w.b.size() % align) {
        w.b.push_back(0);
    }
    for (const auto & t : tensors) {
        for (float v : t.vals) {
            w.put<float>(v);
        }
        while (w.b.size() % align) {
            w.b.push_back(0);
        }
    }
    return w.b;
}

const std::vector<std::pair<std::string, std::string>> k_adapter_kvs = {
    {"general.architecture", "qwen4exp"},
    {"general.type", "adapter"},
    {"adapter.type", "lora"},
};

// the pair of one adapter: rank 4 on hidden 8, vocab 16 (a[k][i] = (k + 1) * (i + 1) / 100,
// b[v][k] = (v - 7) * (k - 1.5) / 50), the shapes the loader wants: lora_a ne (8, 4), lora_b ne (4, 16)
std::vector<tensor_def> adapter_tensors() {
    tensor_def a{"output.weight.lora_a", {8, 4}, {}};
    for (int64_t k = 0; k < 4; ++k) {
        for (int64_t i = 0; i < 8; ++i) {
            a.vals.push_back((float) ((k + 1) * (i + 1)) / 100.0f);
        }
    }
    tensor_def b{"output.weight.lora_b", {4, 16}, {}};
    for (int64_t v = 0; v < 16; ++v) {
        for (int64_t k = 0; k < 4; ++k) {
            b.vals.push_back((float) ((v - 7) * (k - 1.5)) / 50.0f);
        }
    }
    return {a, b};
}

template <typename F> bool throws(F && f) {
    try {
        f();
    } catch (const q4::error &) {
        return true;
    }
    return false;
}

void test_load(const std::string & dir) {
    const std::string path = dir + "/q4lora-test-adapter.gguf";

    // the plain file: alpha 8 over rank 4 -> the epilogue strength is 2
    save(path, build(k_adapter_kvs, {{"adapter.lora.alpha", 8.0f}}, adapter_tensors()));
    std::vector<std::string> notes;
    const q4::lora_table     t = q4::load_lora_adapter(path, 8, 16, &notes);
    CHECK(t.rank == 4);
    CHECK(t.n_embd == 8);
    CHECK(t.n_vocab == 16);
    CHECK(t.scale > 1.9999f && t.scale < 2.0001f);
    CHECK(t.a.size() == 32);
    CHECK(t.b.size() == 64);
    CHECK(t.a[0] == 0.01f);                          // a[0][0] = 1 * 1 / 100
    CHECK(t.a[8 + 7] == 0.16f);                      // a[1][7] = 2 * 8 / 100
    CHECK(t.b[4 * 3 + 0] == 0.12f);                  // b[3][0] = (3 - 7) * (0 - 1.5) / 50
    CHECK(notes.empty());

    // without adapter.lora.alpha the strength is 1
    save(path, build(k_adapter_kvs, {}, adapter_tensors()));
    const q4::lora_table t1 = q4::load_lora_adapter(path, 8, 16);
    CHECK(t1.scale == 1.0f);
    CHECK(t1.rank == 4);

    // an adapter for another architecture loads with a note
    auto other = k_adapter_kvs;
    other[0]     = {"general.architecture", "llama"};
    save(path, build(other, {}, adapter_tensors()));
    notes.clear();
    (void) q4::load_lora_adapter(path, 8, 16, &notes);
    CHECK(notes.size() == 1);

    // refusals: not an adapter, not a lora, a foreign tensor, a missing tensor, shapes that do not fit
    save(path, build({{"general.architecture", "qwen4exp"}}, {}, adapter_tensors()));
    CHECK(throws([&] { (void) q4::load_lora_adapter(path, 8, 16); }));
    save(path, build({{"general.architecture", "qwen4exp"}, {"general.type", "adapter"},
                      {"adapter.type", "full"}},
                     {}, adapter_tensors()));
    CHECK(throws([&] { (void) q4::load_lora_adapter(path, 8, 16); }));
    auto ts  = adapter_tensors();
    ts.push_back(tensor_def{"blk.0.attn_output.weight.lora_a", {8, 4}, ts[0].vals});
    save(path, build(k_adapter_kvs, {}, ts));
    CHECK(throws([&] { (void) q4::load_lora_adapter(path, 8, 16); }));
    save(path, build(k_adapter_kvs, {}, {adapter_tensors()[0]}));
    CHECK(throws([&] { (void) q4::load_lora_adapter(path, 8, 16); }));
    auto bad     = adapter_tensors();
    bad[1].ne    = {5, 16};  // lora_b's rank does not meet lora_a's
    save(path, build(k_adapter_kvs, {}, bad));
    CHECK(throws([&] { (void) q4::load_lora_adapter(path, 8, 16); }));
    save(path, build(k_adapter_kvs, {}, adapter_tensors()));
    CHECK(throws([&] { (void) q4::load_lora_adapter(path, 4, 16); }));   // another hidden size
    CHECK(throws([&] { (void) q4::load_lora_adapter(path, 8, 32); }));   // another vocab
    CHECK(throws([&] { (void) q4::load_lora_adapter(path + ".missing", 8, 16); }));
}

void test_head_rows(const std::string & dir) {
    const std::string      path = dir + "/q4lora-test-adapter.gguf";
    save(path, build(k_adapter_kvs, {}, adapter_tensors()));  // strength 1
    const q4::lora_table   t    = q4::load_lora_adapter(path, 8, 16);
    const int64_t          n_out = 3, ldx = 8, ldg = 16;
    std::vector<float>     x((size_t) (n_out * ldx)), g((size_t) (n_out * ldg), 0.0f);
    for (int64_t i = 0; i < n_out * ldx; ++i) {
        x[(size_t) i] = (float) ((i * 7) % 13 - 6) / 8.0f;
    }
    q4::lora_head_rows(t, x.data(), ldx, n_out, g.data(), ldg);
    for (int64_t i = 0; i < n_out; ++i) {
        for (int64_t v = 0; v < 16; ++v) {
            float want = 0.0f;
            for (int64_t k = 0; k < 4; ++k) {
                float d = 0.0f;
                for (int64_t j = 0; j < 8; ++j) {
                    d += t.a[(size_t) (k * 8 + j)] * x[(size_t) (i * ldx + j)];
                }
                want += t.b[(size_t) (v * 4 + k)] * d;
            }
            CHECK(std::abs(g[(size_t) (i * ldg + v)] - want) < 1e-5f);
        }
    }
    // a vocab slice covers the same rows as the full run's slice
    std::vector<float> g2((size_t) (n_out * ldg), 0.0f);
    q4::lora_head_rows(t, x.data(), ldx, n_out, g2.data(), ldg, 5, 6);
    for (int64_t i = 0; i < n_out; ++i) {
        for (int64_t v = 0; v < 6; ++v) {
            CHECK(std::abs(g2[(size_t) (i * ldg + 5 + v)] - g[(size_t) (i * ldg + 5 + v)]) < 1e-6f);
        }
    }
    // an empty table is a no-op
    q4::lora_table empty;
    std::vector<float> g3((size_t) (n_out * ldg), 1.0f);
    q4::lora_head_rows(empty, x.data(), ldx, n_out, g3.data(), ldg);
    CHECK(g3[0] == 1.0f && g3.back() == 1.0f);
}

}  // namespace

int main() {
    const char *      tmp = std::getenv("TMPDIR");
    const std::string dir = tmp && *tmp ? tmp : ".";
    test_load(dir);
    test_head_rows(dir);
    std::remove((dir + "/q4lora-test-adapter.gguf").c_str());
    if (g_fail) {
        std::fprintf(stderr, "test_lora: %d check(s) failed\n", g_fail);
        return 1;
    }
    std::printf("test_lora: all checks passed\n");
    return 0;
}
