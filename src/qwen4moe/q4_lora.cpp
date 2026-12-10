// Project Maya - qwen4moe
//
// q4_lora.h's loader: llama.cpp's adapter GGUF (train_lora.cpp's format, as convert_lora_to_gguf.py writes it:
// general.type "adapter", adapter.type "lora", adapter.lora.alpha, the tensor pair output.weight.lora_a of
// ne (n_embd, rank) and output.weight.lora_b of ne (rank, n_vocab)). The arithmetic is q4_lora.h's.

#include "q4_lora.h"

#include "q4_gguf.h"
#include "q4_quant.h"

#include <cmath>
#include <memory>

namespace q4 {
namespace {

// dequantizes one tensor of n values to FP32; only the adapter's storage types are accepted
void read_f32(const gguf_tensor & t, const std::string & path, float * dst, int64_t n) {
    if (t.type != (uint32_t) T_F16 && t.type != (uint32_t) T_F32) {
        throw error(path + ": " + t.name + " holds " + type_name(t.type) +
                    "; a lora adapter's tensors are F16 or F32");
    }
    const uint64_t esz = t.type == (uint32_t) T_F32 ? 4 : 2;
    if (t.nelements() != n || t.data == nullptr || t.nbytes < (uint64_t) t.nelements() * esz) {
        throw error(path + ": " + t.name + " must hold " + std::to_string((long long) n) + " values (it holds " +
                    std::to_string((long long) t.nelements()) + ")");
    }
    dequantize_row(t.type, t.data, dst, n);
}

}  // namespace

lora_table load_lora_adapter(const std::string & path, int64_t n_embd, int64_t n_vocab,
                             std::vector<std::string> * notes) {
    if (n_embd < 1 || n_vocab < 1) {
        throw error("--lora: the model has no output head to adapt");
    }
    std::unique_ptr<gguf_model_file> f;
    try {
        f = gguf_model_file::open_file(path);
    } catch (const std::exception & e) {
        throw error(path + ": " + e.what());
    }
    std::string type;
    if (!f->get("general.type", type) || type != "adapter") {
        throw error(path + ": not an adapter GGUF (general.type is '" + type + "', not 'adapter')");
    }
    std::string at;
    if (!f->get("adapter.type", at) || at != "lora") {
        throw error(path + ": not a lora adapter (adapter.type is '" + at + "', not 'lora')");
    }
    std::string arch;
    if (f->get("general.architecture", arch) && arch != "qwen4exp" && notes != nullptr) {
        notes->push_back(path + " was made for architecture '" + arch + "', not qwen4exp");
    }

    const gguf_tensor * ta = nullptr;
    const gguf_tensor * tb = nullptr;
    for (const gguf_tensor & t : f->tensors()) {
        if (t.name == "output.weight.lora_a") {
            ta = &t;
        } else if (t.name == "output.weight.lora_b") {
            tb = &t;
        } else {
            throw error(path + ": " + t.name +
                        " is a tensor this engine cannot apply (v1 adapters touch output.weight only)");
        }
    }
    if (ta == nullptr || tb == nullptr) {
        throw error(path + ": an output.weight.lora_a / output.weight.lora_b tensor pair is needed");
    }
    if (ta->n_dims != 2 || ta->ne[0] != n_embd || tb->n_dims != 2 || tb->ne[1] != n_vocab ||
        ta->ne[1] != tb->ne[0] || ta->ne[1] < 1 || ta->ne[1] > 1 << 20) {
        throw error(path + ": the pair's shapes are (" + std::to_string((long long) ta->ne[0]) + ", " +
                    std::to_string((long long) ta->ne[1]) + ") / (" + std::to_string((long long) tb->ne[0]) + ", " +
                    std::to_string((long long) tb->ne[1]) + "); a model of hidden " +
                    std::to_string((long long) n_embd) + " and vocab " + std::to_string((long long) n_vocab) +
                    " needs (n_embd, rank) / (rank, n_vocab)");
    }

    lora_table out;
    out.rank    = (int32_t) ta->ne[1];
    out.n_embd  = (int32_t) n_embd;
    out.n_vocab = (int32_t) n_vocab;
    float alpha = 0.0f;
    if (f->get("adapter.lora.alpha", alpha)) {
        if (!std::isfinite(alpha) || alpha <= 0.0f) {
            throw error(path + ": adapter.lora.alpha is not a positive number");
        }
        out.scale = alpha / (float) out.rank;
    }
    out.a.assign((size_t) out.rank * (size_t) n_embd, 0.0f);
    out.b.assign((size_t) n_vocab * (size_t) out.rank, 0.0f);
    read_f32(*ta, path, out.a.data(), (int64_t) out.rank * n_embd);
    read_f32(*tb, path, out.b.data(), (int64_t) n_vocab * out.rank);
    return out;
}

void lora_head_rows(const lora_table & t, const float * x, int64_t ldx, int64_t n_out, float * logits, int64_t ldg,
                    int64_t v0, int64_t vn) {
    if (t.rank <= 0 || n_out <= 0) {
        return;
    }
    if (vn <= 0 || v0 + vn > t.n_vocab) {
        v0 = 0;
        vn = t.n_vocab;
    }
    const int64_t r = t.rank;
    std::vector<float> tmp((size_t) r);
    for (int64_t i = 0; i < n_out; ++i) {
        const float * row = x + i * ldx;
        for (int64_t k = 0; k < r; ++k) {
            const float * a = t.a.data() + k * (size_t) t.n_embd;
            float         d = 0.0f;
            for (int64_t j = 0; j < t.n_embd; ++j) {
                d = d + a[j] * row[j];
            }
            tmp[(size_t) k] = d;
        }
        float * g = logits + i * ldg + v0;
        for (int64_t v = 0; v < vn; ++v) {
            const float * b = t.b.data() + (size_t) (v0 + v) * (size_t) r;
            float         d = 0.0f;
            for (int64_t k = 0; k < r; ++k) {
                d = d + b[k] * tmp[(size_t) k];
            }
            g[v] = g[v] + t.scale * d;
        }
    }
}

}  // namespace q4
