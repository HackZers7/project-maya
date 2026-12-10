// Project Maya - qwen4moe
//
// The engine's side of a LoRA adapter on the output projection (--lora; docs/SETTINGS.md, Qwen4's MAYA_QWEN4_LORA):
// llama.cpp's adapter GGUF (general.type "adapter", adapter.type "lora", the pair of tensors
// "<target>.lora_a" / "<target>.lora_b" that train_lora.cpp writes), the table the backend takes (q4_backend.h,
// set_lora), and the arithmetic of the logits epilogue, which the CPU reference calls from its head and the GPU
// backend composes from its own q4_dev_ops::mm calls.
//
// v1 reads adapters that touch output.weight only (LPFchan's Qwen4-35B-A3B multilingual fix is one: rank 37 on the
// final output layer); any other adapter tensor is an error. The correction of one mixed hidden row x is
//   logits[v] += scale * sum_k b[v][k] * (a[k] . x)      (scale = adapter.lora.alpha / rank, 1 without the key)
// applied beside the output projection's matmul, as llama.cpp's build_lora_mm epilogue does.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace q4 {

// One loaded adapter: the A/B pair of output.weight dequantized to FP32, row-major. a is [rank][n_embd] (the file's
// output.weight.lora_a of ne (n_embd, rank), ggml's contiguous-first order), b is [n_vocab][rank]
// (output.weight.lora_b of ne (rank, n_vocab)).
struct lora_table {
    int32_t            rank   = 0;
    int32_t            n_embd = 0;
    int32_t            n_vocab = 0;
    float              scale  = 1.0f;  // the epilogue strength (adapter.lora.alpha / rank; 1 without the key)
    std::vector<float> a;
    std::vector<float> b;
};

// Reads one adapter GGUF and builds the table for a model of n_embd / n_vocab. Throws q4::error for a file that is
// not a lora adapter for this model (another type, tensors other than output.weight's pair, shapes that do not
// match). `notes` gets a line for what is odd but usable (an adapter written for another architecture).
lora_table load_lora_adapter(const std::string & path, int64_t n_embd, int64_t n_vocab,
                             std::vector<std::string> * notes = nullptr);

// The logits epilogue of n_out rows: for each row t, tmp[k] = a[k] . x[t], then
// logits[t][v0 + v] += scale * b[v0 + v] . tmp for v in [0, vn) (vn 0: the whole n_vocab). x is [n_out][ldx] with
// the first n_embd values of each row the mixed hidden state; logits is [n_out][ldg]. No-op on an empty table.
void lora_head_rows(const lora_table & t, const float * x, int64_t ldx, int64_t n_out, float * logits, int64_t ldg,
                    int64_t v0 = 0, int64_t vn = 0);

}  // namespace q4
