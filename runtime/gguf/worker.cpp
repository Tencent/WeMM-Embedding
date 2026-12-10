// MRoPE embedding-batch layout follows WeMM-Video-Quant's llama.cpp worker.
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

template <typename T>
void read_exact(std::ifstream & file, T * data, size_t count) {
    if (!file.read(reinterpret_cast<char *>(data), count * sizeof(T))) {
        throw std::runtime_error("truncated request");
    }
}

void encode(llama_context * ctx, int hidden, int chunk_size, const std::string & path) {
    std::ifstream input(path + "/input.bin", std::ios::binary);
    char magic[8];
    int32_t header[2];
    read_exact(input, magic, 8);
    read_exact(input, header, 2);
    const int tokens = header[0];
    if (std::string(magic, 8) != "WEMMEMB1" || tokens < 1 ||
        uint32_t(tokens) > llama_n_ctx(ctx) || header[1] != hidden) {
        throw std::runtime_error("invalid embedding request or context budget");
    }
    std::vector<float> embeddings(size_t(tokens) * hidden);
    std::vector<llama_pos> positions(size_t(tokens) * 4);
    read_exact(input, embeddings.data(), embeddings.size());
    read_exact(input, positions.data(), positions.size());
    if (input.peek() != EOF || !std::all_of(embeddings.begin(), embeddings.end(), [](float v) {
            return std::isfinite(v);
        })) {
        throw std::runtime_error("invalid input data");
    }

    llama_memory_clear(llama_get_memory(ctx), true);
    llama_seq_id id = 0;
    for (int offset = 0; offset < tokens; offset += chunk_size) {
        const int count = std::min(chunk_size, tokens - offset);
        std::vector<llama_pos> chunk_positions(size_t(count) * 4);
        for (int axis = 0; axis < 4; ++axis) {
            std::copy_n(positions.data() + axis * size_t(tokens) + offset,
                        count, chunk_positions.data() + axis * size_t(count));
        }
        std::vector<int8_t> output(count, 0);
        std::vector<int32_t> sequence_counts(count, 1);
        std::vector<llama_seq_id *> sequence_ids(count, &id);
        if (offset + count == tokens) {
            output.back() = 1;
        }
        llama_batch batch{count, nullptr, embeddings.data() + size_t(offset) * hidden,
                          chunk_positions.data(), sequence_counts.data(), sequence_ids.data(), output.data()};
        if (llama_decode(ctx, batch) != 0) {
            throw std::runtime_error("embedding prefill failed");
        }
    }

    const float * last = llama_get_embeddings_ith(ctx, -1);
    if (last == nullptr || !std::all_of(last, last + hidden, [](float v) { return std::isfinite(v); })) {
        throw std::runtime_error("missing or nonfinite last hidden state");
    }
    std::ofstream output(path + "/last.f32", std::ios::binary);
    output.write(reinterpret_cast<const char *>(last), size_t(hidden) * sizeof(float));
    output.close();
    if (!output) {
        throw std::runtime_error("cannot write last hidden state");
    }
}

int main(int argc, char ** argv) {
    if (argc != 6) {
        std::cerr << "usage: wemm-gguf-embed MODEL GPU_LAYERS THREADS CONTEXT BATCH\n";
        return 2;
    }
    try {
        const int gpu_layers = std::stoi(argv[2]);
        const int threads = std::stoi(argv[3]);
        const int context = std::stoi(argv[4]);
        const int batch = std::stoi(argv[5]);
        if (gpu_layers < 0 || threads <= 0 || context <= 0 || batch <= 0 || batch > context) {
            throw std::runtime_error("invalid runtime parameters");
        }
        ggml_backend_load_all();
        llama_backend_init();
        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = gpu_layers;
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[1], model_params), llama_model_free);
        if (!model || llama_model_rope_type(model.get()) != LLAMA_ROPE_TYPE_IMROPE ||
            llama_model_n_embd_out(model.get()) != llama_model_n_embd_inp(model.get())) {
            throw std::runtime_error("expected a Qwen3.5 interleaved MRoPE backbone");
        }

        auto params = llama_context_default_params();
        params.n_ctx = context;
        params.n_batch = params.n_ubatch = batch;
        params.n_threads = params.n_threads_batch = threads;
        params.embeddings = true;
        params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        params.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        // Control KV cache precision independently of weight quantization.
        params.type_k = params.type_v = GGML_TYPE_F16;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), params), llama_free);
        if (!ctx) {
            throw std::runtime_error("context allocation failed");
        }
        std::cout << "READY\n" << std::flush;
        std::string path;
        while (std::getline(std::cin, path) && !path.empty()) {
            try {
                encode(ctx.get(), llama_model_n_embd_inp(model.get()), batch, path);
                std::cout << "OK\n" << std::flush;
            } catch (const std::exception & error) {
                std::cerr << error.what() << '\n';
                std::cout << "ERROR\n" << std::flush;
            }
        }
        ctx.reset();
        model.reset();
        llama_backend_free();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
