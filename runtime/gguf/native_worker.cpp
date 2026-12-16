#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "nlohmann/json.hpp"

#ifdef WEMM_NATIVE_AUDIO
#include "native_audio_encoder.h"
#include "native_av.h"
#endif

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static float bf16(float value) {
    return ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));
}

static std::vector<float> pool(const float * last, int dimension, bool use_bf16) {
    std::vector<float> values(dimension);
    double norm2 = 0;
    for (int i = 0; i < dimension; ++i) {
        values[i] = use_bf16 ? bf16(last[i]) : last[i];
        norm2 += double(values[i]) * values[i];
    }
    const float magnitude = float(std::sqrt(norm2));
    const float norm = use_bf16 ? bf16(magnitude) : magnitude;
    require(std::isfinite(norm) && norm > 0, "invalid LAST embedding norm");
    for (float & value : values) {
        value /= norm;
        if (use_bf16) value = bf16(value);
    }
    return values;
}

class token_table {
    std::ifstream file;
    size_t offset;
    std::vector<ggml_bf16_t> row;
public:
    token_table(const char * path, int width) : file(path, std::ios::binary), row(width) {
        std::unique_ptr<gguf_context, decltype(&gguf_free)> meta(
            gguf_init_from_file(path, {true, nullptr}), gguf_free);
        require(bool(file) && bool(meta), "cannot open the native language token table");
        const auto tensor = gguf_find_tensor(meta.get(), "token_embd.weight");
        require(tensor >= 0 && gguf_get_tensor_type(meta.get(), tensor) == GGML_TYPE_BF16,
                "expected a protected BF16 token table");
        offset = gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(), tensor);
    }
    void read(llama_token id, float * output) {
        file.seekg(offset + size_t(id) * row.size() * sizeof(row[0]));
        require(bool(file.read(reinterpret_cast<char *>(row.data()), row.size() * sizeof(row[0]))),
                "cannot read BF16 token row");
        ggml_bf16_to_fp32_row(row.data(), output, row.size());
    }
};

static std::vector<llama_token> text_tokens(const mtmd_input_chunk * chunk, bool follows_image,
                                            llama_token vision_end, llama_token audio_pad) {
    size_t count = 0;
    const auto * data = mtmd_input_chunk_get_tokens_text(chunk, &count);
    std::vector<llama_token> ids(data, data + count);
    if (follows_image && ids.size() > 1 && ids.front() == vision_end && ids[1] == audio_pad) {
        const auto end = std::find_if(ids.begin() + 1, ids.end(),
                                     [audio_pad](auto token) { return token != audio_pad; });
        std::rotate(ids.begin(), ids.begin() + 1, end);
    }
    return ids;
}

static void eval_contiguous(mtmd_context * vision, llama_context * ctx, mtmd_input_chunks * chunks,
                            token_table & table, const std::vector<float> & audio, llama_token audio_id,
                            int hidden, int batch_size, const std::vector<llama_token> & ids,
                            const std::vector<llama_pos> & t, const std::vector<llama_pos> & h,
                            const std::vector<llama_pos> & w) {
    std::vector<float> embedding_rows(ids.size() * hidden);
    size_t row = 0, audio_offset = 0;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks, i);
        const auto count = mtmd_input_chunk_get_n_tokens(chunk);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            for (size_t j = 0; j < count; ++j) {
                auto * destination = embedding_rows.data() + (row + j) * hidden;
                if (ids[row + j] == audio_id) {
                    require(audio_offset + hidden <= audio.size(), "audio placeholders exceed projector output");
                    std::transform(audio.data() + audio_offset, audio.data() + audio_offset + hidden,
                                   destination, bf16);
                    audio_offset += hidden;
                } else {
                    table.read(ids[row + j], destination);
                }
            }
        } else {
            require(mtmd_encode_chunk(vision, chunk) == 0, "visual encoder failed");
            const float * values = mtmd_get_output_embd(vision);
            require(values != nullptr, "missing visual embeddings");
            std::transform(values, values + count * hidden, embedding_rows.data() + row * hidden, bf16);
        }
        row += count;
    }
    require(row == ids.size() && audio_offset == audio.size(), "media projection length does not match the prompt");
    llama_seq_id id = 0;
    for (size_t offset = 0; offset < row; offset += batch_size) {
        const int count = std::min<size_t>(batch_size, row - offset);
        std::vector<llama_pos> pos(size_t(count) * 4, 0);
        std::copy_n(t.data() + offset, count, pos.data());
        std::copy_n(h.data() + offset, count, pos.data() + count);
        std::copy_n(w.data() + offset, count, pos.data() + 2 * count);
        std::vector<int32_t> counts(count, 1);
        std::vector<llama_seq_id *> sequences(count, &id);
        std::vector<int8_t> out(count, 0);
        out.back() = offset + count == row;
        llama_batch input{count, nullptr, embedding_rows.data() + offset * hidden,
                          pos.data(), counts.data(), sequences.data(), out.data()};
        require(llama_decode(ctx, input) == 0, "contiguous native embedding prefill failed");
    }
}

#ifdef WEMM_NATIVE_AUDIO
static mtmd::bitmap resize_image(mtmd::bitmap image, int min_pixels, int max_pixels) {
    const auto target = wemm_video::target_size(image.nx(), image.ny(), max_pixels, min_pixels);
    if (target.width == int(image.nx()) && target.height == int(image.ny())) {
        return image;
    }
    clip_image_u8 rgb, resized;
    rgb.set_size({int(image.nx()), int(image.ny())}, false);
    rgb.cpy_buf(std::vector<uint8_t>(image.data(), image.data() + image.n_bytes()));
    wemm_torch_u8_resize::resize(rgb, resized, target.width, target.height, RESIZE_ALGO_BICUBIC);
    return mtmd::bitmap(target.width, target.height, resized.get_ro_buf().data());
}

static void decode_linear(llama_context * ctx, const llama_token * ids, const float * embeddings,
                          size_t count, int hidden, int batch_size, llama_pos & past, bool last) {
    for (size_t offset = 0; offset < count;) {
        const int n = std::min<size_t>(batch_size, count - offset);
        std::vector<llama_pos> positions(size_t(n) * 4, 0);
        for (int axis = 0; axis < 3; ++axis) {
            for (int i = 0; i < n; ++i) {
                positions[axis * n + i] = past + i;
            }
        }
        llama_seq_id id = 0;
        std::vector<int32_t> counts(n, 1);
        std::vector<llama_seq_id *> ids_by_seq(n, &id);
        std::vector<int8_t> output(n, 0);
        output.back() = last && offset + n == count;
        llama_batch input{n, ids ? const_cast<llama_token *>(ids + offset) : nullptr,
                          embeddings ? const_cast<float *>(embeddings + offset * hidden) : nullptr,
                          positions.data(), counts.data(), ids_by_seq.data(), output.data()};
        require(llama_decode(ctx, input) == 0, "audio or text prefill failed");
        offset += n;
        past += n;
    }
}

static void eval_audio_chunks(mtmd_context * vision, llama_context * ctx, mtmd_input_chunks * chunks,
                              const std::vector<float> & audio, llama_token audio_id, int hidden,
                              int batch_size, llama_pos & past, bool joint, llama_token vision_end) {
    const size_t chunk_count = mtmd_input_chunks_size(chunks);
    size_t cursor = 0;
    bool follows_image = false;
    for (size_t i = 0; i < chunk_count; ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks, i);
        const bool last_chunk = i + 1 == chunk_count;
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
            require(mtmd_helper_eval_chunk_single(vision, ctx, chunk, past, 0, batch_size,
                    last_chunk, &past) == 0, "visual prefill failed");
            follows_image = true;
            continue;
        }
        const auto ids = text_tokens(chunk, joint && follows_image, vision_end, audio_id);
        follows_image = false;
        const auto count = ids.size();
        for (size_t start = 0; start < count;) {
            const bool use_audio = ids[start] == audio_id;
            size_t end = start + 1;
            while (end < count && (ids[end] == audio_id) == use_audio) {
                ++end;
            }
            const size_t n = end - start;
            if (use_audio) {
                require(cursor + n <= audio.size() / hidden, "audio placeholders exceed projector output");
                decode_linear(ctx, nullptr, audio.data() + cursor * hidden, n, hidden, batch_size,
                              past, last_chunk && end == count);
                cursor += n;
            } else {
                decode_linear(ctx, ids.data() + start, nullptr, n, hidden, batch_size, past, last_chunk && end == count);
            }
            start = end;
        }
    }
    require(cursor * hidden == audio.size(), "audio placeholders differ from projector output");
}
#endif

int main(int argc, char ** argv) {
    if ((argc != 9 && (argc != 11 || std::string(argv[9]) != "--audio-gguf"))
        || std::string(argv[1]) != "--model" || std::string(argv[3]) != "--mmproj"
        || std::string(argv[5]) != "--input" || std::string(argv[7]) != "--output") {
        std::cerr << "usage: wemm-native-embed --model GGUF --mmproj MMPROJ --input JSON --output JSON"
                     " [--audio-gguf AUDIO]\n";
        return 2;
    }
    try {
        std::ifstream request(argv[6]);
        const auto options = json::parse(request);
        const int threads = options.value("threads", 6);
        const int batch = options.value("batch", 512);
        const int image_id = options.at("image_token_id");
        const int embed_id = options.at("embedding_token_id");

        ggml_backend_load_all();
        llama_backend_init();
        auto mp = llama_model_default_params();
        mp.n_gpu_layers = options.value("gpu_layers", 0);
        std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(argv[2], mp), llama_model_free);
        require(bool(model) && llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_IMROPE,
                "expected a native Qwen3.5 MRoPE GGUF");
        char pooling_metadata[48] = {};
        const auto metadata_size = llama_model_meta_val_str(model.get(), "wemm.embedding.pooling_normalization",
                                                            pooling_metadata, sizeof(pooling_metadata));
        require(metadata_size < int(sizeof(pooling_metadata)), "invalid pooling normalization metadata");
        // GGUFs without this field use BF16 prefix normalization.
        const std::string pooling = metadata_size >= 0 ? pooling_metadata : "bf16_prefix";
        const bool bf16_full = pooling != "fp32_prefix";
        const bool pool_full_first = pooling == "bf16_full_then_fp32_mrl";
        require(!bf16_full || pool_full_first || pooling == "bf16_prefix", "unsupported pooling normalization");
        auto cp = llama_context_default_params();
        cp.n_ctx = options.value("context", 8192);
        cp.n_batch = cp.n_ubatch = batch;
        cp.n_threads = cp.n_threads_batch = threads;
        cp.embeddings = true;
        cp.attention_type = LLAMA_ATTENTION_TYPE_CAUSAL;
        cp.pooling_type = LLAMA_POOLING_TYPE_NONE;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
            llama_init_from_model(model.get(), cp), llama_free);
        require(bool(ctx), "language context allocation failed");
        auto vp = mtmd_context_params_default();
        vp.use_gpu = mp.n_gpu_layers != 0;
        vp.n_threads = threads;
        const int image_min_tokens = options.value("image_min_tokens", 64);
#ifdef WEMM_NATIVE_AUDIO
        // Apply the still-image minimum in its own resize. Video frame pairs
        // can use the four-token minimum.
        vp.image_min_tokens = options.value("hf_image_resize", true) ? 4 : image_min_tokens;
#else
        vp.image_min_tokens = image_min_tokens;
#endif
        vp.image_max_tokens = options.value("image_max_tokens", 8192);
        vp.warmup = false;
        std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision(
            mtmd_init_from_file(argv[4], model.get(), vp), mtmd_free);
        require(bool(vision) && mtmd_support_vision(vision.get()), "visual projector load failed");
        const int hidden = llama_model_n_embd_out(model.get());
        std::unique_ptr<token_table> table;
        if (options.value("contiguous_embeddings", false)) {
            table = std::make_unique<token_table>(argv[2], hidden);
        }
#ifdef WEMM_NATIVE_AUDIO
        std::unique_ptr<wemm_audio::encoder> audio;
        wemm_audio::audio_protocol audio_protocol;
        if (argc == 11) {
            audio_protocol = wemm_audio::read_audio_protocol(argv[10]);
            audio = std::make_unique<wemm_audio::encoder>(argv[10], mp.n_gpu_layers != 0, threads, true);
            require(audio->embedding_size() == hidden, "audio projector width differs from the language model");
        }
#else
        require(argc == 9, "this build lacks the WeMM native audio frontend");
#endif

        json outputs = json::object();
        for (const auto & item : options.at("cases")) {
            std::string prompt = item.at("prompt");
            const std::string name = item.at("name");
            require(!name.empty() && name.find_first_not_of(
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") == std::string::npos,
                    "expected a simple case name");
            const bool muxed = item.value("use_audio_in_video", false);
            const bool has_audio = item.contains("audio") || muxed;
            const bool has_video = item.contains("video");
            const bool joint = has_audio && has_video;
            const int audio_id = options.value("audio_token_id", 248076);
            const int vision_end = options.value("vision_end_token_id", 248054);
            std::vector<float> encoded_audio;
#ifdef WEMM_NATIVE_AUDIO
            const auto evidence_root = std::filesystem::path(argv[8]).parent_path();
            wemm_embedding::av_window window{};
            size_t samples = 0;
            if (has_audio) {
                require(bool(audio), "expected an audio projector");
                require(!muxed || (has_video && !item.contains("audio")), "muxed AV requires one video input");
                const auto evidence = evidence_root / ("audio-" + name);
                require(std::filesystem::create_directory(evidence), "choose a fresh audio evidence directory");
                const std::string source = item.at(muxed ? "video" : "audio");
                if (joint) {
                    window = wemm_embedding::probe_av(item.at("video"), muxed, evidence.string());
                }
                const auto sound = wemm_audio::preprocess(source, evidence.string(), false,
                    audio_protocol.windows, audio_protocol.mel_bins, !joint,
                    window.audio_start, window.audio_end, muxed);
                samples = sound.samples;
                if (muxed) {
                    require(std::abs(double(samples) / wemm_audio::sample_rate -
                            (window.audio_end - window.audio_start)) <= 0.002,
                            "audio samples do not cover the common AV window");
                }
                if (const auto marker = prompt.find("<__audio__>"); marker != std::string::npos) {
                    require(!joint, "joint AV uses the video marker for both tracks");
                    std::string content = "<|audio_start|>";
                    const int padded = sound.segments.size() * audio_protocol.windows;
                    const double tick = audio_protocol.seconds_per_token;
                    const int effective = std::clamp(int(std::ceil(
                        double(samples) / wemm_audio::sample_rate / tick - 1e-9)), 1, padded);
                    int begin = 0;
                    for (int group = 1; begin < effective; ++group) {
                        const int end = std::min(effective, int(std::ceil(group * 5 / tick - 1e-9)));
                        std::ostringstream timestamp;
                        timestamp.imbue(std::locale::classic());
                        timestamp << '<' << std::fixed << std::setprecision(1) << begin * tick << " seconds>";
                        content += timestamp.str();
                        for (int k = begin; k < (end == effective ? padded : end); ++k) {
                            content += "<|audio_pad|>";
                        }
                        begin = end;
                    }
                    prompt.replace(marker, 11, content + "<|audio_end|>");
                }
                for (const auto & mel : sound.segments) {
                    const auto values = audio->encode(mel);
                    encoded_audio.insert(encoded_audio.end(), values.begin(), values.end());
                }
            }
#else
            require(!has_audio && !has_video, "this build lacks the WeMM native media frontend");
#endif
            mtmd::bitmaps bitmaps;
            const auto opts = mtmd_helper_init_opt_default();
            if (item.contains("image")) {
                const std::string path = item.at("image");
                auto bitmap = mtmd_helper_bitmap_init_from_file(vision.get(), path.c_str(), false, opts);
                require(bitmap.bitmap && !bitmap.video_ctx, "expected an image");
#ifdef WEMM_NATIVE_AUDIO
                if (options.value("hf_image_resize", true)) {
                    bitmaps.entries.emplace_back(resize_image(mtmd::bitmap(bitmap.bitmap),
                        image_min_tokens * 1024, vp.image_max_tokens * 1024));
                } else
#endif
                {
                    bitmaps.entries.emplace_back(bitmap.bitmap);
                }
            }
#ifdef WEMM_NATIVE_AUDIO
            if (has_video) {
                require(!item.contains("image"), "expected one visual input per case");
                const auto path = std::filesystem::canonical(item.at("video").get<std::string>()).string();
                const auto evidence = evidence_root / ("video-" + name);
                require(std::filesystem::create_directory(evidence), "choose a fresh video evidence directory");
                json video_request{
                    {"raw_video", path}, {"media", {path}}, {"prompt", prompt},
                    {"sample_mode", "stage3_pyav"}, {"fps", 1.0}, {"max_frames", 64},
                    {"total_pixels", 8192 * 1024}, {"max_frame_pixels", 256 * 1024},
                };
                if (joint) {
                    wemm_embedding::prepare_av_frames(video_request, window, samples, encoded_audio.size() / hidden,
                        audio_protocol.seconds_per_token, evidence.string());
                }
                wemm_video::prepare(video_request, evidence.string(), joint ? &window.video_stream : nullptr);
                prompt = video_request.at("prompt");
                for (const auto & frame : video_request.at("native_prepared_media")) {
                    const std::string frame_path = frame.at("path");
                    auto bitmap = mtmd_helper_bitmap_init_from_file(vision.get(), frame_path.c_str(), false, opts);
                    require(bitmap.bitmap && !bitmap.video_ctx, "cannot read decoded video frame");
                    mtmd_bitmap_set_mergeable(bitmap.bitmap, true);
                    mtmd_bitmap_set_id(bitmap.bitmap, frame.at("id").get<std::string>().c_str());
                    bitmaps.entries.emplace_back(bitmap.bitmap);
                }
            }
#endif
            mtmd_input_text input{prompt.data(), prompt.size(), false, true};
            mtmd::input_chunks chunks(mtmd_input_chunks_init());
            auto pointers = bitmaps.c_ptr();
            require(mtmd_tokenize(vision.get(), chunks.ptr.get(), &input, pointers.data(), pointers.size()) == 0,
                    "native tokenization failed");
            std::vector<llama_token> ids;
            std::vector<llama_pos> t, h, w;
            llama_pos logical = 0;
            bool follows_image = false;
            for (size_t i = 0; i < mtmd_input_chunks_size(chunks.ptr.get()); ++i) {
                const auto * chunk = mtmd_input_chunks_get(chunks.ptr.get(), i);
                if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    const auto text = text_tokens(chunk, joint && follows_image, vision_end, audio_id);
                    const auto count = text.size();
                    ids.insert(ids.end(), text.begin(), text.end());
                    follows_image = false;
                    for (size_t j = 0; j < count; ++j) {
                        t.push_back(logical + j);
                        h.push_back(logical + j);
                        w.push_back(logical + j);
                    }
                } else {
                    follows_image = true;
                    const auto * image = mtmd_input_chunk_get_tokens_image(chunk);
                    require(image != nullptr, "unexpected native media chunk");
                    const int media_id = has_video ? options.at("video_token_id").get<int>() : image_id;
                    for (size_t j = 0; j < mtmd_input_chunk_get_n_tokens(chunk); ++j) {
                        const auto pos = mtmd_image_tokens_get_decoder_pos(image, logical, j);
                        ids.push_back(media_id);
                        t.push_back(pos.t);
                        h.push_back(pos.y);
                        w.push_back(pos.x);
                    }
                }
                logical += mtmd_input_chunk_get_n_pos(chunk);
            }
            require(!ids.empty() && ids.back() == embed_id && ids.size() <= llama_n_ctx(ctx.get()),
                    "expected a final <embedding> token within the context");
            llama_memory_clear(llama_get_memory(ctx.get()), true);
            llama_pos past = 0;
            if (table) {
                eval_contiguous(vision.get(), ctx.get(), chunks.ptr.get(), *table, encoded_audio,
                    audio_id, hidden, batch, ids, t, h, w);
                past = logical;
            } else
#ifdef WEMM_NATIVE_AUDIO
            if (has_audio) {
                eval_audio_chunks(vision.get(), ctx.get(), chunks.ptr.get(), encoded_audio,
                    audio_id, hidden, batch, past, joint, vision_end);
            } else
#endif
            {
                require(mtmd_helper_eval_chunks(vision.get(), ctx.get(), chunks.ptr.get(), 0, 0, batch, true, &past) == 0,
                        "native embedding prefill failed");
            }
            const float * last = llama_get_embeddings_ith(ctx.get(), -1);
            require(last != nullptr && past == logical, "unexpected final MRoPE position or missing embedding");
            const auto full = pool(last, hidden, bf16_full);
            json vectors = {{"full", full}};
            for (int dimension : options.at("mrl_dimensions")) {
                require(dimension >= 1 && dimension <= hidden, "invalid MRL dimension");
                vectors[std::to_string(dimension)] = pool(pool_full_first ? full.data() : last, dimension,
                                                          bf16_full && !pool_full_first);
            }
            outputs[name] = {{"token_ids", ids}, {"position_ids", {t, h, w}}, {"vectors", vectors}};
            std::cout << "NATIVE_CASE " << name << " " << ids.size() << '\n' << std::flush;
        }
        std::ofstream output(argv[8]);
        output << outputs.dump() << '\n';
        output.close();
        require(bool(output), "cannot write native results");
#ifdef WEMM_NATIVE_AUDIO
        audio.reset();
#endif
        vision.reset();
        ctx.reset();
        model.reset();
        llama_backend_free();
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
