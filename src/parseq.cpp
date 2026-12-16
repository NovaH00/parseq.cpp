#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "parseq.hpp"


namespace {

// decoder steps: max 25 characters + 1 [EOS] slot
constexpr int64_t MAX_STEPS = 26;
// output classes per position: 94 charset characters + [EOS]
constexpr int64_t VOCAB_SIZE = 95;
// token ID: start-of-sequence input token (tgt[0])
constexpr int64_t BOS_ID = 95;
// token ID: fills not-yet-decoded positions
constexpr int64_t PAD_ID = 96;
// token ID: end-of-sequence; stop decoding when predicted
constexpr int64_t EOS_ID = 0;

// The 94-character string mapping output token IDs to characters: k_charset[id - 1].
// ID 0 ([EOS]) is excluded since it's not a character, and [BOS]/[PAD] (95/96) are
// input-only, so they're not in the string either.
constexpr char CHARSET[] =
    "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~";  // 94 chars

// Private to this translation unit; never visible to users of parseq.hpp.
struct VariantConfig {
    std::string model_path;
    int encoder_width;
    int encoder_height;
    int patch_width;
    int patch_height;
    int embed_dim;
    int encoder_heads;
    int encoder_depth;
    int decoder_heads;
    int decoder_depth;
};

/**
 * Return the directory containing the loaded libparseq shared library.
 *
 * Uses dladdr() on a function in this library; the returned path is
 * canonicalized so it is independent of the process working directory.
 *
 * Returns:
 *   Path to the library's directory, or an empty path if it cannot be
 *   determined (for example when the code is not in a shared library).
 */
std::filesystem::path library_dir() {
    Dl_info info{};
    if (dladdr(reinterpret_cast<void*>(&library_dir), &info) == 0 || !info.dli_fname)
        return {};

    std::error_code ec;
    std::filesystem::path path = std::filesystem::weakly_canonical(info.dli_fname, ec);
    if (ec)
        path = info.dli_fname;
    return path.parent_path();
}

/**
 * Locate the models directory relative to the library.
 *
 * Search order:
 *   1. <libdir>/../data/parseq_onnx (the staged layout next to libparseq.so)
 *   2. data/parseq_onnx relative to the current working directory
 *
 * Returns:
 *   Canonical path to the directory containing the per-variant model folders.
 *
 * Throws:
 *   - std::runtime_error: If no models directory is found.
 */
std::string resolve_models_dir() {
    std::error_code ec;

    const std::filesystem::path lib_dir = library_dir();
    if (!lib_dir.empty()) {
        const auto candidate = std::filesystem::weakly_canonical(
            lib_dir / ".." / "data" / "parseq_onnx", ec);
        if (!ec && std::filesystem::exists(candidate, ec))
            return candidate.string();
        ec.clear();
    }

    const auto cwd_candidate = std::filesystem::weakly_canonical("data/parseq_onnx", ec);
    if (!ec && std::filesystem::exists(cwd_candidate, ec))
        return cwd_candidate.string();

    throw std::runtime_error(
        "PARSeq: could not find models directory; expected <libdir>/../data/parseq_onnx");
}

/**
 * Look up the configuration for a model variant.
 *
 * Args:
 *   - variant (parseq::PARSeqVariant): Model variant to configure.
 *   - models_dir (const std::string&): Directory holding the variant folders.
 *
 * Returns:
 *   VariantConfig with the model path resolved under models_dir.
 */
VariantConfig get_variant_config(parseq::PARSeqVariant variant, const std::string& models_dir) {
    if (variant == parseq::PARSeqVariant::STANDARD) {
        return VariantConfig {
            .model_path = models_dir + "/parseq",
            .encoder_width  = 128,
            .encoder_height = 32,
            .patch_width    = 8,
            .patch_height   = 4,
            .embed_dim      = 384,
            .encoder_heads  = 6,
            .encoder_depth  = 12,
            .decoder_heads  = 12,
            .decoder_depth  = 1,
        };
    }

    if (variant == parseq::PARSeqVariant::TINY) {
        return VariantConfig {
            .model_path = models_dir + "/parseq-tiny",
            .encoder_width  = 128,
            .encoder_height = 32,
            .patch_width    = 8,
            .patch_height   = 4,
            .embed_dim      = 192,
            .encoder_heads  = 3,
            .encoder_depth  = 12,
            .decoder_heads  = 6,
            .decoder_depth  = 1,
        };
    }

    // PARSeqVariant::PATCH16_224
    return VariantConfig {
        .model_path = models_dir + "/parseq-patch16-224",
        .encoder_width  = 224,
        .encoder_height = 224,
        .patch_width    = 16,
        .patch_height   = 16,
        .embed_dim      = 384,
        .encoder_heads  = 6,
        .encoder_depth  = 12,
        .decoder_heads  = 12,
        .decoder_depth  = 1,
    };
}

/**
 * Return the index of the largest value in an array.
 *
 * Args:
 *   - arr (const float*): Array of at least `size` floats.
 *   - size (int): Number of elements.
 *
 * Returns:
 *   Index of the first maximum element.
 */
int arg_max(const float* arr, int size) {
    int best = 0;
    for (int i = 1; i < size; ++i)
        if (arr[i] > arr[best]) best = i;
    return best;
}

/**
 * Return the argmax token and its softmax probability.
 *
 * Computes the softmax only for the winning class using the max-shift trick,
 * so no full distribution is materialized.
 *
 * Args:
 *   - row (const float*): Pointer to `n` raw logits.
 *   - n (int): Number of classes.
 *
 * Returns:
 *   Pair of (argmax index, softmax probability of that index).
 */
std::pair<int, float> argmax_with_conf(const float* row, int n) {
    int best = 0;
    float mx = row[0];
    for (int j = 1; j < n; ++j) {
        if (row[j] > mx) {
            mx = row[j];
            best = j;
        }
    }
    // Softmax probability of the argmax token = exp(mx - mx) / sum_j exp(row[j] - mx)
    //                                                       = 1 / sum_j exp(row[j] - mx)
    double sum = 0.0;
    for (int j = 0; j < n; ++j) {
        sum += std::exp(static_cast<double>(row[j]) - static_cast<double>(mx));
    }
    return {best, static_cast<float>(1.0 / sum)};
}

/**
 * Create an ONNX Runtime tensor and copy `data` into it.
 *
 * Args:
 *   - alloc (Ort::AllocatorWithDefaultOptions&): Allocator used for the
 *     tensor's buffer.
 *   - data (const std::vector<T>&): Element data; its size must equal the
 *     product of `shape`.
 *   - shape (std::vector<int64_t>): Tensor dimensions.
 *
 * Returns:
 *   An Ort::Value owning the tensor.
 *
 * Throws:
 *   - std::runtime_error: If `data.size()` does not match the shape product.
 */
template <typename T>
Ort::Value make_tensor(
    Ort::AllocatorWithDefaultOptions& alloc,
    const std::vector<T>& data,
    std::vector<int64_t> shape
) {
    int64_t expected = 1;
    for (int64_t d : shape) expected *= d;
    if (expected != static_cast<int64_t>(data.size()))
        throw std::runtime_error(
            "make_tensor: shape product (" + std::to_string(expected) +
            ") != data size (" + std::to_string(data.size()) + ")");

    Ort::Value v = Ort::Value::CreateTensor<T>(alloc, shape.data(), shape.size());
    std::memcpy(v.GetTensorMutableData<T>(), data.data(), data.size() * sizeof(T));
    return v;
}

/**
 * RAII millisecond timer that writes its elapsed time into a double.
 *
 * The referenced double is written on destruction (or on an explicit stop()).
 * Call stop() before returning from a function if the timer targets a local
 * whose value is copied into the return value, so the write lands before the copy.
 */
class ScopedTimer {
public:
    explicit ScopedTimer(double& out_ms)
    : m_out(&out_ms), m_t0(std::chrono::steady_clock::now()) {}

    ~ScopedTimer() { stop(); }

    // Writes elapsed ms and disarms. Safe to call more than once.
    void stop() {
        if (!m_out) return;
        *m_out = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - m_t0).count();
        m_out = nullptr;
    }

private:
    double* m_out;
    std::chrono::steady_clock::time_point m_t0;
};

/**
 * Resolve an effective intra-op thread count.
 *
 * Args:
 *   - requested (int): Requested thread count; <= 0 means auto.
 *   - auto_cap (int): Upper bound used when auto-selecting.
 *
 * Returns:
 *   The thread count to use: requested if positive, otherwise
 *   min(auto_cap, std::thread::hardware_concurrency()).
 */
int resolve_threads(int requested, int auto_cap) {
    if (requested > 0) return requested;
    const unsigned hw = std::thread::hardware_concurrency();
    return static_cast<int>(std::max(1u, std::min(static_cast<unsigned>(auto_cap), hw)));
}

/**
 * Build session options with graph optimization, thread counts and spinning.
 *
 * Args:
 *   - intra_op_threads (int): Number of intra-op threads.
 *   - inter_op_threads (int): Number of inter-op threads.
 *   - allow_spinning (bool): Whether ORT worker threads may spin while idle.
 *
 * Returns:
 *   Configured Ort::SessionOptions.
 */
Ort::SessionOptions make_session_options(int intra_op_threads,
                                         int inter_op_threads,
                                         bool allow_spinning) {
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.SetIntraOpNumThreads(std::max(1, intra_op_threads));
    opts.SetInterOpNumThreads(std::max(1, inter_op_threads));
    opts.AddConfigEntry("session.intra_op.allow_spinning", allow_spinning ? "1" : "0");
    opts.AddConfigEntry("session.inter_op.allow_spinning", allow_spinning ? "1" : "0");
    return opts;
}

} // namespace


namespace parseq {

// ============================================================================
// Private implementation: all state that used to be PARSeq data members.
// Defined only here, so Ort types and VariantConfig stay out of the header.
// ============================================================================
struct PARSeq::Impl {
    VariantConfig cfg;
    Ort::SessionOptions encoder_opts;
    Ort::SessionOptions decoder_opts;
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "parseq"};
    Ort::AllocatorWithDefaultOptions alloc;

    Ort::Session encoder;
    Ort::Session dec_ar;
    Ort::Session dec_ref;

    const char* enc_in[1]  = {"image"};
    const char* enc_out[1] = {"memory"};
    const char* dec_in[2]  = {"tgt", "memory"};
    const char* dec_out[1] = {"logits"};
    Ort::RunOptions run_opts;

    std::vector<int64_t> tgt    = std::vector<int64_t>(MAX_STEPS);
    std::vector<float>   logits = std::vector<float>(MAX_STEPS * VOCAB_SIZE);

    /**
     * Construct the variant config, session options and ONNX sessions.
     *
     * Args:
     *   - variant (PARSeqVariant): Model variant to load.
     *   - config (RuntimeConfig): Per-session threading configuration.
     */
    Impl(PARSeqVariant variant, RuntimeConfig config)
        : cfg(get_variant_config(variant, resolve_models_dir())),
          encoder_opts(make_session_options(resolve_threads(config.encoder_threads, 4),
                                            config.inter_op_threads,
                                            config.encoder_spinning)),
          decoder_opts(make_session_options(resolve_threads(config.decoder_threads, 8),
                                            config.inter_op_threads,
                                            config.decoder_spinning)),
          encoder(env, (cfg.model_path + "/encoder.onnx").c_str(), encoder_opts),
          dec_ar (env, (cfg.model_path + "/decoder_ar.onnx").c_str(), decoder_opts),
          dec_ref(env, (cfg.model_path + "/decoder_refine.onnx").c_str(), decoder_opts)
    {}
};


// ============================================================================
// PARSeq special members
// ============================================================================
PARSeq::PARSeq(PARSeqVariant variant, RuntimeConfig config)
    : m_impl(std::make_unique<Impl>(variant, config)) {}

PARSeq::~PARSeq() = default;
PARSeq::PARSeq(PARSeq&&) noexcept = default;
PARSeq& PARSeq::operator=(PARSeq&&) noexcept = default;


// ============================================================================
// Public API
// ============================================================================
char PARSeq::id_to_char(int token_id) {
    if (token_id < 1 || token_id > 94)
        throw std::out_of_range("Invalid token ID");

    return CHARSET[token_id - 1];
}

int PARSeq::char_to_id(char c) {
    std::string_view charset(CHARSET);

    auto index = charset.find(c);

    if (index == std::string_view::npos)
        throw std::invalid_argument("Unsupported character");

    return static_cast<int>(index) + 1;
}

std::vector<float> PARSeq::preprocess(const Image& img) {
    Impl& im = *m_impl;

    const int channels = img.get_channels();
    if (channels != 1 && channels != 3 && channels != 4)
        throw std::invalid_argument("PARSeq expects 1, 3, or 4 channel image");

    // Generic bicubic resize (Image stays unsigned char, interleaved HWC)
    Image resized = img.resized(
        im.cfg.encoder_width,
        im.cfg.encoder_height
    );
    const unsigned char* src = resized.data();
    const int src_channels = resized.get_channels();

    // Model-specific conversion: HWC -> CHW, RGB, (px/255 - 0.5) / 0.5
    std::vector<float> out(
        3 * im.cfg.encoder_width * im.cfg.encoder_height
    );

    for (int channel_out = 0; channel_out < 3; ++channel_out) {
        const int channel_in = src_channels == 1 ? 0 : channel_out;  // grayscale replicated; RGBA drops alpha

        for (int y = 0; y < im.cfg.encoder_height; ++y) {
            for (int x = 0; x < im.cfg.encoder_width; ++x) {
                const std::size_t src_idx =
                    (static_cast<std::size_t>(y) * im.cfg.encoder_width + x) * src_channels + channel_in;
                const std::size_t dst_idx =
                    static_cast<std::size_t>(channel_out)
                    * im.cfg.encoder_width
                    * im.cfg.encoder_height
                    + static_cast<std::size_t>(y)
                    * im.cfg.encoder_width
                    + x;

                out[dst_idx] = static_cast<float>(src[src_idx]) / 127.5f - 1.0f;
            }
        }
    }
    return out;
}

PredictionResult PARSeq::predict(const Image& img) {
    Impl& im = *m_impl;

    PredictionResult result;
    ScopedTimer total_timer(result.timings.total_ms);

    // --- stage 1: preprocess (resize + normalize) ---
    std::vector<float> image;
    {
        ScopedTimer t(result.timings.preprocess_ms);
        image = preprocess(img);
    }

    // --- stage 2: encoder ---
    Ort::Value memory;
    {
        ScopedTimer t(result.timings.encoder_ms);

        auto image_val = make_tensor(im.alloc, image, {
            1,
            3,
            static_cast<int64_t>(im.cfg.encoder_height),
            static_cast<int64_t>(im.cfg.encoder_width)
        });
        auto enc_outputs = im.encoder.Run(im.run_opts, im.enc_in,
                                          &image_val, 1, im.enc_out, 1);
        memory = std::move(enc_outputs[0]);
    }

    // dec_inputs[0] = tgt (rebuilt each step, owned per step)
    // dec_inputs[1] = memory (owns encoder output; must stay alive through refinement)
    Ort::Value dec_inputs[2];
    dec_inputs[1] = std::move(memory);

    // --- stage 3: autoregressive greedy decoding, up to MAX_STEPS steps ---
    // Position i predicts tgt[i + 1]. Stop as soon as [EOS] is predicted:
    // the decoder is causal, so later steps cannot change any earlier token and
    // the result is truncated at [EOS] anyway.
    int64_t last_ar_row = 0;  // last row whose argmax is a valid next-token prediction
    {
        ScopedTimer t(result.timings.decode_ar_ms);

        std::fill(im.tgt.begin(), im.tgt.end(), PAD_ID);
        im.tgt[0] = BOS_ID;

        for (int64_t i = 0; i < MAX_STEPS; ++i) {
            dec_inputs[0] = make_tensor(im.alloc, im.tgt, {1, MAX_STEPS});
            auto out = im.dec_ar.Run(im.run_opts, im.dec_in, dec_inputs, 2,
                                     im.dec_out, 1);
            const float* p = out[0].GetTensorData<float>();  // [1, 26, 95]
            std::copy(p, p + MAX_STEPS * VOCAB_SIZE, im.logits.begin());
            last_ar_row = i;
            if (i + 1 < MAX_STEPS) {
                // position i predicts tgt[i+1]
                const int id = arg_max(p + i * VOCAB_SIZE, VOCAB_SIZE);
                im.tgt[i + 1] = id;
                if (id == EOS_ID) break;  // end of sequence reached
            }
        }
    }

    // --- stage 4: one refinement pass (refine_iters=1 for pretrained PARSeq) ---
    // Reuse im.tgt: the AR input is no longer needed. Rebuild the refinement
    // input from the AR logits; positions after an early [EOS] remain PAD.
    {
        ScopedTimer t(result.timings.refine_ms);

        std::fill(im.tgt.begin(), im.tgt.end(), PAD_ID);
        im.tgt[0] = BOS_ID;
        const int64_t last_row = std::min<int64_t>(last_ar_row, MAX_STEPS - 2);
        for (int64_t i = 0; i <= last_row; ++i) {
            im.tgt[i + 1] = arg_max(im.logits.data() + i * VOCAB_SIZE,
                                    VOCAB_SIZE);
        }

        dec_inputs[0] = make_tensor(im.alloc, im.tgt, {1, MAX_STEPS});
        auto out = im.dec_ref.Run(im.run_opts, im.dec_in, dec_inputs, 2,
                                  im.dec_out, 1);
        const float* p = out[0].GetTensorData<float>();
        std::copy(p, p + MAX_STEPS * VOCAB_SIZE, im.logits.begin());
    }

    // --- stage 5: decode: argmax, truncate at EOS(0); charset index = id-1 ---
    {
        ScopedTimer t(result.timings.postprocess_ms);

        result.sequence_confidence = 1.0f;
        result.truncated = true;  // cleared once EOS is encountered

        for (int64_t i = 0; i < MAX_STEPS; ++i) {
            const float* row = im.logits.data() + i * VOCAB_SIZE;
            const auto [id, conf] = argmax_with_conf(row, VOCAB_SIZE);
            result.token_ids.push_back(id);

            if (id == EOS_ID) {
                result.truncated = false;
                break;
            }

            result.text += id_to_char(id);
            result.char_confidences.push_back(conf);
            result.sequence_confidence *= conf;
        }
    }

    // Must stop before returning: `return result;` constructs the return value
    // BEFORE local destructors run, so an armed RAII timer would write total_ms
    // into the local after the copy was already made.
    total_timer.stop();

    return result;
}

PredictionResult PARSeq::predict(const std::string img_path) {
    auto img = Image(img_path);

    return predict(img);
}

} // namespace parseq
