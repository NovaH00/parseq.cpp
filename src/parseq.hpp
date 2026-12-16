#pragma once

#include <memory>
#include <string>
#include <vector>

#include "image/image.hpp"


namespace parseq {

/**
 * Selects which exported PARSeq checkpoint to load.
 *
 * Each variant maps to a subdirectory under the compiled-in models directory
 * (see MODELS_DIR in CMakeLists.txt) containing encoder.onnx, decoder_ar.onnx
 * and decoder_refine.onnx.
 *
 * Attributes:
 *   - STANDARD: Standard PARSeq, 128x32 input, 8x4 patches.
 *   - TINY: Reduced-width PARSeq, 128x32 input, 8x4 patches.
 *   - PATCH16_224: PARSeq with 16x16 patches, 224x224 input.
 */
enum class PARSeqVariant {
    STANDARD,
    TINY,
    PATCH16_224
};

/**
 * Per-stage wall-clock timings for a single predict() call.
 *
 * All durations are in milliseconds as fractional double values. total_ms is
 * measured independently end-to-end, so it also covers inter-stage overhead
 * (tensor construction, copies) not attributed to any individual stage.
 *
 * Attributes:
 *   - preprocess_ms (double): Image resize + normalization.
 *   - encoder_ms (double): Encoder ONNX session run.
 *   - decode_ar_ms (double): Full autoregressive decoding loop (all steps).
 *   - refine_ms (double): Single refinement pass.
 *   - postprocess_ms (double): Argmax decoding, EOS truncation, confidences.
 *   - total_ms (double): Measured end-to-end, includes inter-stage overhead.
 */
struct TimingBreakdown {
    double preprocess_ms = 0;
    double encoder_ms = 0;
    double decode_ar_ms = 0;
    double refine_ms = 0;
    double postprocess_ms = 0;
    double total_ms = 0;
};

/**
 * Outcome of decoding one image.
 *
 * Attributes:
 *   - text (std::string): Decoded characters, excluding [EOS].
 *   - token_ids (std::vector<int>): Emitted token IDs, includes [EOS] (0) when reached.
 *   - char_confidences (std::vector<float>): Softmax probability of each emitted character.
 *   - sequence_confidence (float): Product of all char_confidences.
 *   - truncated (bool): True if the 25-character limit was hit before [EOS].
 *   - timings (TimingBreakdown): Per-stage timing breakdown.
 */
struct PredictionResult {
    std::string text;
    std::vector<int> token_ids;
    std::vector<float> char_confidences;
    float sequence_confidence;
    bool truncated;
    TimingBreakdown timings;
};

/**
 * Threading configuration for the three ONNX Runtime sessions.
 *
 * The encoder runs large parallel ops and benefits from a few intra-op
 * threads; the autoregressive decoder runs many small ops, where thread
 * spinning (ORT's default) causes contention and latency spikes across the
 * per-token runs, so spinning defaults to off for the decoder sessions.
 *
 * Attributes:
 *   - encoder_threads (int): Intra-op threads for the encoder session; 0 means
 *     auto (min(4, hardware_concurrency)).
 *   - decoder_threads (int): Intra-op threads for decoder_ar and decoder_refine;
 *     0 means auto (min(8, hardware_concurrency)).
 *   - inter_op_threads (int): Inter-op threads for all sessions.
 *   - encoder_spinning (bool): Allow intra/inter-op thread spinning on the encoder.
 *   - decoder_spinning (bool): Allow intra/inter-op thread spinning on the decoders.
 */
struct RuntimeConfig {
    int encoder_threads = 0;
    int decoder_threads = 0;
    int inter_op_threads = 1;
    bool encoder_spinning = true;
    bool decoder_spinning = false;
};

/**
 * PARSeq scene-text recognizer running the exported ONNX graphs.
 *
 * A PARSeq instance owns the ONNX Runtime sessions and internal scratch
 * buffers, so it is move-only and not thread-safe: reuse of a single instance
 * across threads is not supported (create one instance per thread, or
 * serialize predict() calls).
 */
class PARSeq {
public:
    /**
     * Map a model token ID to its character.
     *
     * Args:
     *   - token_id (int): Token ID in [1, 94]; ID 0 is [EOS] and has no character.
     *
     * Returns:
     *   The character corresponding to the ID.
     *
     * Throws:
     *   - std::out_of_range: If token_id is outside [1, 94].
     */
    static char id_to_char(int token_id);

    /**
     * Map a character to its model token ID.
     *
     * The charset is "0-9a-zA-Z" followed by 32 punctuation characters; IDs are
     * 1-based (0 is reserved for [EOS]).
     *
     * Args:
     *   - c (char): Character to look up.
     *
     * Returns:
     *   The token ID for the character.
     *
     * Throws:
     *   - std::invalid_argument: If the character is not in the charset.
     */
    static int char_to_id(char c);

    /**
     * Load a model variant and create the ONNX Runtime sessions.
     *
     * Args:
     *   - variant (PARSeqVariant): Model variant to load.
     *   - config (RuntimeConfig): Per-session threading configuration.
     *
     * Throws:
     *   - Ort::Exception: If the ONNX model files cannot be loaded.
     */
    PARSeq(PARSeqVariant variant = PARSeqVariant::STANDARD, RuntimeConfig config = {});
    ~PARSeq();

    // unique_ptr<Impl> => move-only, non-copyable
    PARSeq(const PARSeq&) = delete;
    PARSeq& operator=(const PARSeq&) = delete;
    PARSeq(PARSeq&&) noexcept;
    PARSeq& operator=(PARSeq&&) noexcept;

    /**
     * Convert an image to the normalized NCHW input tensor.
     *
     * Resizes the image to the variant's encoder input size with bicubic
     * interpolation, converts interleaved HWC to planar CHW, and normalizes
     * each channel to [-1, 1] as (px / 255 - 0.5) / 0.5. Grayscale input is
     * replicated across 3 channels; RGBA drops alpha.
     *
     * Args:
     *   - img (const Image&): Source image.
     *
     * Returns:
     *   Flattened NCHW tensor data of size 3 * width * height.
     *
     * Throws:
     *   - std::invalid_argument: If the image has an unsupported channel count.
     */
    std::vector<float> preprocess(const Image& img);

    /**
     * Recognize text in an already-loaded image.
     *
     * Runs preprocess, encoder, greedy autoregressive decoding (stopping early
     * as soon as [EOS] is predicted), one refinement pass, then argmax decoding
     * with EOS truncation. Each stage is timed and reported in
     * PredictionResult::timings.
     *
     * Args:
     *   - img (const Image&): Source image.
     *
     * Returns:
     *   Decoded text, token IDs, confidences and timings.
     *
     * Throws:
     *   - std::invalid_argument: If the image has an unsupported channel count.
     *   - Ort::Exception: If an ONNX Runtime session run fails.
     */
    PredictionResult predict(const Image& img);

    /**
     * Load an image from disk and recognize its text.
     *
     * Equivalent to constructing an Image from the path and calling
     * predict(const Image&). The reported timings cover only inference, not
     * image loading.
     *
     * Args:
     *   - img_path (const std::string): Path to an image readable by stb_image.
     *
     * Returns:
     *   Decoded text, token IDs, confidences and timings.
     *
     * Throws:
     *   - std::runtime_error: If the image file cannot be loaded.
     */
    PredictionResult predict(const std::string img_path);

private:
    // Opaque implementation: ONNX sessions, variant config, scratch buffers.
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace parseq
