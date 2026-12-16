#pragma once

#include <memory>
#include <string>
#include <vector>

#include "image/image.hpp"


namespace parseq {

enum class PARSeqVariant {
    STANDARD,
    TINY,
    PATCH16_224
};

struct TimingBreakdown {
    double preprocess_ms = 0;
    double encoder_ms = 0;
    double decode_ar_ms = 0;
    double refine_ms = 0;
    double postprocess_ms = 0;
    double total_ms = 0;   // measured end-to-end, includes inter-stage overhead
};

struct PredictionResult {
    std::string text;
    std::vector<int> token_ids;
    std::vector<float> char_confidences;
    float sequence_confidence;
    bool truncated;
    TimingBreakdown timings;
};


class PARSeq {
public:
    static char id_to_char(int token_id);
    static int char_to_id(char c);

    PARSeq(PARSeqVariant variant = PARSeqVariant::STANDARD, int intra_op_num_threads = 4);
    ~PARSeq();

    // unique_ptr<Impl> => move-only, non-copyable
    PARSeq(const PARSeq&) = delete;
    PARSeq& operator=(const PARSeq&) = delete;
    PARSeq(PARSeq&&) noexcept;
    PARSeq& operator=(PARSeq&&) noexcept;

    std::vector<float> preprocess(const Image& img);
    PredictionResult predict(const Image& img);
    PredictionResult predict(const std::string img_path);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace parseq
