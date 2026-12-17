#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include "image.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <utility>

namespace parseq {

namespace {

/**
 * Catmull-Rom (a = -0.5) cubic interpolation kernel.
 *
 * Args:
 *   - d (double): Distance from the sample point, in source pixels.
 *
 * Returns:
 *   Kernel weight (0 outside the 2-pixel support).
 */
double cubic_weight(double d) {
    d = std::abs(d);
    constexpr double a = -0.5; // Catmull-Rom

    if (d < 1)
        return (a + 2) * d * d * d - (a + 3) * d * d + 1;

    if (d < 2)
        return a * d * d * d - 5 * a * d * d + 8 * a * d - 4 * a;

    return 0;
}

/**
 * Precomputed 4-tap source indices and normalized weights for one output pixel.
 */
struct AxisEntry {
    int idx[4];
    double w[4];
};

/**
 * Compute the 4-tap resampling stencil for one destination coordinate.
 *
 * Maps destination pixel center `dst` back to source space, samples the 4
 * nearest source pixels and normalizes their weights to sum to 1.
 *
 * Args:
 *   - dst (int): Destination pixel index.
 *   - in_size (int): Source dimension length.
 *   - out_size (int): Destination dimension length.
 *
 * Returns:
 *   Tap indices (clamped to source bounds) and normalized weights.
 */
AxisEntry make_axis(int dst, int in_size, int out_size) {
    double src = (dst + 0.5) * in_size / out_size - 0.5;
    int base = static_cast<int>(std::floor(src));

    AxisEntry e{};
    double sum = 0;

    for (int k = 0; k < 4; ++k) {
        int s = base - 1 + k;
        e.idx[k] = std::clamp(s, 0, in_size - 1);
        e.w[k] = cubic_weight(s - src);
        sum += e.w[k];
    }

    for (int k = 0; k < 4; ++k)
        e.w[k] /= sum;

    return e;
}

} // namespace

Image::Image(
    int width,
    int height,
    int channels,
    std::vector<unsigned char> data
)
    : m_width(width),
      m_height(height),
      m_channels(channels),
      m_data(std::move(data))
{}

Image::Image(
    int width,
    int height,
    int channels,
    const unsigned char* data
)
    : m_width(width),
      m_height(height),
      m_channels(channels)
{
    if (!data || width <= 0 || height <= 0 || channels <= 0)
        throw std::invalid_argument("Invalid image data");

    const auto size =
        static_cast<std::size_t>(width) * height * channels;

    m_data.assign(data, data + size);
}

Image::Image(const std::string& path) {
    int original_channels = 0;

    auto* loaded = stbi_load(
        path.c_str(),
        &m_width,
        &m_height,
        &original_channels,
        3
    );

    if (!loaded)
        throw std::runtime_error(stbi_failure_reason());

    std::unique_ptr<unsigned char, decltype(&stbi_image_free)>
        image(loaded, stbi_image_free);

    m_channels = 3;

    const auto size =
        static_cast<std::size_t>(m_width) * m_height * m_channels;

    m_data.assign(image.get(), image.get() + size);
}

int Image::get_width() const {
    return m_width;
}

int Image::get_height() const {
    return m_height;
}

int Image::get_channels() const {
    return m_channels;
}

const unsigned char* Image::data() const {
    return m_data.data();
}

Image Image::resized(int target_width, int target_height) const {
    if (target_width <= 0 || target_height <= 0)
        throw std::invalid_argument("Invalid target size");

    if (m_width <= 0 || m_height <= 0 || m_channels <= 0)
        throw std::invalid_argument("Invalid source image");

    std::vector<AxisEntry> xs, ys;

    for (int x = 0; x < target_width; ++x)
        xs.push_back(make_axis(x, m_width, target_width));

    for (int y = 0; y < target_height; ++y)
        ys.push_back(make_axis(y, m_height, target_height));

    std::vector<unsigned char> out(
        static_cast<std::size_t>(target_width) *
        target_height * m_channels
    );

    for (int y = 0; y < target_height; ++y) {
        for (int x = 0; x < target_width; ++x) {
            for (int c = 0; c < m_channels; ++c) {
                double v = 0;

                for (int ky = 0; ky < 4; ++ky) {
                    for (int kx = 0; kx < 4; ++kx) {
                        std::size_t si =
                            (static_cast<std::size_t>(ys[y].idx[ky]) *
                             m_width + xs[x].idx[kx]) * m_channels + c;

                        v += ys[y].w[ky] *
                             xs[x].w[kx] *
                             m_data[si];
                    }
                }

                v = std::clamp(v, 0.0, 255.0);

                out[
                    (static_cast<std::size_t>(y) * target_width + x)
                    * m_channels + c
                ] = static_cast<unsigned char>(std::lround(v));
            }
        }
    }

    return Image(
        target_width,
        target_height,
        m_channels,
        std::move(out)
    );
}

} // namespace parseq
