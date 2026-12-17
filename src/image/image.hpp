#pragma once

#include <string>
#include <vector>

namespace parseq {

/**
 * In-memory 8-bit image in interleaved HWC layout.
 *
 * Channels are stored in RGB order, one byte per channel value. Instances are
 * cheap to move and copy (the pixel buffer is a std::vector<unsigned char>).
 */
class Image {
private:
    int m_width = 0;
    int m_height = 0;
    int m_channels = 0;
    std::vector<unsigned char> m_data;

public:
    /**
     * Construct from an existing pixel buffer (copied).
     *
     * Args:
     *   - width (int): Image width in pixels.
     *   - height (int): Image height in pixels.
     *   - channels (int): Number of interleaved channels.
     *   - data (std::vector<unsigned char>): Pixel data of size
     *     width * height * channels, copied.
     */
    Image(
        int width,
        int height,
        int channels,
        std::vector<unsigned char> data
    );

    /**
     * Construct from a raw pixel pointer (copied).
     *
     * Args:
     *   - width (int): Image width in pixels.
     *   - height (int): Image height in pixels.
     *   - channels (int): Number of interleaved channels.
     *   - data (const unsigned char*): Pointer to at least
     *     width * height * channels bytes.
     *
     * Throws:
     *   - std::invalid_argument: If data is null or any dimension is non-positive.
     */
    Image(
        int width,
        int height,
        int channels,
        const unsigned char* data
    );

    /**
     * Load an image file through stb_image, converting to 3-channel RGB.
     *
     * Args:
     *   - path (const std::string&): Path to an image file supported by stb_image.
     *
     * Throws:
     *   - std::runtime_error: If stb_image fails to decode the file.
     */
    explicit Image(const std::string& path);

    /**
     * Get the image width.
     *
     * Returns:
     *   Width in pixels.
     */
    int get_width() const;

    /**
     * Get the image height.
     *
     * Returns:
     *   Height in pixels.
     */
    int get_height() const;

    /**
     * Get the channel count.
     *
     * Returns:
     *   Number of interleaved channels.
     */
    int get_channels() const;

    /**
     * Get the pixel buffer pointer.
     *
     * Returns:
     *   Pointer valid until the Image is modified or destroyed.
     */
    const unsigned char* data() const;

    /**
     * Bicubic (Catmull-Rom) resize to the given dimensions.
     *
     * Channel count and interleaved HWC layout are preserved.
     *
     * Args:
     *   - target_width (int): Desired width in pixels (must be > 0).
     *   - target_height (int): Desired height in pixels (must be > 0).
     *
     * Returns:
     *   A new resized Image.
     *
     * Throws:
     *   - std::invalid_argument: If the target size or this image is invalid.
     */
    Image resized(int target_width, int target_height) const;
};

} // namespace parseq
