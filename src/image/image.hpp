#pragma once

#include <string>
#include <vector>

class Image {
private:
    int m_width = 0;
    int m_height = 0;
    int m_channels = 0;
    std::vector<unsigned char> m_data;

public:
    Image(
        int width,
        int height,
        int channels,
        std::vector<unsigned char> data
    );

    Image(
        int width,
        int height,
        int channels,
        const unsigned char* data
    );

    explicit Image(const std::string& path);

    int get_width() const;
    int get_height() const;
    int get_channels() const;

    const unsigned char* data() const;

    Image resized(int target_width, int target_height) const;
};
