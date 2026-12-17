# parseq.cpp

C++20 port of [PARSeq](https://github.com/baudm/parseq) scene-text recognition, running exported ONNX graphs through ONNX Runtime.

- Three model variants: `STANDARD`, `TINY`, `PATCH16_224`
- Single shared library (`libparseq.so`), models loaded relative to the library
- Per-stage timing (preprocess, encoder, autoregressive decode, refine, postprocess)
- Configurable ONNX Runtime threading per session

## Example

```cpp
#include <iostream>
#include "parseq.hpp"

int main(int argc, char** argv) {
    const char* image_path = argc > 1 ? argv[1] : "word.png";

    parseq::PARSeq model(parseq::PARSeqVariant::STANDARD);

    // Predict directly from a path:
    parseq::PredictionResult res = model.predict(image_path);
    std::cout << res.text << " (confidence " << res.sequence_confidence << ")\n";
    std::cout << res.timings.total_ms << " ms\n";

    // Or load the image manually and pass it to predict:
    parseq::Image img(image_path);
    parseq::PredictionResult res2 = model.predict(img);
    std::cout << res2.text << "\n";

    return 0;
}
```

Assuming the build (or release package) is extracted as `dist/` (`include/`, `lib/`, `data/`):

```bash
g++-14 -std=c++20 -I dist/include main.cpp -o main \
  -L dist/lib -lparseq -Wl,-rpath,"$PWD/dist/lib"
./main path/to/image.png
```

## Build

Requirements: `g++` >= 12 (C++20) and CMake >= 3.20.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Everything needed to use the library is staged in `build/dist/` (headers, shared libraries including ONNX Runtime, models, license files).

For clangd, `.clangd` points at `build/`; running the configure step once generates `build/compile_commands.json`.

## CMake integration

### Prebuilt release (`find_package`)

Download and extract the release archive (e.g. into `thirdparty/parseq.cpp-2.0.0-linux-x64/`), then:

```cmake
find_package(parseq 2.0 REQUIRED
    PATHS "${CMAKE_CURRENT_SOURCE_DIR}/thirdparty/parseq.cpp-2.0.0-linux-x64"
    NO_DEFAULT_PATH
)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE parseq::parseq)
```

Alternatively add the extracted directory to `CMAKE_PREFIX_PATH` and call `find_package(parseq 2.0 REQUIRED)`. The extracted directory must stay intact: the packaged config points at its `include/` and `lib/`, and the library finds its models in `data/` next to `lib/`.

### Source via `add_subdirectory` (clone or submodule)

Clone the repository into your project (or add it as a git submodule), keeping its `libs/` and `data/` directories:

```
your-project/
  CMakeLists.txt
  main.cpp
  thirdparty/
    parseq.cpp/        <- git clone or submodule
```

```cmake
add_subdirectory(thirdparty/parseq.cpp)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE parseq::parseq)
```

The subproject builds `libparseq.so` in your build tree and copies `data/` alongside it; the `parseq::parseq` target carries include directories, the C++20 requirement, and link/rpath setup.

## License

Apache License 2.0 — see `LICENSE` and `THIRD_PARTY_NOTICES.md`.
