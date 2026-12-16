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
    parseq::PredictionResult res = model.predict(image_path);

    std::cout << res.text << " (confidence " << res.sequence_confidence << ")\n";
    std::cout << res.timings.total_ms << " ms\n";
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

```cmake
add_subdirectory(third_party/parseq.cpp)
target_link_libraries(app PRIVATE parseq::parseq)
```

The target propagates include directories and the C++20 requirement. The repository must keep its `libs/` and `data/` directories, since the build copies them into the build tree.

## License

Apache License 2.0 — see `LICENSE` and `THIRD_PARTY_NOTICES.md`.
