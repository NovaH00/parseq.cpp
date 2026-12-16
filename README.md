# parseq.cpp

C++20 port of [PARSeq](https://github.com/baudm/parseq) scene-text recognition, running the exported ONNX graphs through ONNX Runtime.

## Requirements

- `g++` >= 12 (or `g++-14` in `CMakeLists.txt`)
- CMake >= 3.20

## Build

```bash
cmake -S . -B build
cmake --build build
```

Build artifacts are laid out as:

```
build/
  include/
    parseq.hpp
    image/image.hpp
  lib/
    libparseq.so -> libparseq.so.0 -> libparseq.so.0.0.1
    libonnxruntime.so -> libonnxruntime.so.1 -> libonnxruntime.so.1.32.0
    libonnxruntime.so.1.32.0
    libonnxruntime_providers_shared.so
```

Public headers are staged automatically and re-synced whenever a header in `src/` changes. `compile_commands.json` is symlinked into the repository root.

`libparseq.so` is built with `$ORIGIN` in its runpath and `DT_NEEDED: libonnxruntime.so.1`, so ONNX Runtime is found next to `libparseq.so` at runtime. The ONNX Runtime shared libraries (and their symlink chain) are staged into `build/lib` alongside it.

## Linking into your program

```bash
g++-14 -std=c++20 -Wall -Wextra -Wpedantic \
  -I build/include \
  main.cpp -o main \
  -L build/lib -lparseq \
  -Wl,-rpath,"$PWD/build/lib"
```

Only `-lparseq` is needed: `libparseq.so` declares `libonnxruntime.so.1` as a dependency and resolves it from its own directory via `$ORIGIN`. At runtime the executable needs to find `libparseq.so` (hence the `-Wl,-rpath,"$PWD/build/lib"`), and that loads `libonnxruntime.so` from the same directory. To ship the binary, copy `build/lib/libparseq.so*` and `build/lib/libonnxruntime.so*` (`libonnxruntime.so.1.32.0` + symlinks + `libonnxruntime_providers_shared.so`) together.

## Using from another CMake project

If you want to clone this repository instead of consuming prebuilt `libs/` + `include/`, use it as a CMake subproject. The clone must keep `libs/` (ONNX Runtime + stb_image) and `data/parseq_onnx/` alongside the sources, because both paths are baked into the build (the model path via the `MODELS_DIR` compile definition, the dependencies via local targets).

### `add_subdirectory`

Vendor the repo into your project tree (or clone it as a git submodule):

```
your-project/
  CMakeLists.txt
  main.cpp
  third_party/
    parseq.cpp/        <- clone here (with libs/ and data/)
```

Then in your CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.20)
project(your-project LANGUAGES CXX)

add_subdirectory(third_party/parseq.cpp)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE parseq::parseq)
```

In main.cpp

```cpp
#include "parseq.hpp"   // include dir is propagated by parseq::parseq

int main() {
    auto model = parseq::PARSeq();
    auto res = model.predict("word.png");
    // ...
}
```

### Notes for both approaches

- `MODELS_DIR` resolves relative to the parseq.cpp source directory at build time, so the models must exist at `<parseq.cpp>/data/parseq_onnx/<variant>/` before running.
- `libparseq.so` has `$ORIGIN` in its runpath and links `libonnxruntime.so.1` from the staged `<build>/lib`; if you copy the final executable or `libparseq.so` elsewhere, ship `libonnxruntime.so.1.32.0`, the symlinks, and `libonnxruntime_providers_shared.so` in the same directory (or point `LD_LIBRARY_PATH` at them).

## Usage

```cpp
#include <iostream>
#include "parseq.hpp"

int main() {
    auto model = parseq::PARSeq(parseq::PARSeqVariant::TINY);

    parseq::PredictionResult res = model.predict("word.png");
    std::cout << res.text << " | " << res.timings.total_ms << " ms\n";

    for (size_t i = 0; i < res.char_confidences.size(); ++i) {
        // per-character softmax confidence
    }
    return 0;
}
```

## API

All public types live in `namespace parseq`:

- `enum class PARSeqVariant { STANDARD, TINY, PATCH16_224 }`
- `class PARSeq`
  - `PARSeq(PARSeqVariant variant = STANDARD, RuntimeConfig config = {})`
  - move-only (non-copyable), holds all runtime state behind a pimpl
  - `std::vector<float> preprocess(const Image&)` — resize to the variant input size, HWC→CHW, normalize to `[-1, 1]`
  - `PredictionResult predict(const Image&)`
  - `PredictionResult predict(const std::string img_path)`
  - `static char id_to_char(int)`, `static int char_to_id(char)` — charset mapping (`0..9a..zA..Z` + 32 punctuation characters)
- `struct PredictionResult`
  - `std::string text`
  - `std::vector<int> token_ids` — includes the terminating `[EOS]` (0) when present
  - `std::vector<float> char_confidences` — softmax probability of each emitted token
  - `float sequence_confidence` — product of all character confidences
  - `bool truncated` — `true` if the decoder hit the 25-character limit without `[EOS]`
  - `TimingBreakdown timings`
- `struct TimingBreakdown` — milliseconds (`double`) per stage:
  `preprocess_ms`, `encoder_ms`, `decode_ar_ms`, `refine_ms`, `postprocess_ms`, `total_ms`
- `struct RuntimeConfig` — per-session ONNX Runtime threading:
  - `int encoder_threads = 0` — intra-op threads for the encoder; `0` means auto (`min(4, hardware_concurrency)`)
  - `int decoder_threads = 0` — intra-op threads for `decoder_ar` and `decoder_refine`; `0` means auto (`min(8, hardware_concurrency)`)
  - `int inter_op_threads = 1`
  - `bool encoder_spinning = true`, `bool decoder_spinning = false` — allow worker-thread spinning (disabled for the tiny decoder ops)

`Image` is compiled into `libparseq.so` and remains in the global namespace.

## Models

Models are resolved through the `MODELS_DIR` compile definition, currently pinned to `<repo>/data/parseq_onnx` in `CMakeLists.txt`. Each variant appends its own subdirectory (`parseq`, `parseq-tiny`, `parseq-patch16-224`), and each must contain:

- `encoder.onnx` — input `image` `[N,3,H,W]`, output `memory`
- `decoder_ar.onnx` — inputs `tgt`, `memory`; output `logits` `[N,26,95]`
- `decoder_refine.onnx` — same signature, used for one refinement pass

## Decoding pipeline

1. Resize/normalize the input to the variant's `encoder_width x encoder_height`.
2. Run the encoder once.
3. Greedy autoregressive decoding for up to `MAX_STEPS = 26` positions (`PAD`-filled `tgt`, `[BOS]` at index 0), stopping as soon as `[EOS]` is predicted.
4. One refinement pass over the AR result (`refine_iters = 1`).
5. Argmax per position, truncate at `[EOS]`, compute per-character confidences.

## Notes

- `predict` reuses internal scratch buffers, so a single `PARSeq` instance is **not** thread-safe. Create one instance per thread, or serialize calls.
- The standard and tiny variants use a 32x128 input; `PATCH16_224` uses 224x224 with 16x16 patches. The input tensor shape is taken from the variant config at runtime.
- Refer to this [fork](https://github.com/NovaH00/parseq) to produce the optimized ONNX models.
