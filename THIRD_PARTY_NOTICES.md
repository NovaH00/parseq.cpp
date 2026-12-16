# Third-Party Notices

This project is licensed under the Apache License 2.0 (see `LICENSE`). It
bundles or depends on the following third-party components and data, which are
provided under their own terms.

## PARSeq (pretrained model files)

- Files: `data/parseq_onnx/parseq/`, `data/parseq_onnx/parseq-tiny/`,
  `data/parseq_onnx/parseq-patch16-224/` (the `.onnx` model exports)
- Upstream: <https://github.com/baudm/parseq>
  (Scene Text Recognition with Permuted Autoregressive Sequence Models, ECCV 2022)
- Fork used for the ONNX export: <https://github.com/NovaH00/parseq>
- Copyright: Darwin Bautista and contributors (upstream); NovaH00 (fork
  modifications)
- License: Apache License 2.0

These ONNX files are exports of the PARSeq pretrained checkpoints, produced
using the fork at <https://github.com/NovaH00/parseq>, which is itself derived
from `baudm/parseq` under Apache-2.0 and adds the optimized ONNX export. The
upstream repository's code is licensed under Apache-2.0; the authors have not
stated a separate license for the pretrained weights, so they are assumed to be
covered by the repository's Apache-2.0 license (see upstream issue #167). The
Apache-2.0 license text is included in this project's `LICENSE` file.

## ONNX Runtime

- Files: `libs/onnxruntime-linux-x64-1.32.0/` and the staged
  `lib/libonnxruntime*.so*` libraries
- Upstream: <https://github.com/microsoft/onnxruntime>
- Copyright: (c) Microsoft Corporation
- License: MIT

Additional third-party notices for the ONNX Runtime binaries are distributed
with the package in
`libs/onnxruntime-linux-x64-1.32.0/ThirdPartyNotices.txt`, and its privacy
statement is in `libs/onnxruntime-linux-x64-1.32.0/Privacy.md`.

```
MIT License

Copyright (c) Microsoft Corporation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## stb_image

- Files: `libs/stb_image/stb_image.h` (compiled into `libparseq.so`)
- Upstream: <https://github.com/nothings/stb>
- Author: Sean Barrett
- License: dual-licensed, MIT or public domain (Unlicense) — this project uses
  the MIT option.

```
ALTERNATIVE A - MIT License
Copyright (c) 2017 Sean Barrett

Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
