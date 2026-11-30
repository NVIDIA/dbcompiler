# Third-Party Notices

This file records license information for DBCompiler's proprietary NVIDIA dependencies and copyright, license, and attribution notices for the incorporated third-party source files listed below.

The incorporated Apache Parquet and Apache Arrow source files are licensed under the Apache License, Version 2.0. The full Apache license text is included in [LICENSE](LICENSE). The upstream source headers and the applicable upstream notices reproduced below remain part of the attribution for these source files.

## Proprietary NVIDIA Dependencies

DBCompiler is released as source code under the Apache License, Version 2.0. DBCompiler releases do not include proprietary NVIDIA dependency binaries. Users obtain these dependencies separately.

Building and running DBCompiler uses separately licensed NVIDIA software, including proprietary components of the CUDA Toolkit, libNVVM, NVRTC, nvJitLink, nvPTXCompiler, nvCOMP, and the NVIDIA Management Library (NVML). Enabling DBCompiler's optional Parquet support additionally requires a separate nvCOMP 6.0 package.

These proprietary components are outside the scope of DBCompiler's Apache-2.0 license and remain subject to their separate license agreements. DBCompiler's Apache-2.0 license grants no rights to these proprietary components. Their use is governed by the license terms accompanying the respective dependency versions.

License references: [NVIDIA CUDA Toolkit EULA](https://docs.nvidia.com/cuda/archive/13.2.0/eula/index.html), [NVIDIA Driver License Agreement](https://www.nvidia.com/en-us/drivers/nvidia-license/), and [NVIDIA nvCOMP License Agreement](https://docs.nvidia.com/cuda/nvcomp/license.html). Components supplied under other licenses retain those licenses.

## Apache Parquet Format 2.13.0

- Project: [Apache Parquet Format](https://github.com/apache/parquet-format).
- Release tag: `apache-parquet-format-2.13.0`.
- Upstream commit: `c47e2a66e88943fc46fde1b028a9432f14fdf5c0`.
- Upstream source: [src/main/thrift/parquet.thrift](https://github.com/apache/parquet-format/blob/c47e2a66e88943fc46fde1b028a9432f14fdf5c0/src/main/thrift/parquet.thrift).
- Local file: [thrift/parquet.thrift](thrift/parquet.thrift).
- License: `Apache-2.0`. See the [upstream LICENSE](https://github.com/apache/parquet-format/blob/c47e2a66e88943fc46fde1b028a9432f14fdf5c0/LICENSE) and the included [license text](LICENSE).

The file was introduced in DBCompiler commit `8d1a2299b352d71c8313399f8641a1fb830e2227` on July 21, 2026, in the America/Los_Angeles time zone. Reversing the namespace rename and the encoding extension (then named `NVCOMP`) in that original import produces a byte-for-byte match to the upstream file in release 2.13.0. This establishes the upstream content baseline. The import did not record which upstream checkout supplied that content.

Local modifications:

- Rename the C++ namespace from `parquet` to `parquet_format` to avoid collisions with Arrow's Parquet library.
- Add the nonstandard `Encoding.DBCOMPILER_CUSTOM = 10` value and document the local encoding.

The following attribution is reproduced from the release's [NOTICE](https://github.com/apache/parquet-format/blob/c47e2a66e88943fc46fde1b028a9432f14fdf5c0/NOTICE):

```text
Apache Parquet Format
Copyright 2014 The Apache Software Foundation

This product includes software developed at
The Apache Software Foundation (http://www.apache.org/).
```

## Apache Arrow 25.0.0

- Project: [Apache Arrow](https://arrow.apache.org/).
- Release tag: `apache-arrow-25.0.0`.
- Release date: [July 10, 2026](https://arrow.apache.org/release/25.0.0.html).
- Upstream commit: `59bea6ec485e7fe351d1aa6753f964f6a6bc353a`.
- Upstream source: [cpp/src/arrow/c/abi.h](https://github.com/apache/arrow/blob/59bea6ec485e7fe351d1aa6753f964f6a6bc353a/cpp/src/arrow/c/abi.h).
- Local file: [python/csrc/arrow_c_abi.hpp](python/csrc/arrow_c_abi.hpp).
- License: `Apache-2.0`. See the [upstream LICENSE.txt](https://github.com/apache/arrow/blob/59bea6ec485e7fe351d1aa6753f964f6a6bc353a/LICENSE.txt) and the included [license text](LICENSE).

The file was introduced in DBCompiler commit `1aa632f657dca56cc2eb013a195ac87d0efd9ab0` on July 28, 2026, in the America/Los_Angeles time zone. Arrow 25.0.0 is the latest release published before that import whose selected declarations match the imported source. It is the verified reference release for this notice. The exact original upstream revision is unknown because the selected declarations are unchanged across multiple Arrow releases.

The incorporated C Data Interface and C Device Data Interface declarations consist of three structures (`ArrowSchema`, `ArrowArray`, and `ArrowDeviceArray`), the `ArrowDeviceType` typedef, the three `ARROW_FLAG_*` constants, and the `ARROW_DEVICE_CPU` and `ARROW_DEVICE_CUDA` constants. All nine declarations match the reference source after comments and whitespace are removed.

Local modifications:

- Retain the selected declarations and their interface guards, omitting unused interfaces, device constants, and the upstream C linkage wrapper.
- Use `<cstdint>` and adapt comments for DBCompiler's Python bridge.
- Include NVIDIA SPDX attribution alongside the upstream Apache source header.

The following attribution is reproduced from the portion of the release's [NOTICE.txt](https://github.com/apache/arrow/blob/59bea6ec485e7fe351d1aa6753f964f6a6bc353a/NOTICE.txt) applicable to the incorporated interface declarations:

```text
Apache Arrow
Copyright 2016-2026 The Apache Software Foundation

This product includes software developed at
The Apache Software Foundation (http://www.apache.org/).
```
