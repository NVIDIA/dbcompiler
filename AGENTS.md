# Licensing

- Use the Apache License 2.0 for new files merged into `main`. For files that support comments, follow the repository header format with `SPDX-License-Identifier: Apache-2.0`.

# Code Style

- Use descriptive variable names. For example, `row_idx` over `i`, `col_idx` over `j`, `output_idx` over `idx`.
- Use `underscore_style` for constants instead of `kCamelCase`. For example, `days_in_a_week` over `kDaysInAWeek`. Use `UpperCamelCase` for our own types.
- The maximum line length is 100 in C++/CUDA source code, and documentation comments should be filled to that width where practical.
- Do not hard-wrap paragraphs in Markdown docs. Each paragraph should be a single line.
- Use explicit simple types instead of `auto` where the type is obvious (e.g., `SizeType` or `Column`). Complex types like `std::unique_ptr<rmm::device_uvector<void*>>` should still use `auto` if needed.

# Workflow

- Activate the `dbcompiler` conda environment before formatting, configuring, compiling, or running tests.
- Configuring, compiling, and testing require a visible NVIDIA GPU. The sandbox may hide GPU devices. When that happens, request permission to rerun the relevant command outside the sandbox.
- After changing C/C++/CUDA source files, use clang-format with the style specified in the `.clang-format` file in the project root.
- Check if we can use helper functions in `include/dbcompiler/utilities` to simplify the implementation.
- If a feature is left unimplemented on purpose, fail loudly by throwing `NotImplementedError`.
- We should build in parallel, but run tests one after another.
- In LLVM code generation, always short-circuit compound Boolean conditions.

# Documentation

- Organize documentation for a human reader encountering the abstraction for the first time.
- Prefer concrete and easy-to-understand language. Avoid unexplained jargon.
- Explain intent and non-obvious design decisions. Avoid narrating self-explanatory code.
- In public headers, document observable behavior rather than internal implementation.
- Document public functions with Doxygen `/** ... */` blocks. Brief `///` comments are fine for data members and enumerators.
- Prefer complete sentences over joining clauses with semicolons.
