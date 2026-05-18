# DBCompiler

GPU OLAP query engine backend through runtime code generation.

## Environment Setup (with conda/mamba)

First, make sure [miniforge](https://github.com/conda-forge/miniforge#unix-like-platforms-macos-linux--wsl) is installed on the system. We can verity that by running `mamba --version`.

To install all dependencies for this project, run the following command in the project root.
```bash
mamba env create -f conda/env-x86_64.yml
```

After the dependencies are installed, we can enable the environment with
```bash
conda activate dbcompiler
```

## Environment Setup (with devcontainer)

Follow the instruction [here](https://github.com/trailofbits/claude-code-devcontainer?tab=readme-ov-file#prerequisites) to set up Devcontainer with Claude Code.

Then, run
```
devc rebuild
devc shell
```

Note: if you wish to run Claude Code with unrestricted autorun in the devcontainer, please understand the consequences [here](https://agent-security-readiness.nvidia.com/devcontainer.html).

## Building

```bash
# Configure (only needed the first time, or after editing CMakeLists.txt / yml files)
cmake -S . -B build

# Build the library and all test binaries
cmake --build build -j

# Run all tests
ctest --test-dir build

# Run specific test with verbose output
ctest --test-dir build -V -R FilterTest
```

## Documentation

- [Operators and Execution Model](docs/operators.md)
- [JIT Compilation](docs/jit.md)
- [String Representation](docs/strings.md)
