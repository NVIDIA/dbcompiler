# shellcheck shell=sh
# Conda (Miniforge) activation — shared by bash and zsh so the project env is
# active in either interactive shell. Sourced manually so we don't have to run
# `conda init` and dirty the rc files.
export CONDA_DIR="/opt/miniforge3"
if [ -f "$CONDA_DIR/etc/profile.d/conda.sh" ]; then
    . "$CONDA_DIR/etc/profile.d/conda.sh"
    [ -f "$CONDA_DIR/etc/profile.d/mamba.sh" ] && . "$CONDA_DIR/etc/profile.d/mamba.sh"

    # Some shell launchers (e.g. `devc shell`, VS Code's env probe) source the rc
    # files twice in a nested shell. `conda activate` is idempotent, so on the
    # second pass it will NOT move the env's bin back to the front of PATH — but
    # the unconditional `~/.local/bin` and `fnm` prepends in .zshrc do run again
    # and leapfrog it, leaving `python` resolving to ~/.local/bin. Deactivating
    # first when already active makes the activate below restore the env's bin to
    # the front, no matter how many times this file is sourced.
    if [ -n "${CONDA_PREFIX:-}" ]; then
        conda deactivate 2>/dev/null || true
    fi
    conda activate dbcompiler 2>/dev/null || true
fi
