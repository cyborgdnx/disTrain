# Installation

`disTrain` uses [uv](https://docs.astral.sh/uv/) to manage its environment. uv installs Python 3.11, PyTorch and every other dependency into a local `.venv/` folder. The exact versions are pinned in `uv.lock`, so everyone gets the same environment. Dependencies are declared in one place, `pyproject.toml`.

1. Install uv (once):
   ```
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   On Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. Clone the repository and go inside:
   ```
   git clone https://github.com/evotools/disTrain.git
   cd disTrain/
   ```
3. Install the environment, choosing **one** PyTorch build:
   ```
   uv sync --extra cpu     # CPU-only PyTorch 2.1.2 (Linux, Windows, macOS): trying it out, CPU machines
   uv sync --extra gpu     # PyTorch 2.1.2 built for CUDA 12.1 (Linux, Windows): training on GPUs
   ```
   Both also install `pytest`, for running the tests. Add `--no-dev` to leave it out. You don't need to install Python yourself, because uv downloads Python 3.11 if it isn't there.

Then activate the environment, after which `distrain` is available directly:
```
source .venv/bin/activate            # Windows: .venv\Scripts\activate
distrain --help
distrain train --tune data.location="<your-data-location>" training.gpus=1
```
or run commands through uv without activating anything. Pass the **same `--extra`** you installed with:
```
uv run --extra gpu distrain train --tune data.location="<your-data-location>" training.gpus=1
uv run --extra cpu pytest            # run the tests
```

!!! warning
    `uv run` re-checks the environment against `uv.lock` before running anything. If you leave out `--extra`, uv replaces your chosen PyTorch with the default PyPI build, which on Linux is a 2.5 GB CUDA download. To avoid this, activate `.venv` and call `distrain` directly, or always pass the same `--extra`. You can also set `UV_NO_SYNC=1` so that `uv run` never changes the environment.


!!! note 
    On HPC clusters (for example SGE with `qsub`), job scripts don't always see the PATH from your login shell. Activate the environment inside the job script with `source /path/to/disTrain/.venv/bin/activate` and then call `distrain`. You only need uv itself (`~/.local/bin/uv`) to install or update the environment, not to run training.