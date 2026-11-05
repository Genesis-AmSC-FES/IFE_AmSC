# IFE_AmSC

IFE_AmSC provides an end-to-end path for turning heterogeneous experimental and
simulation outputs into AI-ready data and using those data in machine-learning
applications. We developed a modular workflow that gets the raw data AI-ready,
by making it self-describing, accessible, discoverable, and ready for downstream ML applications.

## Workflow Overview

```text
Raw experimental or simulation data
        |
        v
+------------------------------------------+
| AI-ready data workflow                   |
| 1. Standardization (shim)                |
| 2. Campaign organization and discovery  |
| 3. Feature extraction                    |
+------------------------------------------+
        |
        v
ML-ready dataset
        |
        v
Machine-learning applications
        |
        v
Models, predictions, and analysis products
        |
        v
Inference, visualization, and decision support
```

The workflow is organized into three layers:

1. **Shim layer:** The shim converts application-specific raw outputs into
   a consistent openPMD/ADIOS2 representation. This establishes common data and
   metadata conventions while preserving scientific context and provenance.
2. **Campaign layer:** HPC Campaign packages standardized datasets in
   checksummed TAR replicas, groups them into campaign archives, and builds
   searchable indexes. This makes runs easier to locate, compare, query, and
   share without manually inspecting individual files, while enabling remote
   access to federated data.
3. **Feature extraction layer:** Query-driven extraction transforms campaign data into
   curated tables of features and targets suitable for ML and scientific
   analysis. This creates a reproducible boundary between data preparation and
   model development, focusing on the QoI suitable for the scientific data and ML application.


**ML applications:** AI-ready datasets can support surrogate modeling, ML-driven control, anomaly detection etc as the downstream ML applications.

## Project Status

RHINO is the first implemented application workflow. It currently supports:

1. Converting raw RHINO outputs to openPMD/ADIOS2 BP5 datasets
2. Organizing and indexing those datasets with HPC Campaign
3. Extracting ML-ready features from campaign data
4. Training and evaluating surrogate models
5. Running a local surrogate inference and visualization demo

The LASER AI-ready workflow is nearly complete and is being finalized.

The Python packaging under `RHINO/src/` and `RHINO/pyproject.toml` is under
active development. The package structure, installation process, and
command-line interfaces may change as more of the workflow is incorporated into
the package.

## Repository Structure

```text
IFE_AmSC/
|-- environment.yml
|-- schema.md
|-- RHINO/
|   |-- AI_ready_workflow/
|   |   |-- 1_shim/
|   |   |-- 2_campaign/
|   |   `-- 3_feature_extraction/
|   |-- ML/
|   |   `-- surrogate_training/
|   |-- demo/
|   |   `-- surrogate/
|   |-- src/
|   |   `-- rhino/
|   |-- tests/
|   `-- pyproject.toml
`-- Laser/                         # AI-ready workflow nearing completion
```

The `AI_ready_workflow` directory contains the three ordered stages that turn
raw application output into AI-ready data. Machine-learning training is kept
separate under `ML`, while runnable inference and visualization applications
belong under `demo`.

## Environment Setup

The `IFE` environment supports the AI-ready workflow: converting raw scientific
outputs to openPMD/BP5, organizing campaigns, extracting features, and using
surrogate models. RHINO packaging and release are still being finalized; an
editable installation of the RHINO package is not a prerequisite for this
environment setup, and packaging tests are not an environment readiness check.

The recipe below records the manual setup verified on Perlmutter on
2026-11-05. Follow the steps in order and review each package transaction.
The existing `environment.yml` is an earlier development-environment recipe;
it has not yet been reconciled with this manual build and must not be treated
as a replacement for these instructions.

### Platform prerequisites

- **Perlmutter:** load `module load conda` before using Conda. The supplied
  Miniforge base environment manages environments; the project environment is
  named `IFE`. GNU GCC/G++ 14.3.0 was used for the native ADIOS2 build.
- **Personal computers:** install and initialize Conda/Miniforge first; omit
  `module load conda`. A C/C++ compiler, Git, and SQLite/zlib development
  libraries must be available to CMake. Compiler setup differs by OS. The
  native build and CUDA wheel below were verified on Linux x86_64 at NERSC;
  macOS/Windows builds and alternative PyTorch CPU/GPU wheels have not been
  validated by this recipe.
- Campaign archiving/publication uses `tar` and `rsync`. These were provided by
  Perlmutter. The `sqlite3` CLI is supplied by the Conda SQLite package.

Clone this repository if needed, then use its root as the working directory:

```bash
git clone https://github.com/cbhowmic/IFE_AmSC.git
cd IFE_AmSC
```

### 1. Create IFE and install build prerequisites

Use an unused environment name; these commands do not remove or replace an
existing environment. On Perlmutter, first run `module load conda`.

```bash
conda create --name IFE --channel conda-forge python=3.11 pip
conda activate IFE
conda install --channel conda-forge cmake ninja git sqlite zlib pip numpy
which python gcc g++
gcc --version
g++ --version
```

### 2. Build campaign-enabled native ADIOS2 tools

The native `bpls` executable must be compiled with `Campaign: ON`. Installing
Python ADIOS2 alone does not provide this native tool. Install the native
build in its own prefix so its files are separate from Conda/Python packages.
The tested source revision configured as ADIOS2 `2.12.0.303`.

```bash
git clone https://github.com/ornladios/ADIOS2.git \
  "$HOME/Projects/ADIOS2-IFE-source"
git -C "$HOME/Projects/ADIOS2-IFE-source" checkout --detach \
  1156d12c78025b38a327e40559e845ade8544899

cmake \
  -S "$HOME/Projects/ADIOS2-IFE-source" \
  -B "$HOME/Projects/ADIOS2-IFE-source/build-ife" \
  -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$CONDA_PREFIX/opt/adios2" \
  -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
  -DCMAKE_C_COMPILER=gcc \
  -DCMAKE_CXX_COMPILER=g++ \
  -DADIOS2_USE_Campaign=ON \
  -DADIOS2_USE_Python=OFF \
  -DADIOS2_USE_MPI=OFF \
  -DADIOS2_USE_Fortran=OFF \
  -DADIOS2_USE_HDF5=OFF \
  -DADIOS2_BUILD_EXAMPLES=OFF \
  -DBUILD_TESTING=OFF

cmake --build "$HOME/Projects/ADIOS2-IFE-source/build-ife" --parallel 2
cmake --install "$HOME/Projects/ADIOS2-IFE-source/build-ife"
export PATH="$CONDA_PREFIX/opt/adios2/bin:$PATH"
which bpls
bpls --version
```

Check the CMake summary for `Campaign: ON` before compiling. Native HDF5, MPI,
and Python bindings are intentionally disabled for this tool build; the
Python libraries are installed separately below. `which bpls` should resolve
to `IFE/opt/adios2/bin/bpls`. This PATH export applies to the current shell;
repeat it after activating IFE in a new terminal or batch job. Automatic
activation hooks are a remaining setup task, not a verified part of this recipe.

### 3. Install scientific Python libraries and Python ADIOS2

```bash
conda install --channel conda-forge \
  scipy pandas matplotlib openpyxl seaborn \
  scikit-learn lmfit h5py pyyaml tqdm
python -m pip install "adios2==2.12.1.1001"
```

The Python ADIOS2 wheel and the source-built native tools are separate
installations. Both were independently verified against a RHINO ACA archive.

### 4. Install HPC Campaign from its source checkout

The working `adios2-campaign` environment used an editable checkout of HPC
Campaign. Reproduce that method at the verified revision below. The checkout
must remain available after installation because editable imports use its
source files. If the directory already exists, inspect its revision and local
changes before deciding whether to reuse it; do not reset another user's work.

```bash
git clone https://github.com/ornladios/hpc-campaign.git \
  "$HOME/Projects/hpc-campaign"
git -C "$HOME/Projects/hpc-campaign" checkout --detach \
  df0502c90fb28312004be319dc672dd4f1e08ff8
python -m pip install -e "$HOME/Projects/hpc-campaign"
which hpc_campaign
hpc_campaign index --help
```

This source revision reports version `0.7.0` and includes the `index` command.
The PyPI `0.7.0` installation inspected in the older environment did not
include that command, so the version label alone is insufficient verification.
Pip handles the setuptools source installation; HPC Campaign has no separate
CMake compilation step.

### 5. Install openPMD with its ADIOS2 backend

```bash
python -m pip install --only-binary=:all: "openpmd-api==0.17.0"
python - <<'PY'
import openpmd_api as io
print("Version:", io.__version__)
print("Backends:", io.variants)
assert io.variants["adios2"]
PY
```

The tested Linux wheel provides ADIOS2 and HDF5 backends. A proposed Conda
installation of openPMD 0.17.0 also installed ADIOS2 2.11.0 and downgraded
Python/HDF5, so that transaction was not used. If pip cannot find a wheel for
your platform, stop and determine a suitable source build rather than silently
switching installation methods.

### 6. Install surrogate-training and demo Python dependencies

On the tested Linux/NVIDIA system, PyTorch 2.6.0 installed the CUDA 12.4 wheel:

```bash
python -m pip install "torch==2.6.0"
python -m pip install \
  "mlflow==3.15.1" "fastmcp==3.4.7" "starlette==1.6.0"
```

GPU execution also requires a compatible NVIDIA driver and access to a GPU.
A CPU-only machine or a different OS needs its corresponding PyTorch wheel;
the CUDA dependency set above is not a portable requirement for every computer.

### 7. Install Node.js and notebook dependencies

```bash
conda install --channel conda-forge nodejs
conda install --channel conda-forge jupyter ipykernel ipywidgets ipympl
conda install --channel conda-forge \
  "importlib-metadata>=3.7,<10,!=4.7.0"
python -m pip check
python -c "import mlflow, jupyter, ipykernel, ipywidgets, ipympl; print('Imports OK')"
node --version
npm --version
```

The notebook installation initially selected `importlib-metadata 10.0.0`,
which conflicts with MLflow Skinny 3.15.1. The constraint above selected
`9.1.0` and restored a clean `pip check`. Preserve this constraint when updating
the environment, and run `python -m pip check` after Conda or pip changes.
Node.js `26.13.0` and npm `11.20.0` were available in the recorded environment.

Optional Jupyter kernel registration (not required for terminal workflows):

```bash
python -m ipykernel install --user --name ife --display-name "IFE"
```

On [NERSC Jupyter](https://jupyter.nersc.gov/), select the `IFE` kernel after
registration. Long training and resource-intensive work should run in an
appropriate Slurm compute allocation.

### Environment checks performed

- `python -m pip check`: no broken requirements after the metadata constraint.
- Native `bpls` and Python ADIOS2: both read an existing RHINO ACA archive;
  Python reported 1,920 variables for the specific archive used in validation.
- `hpc_campaign index --help`: the source-installed index CLI was available.
- openPMD 0.17.0: ADIOS2 backend enabled, and a temporary BP5 write/read round
  trip passed. The single-iteration smoke test emitted a group-based encoding
  performance warning; workflow iteration encoding still needs review.
- PyTorch `2.6.0+cu124`: a CUDA tensor computation passed on an NVIDIA
  A100-PCIE-40GB. GPU detection alone was not used as the computation check.
- MLflow, FastMCP, Starlette, and notebook libraries: imports passed.
- `tar`, `rsync`, `sqlite3`, CMake, Ninja, and GNU compilers: executable paths checked.

To repeat ACA checks, select an archive accessible to your account. Dataset
paths are user-specific and are not installed with this repository:

```bash
ACA_PATH=/absolute/path/to/existing.aca
bpls -a "$ACA_PATH"
python - "$ACA_PATH" <<'PY'
import sys
import adios2
reader = adios2.FileReader(sys.argv[1])
print("ACA variables:", len(reader.available_variables()))
reader.close()
PY
```

### Recorded versions and remaining validation

The scientific stack checked in this environment included NumPy 2.4.6,
SciPy 1.17.1, pandas 2.3.3, matplotlib 3.11.2, openpyxl 3.1.5, seaborn 0.13.2,
scikit-learn 1.9.1, lmfit 1.3.4, h5py 3.16.0, PyYAML 6.0.3, and tqdm 4.70.1.
These are observed versions, not a cross-platform lockfile. Conda's unpinned
scientific dependencies can resolve differently on another date or platform.

The complete raw-data -> openPMD -> campaign -> feature-table workflow has
not yet been validated in the new IFE environment. Workflow revisions and
validation are the next phase, separate from RHINO packaging/release tests.
Node/npm are installed, but frontend dependencies and the frontend build are
also pending. When starting that phase, run these from the repository root:

```bash
npm --prefix RHINO/demo/surrogate/react_flow_viz ci
npm --prefix RHINO/demo/surrogate/react_flow_viz run build
```

## Data Products

The workflow produces several kinds of data and model artifacts:

- `.bp5`: standardized openPMD/ADIOS2 simulation datasets
- `.tar`, `.sha256`, and `.tar.idx`: verified, indexed archival replicas
- `.aca`: campaign archives
- `.acx`: searchable campaign indexes
- `.csv` or `.parquet`: ML-ready feature tables
- `.pt`: trained PyTorch model artifacts

Raw simulation data and large generated artifacts should generally be stored in
the appropriate project data location rather than committed to Git.

