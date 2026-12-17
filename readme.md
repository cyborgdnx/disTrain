# DisTrain: A distributed training system
![Python Version](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/pytorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![PyTorch Lightning](https://img.shields.io/badge/pytorch%20lightning-2.0+-792EE5?logo=pytorchlightning&logoColor=white)
![CUDA](https://img.shields.io/badge/cuda-11.8+-76B900?logo=nvidia&logoColor=white)
![Ubuntu](https://img.shields.io/badge/Ubuntu-22.04-E95420?logo=ubuntu&logoColor=white)

DisTrain is a distributed training system for sequence-to-function (S2F) models on genomic data, built on PyTorch Lightning and driven by Hydra configs. It reads sharded h5 files containing sequence and counts values, one-hot encodes the bases (A, C, G, T), and trains on one or several GPUs within a single node. A single command launches an Optuna search over multiple parameters, with each trial scored by the mean correlation across all n cross-validation folds. Your test shards are separated out before tuning begins, so they never touch training or hyperparameter selection, and the tuning step can run on a subset of shards to save time. 

You can use your own architecture as long as it subclasses `nn.Module`. Training behaviour such as epochs, warmup, early stopping, gradient clipping, and loss function is controlled from config.yaml or overridden inline, for example training.n_epochs=50. The environment is managed with uv and pinned in `uv.lock` (CPU and CUDA 12.1 GPU setups), and Docker images are available for CUDA 11.8 and 12.1.


## Table of contents
- [Installation](#installation)
- [Modules](#modules)
  - [Data section](#data-section)
    - [datamodule](#datamodule-generalised-data-loader)
    - [genomeloader](#genomeloader-parsing-and-encoding-genomic-sequences)
  - [Model section](#model-section)
    - [Adding new models](#adding-new-models)
  - [Core Engine section](#core-engine-section)
- [Configuration](#configuration)
  - [config.yaml](#configyaml-file)
    - [Data configuration](#data-configuration)
    - [Training configuration](#training-configuration)
    - [Optimization and Tuning](#optimization-and-tuning) 
      - [Learning-rate scheduling](#learning-rate-scheduling)
  - [Hyperparameters](#hyperparamsyaml-file)
- [Running the pipeline](#running-the-pipeline)
- [Checkpoints and resuming](#checkpoints-and-resuming)
- [Overriding configurrations](#overriding-configurations)
- [Docker container](#docker-containers)
- [Tuning principle](#tuning-principle)
- [Acknowledgements](#acknowledgements)

## Installation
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

> [!WARNING]
>
> `uv run` re-checks the environment against `uv.lock` before running anything. If you leave out `--extra`, uv replaces your chosen PyTorch with the default PyPI build, which on Linux is a 2.5 GB CUDA download. To avoid this, activate `.venv` and call `distrain` directly, or always pass the same `--extra`. You can also set `UV_NO_SYNC=1` so that `uv run` never changes the environment.

> [!NOTE]
>
> On HPC clusters (for example SGE with `qsub`), job scripts don't always see the PATH from your login shell. Activate the environment inside the job script with `source /path/to/disTrain/.venv/bin/activate` and then call `distrain`. You only need uv itself (`~/.local/bin/uv`) to install or update the environment, not to run training.

## Modules
The entire database has three main sections of modules that work together to form the complete pipeline.
### Data section
#### `datamodule`: data loader
The `datamodule` section acts as the dataloader for model training. However, in this implementation, the module has been defined to process text data in h5 formats. The section will create `train_dataloader`, `val_dataloder` and `test_dataloader`, that are to be used during training, validation and test, respectively.

#### `genomeloader`: parsing and encoding genomic sequences
The `genomeloader` section has been designed specifically to parse the h5 files and conver the bases the sequences into their one-hot encoded form. The following one-hot encoded method is being used:

| A | C | G | T |
| - | - | - | - |
| 1 | 0 | 0 | 0 |
| 0 | 1 | 0 | 0 |
| 0 | 0 | 1 | 0 |
| 0 | 0 | 0 | 1 |

#### Input file format
Each shard is one h5 file named `<anything>_<chunkID>.h5` (for example `genome_7.h5`). DisTrain matches files to chunks using the part after the last `_`. Every file needs two datasets of the same length:

| Dataset (default name) | Contents |
| - | - |
| `sequence` | One DNA sequence per record, stored as bytes (for example `b"ACGT..."`). Letters other than A, C, G and T (such as `N`) are encoded as all zeros. Sequences are padded with `N` or truncated to `data.sequence_len`. |
| `cDNA_count` | One regression target per sequence (for example a count, or a log2 RNA/DNA ratio) |

If your files use other names, set them in the `datatype` section of `config.yaml` or on the command line. You don't need to rewrite the files:

```
datatype:
  name: "genome"
  params:
    bp_len: ${data.sequence_len}
    seq_key: "sequence"       # h5 dataset holding the DNA sequences
    target_key: "cDNA_count"  # h5 dataset holding the regression target
```

```bash
distrain train data.location=./data datatype.params.target_key=Dev_log2_enrichment
```

DisTrain checks every file when the dataset is built. If a file is missing either dataset, or the two have different lengths, it stops before training and the error lists the datasets the file does contain. Changing `seq_key` or `target_key` to a non-default value counts as a different run, so a checkpoint trained on another target is never resumed.

### Model section
DisTrain comes with EvaReg model built-in. If you don't provide your own model definition then `disTrain` will use the EvaReg models to train on your data.

#### Adding new models
New models can be defined in a `class`. DisTrain has been designed in such a way that it will look for the class where the model has been defined. It will check if your `model-class` is a sub-class of `nn.Module`. If the check passes, then it will automatically use the model for training.


### Core Engine section
This contains the core training engine that will be used for training the model. The engine inherits `pl.LighningModule`, which means that some of the training, validation and testing functions are already defined and have to be updated for our specific task. The core engine class has functions for `train_step`, `validation_step` and `test_step`. 

Both validation (`val_corr`) and test (`test_corr`) report one Spearman correlation computed over the whole validation or test set, with predictions gathered from every GPU. The steps only collect predictions; the correlation is computed once at the end of the epoch.

> [!NOTE]
> Earlier versions computed `test_corr` per batch and averaged the batch values. That number depends on the batch size and is not a Spearman correlation of the test set, so test scores from runs before this fix are not comparable with new ones. `val_corr` (and therefore tuning) was already computed correctly.


## Configuration
For training the model, you will only need to make changes to the `configs` folder and set the hyperparamters or data according to your task. Although, this codebase is designed for multi-GPU training, this can be easily reused for a single-GPU training
### `config.yaml` file
This is the main configuration file that controls the flow of model training. 

#### Data configuration

```
data:
  location: "./data"
  total_chunks: 29
  sequence_len: 600
  batch_size: 64
  num_workers: 1
  num_folds: 3
  current_fold: 0  
  test_split: [8, 13]
```
For the data configuration, the pipeline uses the `config.yaml` file. The YAML file has all the necessary info for running the model.
- `location`: Contains the location of the data
- `total_chunks`: How many chromosomes/shards are there on the dataset
- `sequence_len`: Length of sequences to be used for model training
- `batch_size`: Batch size to be used for model training
- `num_workers`: Number of workers to be used during data loading
- `num_folds`: Used for $n$-fold cross-validation training
- `current_fold`: On which fold the model is currently running
- `test_split`: Which shards/chromosomes are to be used for model testing

> [!NOTE]
> 
>The values in the data section is specifically used during model training. The values related to batch size, folds constantly change during n-fold cross-validation for hyperparameter search. DisTrain accesses these values and selects values based on optuna search and replaces these values with the current set of values found during hyperparameter search

#### Training configuration
```
training:
  gpus: 6
  nodes: 1
  n_epochs: 30
  warmup_epochs: 5
  use_amp: true
  early_stop_patience: 3
  grad_clip: 0.5
  criterion: 'MSELoss'
  resume: "auto"
```
For accessing the parameters related to model training, the pipeline uses the `config.yaml` file. It has the following necessary parameters:
- `gpus`: Total number of GPUs you have to train your model
- `nodes`: How many nodes are there in your machine. This system works best for a single node, multi-GPU configuration
- `n_epochs`: How many epochs should the model be trained
- `warmup_epochs`: How many epochs the learning rate takes to rise linearly from `optim.min_lr` to `optim.max_lr` (used by the warmup schedulers, see [Learning-rate scheduling](#learning-rate-scheduling)). Must be smaller than `n_epochs`; `0` means no warmup
- `use_amp`: To use automatic mixed precision (Note: Currently, this has not been used in any of our model trainings)
- `early_stop_patience`: How many epochs should the pipeline wait till it stop the training knowing that the model performance isn't improving (depending on validation loss)
- `grad_clip`: Gradients have been clipped to ensure stable model training
- `criterion`: Loss function to be used for model training
- `resume`: What to do when a checkpoint directory from an earlier run already exists: `auto` (default), `never` or `force`. See [Checkpoints and resuming](#checkpoints-and-resuming)

#### Optimization and Tuning

```
optim:
  min_lr: 1e-5
  max_lr: 1e-2
  decay: 1e-7
  optimizer: 'Adam'
  scheduler:
    name: "warmup_cosine"
    torch_class: null
    params: {}
    interval: "epoch"
    monitor: "val_loss"

tuning:
  n_trials: 30
  n_tuning_chunks: 10
  db_url: "sqlite:///optuna_study.db"
  cleanup_tuning_checkpoints: false
```
For optimization and tuning the models, the following parameters are used:
- `min_lr`: The minimum LR to start the model training (helpful for schedulers)
- `max_lr`: The maximum LR for the model to reach (values will be multiplied in steps to reach this LR)
- `decay`: The decay rate that should be put on the optimizer
- `optimizer`: The optimizer that should be used during the process. We have mainly used the optimizers already present within the definition of PyTorch library. However, custom optimizers could be built and integrated with this system
- `scheduler`: Which learning-rate schedule to use. See [Learning-rate scheduling](#learning-rate-scheduling) below

- `n_trials`: Total number of trials that Optuna should run to find the hyperparamters optimal for training
- `n_tuning_chunks`: If you want to use a sub-section of the data to do hyperaparamter tuning
- `db_url`: To which database should Optuna save its findings
- `cleanup_tuning_checkpoints`: Should all tuning related files be removed after completing the tuning process?

#### Learning-rate scheduling

`optim.scheduler.name` selects the learning-rate schedule. The scheduler is stepped once per epoch unless stated otherwise.

| `name` | What it does | Starting LR |
|---|---|---|
| `warmup_cosine` (default) | DisTrain's own scheduler (`src/training/schedulers.py`). The LR rises linearly from `min_lr` to `max_lr` over `training.warmup_epochs`, then follows a cosine curve from `max_lr` down towards 0 over the remaining epochs. | `min_lr` |
| `torch_warmup_cosine` | The same schedule built only from PyTorch's own schedulers: `SequentialLR(LinearLR, CosineAnnealingLR)`. Use it if you prefer to rely on PyTorch's implementation. | `min_lr` |
| `torch` | Any scheduler class in [`torch.optim.lr_scheduler`](https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate), named by `torch_class` and built with the keyword arguments in `params`. `min_lr` and `warmup_epochs` are not used. | `max_lr` |
| `none` | No scheduler. The LR stays at `max_lr` throughout training. | `max_lr` |

The other keys are only used with `name: torch`:
- `torch_class`: The class name in `torch.optim.lr_scheduler`, for example `StepLR`, `ExponentialLR`, `MultiStepLR`, `CosineAnnealingWarmRestarts`, `OneCycleLR` or `ReduceLROnPlateau`
- `params`: Keyword arguments for that class (everything except the optimizer)
- `interval`: Step the scheduler every `"epoch"` (default) or every training `"step"` (batch). Per-step schedulers such as `OneCycleLR` need `"step"`
- `monitor`: The logged metric that `ReduceLROnPlateau` watches (`val_loss` by default, or `val_corr` with `params.mode: max`)

Examples:
```bash
# PyTorch's own warmup + cosine
distrain train optim.scheduler.name=torch_warmup_cosine data.location=./data

# Halve the LR every 5 epochs, starting from max_lr
distrain train optim.scheduler.name=torch optim.scheduler.torch_class=StepLR \
    +optim.scheduler.params.step_size=5 +optim.scheduler.params.gamma=0.5 data.location=./data

# Reduce the LR when validation loss stops improving
distrain train optim.scheduler.name=torch optim.scheduler.torch_class=ReduceLROnPlateau \
    +optim.scheduler.params.patience=2 data.location=./data

# Constant LR
distrain train optim.scheduler.name=none data.location=./data
```
Keys inside `params` don't exist in the default config, so they need a leading `+` on the command line. You can also set them directly in `config.yaml`. A wrong scheduler name, an unknown `torch_class`, a bad argument in `params`, or `warmup_epochs >= n_epochs` stops the run straight away with an error that says which setting to fix.

> [!NOTE]
> Before this option existed, DisTrain's warmup scheduler had a bug: right after warmup the LR fell from `max_lr` back to `min_lr`, and the cosine phase then annealed from `min_lr`. With the default config (`min_lr: 1e-5`, `max_lr: 1e-2`) that means most of training ran at about 1e-5. The bug is fixed, so for the same config, runs from earlier versions and runs from this version train differently.

During Optuna tuning, `min_lr` and `max_lr` are sampled for every trial whatever scheduler you choose, but `torch` and `none` only use `max_lr`.

### `hyperparams.yaml` file
This section of the configuration will only be used if you opt for Optuna finetuning. 

```
min_lr: [1e-8, 1e-4]
max_lr: [1e-4, 1e-1]
decay: [1e-8, 1e-2]
batch_sizes: [8, 16, 32, 64, 128]
optimizers: ["Adam", "RMSprop", "SGD", "AdamW"]
```
- `min_lr` gives you a range for the model to start it's base learning from
- `max_lr` gives you a range for the model to select what multiplication factor should be used for the schedulers
- `decay` gives you a range for the Optuna system to set a value during its search
- `batch_sizes` gives you a set of batch sizes that could be used during model training
- `optimizers` gives you a set of optimizers that could be used during model training

## Running the pipeline
DisTrain is an installable package, so after installing (see above) you can simply call it. Run the commands below with the `.venv` environment activated, or prefix them with `uv run --extra gpu`.

To call distrain and train (and hyperparameter tuning) it on your data using EvaReg models use the following command:

```
distrain train --tune data.location="<your-data-location>" training.gpus=1
```

If you want to use your own model, you can use the following:

```
distrain train --tune data.location="./data" training.gpus=1 --model-file "./other_models/humpy.py" --model-class "Humpy"
```

> [!NOTE]
> 
>We have used Hydra in our package, which means that all the configuration files are internally connected to each other and that makes the training/tuning quite easy

## Checkpoints and resuming
Every run saves its checkpoints in the folder you run `distrain` from:
- final training goes to `checkpoints/final_training/`;
- tuning goes to `checkpoints/tuning/trial_<n>/fold_<k>/`.

Each of these folders holds:
- `best_model.ckpt` (or `best-<epoch>-<val_corr>.ckpt` when tuning): the epoch with the highest validation correlation;
- `last.ckpt`: the most recent epoch, overwritten after every epoch. An interrupted run resumes from this file;
- `final_model_weights.ckpt` (final training only): **a copy of the best checkpoint**, i.e. the exact model behind the reported test score. Use this file for predictions. It's a normal Lightning checkpoint (weights under `state_dict`). If you want the weights from the end of training instead, use `last.ckpt`;
- `run_fingerprint.json`.

The fingerprint records every setting that changes what gets trained: the config, the model, and for a model loaded with `--model-file`, the contents of that file. It also records whether the run finished and its best validation correlation.

When you start a run and its folder already exists, `training.resume` decides what happens:

| `training.resume` | Same settings, run was interrupted | Same settings, run had finished | Different settings, or no fingerprint (checkpoints from older DisTrain versions) |
|---|---|---|---|
| `auto` (default) | continues from `last.ckpt` | reuses the result and doesn't train again (with `do_test: true` the test set is evaluated again) | the old folder is renamed to `<folder>.stale-<date-time>` and training starts from scratch |
| `never` | starts from scratch (old folder renamed) | starts from scratch (old folder renamed) | starts from scratch (old folder renamed) |
| `force` | continues from `last.ckpt` | continues from `last.ckpt` | continues from `last.ckpt`, with a warning |

Old folders are only renamed, never deleted, so you can still get them back. The warning lists the settings that changed, for example `config.optim.max_lr`. Settings that only affect *how* a run executes don't stop it from resuming: `data.location`, `data.num_workers`, `training.gpus`, `training.nodes`, `training.strategy` and `do_test`. That means you can move your data or resume on a machine with a different number of GPUs.

The score reported for a run, and used by Optuna, is the validation correlation of the **best** epoch (the epoch saved as the best checkpoint), not the last one. With `do_test: true`, the test set is evaluated on that same best checkpoint.

> [!NOTE]
> In earlier versions, `final_model_weights.ckpt` held the weights from the **last** epoch, which is usually not the model the reported test score came from, and `last.ckpt` could lag several epochs behind. If you saved files from those versions, `best_model.ckpt` in the same folder is the model behind the reported score.

## Docker containers
Altenratively, if you don't want to install from scratch and would rather use a docker container then that could pulled from the following repository: `tanmaydnx/distrain`

You can pull the following images for your jobs:
```
docker pull tanmaydnx/distrain:latest-11.8
```
or 
```
docker pull tanmaydnx/distrain:latest-12.1
```

Choose any of the above docker containers.

> [!NOTE]
> 
> The docker containers have been built using specific CUDA versions. `distrain:latest-11.8` has been compiled in CUDA 11.8 and `distrain:latest-12.1` has been compiled in CUDA 12.1

## Overriding configurations
For your training, you can easily override the current set parameters on `disTrain`. Consider the following examples:

Suppose, you want to change the total number of GPUs on the config file to match your hardware specification. You could use the following:

```
training.gpus=1
```

Or, if you want to change the number of epochs you want the model to train then you could use the following:

```
training.n_epochs=50
```

## Tuning principle
<p align="center">
  <img src="./assets/cv.png" width="500">
</p>

In our tuning pipeline, we have focused on making it less biased as much as possible. One of the key things that we have integrated in our system is doing a $n$-fold cross-validation that makes sure that the model doesn't rely too much on only one section of the data and has generalises over all the data that it has at its disposal. 

The tuning process proceeds as such:
- from the very start of the process, the test dataset is separated out. This ensures that the test data remains out of the training data at every step during its hyperparameter search/tuning and training processes
- With the rest of the data, we split the data into $n$-folds
- For each fold that is left out for validation, the model is trained on a set of parameters. The model is trained for a total $p$ epochs, as set by the user
- The model is then tested on the validation dataset (the fold of dataset that was left out). Then the next fold is chosen as the validation fold data and the training progresses as mentioned above. At each stage, we collect the correlations
- After all the folds have been a part of the validation data exactly once, we take the mean of all the correlations. The mean correlation becomes the metric for the Optuna pipeline to know how well the hyperparameters did for that round of training
- The steps continue till $k$ number of trials


> [!NOTE]
> 
>This increases the tuning/training time a lot. But this also ensures that the model is trained in a bias-free environment. If you want to implement the system into your code then you might want to make sure that you implement some strategies that can make the system faster for your dastaset

## Acknowledgements
We thank the open-source community for their invaluable contributions to science and making knowledge free for all. 
