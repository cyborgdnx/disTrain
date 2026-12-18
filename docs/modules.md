
he entire database has three main sections of modules that work together to form the complete pipeline.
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

!!! note
    Earlier versions computed `test_corr` per batch and averaged the batch values. That number depends on the batch size and is not a Spearman correlation of the test set, so test scores from runs before this fix are not comparable with new ones. `val_corr` (and therefore tuning) was already computed correctly.


## Learning-rate scheduling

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

!!! note
    Before this option existed, DisTrain's warmup scheduler had a bug: right after warmup the LR fell from `max_lr` back to `min_lr`, and the cosine phase then annealed from `min_lr`. With the default config (`min_lr: 1e-5`, `max_lr: 1e-2`) that means most of training ran at about 1e-5. The bug is fixed, so for the same config, runs from earlier versions and runs from this version train differently.

During Optuna tuning, `min_lr` and `max_lr` are sampled for every trial whatever scheduler you choose, but `torch` and `none` only use `max_lr`.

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

!!! note
    In earlier versions, `final_model_weights.ckpt` held the weights from the **last** epoch, which is usually not the model the reported test score came from, and `last.ckpt` could lag several epochs behind. If you saved files from those versions, `best_model.ckpt` in the same folder is the model behind the reported score.