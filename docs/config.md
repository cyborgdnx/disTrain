For training the model, you will only need to make changes to the `configs` folder and set the hyperparamters or data according to your task. Although, this codebase is designed for multi-GPU training, this can be easily reused for a single-GPU training.

## `config.yaml` file
This is the main configuration file that controls the flow of model training. The configuration YAML file is divided into several sub-sections for the ease of use.

### Data configuration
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

!!! note
    The values in the data section is specifically used during model training. The values related to batch size, folds constantly change during n-fold cross-validation for hyperparameter search. DisTrain accesses these values and selects values based on optuna search and replaces these values with the current set of values found during hyperparameter search

### Datatype configuration
```
datatype:
  name: "genome"
  params:
    bp_len: ${data.sequence_len}
    seq_key: "sequence"       # h5 dataset holding the DNA sequences (bytes)
    target_key: "cDNA_count"  # h5 dataset holding the regression target, one value per sequence
```

The datatype configuration ensures the H5 files that were being put as an input has receives the correct sequence and score keys. During data loading and model training, these keys would be used by disTrain.

### Model configuration
```
model:
  name: 'evareg'
  params:
    num_classes: 1
    in_channels: 4
```

The model configuration ensures that disTrain can access the desired model for the model training. By default, an in-built model `evareg` has been initialised. However, that could easily be overriden. Please check the overrides section for a detailed understanding of [overriding the model specifications](overrides.md).

- `name`: Name of the model
- `params.num_classes`: How many outputs is the model going to have?
- `params.in_channels`: How many input channels the model is going to receive? (Here, it's 4 because it has been explicitly designed for genomic sequences; 4 represents the 4 nucleotides: A, C, G, T)

### Training configuration
```
training:
  gpus: 6
  nodes: 1
  n_epochs: 15
  warmup_epochs: 5
  precision: "32"
  strategy: "ddp_spawn"
  early_stop_patience: 5
  grad_clip: 0.5
  criterion: 'MSELoss'
  resume: "auto"          # auto: resume last.ckpt only if it came from this exact config | never | force
```

For accessing the parameters related to model training, the pipeline uses the `config.yaml` file. It has the following necessary parameters:

- `gpus`: Total number of GPUs you have to train your model
- `nodes`: How many nodes are there in your machine. This system works best for a single node, multi-GPU configuration
- `n_epochs`: How many epochs should the model be trained
- `warmup_epochs`: How many epochs the learning rate takes to rise linearly from `optim.min_lr` to `optim.max_lr` (used by the warmup schedulers, see [Learning-rate scheduling](modules/#learning-rate-scheduling)). Must be smaller than `n_epochs`; `0` means no warmup
- `use_amp`: To use automatic mixed precision (Note: Currently, this has not been used in any of our model trainings)
- `early_stop_patience`: How many epochs should the pipeline wait till it stop the training knowing that the model performance isn't improving (depending on validation loss)
- `grad_clip`: Gradients have been clipped to ensure stable model training
- `criterion`: Loss function to be used for model training
- `resume`: What to do when a checkpoint directory from an earlier run already exists: `auto` (default), `never` or `force`. 


### Optimization and Tuning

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
- `scheduler`: Which learning-rate schedule to use. See [Learning-rate scheduling](modules/#learning-rate-scheduling)

- `n_trials`: Total number of trials that Optuna should run to find the hyperparamters optimal for training
- `n_tuning_chunks`: If you want to use a sub-section of the data to do hyperaparamter tuning
- `db_url`: To which database should Optuna save its findings
- `cleanup_tuning_checkpoints`: Should all tuning related files be removed after completing the tuning process?



## `hyperparams.yaml` file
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