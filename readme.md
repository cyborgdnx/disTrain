# DisTrain: Distributed Training for Genomic Deep Learning

![Python](https://img.shields.io/badge/python-3.11-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![PyTorch Lightning](https://img.shields.io/badge/PyTorch_Lightning-2.0+-792EE5?logo=pytorchlightning&logoColor=white)
![CUDA](https://img.shields.io/badge/CUDA-11.8+-76B900?logo=nvidia&logoColor=white)
![Documentation](https://readthedocs.org/projects/distrain/badge/?version=latest)
![Status](https://img.shields.io/badge/status-active_development-orange)

DisTrain is a modular, configuration-driven distributed training framework for genomic sequence-to-function (S2F) modelling. Built on PyTorch Lightning and Hydra, it integrates genomic data processing, distributed model training, hyperparameter optimisation and cross-validation into a unified computational framework.

DisTrain is designed to allow researchers to focus on model architecture and biological questions without having to implement the underlying training infrastructure.

## Key features

- **Distributed training** — Single-GPU and multi-GPU training within a single computational node.
- **Genomic data processing** — Native support for sharded HDF5 datasets and automatic one-hot encoding of DNA sequences.
- **Model flexibility** — Integration of custom PyTorch model architectures.
- **Hyperparameter optimisation** — Automated hyperparameter search using Optuna.
- **Cross-validation** — Integrated n-fold cross-validation for robust model selection.
- **Independent test evaluation** — Separation of held-out test data from training and hyperparameter selection.
- **Configuration-driven experiments** — Centralised experiment management through Hydra configurations and command-line overrides.
- **Checkpoint management** — Resume interrupted experiments and manage training checkpoints.
- **Reproducible environments** — Dependency management using uv and support for Docker containers.

## Training workflow

DisTrain integrates the different stages of model development into a unified training pipeline:

1. Genomic data loading and sequence encoding.
2. Dataset partitioning and test-set isolation.
3. Cross-validation and hyperparameter optimisation.
4. Model training and validation.
5. Independent test-set evaluation.

During hyperparameter optimisation, each Optuna trial is evaluated using the mean validation correlation across all cross-validation folds. Independent test shards are excluded from the optimisation process to prevent data leakage.

Hyperparameter optimisation can also be performed on a subset of the available training shards to reduce computational overhead.

![DisTrain cross-validation workflow](assets/cv.png)

## Documentation

The complete documentation is available at:

**[distrain.readthedocs.io](https://distrain.readthedocs.io/)**

The documentation covers:

- Installation and environment setup
- Supported genomic data formats
- Model integration and custom architectures
- Configuration management
- Distributed training
- Cross-validation and hyperparameter optimisation
- Checkpoint management
- Docker and HPC environments

## Development status

> [!NOTE]
> DisTrain is currently under active development. The source code is maintained in a private development repository and will be released incrementally.
>
> The public documentation provides an overview of the framework, its capabilities and intended usage ahead of the initial software release.

## Technology stack

| Technology | Purpose |
| --- | --- |
| PyTorch | Deep learning and model development |
| PyTorch Lightning | Distributed training and orchestration |
| Hydra | Configuration management |
| Optuna | Hyperparameter optimisation |
| HDF5 | Genomic data storage |
| uv | Dependency and environment management |
| Docker | Containerised execution |

## Contributing

External code contributions are not currently open while the framework is under active development.

Feedback, suggestions and discussions regarding the framework are welcome through [GitHub Issues](https://github.com/cyborgdnx/disTrain/issues).

## Acknowledgements

DisTrain builds upon the open-source scientific computing and machine learning ecosystem, particularly PyTorch, PyTorch Lightning, Hydra and Optuna.