# Welcome to DisTrain

**A configuration-driven distributed training framework for genomic sequence-to-function modelling.**

DisTrain is a distributed deep learning framework designed for training, optimising and evaluating sequence-to-function (S2F) models on genomic data. Built on PyTorch, PyTorch Lightning and Hydra, DisTrain provides a unified and configurable environment for developing genomic deep learning models.

The framework simplifies the process of model training by integrating genomic data processing, distributed computation, cross-validation, hyperparameter optimisation and model evaluation into a single pipeline.

## Motivation

Deep learning has become an increasingly important tool for understanding the relationship between genomic sequences and their biological functions. However, training these models often requires substantial computational resources, extensive hyperparameter optimisation and careful experimental design.

Managing these processes independently can introduce unnecessary complexity and make experiments difficult to reproduce.

DisTrain addresses these challenges by providing a modular and configuration-driven training framework, allowing researchers to focus on model development and biological questions rather than the underlying training infrastructure.

## Key features

- **Distributed training:** Train models across single or multiple GPUs within a single computational node using PyTorch Lightning.
- **Genomic data processing:** Native support for sharded HDF5 datasets and automatic one-hot encoding of DNA sequences.
- **Model flexibility:** Integrate custom PyTorch architectures without modifying the core training engine.
- **Hyperparameter optimisation:** Automated hyperparameter search powered by Optuna.
- **Cross-validation:** Integrated n-fold cross-validation for model selection and performance assessment.
- **Independent test evaluation:** Held-out test datasets remain separate from training and hyperparameter optimisation.
- **Configuration-driven experiments:** Manage training parameters, model architectures, data processing and optimisation through Hydra configurations.
- **Checkpoint management:** Resume interrupted training runs and manage model checkpoints.
- **Reproducibility:** Version-controlled configurations and dependency management through uv.
- **Containerisation:** Docker support for consistent computational environments.

## How DisTrain works

DisTrain brings together the different stages of genomic deep learning into a unified workflow:

1. Genomic data loading and sequence encoding.
2. Dataset partitioning and cross-validation.
3. Hyperparameter optimisation.
4. Model training and validation.
5. Independent test-set evaluation.

Each stage is controlled through configuration files, enabling users to modify experimental settings without changing the underlying training implementation.

## Who is DisTrain for?

DisTrain is designed for researchers and developers working in:

- Computational biology
- Computational genomics
- Bioinformatics
- Regulatory genomics
- Deep learning for biological sequences
- Sequence-to-function modelling

The modular architecture makes it suitable for experimenting with different neural network architectures, genomic datasets and training strategies.

## Built with

DisTrain integrates established tools from the scientific computing and machine learning ecosystem:

| Technology | Purpose |
| --- | --- |
| PyTorch | Deep learning and model development |
| PyTorch Lightning | Training orchestration and distributed computation |
| Hydra | Configuration management |
| Optuna | Hyperparameter optimisation |
| HDF5 | Genomic data storage |
| uv | Dependency and environment management |
| Docker | Containerised execution |

## Development status

DisTrain is currently under active development. This documentation provides an overview of the framework, its architecture, capabilities and intended usage.

The source code is currently maintained privately and will be made publicly available in stages as development progresses.

Visit the [GitHub repository](https://github.com/cyborgdnx/disTrain) for project updates and future releases.

## Getting started

Explore the documentation to learn more about DisTrain, its configuration system, supported data formats and model training workflows.