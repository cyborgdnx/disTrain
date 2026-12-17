# Quickstart
DisTrain is an installable package, so after installing (see above) you can simply call it. Run the commands below with the `.venv` environment activated, or prefix them with `uv run --extra gpu`.

To call distrain and train (and hyperparameter tuning) it on your data using EvaReg models use the following command:

```
distrain train --tune data.location="<your-data-location>" training.gpus=1
```

If you want to use your own model, you can use the following:

```
distrain train --tune data.location="./data" training.gpus=1 --model-file "./other_models/humpy.py" --model-class "Humpy"
```

!!! note
    We have used Hydra in our package, which means that all the configuration files are internally connected to each other and that makes the training/tuning quite easy