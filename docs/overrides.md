For your training, you can easily override the current set parameters on `disTrain`. Consider the following examples:

Suppose, you want to change the total number of GPUs on the config file to match your hardware specification. You could use the following:

## Config overrides
```
training.gpus=1
```

Or, if you want to change the number of epochs you want the model to train then you could use the following:

```
training.n_epochs=50
```

## Model overrides
If you want to use your own model, you can use the following:

```
distrain train --tune data.location="./data" training.gpus=1 --model-file "./other_models/humpy.py" --model-class "Humpy"
```