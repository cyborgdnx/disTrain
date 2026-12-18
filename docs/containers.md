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

!!! note
    The docker containers have been built using specific CUDA versions. `distrain:latest-11.8` has been compiled in CUDA 11.8 and `distrain:latest-12.1` has been compiled in CUDA 12.1