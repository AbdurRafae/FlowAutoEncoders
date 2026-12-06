# Flow AutoEncoders

Official `PyTorch` implementation of **Flow AutoEncoders** — normalizing flows with approximate inverses, parameterized as separate encoder and decoder networks, covering both full-dimensional ($d=D$) and bottleneck ($d<D$) settings.

This repository implements **Normalizing Autoencoders (NAEs)**. The accompanying paper ([link](abdurrafae.github.io/AAAI_2027/NAE.pdf)) shows that the surrogate losses used by existing flow autoencoders are suboptimal: both the encoder and decoder surrogates must be optimized in alignment with the reconstruction loss. NAE addresses this with a conditional loss that aligns the surrogate-loss gradient with that of the reconstruction loss.

**Paper, authors, and BibTeX will be added upon publication.**


**Acknowledgement**
The code in this repository is adapted from the official implementation of FFF ([Free-form flows: Make Any Architecture a Normalizing Flow](http://arxiv.org/abs/2310.16624)) and FIF ([Learning Distributions on Manifolds with Free-form Flows](https://arxiv.org/abs/2312.09852)), available at [https://github.com/vislearn/FFF](https://github.com/vislearn/FFF). We acknowledge the original authors for making their code publicly available.

## Installation

To run our experiments, install the dependencies first:

```bash
pip install -r requirements.txt
```

If you want to import our loss into your project, install our package using `pip`:

```bash
pip install .
```
In the last line, use `pip install -e .` if you want to edit our code.

Then you can import the package via

```python
import NAE
```


## Basic usage

### Train your own Normalizing Autoencoder 

See [tutorial.ipynb](tutorial.ipynb) for an example on how to learn a NAE for toy data.

### Reproduce our experiments

All training configurations from our papers can be found in the `configs/` directories.

The training framework is built on [lightning-trainable](https://github.com/LarsKue/lightning-trainable), a configuration wrapper around [PyTorch Lightning](https://lightning.ai/pytorch-lightning). There is no `main.py`, but you can train models via the `lightning_trainable.launcher.fit` module.
For example, to train the Boltzmann generator on DW4:
```bash
python -m lightning_trainable.launcher.fit configs/full_dim/dw4.yaml --name '{data_set[name]}'
```

This will create a new directory `lightning_logs/dw4/`. You can monitor the run via `tensorboard`:
```bash
tensorboard --logdir lightning_logs
```

When training has finished, you can import the model via
```python
import NAE

model = NAE.NAE.load_from_checkpoint(
    'lightning_logs/dw4/version_0/checkpoints/last.ckpt'
)
```

If you want to overwrite the default parameters, you can add `key=value`-pairs after the config file:
```bash
python -m lightning_trainable.launcher.fit configs/full_dim/dw4.yaml batch_size=128 loss_weights.noisy_reconstruction=20 --name '{data_set[name]}'
```

Some experiments require 2-stage training, once the first training is done, you can continue by adding the 2nd config file to overwrite the parameters:
```bash
python -m lightning_trainable.launcher.fit --continue-from lightning_logs/lj55/version_0/checkpoints/last.ckpt configs/full_dim/lj55.yaml configs/full_dim/lj55_continued.yaml --name '{data_set[name]}'
```

To train using the original Free-form Flow (FFF) or Free-form Injective Flow (FIF) loss (i.e., the encoder surrogate only), change the `surrogate_version` parameter from `'cond'` to `'enc'` in your configuration file. For example:

```yaml
surrogate_version: 'enc'   # Use encoder surrogate loss (FFF/FIF)
```

Alternatively, you can override this at the command line:

```bash
python -m lightning_trainable.launcher.fit configs/NAE/dw4.yaml surrogate_version=enc
```

This will disable the Conditional loss and fall back to the encoder-only surrogate loss used in the original FFF/FIF papers.

#### Known issues

Training with $E(n)$-GNNs is sometimes unstable. This is usually caught with an assertion in a later step and training is stopped.
In almost all cases, training can be stably resumed from the last epoch checkpoint by passing the `--continue-from [CHECKPOINT]` flag to the training, such as:
```bash
python -m lightning_trainable.launcher.fit --continue-from lightning_logs/dw4/version_0/checkpoints/last.ckpt configs/full_dim/dw4.yaml --name '{data_set[name]}' 
```
This reloads the entire training state (model state, optim state, epoch, etc.) from the checkpoint and continues training from there.
