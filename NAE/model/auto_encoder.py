from collections import OrderedDict

import torch.nn
from torch import nn
from torch.nn import Module
from inspect import isclass
from NAE.base import Model_HParams
from NAE.model.utils import make_dense

def get_module(name):
    """ Get a nn.Module in a case-insensitive way """
    modules = torch.nn.__dict__
    modules = {
        key.lower(): value for key, value in modules.items()
        if isclass(value) and issubclass(value, torch.nn.Module)
    }

    return modules[name.lower()]

class FullyConnectedNetworkHParams(Model_HParams):
    layer_spec: list
    skip_connection: bool = False
    detached_latent: bool = False
    id_init: bool = False
    activation: str = 'silu'
    final_layer_activation: bool | str = False

    def __init__(self, **hparams):
        # Compatibility with old checkpoints
        if "latent_layer_spec" in hparams:
            assert len(hparams["latent_layer_spec"]) == 0
            del hparams["latent_layer_spec"]
        super().__init__(**hparams)


class SkipConnection(Module):
    def __init__(self, inner: Module, id_init=False):
        super().__init__()
        self.inner = inner
        if id_init:
            self.scale = torch.nn.Parameter(torch.zeros(1))
        else:
            self.scale = None

    def forward(self, x, **kwargs):
        out = self.inner(x, **kwargs)
        if self.scale is not None:
            out = out * self.scale
        return x[..., :out.shape[-1]] + out


class FullyConnectedNetwork(nn.Module):
    hparams: FullyConnectedNetworkHParams

    def __init__(self, hparams: dict | FullyConnectedNetworkHParams):
        if not isinstance(hparams, FullyConnectedNetworkHParams):
            hparams = FullyConnectedNetworkHParams(**hparams)

        super().__init__()
        self.hparams = hparams
        self.model = self.build_model()
        if self.hparams.final_layer_activation:
            print('Creating a sigmoid layer')
            self.final_act = get_module(self.hparams.final_layer_activation)()

        if self.hparams.latent_dim != self.hparams.data_dim and self.hparams.skip_connection:
            raise ValueError("Can only have skip connection if data_dim = latent_dim")

    def encode(self, x, c=None):
        if c is None:
            x = self.model.encoder(x)
        else:
            x = self.model.encoder(torch.cat([x, c], -1))
        if self.hparams.final_layer_activation:
            x = self.final_act(x)
        return x

    def decode(self, z, c=None):
        if c is None:
            return self.model.decoder(z)
        return self.model.decoder(torch.cat([z, c], -1))

    def build_model(self) -> nn.Module:
        data_dim = self.hparams.data_dim
        cond_dim = self.hparams.cond_dim

        # Nonlinear projection
        widths = [
            data_dim,
            *self.hparams.layer_spec,
            self.hparams.latent_dim
        ]
        encoder = make_dense([
            widths[0] + cond_dim,
            *widths[1:]
        ], self.hparams.activation)
        decoder = make_dense([
            widths[-1] + cond_dim,
            *widths[-2::-1]
        ], self.hparams.activation)

        modules = OrderedDict(
            encoder=encoder,
            decoder=decoder
        )
        # Apply skip connections
        if self.hparams.skip_connection:
            new_modules = OrderedDict()
            for key, value in modules.items():
                new_modules[key] = SkipConnection(value,id_init=self.hparams.get('id_init',False))
            modules = new_modules
        return torch.nn.Sequential(modules)
