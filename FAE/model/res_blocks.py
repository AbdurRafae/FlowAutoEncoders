from collections import OrderedDict
from math import prod

import torch
import torch.nn as nn

from FAE.model.auto_encoder import SkipConnection
from FAE.model.utils import guess_image_shape, wrap_batch_norm2d
from FAE.base import Model_HParams

def make_layer(layer_spec, tmp):
    

    layers = []
    for layer in layer_spec:
        in_dim = tmp.shape[1]
        if layer["type"] == "conv":
            _layer = nn.Conv2d(
                    in_dim,
                    layer["out"],
                    kernel_size=layer["k"],
                    stride=layer["s"],
                    padding=layer["p"]
                )
            
        elif layer["type"] == "convt":
            _layer = nn.ConvTranspose2d(
                    in_dim,
                    layer["out"],
                    kernel_size=layer["k"],
                    stride=layer["s"],
                    padding=layer["p"],
                    output_padding=layer["op"],
                )
        elif layer["type"] == "res":
            _layer = ResBlock(in_dim, layer['activation'])
        elif layer['type'] == 'act':
            _layer = get_activation(layer['activation'])
        elif layer['type'] == 'batch_norm':
            _layer = nn.BatchNorm2d(in_dim)
        elif layer['type'] == 'instance_norm':
            _layer = nn.InstanceNorm2d(in_dim)
        else:
            raise ValueError(f"Improper layer type found {layer['type']}")
        
        if layer['type'] in ['conv', 'convt', 'res']:
            tmp = _layer(tmp)
        layers.append(_layer)
        

    return nn.Sequential(*layers), tmp


class ConvResNetHParams(Model_HParams):

    encoder_spec: list = []
    decoder_spec: list = []

    activation: str = "relu"

    skip_connection: bool = False
    batch_norm: bool | str = False
    instance_norm: bool = False

    last_output_activation: str = "sigmoid"

    ch_factor: int = 1

    def __init__(self, **hparams):
        super().__init__(**hparams)


def get_activation(name):
    if name == "relu":
        return nn.ReLU()
    if name == "silu":
        return nn.SiLU()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(name)


class ResBlock(nn.Module):

    def __init__(self, channels, activation="relu"):
        super().__init__()

        act = get_activation(activation)

        self.net = nn.Sequential(
            act,
            nn.Conv2d(channels, 32, 3, 1, 1),
            act,
            nn.Conv2d(32, channels, 1, 1)
        )

    def forward(self, x):
        return x + self.net(x)


class ConvResNet(nn.Module):

    hparams: ConvResNetHParams

    def __init__(self, hparams: dict | ConvResNetHParams):

        if not isinstance(hparams, ConvResNetHParams):
            hparams = ConvResNetHParams(**hparams)

        super().__init__()

        self.hparams = hparams
        self.model = self.build_model()

    def cat_x_c(self, x, c):
        # Reshape as image, and concatenate conditioning as channel dimensions
        has_batch_dimension = len(x.shape) > 1
        if not has_batch_dimension:
            x = x[None, :]
            c = c[None, :]
        batch_size = x.shape[0]
        input_shape = guess_image_shape(self.hparams.data_dim)
        x_img = x.reshape(batch_size, *input_shape)
        c_img = c[:, :, None, None] * torch.ones(batch_size, self.hparams.cond_dim, *input_shape[1:], device=c.device)
        out = torch.cat([x_img, c_img], -3).reshape(batch_size, -1)
        if not has_batch_dimension:
            out = out[0]
        return out

    def encode(self, x, c):
        return self.model.encoder(self.cat_x_c(x, c))

    def decode(self, z, c):
        return self.model.decoder(torch.cat([z, c], -1))

    def build_model(self):

        input_dim = self.hparams.data_dim
        cond_dim = self.hparams.cond_dim
        input_shape = guess_image_shape(input_dim)

        encoder = nn.Sequential(
            nn.Unflatten(-1, (input_shape[0] + cond_dim, *input_shape[1:]))
        )

        tmp = encoder(
            self.cat_x_c(
                torch.randn(1, input_dim),
                torch.randn(1, cond_dim)
            )
        )

        n_channels = input_shape[0] + cond_dim
        
        for i, layer_spec in enumerate(self.hparams.encoder_spec):
            layer, tmp = make_layer(layer_spec, tmp=tmp)
            encoder.append(layer)  

            if tmp.nelement() < self.hparams.latent_dim:
                raise ValueError(
                    f"Encoder layer {i} reduces dimension "
                    f"to {tmp.nelement()} which is smaller "
                    f"than latent_dim {self.hparams.latent_dim}"
                )

        encoder.append(nn.Flatten(-3, -1))

        out_dim = tmp.nelement()

        linear = nn.Linear(out_dim, self.hparams.latent_dim)

        encoder.append(linear)
        
        decoder = nn.Sequential()

        for i, layer_spec in enumerate(self.hparams.decoder_spec):
            if i==0:
                latent_channels = layer_spec[0]["out"]
                latent_size = layer_spec[0]['size']

                if isinstance(latent_size, int):
                    latent_size = (latent_size, latent_size)

                n_channels = latent_channels + cond_dim

                linear = nn.Linear(
                    self.hparams.latent_dim + cond_dim,
                    n_channels * prod(latent_size)
                )

                decoder.append(linear)

                decoder.append(
                    nn.Unflatten(-1, (n_channels, *latent_size))
                )

                tmp = decoder(
                    torch.randn(1, self.hparams.latent_dim + cond_dim)
                )
            else:
                layer, tmp = make_layer(layer_spec, tmp=tmp)
                decoder.append(layer)  


        out_shape = tmp.shape[1:]

        if out_shape != input_shape:
            raise ValueError(
                f"Decoder produces {out_shape}, "
                f"expected {input_shape}"
            )

        decoder.append(nn.Flatten(-3, -1))

        modules = OrderedDict(
            encoder=encoder,
            decoder=decoder
        )

        if self.hparams.skip_connection:

            new_modules = OrderedDict()

            for key, value in modules.items():
                new_modules[key] = SkipConnection(value)

            modules = new_modules

        return nn.Sequential(modules)