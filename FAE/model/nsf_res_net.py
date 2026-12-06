#### Code for models taken from https://github.com/bayesiains/nsf

from collections import OrderedDict

import torch.nn
from torch import nn
from torch.nn import functional as F, init
from inspect import isclass

from .auto_encoder import SkipConnection
from FAE.base import Model_HParams
from .utils import wrap_batch_norm1d, make_dense


def get_module(name):
    """ Get a nn.Module in a case-insensitive way """
    modules = torch.nn.__dict__
    modules = {
        key.lower(): value for key, value in modules.items()
        if isclass(value) and issubclass(value, torch.nn.Module)
    }

    return modules[name.lower()]


### Defining self GLU function since derivative for aten::glu_jvp is not implemented
class GLU(nn.Module):
    """
    Gated Linear Unit (GLU) activation function.
    
    GLU splits the input into two equal parts along the last dimension:
    - One part passes through a sigmoid gate
    - The other part passes through (optionally) an activation function
    - Output = activation(part1) * sigmoid(part2)
    
    Args:
        dim (int): dimension along which to split the input (default: -1)
        activation (callable): activation function to apply to the first half 
                              (default: identity)
    """
    def __init__(self, activation=None):
        super(GLU, self).__init__()
        self.activation = activation if activation is not None else lambda x: x
        
    def forward(self, x, dim):
        # Split the input into two equal parts along the specified dimension
        a, b = torch.chunk(x, 2, dim=dim)
        # Apply activation to first part, sigmoid to second part, then multiply
        return self.activation(a) * torch.sigmoid(b)


class ResidualBlock(nn.Module):
    """A general-purpose residual block. Works only with 1-dim inputs."""

    def __init__(self,
                 features,
                 context_features,
                 activation=F.relu,
                 dropout_probability=0.,
                 use_batch_norm=False):
        super().__init__()

        if activation=='relu':
            self.activation = F.relu
        elif activation=='silu':
            self.activation = F.silu
        elif activation=='softplus':
            self.activation = F.softplus
        elif activation=='gelu':
            self.activation = F.gelu
        else:
            raise ValueError("Improper value for activation given")

        self.use_batch_norm = use_batch_norm
        if use_batch_norm:
            self.batch_norm_layers = nn.ModuleList([
                nn.BatchNorm1d(features, eps=1e-3)
                for _ in range(2)
            ])
        if context_features is not None:
            self.context_layer = nn.Linear(context_features, features)
        self.linear_layers = nn.ModuleList([
            nn.Linear(features, features)
            for _ in range(2)
        ])
        self.dropout = nn.Dropout(p=dropout_probability)
        self.glu = GLU()

    def forward(self, inputs, context=None):
        temps = inputs
        if self.use_batch_norm:
            temps = self.batch_norm_layers[0](temps)
        temps = self.activation(temps)
        temps = self.linear_layers[0](temps)
        if self.use_batch_norm:
            temps = self.batch_norm_layers[1](temps)
        temps = self.activation(temps)
        temps = self.dropout(temps)
        temps = self.linear_layers[1](temps)
        if context is not None:
            temps = self.glu(
                torch.cat(
                    (temps, self.context_layer(context)),
                    dim=1
                ),
                dim=1
            )
        return inputs + temps



class ResidualNet(nn.Module):
    """A general-purpose residual network. Works only with 1-dim inputs."""
    def __init__(self,
                 in_features,
                 out_features,
                 hidden_features,
                 context_features=None,
                 num_blocks=2,
                 activation="relu",
                 dropout_probability=0.,
                 use_batch_norm=False):
        super().__init__()
        self.hidden_features = hidden_features
        self.context_features = context_features
        if context_features is not None:
            self.initial_layer = nn.Linear(in_features + context_features, hidden_features)
        else:
            self.initial_layer = nn.Linear(in_features, hidden_features)
        self.blocks = nn.ModuleList([
            ResidualBlock(
                features=hidden_features,
                context_features=context_features,
                activation=activation,
                dropout_probability=dropout_probability,
                use_batch_norm=use_batch_norm,
            ) for _ in range(num_blocks)
        ])
        self.final_layer = nn.Linear(hidden_features, out_features)

    def forward(self, inputs, context=None):
        if context is None:
            temps = self.initial_layer(inputs)
        else:
            temps = self.initial_layer(
                torch.cat((inputs, context), dim=1)
            )
        for block in self.blocks:
            temps = block(temps, context=context)
        outputs = self.final_layer(temps)
        return outputs
    


class NSF_ResNetHParams(Model_HParams):
    layers_spec: list
    activation: str = "silu"
    batch_norm: str | bool = False
    dropout: float | None = 0.
    final_layer_activation: str | bool = False

    final_batch_norm: bool | str = False
    final_linear: None | bool = None
    id_init: bool = False
    
class NSF_ResNet(nn.Module):
    hparams: NSF_ResNetHParams

    def __init__(self, hparams: dict | NSF_ResNetHParams):
        if not isinstance(hparams, NSF_ResNetHParams):
            hparams = NSF_ResNetHParams(**hparams)

        super().__init__()
        self.hparams = hparams
        if self.hparams.final_layer_activation:
            print('Creating a sigmoid layer')
            self.final_act = get_module(self.hparams.final_layer_activation)()
        
        self.model = self.build_model()

    def encode(self, x, c=None):
        for block in self.model.encoder:
            x = block(x, context = c)
        if self.hparams.final_layer_activation:
            x = self.final_act(x)
        return x
    
    def decode(self, z, c=None):
        for block in self.model.decoder:
            z = block(z, context = c)
        return z[..., :self.hparams.data_dim]

    def build_model(self) -> nn.Module:
        data_dim = self.hparams.data_dim
        cond_dim = self.hparams.cond_dim

        # Since we are not predicting the parameters of the splines
        # We just project to data dim and add to input
        activation = self.hparams.activation

        encoder = nn.Sequential()
        for widths in self.hparams.layers_spec:
            flow = ResidualNet(in_features=data_dim,
                               out_features=data_dim,
                               hidden_features=widths[0],
                               num_blocks=len(widths),
                               context_features=None if cond_dim==0 else cond_dim,
                               activation=activation,
                               dropout_probability=self.hparams.dropout,
                               use_batch_norm=self.hparams.batch_norm,
                               )
            encoder.append(SkipConnection(flow, self.hparams.id_init))

       
        decoder = nn.Sequential()
        for widths in self.hparams.layers_spec[::-1]:
            flow = ResidualNet(in_features=data_dim,
                               out_features=data_dim,
                               hidden_features=widths[0],
                               num_blocks=len(widths),
                               context_features=None if cond_dim==0 else cond_dim,
                               activation=activation,
                               dropout_probability=self.hparams.dropout,
                               use_batch_norm=self.hparams.batch_norm,
                               )
            decoder.append(SkipConnection(flow, self.hparams.id_init))     
            
               
        return torch.nn.Sequential(OrderedDict(
            encoder=encoder,
            decoder=decoder
        ))