# MIT License
#
# Copyright (c) 2024 Computer Vision and Learning Lab, Heidelberg
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
import functools
from collections import namedtuple
from functools import wraps, partial
from math import sqrt, prod
from typing import Union
import numpy as np

import torch
from torch.distributions import Distribution
from torch.autograd import grad
from torch.func import jvp, vjp

from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual

from FAE.utils.utils import sum_except_batch, fix_device
from FAE.utils.types import Transform

SurrogateOutput = namedtuple(
    "SurrogateOutput", ["surrogate", "z", "x1", "regularizations"]
)


def sample_v(
    x: torch.Tensor, hutchinson_samples: int) -> torch.Tensor:
    """
    Sample a random vector v of shape (*x.shape, hutchinson_samples)
    with scaled orthonormal columns.

    The reference data is used for shape, device and dtype.

    :param x: Reference data. Shape: (batch_size, ...).
    :param hutchinson_samples: Number of Hutchinson samples to draw.
    :param manifold: Optional manifold on which the data lies. If provided,
        the vectors are sampled in the tangent space of the manifold.
    :return: Random vectors of shape (batch_size, ...)
    """
    batch_size, total_dim = x.shape[0], prod(x.shape[1:])

    if hutchinson_samples > total_dim:
        raise ValueError(
            f"Too many Hutchinson samples: got {hutchinson_samples}, \
                expected <= {total_dim}"
        )
    v = torch.randn(
        batch_size, total_dim, hutchinson_samples, device=x.device, dtype=x.dtype
    )
    q = torch.linalg.qr(v).Q.reshape(*x.shape, hutchinson_samples)
    return q * sqrt(total_dim)


def volume_change_surrogate_dual(
    x: torch.Tensor,
    encode: Transform,
    decode: Transform,
    hutchinson_samples: int = 1,
    surrogate_version = "cond", 
    trace_space = 'latent',
    **kwargs
) -> SurrogateOutput:
    r"""Computes the surrogate for the volume change term in the change of
    variables formula. The surrogate is given by:
    $$
    v^T f_\theta'(x) \texttt{SG}(g_\phi'(z) v).
    $$
    The gradient of the surrogate is the gradient of the volume change term.

    :param x: Input data. Shape: (batch_size, ...)
    :param encode: Encoder function. Takes `x` as input and returns a latent
        representation `z` of shape (batch_size, latent_shape).
    :param decode: Decoder function. Takes a latent representation `z` as input
        and returns a reconstruction `x1`.
    :param hutchinson_samples: Number of Hutchinson samples to use for the
        volume change estimator. The number of hutchinson samples must be less
        than or equal to the total dimension of the data.
    :param manifold: Manifold on which the latent space lies. If provided, the
        volume change is computed in the tangent space of the manifold.
    :return: The computed surrogate of shape (batch_size,), latent representation
        `z`, reconstruction `x1` and regularization metrics computed on the fly.
    """
    regularizations = {}
    surrogate = 0
    v_list = []   # will hold v^T J
    j_list = []   # will hold v^T J
    g_list = []   # will hold G v
    eps = 1e-8
    
    def _update(key, value):
        regularizations[key] = regularizations.get(key,0) + value

    if trace_space not in ['data', 'latent']:
        raise ValueError(f"trace_space needs to be either data or latent, given {trace_space}")

    if trace_space == 'latent':
        x.requires_grad_()
        z = encode(x)
        vs = sample_v(z, hutchinson_samples)
    else:
        vs = sample_v(x, hutchinson_samples)

    for k in range(hutchinson_samples):
        v = vs[..., k]

        if trace_space == 'latent':
            (J_v,) = grad(z, x, v, create_graph=True)
        else:
            # z, J_v = jvp(encode, (x,), (v,))
            with dual_level():
                dual_x = make_dual(x, v)
                dual_z = encode(dual_x)
                z, J_v = unpack_dual(dual_z)

        B, latent_dim_z = z.shape[0] ,prod(z.shape[1:])
        data_dim_x = prod(x.shape[1:])
        rank = min(latent_dim_z, data_dim_x)

        if trace_space == 'latent':
            # x1, G_v = jvp(decode, (z,), (v,))
            with dual_level():
                dual_z = make_dual(z, v)
                dual_x1 = decode(dual_z)
                x1, G_v = unpack_dual(dual_x1)
        else:
            x1 = decode(z)
            (G_v,) = grad(x1, z, v, create_graph=True)

        v_list.append(v)
        j_list.append(J_v)
        g_list.append(G_v)
    
    K = hutchinson_samples
    v_stack = torch.stack(v_list, dim=0)   # (K, B, *spatial)
    j_stack = torch.stack(j_list, dim=0)
    g_stack = torch.stack(g_list, dim=0)

    v_flat = v_stack.reshape(K, B, -1)    # (K, B, D)
    j_flat = j_stack.reshape(K, B, -1)
    g_flat = g_stack.reshape(K, B, -1) 
    
    v_norm_sq = torch.einsum('ibd,ibd->ib', v_flat, v_flat).detach()       # (K, B)
    j_norm_sq = torch.einsum('ibd,ibd->ib', j_flat, j_flat).detach() + eps
    g_norm_sq = torch.einsum('ibd,ibd->ib', g_flat, g_flat).detach() + eps
    vJGv = torch.einsum('ibd,ibd->ib', j_flat, g_flat)  # (K, B)
  
        
    max_J_surrogate = torch.einsum('ibd,ibd->ib', j_flat, g_flat.detach()) # (K, B)
    min_G_surrogate = torch.einsum('ibd,ibd->ib', j_flat.detach(), g_flat) # (K, B)

    mask_1 = (vJGv>rank).type_as(x).detach() 
    mask_2 = (1 - mask_1).detach()

    _update("mask_1", mask_1.mean(dim=0)) 
    _update("mask_2", mask_2.mean(dim=0))
    
    ## We minimize the surrogate, so for max_J, the surrogate is -ve 
    ## mask_1 -> vJGv = [v_norm_sq,inf], dot is larger, we need to minimize G
    ## mask_2 -> vJGv = [-inf, v_norm_sq], dot is smaller, we need to maxmimize J
    if surrogate_version =='cond':
        surrogate = ((mask_1)*min_G_surrogate + (mask_2)*(-max_J_surrogate)) #- mask_3*(min_G_surrogate)
    elif surrogate_version =='enc':
        surrogate = -max_J_surrogate
    elif surrogate_version == 'dec':
        surrogate = min_G_surrogate
    else:
        raise ValueError('Improper surrogate trace_version') 
    
    ## Adding -ve here since we add to likelihood which is then maximized
    surrogate = -(surrogate).mean(0)

    _update("Jv_norm", torch.sqrt(j_norm_sq).mean(0))
    _update("vG_norm", torch.sqrt(g_norm_sq).mean(0))
    
    regularizations["vJGv_factor"] =  torch.abs(vJGv-rank).mean(0)
    regularizations["vJGv"] =  ((vJGv-rank)**2/(2 * rank)).mean(0)
    regularizations["surrogate"] =  (vJGv/rank).mean(0)

    return SurrogateOutput(surrogate, z, x1, regularizations)


def reconstruction_loss(
    a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:

    return torch.sum((a - b) ** 2, dim=tuple(range(1, len(a.shape))))


def test_surrogate_loss(
    x: torch.Tensor,
    encode: Transform,
    decode: Transform,
    latent_distribution: Distribution,
    beta: Union[float, torch.Tensor],
    hutchinson_samples: int = 1,
    **kwargs
) -> torch.Tensor:
    r"""Compute the per-sample FlowAE/FIF loss:
    $$
    \mathcal{L} = \beta ||x - decode(encode(x))||^2 - \log p_Z(z)
        - \sum_{k=1}^K v_k^T f'(x) stop_grad(g'(z)) v_k
    $$
    where $E[v_k^T v_k] = 1$, and $ f'(x) $ and $ g'(z) $ are the Jacobians of
    `encode` and `decode`.

    :param x: Input data. Shape: (batch_size, ...)
    :param encode: Encoder function. Takes `x` as input and returns a latent
        representation `z` of shape (batch_size, latent_shape).
    :param decode: Decoder function. Takes a latent representation `z` as input
        and returns a reconstruction `x1`.
    :param latent_distribution: Latent distribution of the model.
    :param beta: Weight of the mean squared error.
    :param hutchinson_samples: Number of Hutchinson samples to use for the
        volume change estimator.
    :return: Per-sample loss. Shape: (batch_size,)"""
    surrogate = volume_change_surrogate_dual(x, encode, decode, hutchinson_samples,**kwargs)
    mse = reconstruction_loss(x, surrogate.x1)
    log_prob = latent_distribution.log_prob(surrogate.z)
    nll = -sum_except_batch(log_prob) - surrogate.surrogate
    return beta * mse + nll