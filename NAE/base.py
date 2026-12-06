from collections import namedtuple, defaultdict
from copy import deepcopy
from importlib import import_module
from math import prod, log10

import torch
from lightning_trainable import Trainable, TrainableHParams
from lightning_trainable.hparams import HParams
from lightning_trainable.trainable.trainable import auto_pin_memory, SkipBatch
from torch.distributions import Independent, Normal
from torch.nn import Sequential
from torch.utils.data import DataLoader, IterableDataset
from torch.optim.optimizer import Optimizer
from pathlib import Path

import NAE.data as data
from NAE.distributions.multivariate_student_t import MultivariateStudentT
from NAE.loss import volume_change_surrogate_dual
from NAE.model.utils import TrainWallClock
from NAE.utils.func import compute_jacobian
import NAE.evaluate.bg as bg_eval

from typing import (
    Optional,
    Union
)

class Model_HParams(HParams):
    data_dim: int
    cond_dim: int
    latent_dim: int | str = "data"

class NAE_HParams(TrainableHParams):
    latent_distribution: dict = dict(
        name="normal"
    )
    data_set: dict
    noise: float | list = 0.0
    track_train_time: bool = False

    models: list

    loss_weights: dict
    log_det_estimator: dict = dict(
        name="surrogate",
        hutchinson_samples=1,
        trace_space='latent',
        surrogate_version ='cond',
    )
    skip_val_nll: bool | int = False
    skip_val: bool | int = False
    exact_train_nll_every: int | None = None

    warm_up_epochs: int | list = 0
    exact_chunk_size: None | int = None

    image_channels: int = 0
    image_size: list | int | None = None
    val_batch_size: int | None = None


LogProbResult = namedtuple("LogProbResult", ["z", "x1", "log_prob", "regularizations"])
VolumeChangeResult = namedtuple("VolumeChangeResult", ["out", "volume_change", "regularizations"])
ConditionedBatch = namedtuple("ConditionedBatch", [
    "x0", "x_noisy", "loss_weights", "condition", "dequantization_jac"
])


class NAE(Trainable):
    """
    This class abstracts the joint functionalities of free-form flows (FlowAE)
    and Free-form injective flows (FIF).
    """
    hparams: NAE_HParams

    def __init__(self, hparams: NAE_HParams | dict):
        train_data, val_data, test_data = data.load_dataset(**hparams["data_set"])

        super().__init__(hparams, train_data=train_data, val_data=val_data, test_data=test_data)
        if self.hparams.val_batch_size is None:
            self.hparams.val_batch_size = self.hparams.batch_size

        try:
            self._data_dim = train_data.data_dim
            self._data_cond_dim = train_data.cond_dim
            if self._data_cond_dim is None or self._data_dim is None:
                raise AttributeError
        except AttributeError:
            data_sample = train_data[0]
            self._data_dim = prod(data_sample[0].shape)
            if len(data_sample) == 1:
                self._data_cond_dim = 0
            else:
                if len(data_sample[1].shape) != 1:
                    raise NotImplementedError("More than one condition dimension is not supported.")
                self._data_cond_dim = data_sample[1].shape[0]

        # Build model
        self.models = build_model(self.hparams.models, self.data_dim, self.cond_dim)
        self.epoch_num = 0        

        # Learnt latent distribution
        self.latents = {}
        default_latent = self.get_latent(self.device)
        if isinstance(default_latent, torch.nn.Module):
            self.learnt_latent = default_latent

        if self.data_dim>self.latent_dim:
            self.bottleneck =True

        elif self.data_dim==self.latent_dim:
            self.bottleneck = False

        elif self.data_dim < self.latent_dim:
            raise ValueError("Data dimension can not be larger than latent dimension.")

    def train_dataloader(self) -> DataLoader | list[DataLoader]:
        """
        Configures the Train DataLoader for Lightning. Uses the dataset you passed as train_data.

        @return: The DataLoader Object.
        """
        if self.train_data is None:
            return []
        kwargs = {}
        try:
            kwargs["collate_fn"] = self.train_data.collate_fn
        except AttributeError:
            pass
        return DataLoader(
            dataset=self.train_data,
            batch_size=self.hparams.batch_size,
            shuffle=not isinstance(self.train_data, IterableDataset),
            pin_memory=auto_pin_memory(self.hparams.pin_memory, self.hparams.accelerator),
            num_workers=self.hparams.num_workers,
            **kwargs,
        )

    def val_dataloader(self) -> DataLoader | list[DataLoader]:
        """
        Configures the Validation DataLoader for Lightning. Uses the dataset you passed as val_data.

        @return: The DataLoader Object.
        """
        if self.val_data is None:
            return []
        kwargs = {}
        try:
            kwargs["collate_fn"] = self.train_data.collate_fn
        except AttributeError:
            pass
        return DataLoader(
            dataset=self.val_data,
            batch_size=self.hparams.val_batch_size,
            shuffle=False,
            pin_memory=auto_pin_memory(self.hparams.pin_memory, self.hparams.accelerator),
            num_workers=self.hparams.num_workers,
            **kwargs,
        )

    def test_dataloader(self) -> DataLoader | list[DataLoader]:
        """
        Configures the Test DataLoader for Lightning. Uses the dataset you passed as test_data.

        @return: The DataLoader Object.
        """
        if self.test_data is None:
            return []
        kwargs = {}
        try:
            kwargs["collate_fn"] = self.train_data.collate_fn
        except AttributeError:
            pass
        return DataLoader(
            dataset=self.test_data,
            batch_size=self.hparams.batch_size,
            shuffle=False,
            pin_memory=auto_pin_memory(self.hparams.pin_memory, self.hparams.accelerator),
            num_workers=self.hparams.num_workers,
            **kwargs,
        )


    # Uncomment if you want to calculate bg_nll
    # def on_validation_epoch_end(self):
    #     if (self.hparams.skip_val_nll is not True and (self.hparams.skip_val_nll is False or (
    #                 isinstance(self.hparams.skip_val_nll, int)
    #                 and ((self.current_epoch+1) % self.hparams.skip_val_nll == 0)
    #         ))):
    #         dataset = self.hparams.data_set.name
    #         if dataset in ['dw4', 'lj13', 'lj55']:
    #             n_samples = {
    #                 "dw4": 10000,
    #                 "lj13": 1000,
    #                 "lj55": 1000,
    #             }

    #             ckpt_file = Path(f'lightning_logs/{self.logger._name}/version_{self.logger._version}/checkpoints') / "last.ckpt"
    #             bg, bg_samples = bg_eval.sample_boltzmann(self, ckpt_file, n_samples[dataset],force_update=False)
    #             nll = bg_eval.nll(self, ckpt_file, bg, data='validation',force_update=True) 

    #             self.log('BG/nll', nll)
    #     return super().on_validation_epoch_end()
    
    def configure_gradient_clipping(
        self,
        optimizer: Optimizer,
        gradient_clip_val: Optional[Union[int, float]] = None,
        gradient_clip_algorithm: Optional[str] = None,
    ) -> None:
        """Perform gradient clipping for the optimizer parameters. Called before :meth:`optimizer_step`.

        Args:
            optimizer: Current optimizer being used.
            gradient_clip_val: The value at which to clip gradients. By default, value passed in Trainer
                will be available here.
            gradient_clip_algorithm: The gradient clipping algorithm to use. By default, value
                passed in Trainer will be available here.

        Example::

            def configure_gradient_clipping(self, optimizer, gradient_clip_val, gradient_clip_algorithm):
                # Implement your own custom logic to clip gradients
                # You can call `self.clip_gradients` with your settings:
                self.clip_gradients(
                    optimizer,
                    gradient_clip_val=gradient_clip_val,
                    gradient_clip_algorithm=gradient_clip_algorithm
                )

        """
        pre_clip_norm = torch.nn.utils.get_total_norm(self.models.parameters(), norm_type=2.0)
        self.log('stats/pre_clip_norm', pre_clip_norm)

        # Store original gradients for comparison
        grad_copies = {}
        for name,p in self.models.named_parameters():
            if (p.grad is not None):
                grad_copies[name]=(p.grad.clone())

        self.clip_gradients(
            optimizer, gradient_clip_val=gradient_clip_val, gradient_clip_algorithm=gradient_clip_algorithm
        )

        # Compare
        total_change = 0.0
        for name,p in self.models.named_parameters():
            if (p.grad is not None):
                diff = torch.norm(p.grad - grad_copies.get(name,p.grad), p=2).item()
                total_change += diff ** 2

        total_change = torch.sqrt(torch.tensor(total_change)).item()
        self.log('stats/total_grad_change', total_change)
        self.log('stats/relative_change', total_change / (pre_clip_norm + 1e-8))

    def get_latent(self, device):
        # Learnable distributions should just be moved to the right device, so that parameters are shared
        if self.latents and isinstance(next(iter(self.latents.values())), torch.nn.Module):
            return next(iter(self.latents.values())).to(device)

        if device not in self.latents:
            latent_hparams = deepcopy(self.hparams.latent_distribution)
            distribution_name = latent_hparams.pop("name")
            latent = self._make_latent(distribution_name, device, **latent_hparams)
            assert latent is not None, (f"Found None latent distribution for name {distribution_name}."
                                        f"This is likely due to an error in the code, not the config.")
            self.latents[device] = latent
        return self.latents[device]

    def _make_latent(self, name, device, **kwargs):
        if name == "normal":
            loc = torch.zeros(self.latent_dim, device=device)
            scale = torch.ones(self.latent_dim, device=device)

            return Independent(
                Normal(loc, scale), 1,
            )
        elif name == "student_t":
            df = self.hparams.latent_distribution["df"] * torch.ones(1, device=device)
            return MultivariateStudentT(df, self.latent_dim)
        elif name == "position-feature-prior":

            from NAE.data.qm9.models import DistributionNodes
            from NAE.model.en_graph_utils.position_feature_prior import PositionFeaturePrior
            
            if self.hparams.data_set.name=='dw4':
                nodes_dist = DistributionNodes({
                    4: 1
                })
            elif self.hparams.data_set.name=='lj13':
                nodes_dist = DistributionNodes({
                    13: 1
                })
            elif self.hparams.data_set.name=='lj55':
                nodes_dist = DistributionNodes({
                    55: 1
                })
            elif self.hparams.data_set.name=='qm9':
                ### Taken from https://github.com/ehoogeboom/e3_diffusion_for_molecules/blob/main/configs/datasets_config.py
                qm9_with_h = {
                    'name': 'qm9',
                    'atom_encoder': {'H': 0, 'C': 1, 'N': 2, 'O': 3, 'F': 4},
                    'atom_decoder': ['H', 'C', 'N', 'O', 'F'],
                    'n_nodes': {22: 3393, 17: 13025, 23: 4848, 21: 9970, 19: 13832, 20: 9482, 16: 10644, 13: 3060,
                                15: 7796, 25: 1506, 18: 13364, 12: 1689, 11: 807, 24: 539, 14: 5136, 26: 48, 7: 16, 10: 362,
                                8: 49, 9: 124, 27: 266, 4: 4, 29: 25, 6: 9, 5: 5, 3: 1},
                    'max_n_nodes': 29,
                    'atom_types': {1: 635559, 2: 101476, 0: 923537, 3: 140202, 4: 2323},
                    'distances': [903054, 307308, 111994, 57474, 40384, 29170, 47152, 414344, 2202212, 573726,
                                1490786, 2970978, 756818, 969276, 489242, 1265402, 4587994, 3187130, 2454868, 2647422,
                                2098884,
                                2001974, 1625206, 1754172, 1620830, 1710042, 2133746, 1852492, 1415318, 1421064, 1223156,
                                1322256,
                                1380656, 1239244, 1084358, 981076, 896904, 762008, 659298, 604676, 523580, 437464, 413974,
                                352372,
                                291886, 271948, 231328, 188484, 160026, 136322, 117850, 103546, 87192, 76562, 61840,
                                49666, 43100,
                                33876, 26686, 22402, 18358, 15518, 13600, 12128, 9480, 7458, 5088, 4726, 3696, 3362, 3396,
                                2484,
                                1988, 1490, 984, 734, 600, 456, 482, 378, 362, 168, 124, 94, 88, 52, 44, 40, 18, 16, 8, 6,
                                2,
                                0, 0, 0, 0,
                                0,
                                0, 0],
                    'colors_dic': ['#FFFFFF99', 'C7', 'C0', 'C3', 'C1'],
                    'radius_dic': [0.46, 0.77, 0.77, 0.77, 0.77],
                    'with_h': True}
                nodes_dist = DistributionNodes(qm9_with_h['n_nodes'])

            return PositionFeaturePrior(**kwargs, nodes_dist=nodes_dist, device=device)
        else:
            raise ValueError(f"Unknown latent distribution: {name!r}")

    @property
    def latent_dim(self):
        return self.models[-1].hparams.latent_dim

    def is_conditional(self):
        return self._data_cond_dim != 0

    @property
    def cond_dim(self):
        soft_flow_cond_dim = 1 if isinstance(self.hparams.noise, list) else 0
        hp_aware_cond_dim = sum(
            1 if isinstance(weight, list) else 0
            for weight in self.hparams.loss_weights.values()
        )

        return self._data_cond_dim + soft_flow_cond_dim + hp_aware_cond_dim

    @property
    def data_dim(self):
        return self._data_dim

    def configure_callbacks(self):
        callbacks = super().configure_callbacks()
        if self.hparams.track_train_time:
            callbacks.append(TrainWallClock())
        return callbacks

    def validation_step(self, batch, batch_idx):
        skip_val = self.hparams.skip_val

        if (skip_val is not True and (skip_val is False or (
            isinstance(skip_val, int)
            and ((self.current_epoch+1) % skip_val== 0)))):

            metrics = self.compute_metrics(batch, batch_idx)
            for key, value in metrics.items():
                self.log(f"validation/{key}", value,
                        prog_bar=key == self.hparams.loss)
        else:
            return

    def encode(self, x, c, intermediate=False):
        if intermediate:
            outs = []
        for model in self.models:
            x = model.encode(x, c)
            if intermediate:
                outs.append(x)
        if intermediate:
            x = x, outs
        return x

    def decode(self, z, c, intermediate=False):
        if intermediate:
            outs = []
        for model in self.models[::-1]:
            z = model.decode(z, c)
            if intermediate:
                outs.append(z)
        if intermediate:
            z = z, outs
        return z

    def _encoder_jac(self, x, c, **kwargs):
        return compute_jacobian(
            x, self.encode, c,
            chunk_size=self.hparams.exact_chunk_size,
            **kwargs
        )

    def _decoder_jac(self, z, c, **kwargs):
        return compute_jacobian(
            z, self.decode, c,
            chunk_size=self.hparams.exact_chunk_size,
            **kwargs
        )

    def _encoder_volume_change(self, x, c, **kwargs) -> VolumeChangeResult:
        if self.bottleneck:
            z, jac_enc = self._encoder_jac(x, c, **kwargs)
            jac_enc = jac_enc.reshape(x.shape[0], prod(z.shape[1:]), prod(x.shape[1:]))
            jtj = torch.einsum("bik,bjk->bij", jac_enc, jac_enc)
            log_det = jtj.slogdet()[1] / 2
            return VolumeChangeResult(z, log_det, {})
        else:
            z, jac_enc = self._encoder_jac(x, c, **kwargs)
            jac_enc = jac_enc.reshape(x.shape[0], prod(z.shape[1:]), prod(x.shape[1:]))
            log_det = jac_enc.slogdet()[1]
            return VolumeChangeResult(z, log_det, {})

    def _decoder_volume_change(self, z, c, **kwargs) -> VolumeChangeResult:
        if self.bottleneck:
            # Forward gradient is faster because latent dimension is smaller than data dimension
            x1, jac_dec = self._decoder_jac(z, c, grad_type="forward", **kwargs)
            jac_dec = jac_dec.reshape(z.shape[0], prod(x1.shape[1:]), prod(z.shape[1:]))
            jjt = torch.einsum("bki,bkj->bij", jac_dec, jac_dec)
            log_det = jjt.slogdet()[1] / 2
            return VolumeChangeResult(x1, log_det, {})
        else:
            x1, jac_dec = self._decoder_jac(z, c, **kwargs)
            jac_dec = jac_dec.reshape(z.shape[0], prod(x1.shape[1:]), prod(z.shape[1:]))
            log_det = jac_dec.slogdet()[1]
            return VolumeChangeResult(x1, log_det, {})

    def forward(self, x, c):
        return self.decode(self.encode(x, c), c)

    def _latent_log_prob(self, z, c):
        try:
            return self.get_latent(z.device).log_prob(z, c)
        except TypeError:
            return self.get_latent(z.device).log_prob(z)

    def sample(self, sample_shape, condition=None, latent_scale=1.0):
        """
        Sample via the decoder.
        """
        z = self.get_latent(self.device).sample(sample_shape) * latent_scale
        z = z.reshape(prod(sample_shape), *z.shape[len(sample_shape):])
        batch = [z]
        if condition is not None:
            batch.append(condition)
        c = self.apply_conditions(batch).condition
        x = self.decode(z, c)
        return x.reshape(sample_shape + x.shape[1:])

    def exact_log_prob(self, x, c=None, jacobian_target="decoder",
                       input_is_z=False, **kwargs) -> LogProbResult:
        metrics = {}

        if c is None and not self.is_conditional():
            c = torch.empty((x.shape[0], 0), device=x.device, dtype=x.dtype)

        if input_is_z:
            if jacobian_target != "decoder":
                raise NotImplementedError("Cannot compute encoder Jacobian for z input.")
            z = x
            vol_change_enc = None
        else:
            if jacobian_target in ["encoder", "both"]:
                volume_change_enc = self._encoder_volume_change(x, c, **kwargs)
                z = volume_change_enc.out
                vol_change_enc = volume_change_enc.volume_change

                metrics.update(volume_change_enc.regularizations)
                metrics["vol_change_encoder"] = vol_change_enc
            else:
                z = self.encode(x, c)
                vol_change_enc = None

        if jacobian_target in ["decoder", "both"]:
            volume_change_dec = self._decoder_volume_change(z, c, **kwargs)
            x1 = volume_change_dec.out
            vol_change_dec = -volume_change_dec.volume_change

            metrics.update(volume_change_dec.regularizations)
            metrics["vol_change_decoder"] = vol_change_dec
        else:
            x1 = self.decode(z, c)
            vol_change_dec = None

        if jacobian_target == "encoder":
            volume_change = vol_change_enc
        else:
            # If "both" is specified, we prefer the decoder
            volume_change = vol_change_dec

        latent_log_prob = self._latent_log_prob(z, c)

        # Add additional nll terms if requested
        for key, value in list(metrics.items()):
            if key.startswith("vol_change_"):
                metrics[key.replace("vol_change_", "nll_")] = -(latent_log_prob + value)

        if ('vol_change_encoder' in metrics) and ('vol_change_decoder' in metrics):
            metrics["vol_diff"] = torch.abs(metrics["vol_change_decoder"] - metrics["vol_change_encoder"])

        return LogProbResult(
            z, x1, latent_log_prob + volume_change, metrics
        )

    def surrogate_log_prob(self, x, c, **kwargs) -> LogProbResult:
        # Then compute JtJ
        config = deepcopy(self.hparams.log_det_estimator)
        estimator_name = config.pop("name")
        assert estimator_name == "surrogate"

        def wrapped_encode(x):
            z = self.encode(x, c, intermediate=False)
            return z

        def wrapped_decode(z):
            x = self.decode(z, c, intermediate=False)
            return x

        out = volume_change_surrogate_dual(
            x,
            wrapped_encode,
            wrapped_decode,
            **config
        )

        volume_change = out.surrogate
        latent_prob = self._latent_log_prob(out.z, c)

        return LogProbResult(
            out.z, out.x1, latent_prob + volume_change, out.regularizations
        )

    def _reconstruction_loss(self, a, b):
        return torch.sum((a - b).reshape(a.shape[0], -1) ** 2, -1)
        
    def compute_metrics(self, batch, batch_idx) -> dict:
        """
        Computes the metrics for the given batch.

        Rationale:
        - In training, we only compute the terms that are actually used in the loss function.
        - During validation, all possible terms and metrics are computed.

        :param batch:
        :param batch_idx:
        :return:
        """
        conditioned = self.apply_conditions(batch)
        loss_weights = conditioned.loss_weights
        x = conditioned.x_noisy
        c = conditioned.condition
        x0 = conditioned.x0
        deq_vol_change = conditioned.dequantization_jac

        loss_values = {}
        metrics = {}

        def check_keys(*keys):
            return any(
                (loss_key in loss_weights)
                and
                (
                    torch.any(loss_weights[loss_key] > 0)
                    if torch.is_tensor(loss_weights[loss_key]) else
                    loss_weights[loss_key] > 0
                )
                for loss_key in keys
            )

        # Empty until computed
        x1 = z = None

        # Negative log-likelihood
        if not self.training or (
                self.hparams.exact_train_nll_every is not None
                and batch_idx % self.hparams.exact_train_nll_every == 0
        ):
            key = "nll_exact" if self.training else "nll"
            # todo unreadable
            if self.training or (self.hparams.skip_val_nll is not True and (self.hparams.skip_val_nll is False or (
                    isinstance(self.hparams.skip_val_nll, int)
                    and ((self.current_epoch+1) % self.hparams.skip_val_nll == 0)
            ))):
                with torch.no_grad():
                    log_prob_result = self.exact_log_prob(x=x, c=c, jacobian_target="both")
                z = log_prob_result.z
                x1 = log_prob_result.x1
                loss_values[key] = -log_prob_result.log_prob - deq_vol_change
                latent_dim_z = prod(z.shape[1:])
                loss_values[f"{key}_normed"] = (-log_prob_result.log_prob - deq_vol_change)/latent_dim_z
                loss_values.update(log_prob_result.regularizations)
                with torch.enable_grad():
                    val_prob_surrogate = self.surrogate_log_prob(x=x, c=c)
                loss_values.update(val_prob_surrogate.regularizations)
            else:
                loss_weights["nll"] = 0
                loss_weights["nll_normed"] = 0
                with torch.enable_grad():
                    val_prob_surrogate = self.surrogate_log_prob(x=x, c=c)
                loss_values.update(val_prob_surrogate.regularizations)
                

        if self.training and (check_keys("nll") or check_keys("nll_normed")):
            warm_up = self.hparams.warm_up_epochs
            if isinstance(warm_up, int):
                warm_up = warm_up, warm_up + 1
            nll_start, warm_up_end = warm_up
            if nll_start == 0 and isinstance(self.hparams.warm_up_epochs, int):
                nll_warmup = 1
            else:
                nll_warmup = soft_heaviside(
                    self.current_epoch + batch_idx / len(
                        self.trainer.train_dataloader
                        if self.training else
                        self.trainer.val_dataloaders
                    ),
                    nll_start, warm_up_end
                )
            loss_weights["nll"] *= nll_warmup

            if (check_keys("nll") or check_keys("nll_normed")):
                log_prob_result = self.surrogate_log_prob(x=x, c=c)
                z = log_prob_result.z
                x1 = log_prob_result.x1
                loss_values["nll"] = -log_prob_result.log_prob - deq_vol_change
                latent_dim_z = prod(z.shape[1:])
                loss_values["nll_normed"] = (-log_prob_result.log_prob - deq_vol_change)/latent_dim_z
                loss_values.update(log_prob_result.regularizations)

        # In case they were skipped above
        if z is None:
            z = self.encode(x, c)
        if x1 is None:
            x1 = self.decode(z, c)

        # Wasserstein distance of marginal to Gaussian
        with torch.no_grad():
            z_marginal = z.reshape(-1)
            z_gauss = torch.randn_like(z_marginal)

            z_marginal_sorted = z_marginal.sort().values
            z_gauss_sorted = z_gauss.sort().values

            metrics["z 1D-Wasserstein-1"] = (z_marginal_sorted - z_gauss_sorted).abs().mean()
            metrics["z std"] = torch.std(z_marginal)

        # Reconstruction
        if not self.training or check_keys("reconstruction", "noisy_reconstruction","reconstruction_normed","noisy_reconstruction_normed"):
            data_dim_x = prod(x.shape[1:])
            loss_values["reconstruction"] = self._reconstruction_loss(x0, x1)
            loss_values["noisy_reconstruction"] = self._reconstruction_loss(x, x1)
            loss_values["reconstruction_normed"] = loss_values["reconstruction"]/data_dim_x
            loss_values["noisy_reconstruction_normed"] = loss_values["noisy_reconstruction"]/data_dim_x

        # Cyclic consistency of latent code
        if not self.training or check_keys("z_reconstruction"):
            # Not reusing x1 from above, as it does not detach z
            z1 = self.encode(x1, c)
            loss_values["z_reconstruction"] = self._reconstruction_loss(z, z1)

        # Cyclic consistency of latent code -- gradient only to encoder
        if not self.training or check_keys("z_reconstruction_encoder"):
            # Not reusing x1 from above, as it does not detach z
            x1_detached = x1.detach()
            z1 = self.encode(x1_detached, c)
            loss_values["z_reconstruction_encoder"] = self._reconstruction_loss(z, z1)

        # Cyclic consistency of latent code sampled from Gauss
        if not self.training or check_keys("z_sample_reconstruction"):
            z_random = self.get_latent(z.device).sample((z.shape[0],))
            if isinstance(z_random, tuple):
                z_random, c_random = z_random
            else:
                c_random = c
            try:
                # Sanity checks might fail for random data
                z1_random = self.encode(self.decode(z_random, c_random), c_random)
                loss_values["z_sample_reconstruction"] = self._reconstruction_loss(z_random, z1_random)
            except:
                loss_values["z_sample_reconstruction"] = float("nan") * torch.ones(z_random.shape[0])

        # Reconstruction of Gauss with double std -- for invertibility
        if not self.training or check_keys("x_sample_reconstruction"):
            # As we only care about the reconstruction, can ignore noise scale
            x_random = self.get_latent(z.device).sample((z.shape[0],))
            if isinstance(x_random, tuple):
                x_random, c_random = x_random
            else:
                c_random = c
            try:
                # Sanity checks might fail for random data
                x1_random = self.decode(self.encode(x_random, c_random), c_random)
                loss_values["x_sample_reconstruction"] = self._reconstruction_loss(x_random, x1_random)
            except:
                loss_values["x_sample_reconstruction"] = float("nan") * torch.ones(x_random.shape[0])

        # Reconstruction of Gauss with double std -- for invertibility
        if not self.training or check_keys("shuffled_reconstruction"):
            # Make noise scale independent of applied noise, reconstruction should still be fine
            x_shuffled = x[torch.randperm(x.shape[0])]
            z_shuffled = self.encode(x_shuffled, c)
            x_shuffled1 = self.decode(z_shuffled, c)
            loss_values["shuffled_reconstruction"] = self._reconstruction_loss(x_shuffled, x_shuffled1)

        # Compute loss as weighted loss
        metrics["loss"] = sum(
            (weight * loss_values[key]).mean(-1)
            for key, weight in loss_weights.items()
            if check_keys(key) and (self.training or key in loss_values)
        )

        # Metrics are averaged, non-weighted loss_values
        invalid_losses = []
        for key, weight in loss_values.items():
            # One value per key
            if loss_values[key].shape != (x.shape[0],):
                invalid_losses.append(key)
            else:
                metrics[key] = loss_values[key].mean(-1)
        if len(invalid_losses) > 0:
            raise ValueError(f"Invalid loss shapes for {invalid_losses}")

        # Store loss weights
        if self.training:
            for key, weight in loss_weights.items():
                if not torch.is_tensor(weight):
                    weight = torch.tensor(weight)
                self.log(f"weights/{key}", weight.float().mean())

        # Check finite loss
        if not torch.isfinite(metrics["loss"]) and self.training:
            self.trainer.save_checkpoint("erroneous.ckpt")
            print(f"Encountered nan loss from: {metrics}!")
            raise SkipBatch

        return metrics

    def on_train_epoch_end(self) -> None:
        try:
            for key, value in self.val_data.compute_metrics(self).items():
                self.log(f"validation/{key}", value)
        except (AttributeError, TypeError):
            pass
    

    def apply_conditions(self, batch) -> ConditionedBatch:
        x0 = batch[0]
        base_cond_shape = (x0.shape[0], 1)
        device = x0.device
        dtype = x0.dtype

        conds = []

        # Dataset condition
        if len(batch) != (2 if self.is_conditional() else 1):
            raise ValueError("You must pass a batch including conditions for each dataset condition")
        if len(batch) > 1:
            conds.append(batch[1])

        # SoftFlow
        noise_conds, x, dequantization_jac = self.dequantize(batch)
        conds.extend(noise_conds)

        # Loss weight aware
        loss_weights = defaultdict(float, self.hparams.loss_weights)
        for loss_key, loss_weight in self.hparams.loss_weights.items():
            if isinstance(loss_weight, list):
                min_weight, max_weight = loss_weight
                if not self.training:
                    # Per default, select the first value in the list
                    max_weight = min_weight
                weight_scale = rand_log_uniform(
                    min_weight, max_weight,
                    shape=base_cond_shape, device=device, dtype=dtype
                )
                loss_weights[loss_key] = (10 ** weight_scale).squeeze(1)
                conds.append(weight_scale)

        if len(conds) == 0:
            c = torch.empty((x.shape[0], 0), device=x.device, dtype=x.dtype)
        elif len(conds) == 1:
            # This is a hack to pass through the info dict from QM9
            c, = conds
        else:
            c = torch.cat(conds, -1)
        return ConditionedBatch(x0, x, loss_weights, c, dequantization_jac)

    def dequantize(self, batch):
        x0 = batch[0]
        base_cond_shape = (x0.shape[0], 1)
        device = x0.device
        dtype = x0.dtype

        noise = self.hparams.noise
        if isinstance(noise, list):
            min_noise, max_noise = noise
            if not self.training:
                max_noise = min_noise
            noise_scale = rand_log_uniform(
                max_noise, min_noise,
                shape=base_cond_shape, device=device, dtype=dtype
            )
            x = x0 + torch.randn_like(x0) * (10 ** noise_scale)
            noise_conds = [noise_scale]
        else:
            if noise > 0:
                x = x0 + torch.randn_like(x0) * noise
            else:
                x = x0
            noise_conds = []
        return noise_conds, x, torch.zeros(x0.shape[0], device=device, dtype=dtype)


def build_model(models, data_dim: int, cond_dim: int, last_output_activation: str='sigmoid'):
    if not isinstance(models[0], dict):
        return Sequential(*models)
    models = deepcopy(models)
    model = Sequential()
    for ii, model_spec in enumerate(models):
        module_name, class_name = model_spec.pop("name").rsplit(".", 1)
        model_spec["data_dim"] = data_dim
        model_spec["cond_dim"] = cond_dim
        if model_spec.get("latent_dim", "data") == "data":
            model_spec["latent_dim"] = data_dim
        model.append(
            getattr(import_module(module_name), class_name)(model_spec)
        )
        data_dim = model_spec["latent_dim"]
    return model


def soft_heaviside(pos, start, stop):
    return max(0., min(
        1.,
        (pos - start)/(stop - start)
    ))


def rand_log_uniform(vmin, vmax, shape, device, dtype):
    vmin, vmax = map(log10, [vmin, vmax])
    return torch.rand(
        shape, device=device, dtype=dtype
    ) * (vmin - vmax) + vmax


def wasserstein2_distance_gaussian_approximation(x1, x2):
    # Returns the squared 2-Wasserstein distance between the Gaussian approximation of two datasets x1 and x2
    # 1. Calculate mean and covariance of x1 and x2
    # 2. Use fact that tr( ( cov1^(1/2) cov2 cov1^(1/2) )^(1/2) ) = sum(eigvals( ( cov1^(1/2) cov2 cov1^(1/2) )^(1/2) ))
    # = sum(eigvals( cov1 cov2 )^(1/2))
    # 3. Return ||m1 - m2||^2 + tr( cov1 + cov2 - 2 ( cov1^(1/2) cov2 cov1^(1/2) )^(1/2) )
    m1 = x1.mean(0)
    m2 = x2.mean(0)
    cov1 = (x1 - m1[None]).T @ (x1 - m1[None]) / x1.shape[0]
    cov2 = (x2 - m2[None]).T @ (x2 - m2[None]) / x2.shape[0]
    cov_product = cov1 @ cov2
    eigenvalues_prod = torch.relu(torch.linalg.eigvals(cov_product).real)
    m_part = torch.sum((m1 - m2) ** 2)
    cov_part = torch.trace(cov1) + torch.trace(cov2) - 2 * torch.sum(torch.sqrt(eigenvalues_prod))
    return m_part + cov_part
