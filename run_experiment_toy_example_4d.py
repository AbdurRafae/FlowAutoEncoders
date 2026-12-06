import torch.multiprocessing as mp
import shutil
from pathlib import Path
import hashlib


import torch
import numpy as np
from tqdm.auto import trange
from copy import deepcopy
import matplotlib.pyplot as plt

import datetime
import FAE
from math import sqrt, prod

from torch.utils.tensorboard import SummaryWriter
import io

from collections import namedtuple
from itertools import product
from FAE.utils.types import Transform
from FAE.utils.func import compute_jacobian, compute_volume_change

from torch.autograd import grad
from torch.autograd.forward_ad import dual_level, make_dual, unpack_dual
from FAE.utils.utils import sum_except_batch, mean_except_batch
from sklearn.neighbors import NearestNeighbors


SurrogateOutput = namedtuple(
    "SurrogateOutput", ["surrogate", "z", "x1", "regularizations"]
)

latent_dim = 2
data_set_name = "4d_combined"

def save_file():
    experiment_name = data_set_name+f'_l_dim_{latent_dim}'+'_temp'

    data_time_value = datetime.datetime.now().__format__("%m_%d_%H_%M_%S")
    src = Path("./run_experiment_toy_example_4d.py")
    dst = Path(f"./runs/{experiment_name}/meta/toy_example_{data_time_value}.py")

    # Create destination folder if it does not exist
    dst.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(src, dst)

    return experiment_name, dst

dim = 4
depth = 5
hidden_dim = 256
non_linearity = "SiLU"
skip_connection = False
test_batch_size = 10000

lr = 0.001
gradient_clip = 1
n_steps = 30_001 #100_000
batch_size = 256

device = "cpu"

if device == "cpu":
    # This is usually faster
    torch.set_num_threads(1)

class SkipConnection(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x, *args, **kwargs):
        return x + self.inner(x, *args, **kwargs)


def build_mlp(in_dim, out_dim, hidden_dim, depth, non_linearity_name, skip_connection: bool):
    non_linearity_cls = getattr(torch.nn, non_linearity_name)

    layers = [torch.nn.Linear(in_dim, hidden_dim), non_linearity_cls()]
    for _ in range(depth - 1):
        layers.append(torch.nn.Linear(hidden_dim, hidden_dim))
        layers.append(non_linearity_cls())
    layers.append(torch.nn.Linear(hidden_dim, out_dim))

    model = torch.nn.Sequential(*layers)
    if skip_connection:
        return SkipConnection(model)
    return model

def init_weights(m):
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight, gain=np.sqrt(2))

def make_batch(n_samples):
    if data_set_name == "4d_combined":
        from sklearn.datasets import make_moons
        moons = make_moons(n_samples, noise=0.1)
        cluster_ids = np.arange(n_samples)%8 
        angles = cluster_ids / 8 * 2 * np.pi
        means = np.stack([np.cos(angles), np.sin(angles)], axis=1) * 2.0
        cluster_samples = means + np.random.randn(n_samples, 2) * 0.1
        data = []
        for ii in range(2):
            data.append(np.concatenate([cluster_samples[cluster_ids%2==ii],moons[0][moons[1]==ii]],axis=-1))
        samples = np.concatenate(data, axis=0)
        return torch.from_numpy(samples).float()
    else:
        raise ValueError(f"Invalid data set name {data_set_name}")


def create_objects():
    encoder = build_mlp(dim, latent_dim, hidden_dim, depth, non_linearity, skip_connection).to(device)
    decoder = build_mlp(latent_dim, dim, hidden_dim, depth, non_linearity, skip_connection).to(device)

    encoder.apply(init_weights)
    decoder.apply(init_weights)

    test_batch = make_batch(test_batch_size).to(device)

    return encoder, decoder, test_batch


def load_or_create_objects(
    path,
    device,
    create_fn,
):
    """
    create_fn: function with no arguments that returns
               (encoder, decoder, test_batch)
    """
    path = Path(path)

    if path.exists():
        print(f"Loading objects from {path}")
        checkpoint = torch.load(path, map_location=device,weights_only=False)

        encoder = checkpoint["encoder"].to(device)
        decoder = checkpoint["decoder"].to(device)
        test_batch = checkpoint["test_batch"].to(device)

    else:
        print(f"No checkpoint found at {path}, creating objects")
        encoder, decoder, test_batch = create_fn()

        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "encoder": encoder,
                "decoder": decoder,
                "test_batch": test_batch,
            },
            path,
        )

    return encoder, decoder, test_batch
    

def plot_data(data, plot_kwargs, title=None, legend=None):
    fig, ax = plt.subplots(2,2,figsize=(8,8),sharex=True,sharey=True)
    for ii in range(2):
        for jj in range(2):
            for d,p in zip(data,plot_kwargs):
                ax[ii,jj].scatter(*d[:,[ii*2,jj*2+1]].T, **p)
                if legend:
                    ax[ii,jj].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig

def save_objects(encoder, decoder, test_batch, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "encoder": encoder,
            "decoder": decoder,
            "test_batch": test_batch,
        },
        path,
    )


def exact_nll(test_batch, encoder, decoder, latent):

    z, jac_enc = compute_jacobian(test_batch, encoder)
    x1, jac_dec = compute_jacobian(z, decoder)
    
    vol_change_dec = -compute_volume_change(jac_dec)
    vol_change_enc = compute_volume_change(jac_enc)

    nll_out_nll = -latent.log_prob(z)
    nll_out_nll -= vol_change_dec

    return nll_out_nll, z, x1, vol_change_enc, vol_change_dec, {} 


def volume_change_surrogate(
    x: torch.Tensor,
    encode: Transform,
    decode: Transform,
    latent,
    hutchinson_samples: int = 1,
    trace_version = "cond", 
    trace_space = 'latent',
) -> SurrogateOutput:
    regularizations = {}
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
        vs = FAE.loss.sample_v(z, hutchinson_samples)
    else:
        vs = FAE.loss.sample_v(x, hutchinson_samples)

    for k in range(hutchinson_samples):
        v = vs[..., k]

        if trace_space == 'latent':
            (J_v,) = grad(z, x, v, create_graph=True)
        else:
            with dual_level():
                dual_x = make_dual(x, v)
                dual_z = encode(dual_x)
                z, J_v = unpack_dual(dual_z)

        B, latent_dim_z = z.shape[0] ,prod(z.shape[1:])
        data_dim_x = prod(x.shape[1:])
        rank = min(latent_dim_z, data_dim_x)

        if trace_space == 'latent':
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

    v_flat = v_stack.reshape(K, B, -1)    # (K, B, D) – probe vectors
    j_flat = j_stack.reshape(K, B, -1)    # (K, B, D) – vA (row-vector representation)
    g_flat = g_stack.reshape(K, B, -1)    # (K, B, D) – Bv (column-vector representation)

    eps = 1e-8

    v_norm_sq = torch.einsum('ibd,ibd->ib', v_flat, v_flat).detach()       # (K, B)
    j_norm_sq = torch.einsum('ibd,ibd->ib', j_flat, j_flat).detach() + eps
    g_norm_sq = torch.einsum('ibd,ibd->ib', g_flat, g_flat).detach() + eps
    max_J_surrogate = torch.einsum('ibd,ibd->ib', j_flat, g_flat.detach()) # (K, B)
    min_G_surrogate = torch.einsum('ibd,ibd->ib', j_flat.detach(), g_flat) # (K, B)
    vJGv = torch.einsum('ibd,ibd->ib', j_flat, g_flat) 
        
    mask_1 = (vJGv>v_norm_sq).type_as(x).detach() 
    mask_2 = 1 - mask_1 

    _update("mask_1", mask_1.mean(dim=0)) 
    _update("mask_2", mask_2.mean(dim=0))

   
    ## We minimize the surrogate, so for max_J, the surrogate is -ve
    ## mask 1 -> vJGv = [rank,inf], dot is larger, we need to minimize G
    ## mask 2 -> vJGv = [-inf, rank], dot is smaller, we need to maxmimize J
    if trace_version=='cond':
        surrogate = (mask_1*min_G_surrogate + (mask_2)*(-max_J_surrogate))
    elif trace_version=='under':
        surrogate = -max_J_surrogate
    elif trace_version == 'over':
        surrogate = min_G_surrogate
    else:
        raise ValueError('Improper surrogate trace_version') 
    
    surrogate = -(surrogate).mean(0) # (K, B)
        
    _update("surrogate", vJGv.mean(dim=0))
    _update("Jv_norm", j_norm_sq.mean(dim=0))
    _update("vG_norm", g_norm_sq.mean(dim=0))

    regularizations["vJGv_factor"] =  torch.abs(regularizations["surrogate"]-rank)
    regularizations["vJGv"] = ((regularizations["surrogate"]-rank)**2/(2 * rank))
    _update("recon", sum_except_batch((x - x1) ** 2) )
    _update("nll", (-latent.log_prob(z) - surrogate))
    regularizations["surrogate"] = regularizations["surrogate"]/rank

    return SurrogateOutput(surrogate, z, x1, regularizations)
 
def run_experiment(args_dict):
    experiment_name = args_dict['experiment_name']
    trace_version = args_dict['trace_version']
    #num_samples = args_dict['num_samples']
    #noise_level = args_dict['noise_value']
    hutchinson_sample = args_dict['hutchinson_sample']

    if args_dict['run_name'] is None:
        run_name = "_DT_"+datetime.datetime.now().__format__("%m_%d_%H_%M_%S")
    else:
        run_name = args_dict['run_name']+"_DT_"+datetime.datetime.now().__format__("%m_%d_%H_%M_%S")

    writer = SummaryWriter(log_dir=f"runs/{experiment_name}/{run_name}")
    src = args_dict["dst"] 
    dst = Path(f"runs/{experiment_name}/{run_name}/")

    # Create destination folder if it does not exist
    dst.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(src, str(dst)+"/code.py")
    print(f"Starting {run_name}")

    run = args_dict['run']
    # encoder, decoder, test_batch_OG = load_or_create_objects(
    #             path=f"./runs/{experiment_name}/meta/{run}/objects.pt",
    #             device=device,
    #             create_fn=create_objects,
    #         )
    hash_object = hashlib.sha256(run_name.encode())
    # Convert hash to integer and constrain to valid seed range
    seed = int(hash_object.hexdigest(), 16) % 10241024
    torch.manual_seed(seed)
    encoder, decoder, test_batch_OG = create_objects()
    test_batch = test_batch_OG[torch.randint(low=0, high=test_batch_size, size=(test_batch_size//10,))]
    #atch = make_batch(num_samples).to(device)

    def sample(n_samples):
        z = torch.randn(n_samples, latent_dim, device=device)
        return decoder(z)

    latent = torch.distributions.Independent(
        torch.distributions.Normal(
            loc=torch.zeros(latent_dim, device=device),
            scale=torch.ones(latent_dim, device=device),
        ),
        1
    )

    parameters = [*encoder.parameters(), *decoder.parameters()]
    optim = torch.optim.Adam(parameters, lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optim, T_max=n_steps
    )

    loss_history = []

    neigh_test = NearestNeighbors(n_neighbors=1)
    neigh_test.fit(test_batch)

    with trange(scheduler.last_epoch, n_steps) as pbar:
        for step in pbar:
            if step==n_steps-1:
                test_batch = test_batch_OG
            optim.zero_grad()
            #x = batch[torch.randint(low=0, high=num_samples, size=(batch_size,))]
            #x = x + noise_level*torch.randn_like(x) 
            x = make_batch(batch_size).to(device)

            surrogate = volume_change_surrogate(
                x, encoder, decoder, latent=latent, trace_space=args_dict['mode'], trace_version=trace_version, hutchinson_samples=hutchinson_sample
            )           
            loss = sum(args_dict['alphas'].get(entry,0)*surrogate.regularizations[entry] for entry in surrogate.regularizations.keys())
            
            for key in surrogate.regularizations.keys():
                writer.add_scalar(f"Training/{key}", surrogate.regularizations[f"{key}"].mean().item(), step)

            writer.add_scalar(f"Training/beta", beta, step)

            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(parameters, gradient_clip)
            
            if any(torch.any(torch.isnan(param.grad)) for param in parameters):
                print(f"WARNING: NaN gradient in {step=}, skipping this step.")
            else:
                optim.step()

            scheduler.step()

            if step % 100 == 0:
                with torch.no_grad():
                    nll_out_nll, nll_out_z, nll_out_x1, vol_change_enc, vol_change_dec, nll_out_regularizations = exact_nll(
                        test_batch, encoder, decoder, latent
                    )
                    reconstruction = ((test_batch - nll_out_x1) ** 2).sum(-1).mean(-1)

                    z = torch.randn(batch_size, latent_dim, device=device) 
                    z1 = encoder(decoder(z))
                    z_re_construction = ((z - z1) ** 2).sum(-1).mean(-1)

                    sampled = sample(len(test_batch)).cpu()
                    dist = neigh_test.kneighbors(sampled)
                    dist_of_sample_to_orig = dist[0].mean()

                    nll_average = -latent.log_prob(nll_out_z) - 0.5*(vol_change_enc+vol_change_dec)

                    # Log to TensorBoard
                    writer.add_scalar("Test/Reconstruction", reconstruction.item(), step)
                    writer.add_scalar("Test/NLL", nll_out_nll.mean().item(), step)
                    writer.add_scalar("Test/NLL_diff", torch.abs(nll_average-nll_out_nll).mean().item(), step)
                    writer.add_scalar("LR", scheduler.get_last_lr()[0], step)
                    writer.add_scalar("Test/sample_dist", dist_of_sample_to_orig, step)
                    writer.add_scalar("Test/z_recon", z_re_construction.item(), step)
                    writer.add_scalar("Test/z_std", nll_out_z.std().item(), step)
                    writer.add_scalar("Test/vol_change_enc", vol_change_enc.mean().item(), step)
                    writer.add_scalar("Test/vol_change_dec", vol_change_dec.mean().item(), step)
                    writer.add_scalar("Test/vol_diff", torch.abs(vol_change_enc-vol_change_dec).mean().item(), step)

                    loss_history.append({
                        "step" : step,
                        "reconstruction": reconstruction.item(),
                        "z_std" : nll_out_z.std().item(),
                        "nll": nll_out_nll.mean().item(),
                        'z_reconstruction': z_re_construction.item(),
                        "lr": scheduler.get_last_lr()[0],
                        'sample_dist': dist_of_sample_to_orig,
                    })


            if (step % (n_steps//5) == 0):
                with torch.no_grad():
                    latents_reps = encoder(test_batch)
                    reconstructed_test_batch = decoder(latents_reps).detach().cpu()
                    test_batch = test_batch.cpu()
                    sampled = sampled.cpu()
                    latents_reps = latents_reps.cpu()


                    fig1 = plot_data([test_batch, reconstructed_test_batch], 
                            [dict(label="True", s=4, alpha=1, edgecolors='none'), 
                            dict(label="Recon", s=3, alpha=0.5, edgecolors='none')],
                                title=f"True vs Recon\nReconstuction: {reconstruction:.1e}",
                                legend=True)

                    buf1 = io.BytesIO()
                    fig1.savefig(buf1, format="png", bbox_inches="tight")
                    buf1.seek(0)

                    img1 = torch.tensor(plt.imread(buf1)).permute(2, 0, 1)  # CHW
                    writer.add_image("Recon", img1, global_step=step)

                    plt.close(fig1)


                    # ---------- 2) True vs Sampled ----------
                    fig2 = plot_data([test_batch, sampled], 
                    [dict(label="True", s=4, alpha=1, edgecolors='none'), 
                    dict(label="FlowAE", s=3, alpha=0.3, edgecolors='none', color='black')],
                        title=f"True vs Sampled\n{dist_of_sample_to_orig=:.2f}",
                        legend=True)

                    buf2 = io.BytesIO()
                    fig2.savefig(buf2, format="png", bbox_inches="tight")
                    buf2.seek(0)

                    img2 = torch.tensor(plt.imread(buf2)).permute(2, 0, 1)  # CHW
                    writer.add_image("Sampling", img2, global_step=step)

                    plt.close(fig2)

                                        # ---------- 2) True vs Sampled ----------
                    

                    if latent_dim==2:
                        fig3, ax3 = plt.subplots(figsize=(5, 5))
                        ax3.scatter(*latents_reps.T, label="Latent_Dim", s=7, alpha=0.5, edgecolors='none', c = test_batch.sum(axis=1))
                    elif latent_dim==1:
                        fig3, ax3 = plt.subplots(figsize=(5, 5))
                        latents_2 = torch.hstack([latents_reps,torch.rand_like(latents_reps)])
                        ax3.scatter(*latents_2.T, label="Latent_Dim", s=7, alpha=0.5, edgecolors='none', c = latents_reps)
                    elif latent_dim==3:
                        fig3 = plt.figure()
                        ax3 = fig3.add_subplot(projection='3d')
                        ax3.scatter(*latents_reps.T, label="Latent_Dim", s=7, alpha=0.5, edgecolors='none', c = test_batch.sum(axis=1))


                    if latent_dim==4:
                        fig3 = plot_data([latents_reps], 
                                [dict(label="Latent_Dim", s=7, alpha=0.5, edgecolors='none', c = test_batch.sum(axis=1))],
                                    title=f"Latent_dim\nNLL: {nll_out_nll.mean():.2f}",
                                    legend=True)
                    else:
                        ax3.set_title(f"Latent_dim\nNLL: {nll_out_nll.mean():.2f}")
                        ax3.legend()

                    buf3 = io.BytesIO()
                    fig3.savefig(buf3, format="png", bbox_inches="tight")
                    buf3.seek(0)

                    img3 = torch.tensor(plt.imread(buf3)).permute(2, 0, 1)  # CHW
                    writer.add_image("Latents_rep", img3, global_step=step)

                    plt.close(fig3)


    
    hparams = {
        "trace_version" : args_dict['trace_version'],
        "run" : args_dict['run'],
        "mode": args_dict['mode'],
        **args_dict['alphas']
    }

    save_objects(encoder, decoder, test_batch, path=f"{dst}/objects.pt",)

    writer.add_hparams(hparams, loss_history[-1])
    writer.flush()
    # Close this writer
    writer.close()
    print(f"{run_name} Finished")

if __name__ == "__main__":
    experiment_name, dst = save_file()
       
    #mp.set_start_method('spawn')  # safer for PyTorch
    #beta_values = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512, 1024]
    #mode = 'latent'
    #num_samples = 100000
    noise_value = 0.01
    hutchinson_sample = 1
    #trace_versions = ["cond"]#,"enc"

    beta_values = [0.1,0.2,0.5,1,2,5,10,20,50,100,200,500,1000]
    mode = 'data'
    trace_versions = ["cond"]

    import time
    first_run = True
    max_parallel = len(beta_values)
    processes_alive = []
    for ii in range(10):
        for beta in beta_values:
            for trace_version in trace_versions:
                while len(processes_alive) >= max_parallel:
                        # remove finished processes
                        processes_alive = [p for p in processes_alive if p.is_alive()]
                        time.sleep(10)  # avoid busy waiting
                    
                args_dict = {"alphas" :{"nll":1,"recon":beta},
                            "trace_version" : trace_version,
                            "noise_value" : noise_value,
                            "hutchinson_sample":hutchinson_sample,
                            "mode":mode,
                            "run" : ii,
                            "run_name": f'{trace_version}_{mode}_rank_fix_recon_{beta}_run_{ii}',
                            "dst": dst,
                            "experiment_name":experiment_name}
        
                p = mp.Process(target=run_experiment, args=(args_dict,))
                p.start()
                processes_alive.append(p)

    for p in processes_alive:
        p.join()
