import math
from dataclasses import dataclass
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref
"""

This file closely follows the mamba_simple.py from the official Mamba implementation, and the mamba-minimal by @johnma2006.
The major differences are :
-the convolution is done with torch.nn.Conv1d
-the selective scan is done in PyTorch

A sequential version of the selective scan is also available for comparison.

- A Mamba model is composed of several layers, which are ResidualBlock.
- A ResidualBlock is composed of a MambaCrossBlock, a normalization, and a residual connection : ResidualBlock(x) = mamba(norm(x)) + x
- This leaves us with the MambaCrossBlock : its input x is (B, L, D) and its outputs y is also (B, L, D) (B=batch size, L=seq len, D=model dim).
First, we expand x into (B, L, 2*ED) (where E is usually 2) and split it into x and z, each (B, L, ED).
Then, we apply the short 1d conv to x, followed by an activation function (silu), then the SSM.
We then multiply it by silu(z).
See Figure 3 of the paper (page 8) for a visual representation of a MambaCrossBlock.

"""

@dataclass
class MambaCrossConfig:
    d_model: int # D
    n_layers: int
    dt_rank: Union[int, str] = 'auto'
    d_state: int = 16 # N in paper/comments
    expand_factor: int = 2 # E in paper/comments
    d_conv: int = 4
    modal_bias: float = 0.8

    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = "random" # "random" or "constant"
    dt_scale: float = 1.0
    dt_init_floor = 1e-4

    bias: bool = False
    conv_bias: bool = True

    pscan: bool = True # use parallel scan mode or sequential mode when training

    def __post_init__(self):
        self.d_inner = 1024

        self.x1_inner = 768
        self.x2_inner = 256

        self.x1_dt_rank = self.dt_rank
        self.x2_dt_rank = self.dt_rank

        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)

class MambaCrossModel(nn.Module):
    def __init__(self, config: MambaCrossConfig):
        super().__init__()

        self.config = config

        self.layers = nn.ModuleList([ResidualCrossBlock(config) for _ in range(config.n_layers)])

    def forward(self, x1, x2):
        # x : (B, L, D)

        # y : (B, L, D)

        for layer in self.layers:
            x = layer(x1, x2)

        return x
    
    def step(self, x, caches):
        # x : (B, L, D)
        # caches : [cache(layer) for all layers], cache : (h, inputs)

        # y : (B, L, D)
        # caches : [cache(layer) for all layers], cache : (h, inputs)

        for i, layer in enumerate(self.layers):

            x, caches[i] = layer.step(x, caches[i])

        return x, caches

class ResidualCrossBlock(nn.Module):
    def __init__(self, config: MambaCrossConfig):
        super().__init__()
        self.config = config
        self.mixer = MambaCrossBlock(config)
        self.norm1 = RMSNorm(config.d_model)
        self.norm2 = RMSNorm(config.d_model)
        self.Bias = nn.Parameter(torch.tensor(config.modal_bias))

    def forward(self, x1, x2):
        # x1, x2 : (B, L, D)

        # output : (B, L, D)
        output1 = self.mixer(self.norm1(x1), self.norm2(x2)) + x1*self.Bias + x2*(1-self.Bias)

        return output1
    
    def step(self, x, cache):
        # x : (B, D)
        # cache : (h, inputs)
                # h : (B, ED, N)
                # inputs: (B, ED, d_conv-1)

        # output : (B, D)
        # cache : (h, inputs)

        output, cache = self.mixer.step(self.norm1(x), cache)
        output = output + x
        return output, cache

class MambaCrossBlock(nn.Module):
    def __init__(self, config: MambaCrossConfig):
        super().__init__()

        self.config = config

        # projects block input from D to 2*ED (two branches)
        self.in_proj1 = nn.Linear(config.d_model, 3 * config.x1_inner, bias=config.bias)
        self.in_proj2 = nn.Linear(config.d_model, 3 * config.x2_inner, bias=config.bias)

        
        self.conv1d1 = nn.Conv1d(in_channels=config.x1_inner, out_channels=config.x1_inner, 
                              kernel_size=config.d_conv, bias=config.conv_bias, 
                              groups=config.x1_inner,
                              padding=config.d_conv - 1)

        self.conv1d2 = nn.Conv1d(in_channels=config.x2_inner, out_channels=config.x2_inner, 
                              kernel_size=config.d_conv, bias=config.conv_bias, 
                              groups=config.x2_inner,
                              padding=config.d_conv - 1)

        # projects x to input-dependent Δ, B, C
        self.x1_proj = nn.Linear(config.x1_inner, config.x1_dt_rank + 2 * config.d_state, bias=False)
        self.x2_proj = nn.Linear(config.x2_inner, config.x2_dt_rank + 2 * config.d_state, bias=False)

        # projects Δ from dt_rank to d_inner
        self.dt_proj1 = nn.Linear(config.x1_dt_rank, config.x2_inner, bias=True)
        self.dt_proj2 = nn.Linear(config.x2_dt_rank, config.x1_inner, bias=True)

        # dt initialization
        # dt weights
        dt_init_std1 = config.x1_dt_rank**-0.5 * config.dt_scale
        dt_init_std2 = config.x2_dt_rank**-0.5 * config.dt_scale
        if config.dt_init == "constant":
            nn.init.constant_(self.dt_proj1.weight, dt_init_std1)
            nn.init.constant_(self.dt_proj2.weight, dt_init_std2)
        elif config.dt_init == "random":
            nn.init.uniform_(self.dt_proj1.weight, -dt_init_std1, dt_init_std1)
            nn.init.uniform_(self.dt_proj2.weight, -dt_init_std2, dt_init_std2)
        else:
            raise NotImplementedError
        
        # dt bias
        dt1 = torch.exp(
            torch.rand(config.x2_inner) * (math.log(config.dt_max) - math.log(config.dt_min)) + math.log(config.dt_min)
        ).clamp(min=config.dt_init_floor)
        inv_dt1 = dt1 + torch.log(-torch.expm1(-dt1)) # inverse of softplus: https://github.com/pytorch/pytorch/issues/72759
        dt2 = torch.exp(
            torch.rand(config.x1_inner) * (math.log(config.dt_max) - math.log(config.dt_min)) + math.log(config.dt_min)
        ).clamp(min=config.dt_init_floor)
        inv_dt2 = dt2 + torch.log(-torch.expm1(-dt2))
        with torch.no_grad():
            self.dt_proj1.bias.copy_(inv_dt1)
            self.dt_proj2.bias.copy_(inv_dt2)
        self.Bias =  nn.Parameter(torch.tensor(config.modal_bias-config.modal_bias+0.5))

        # S4D real initialization
        A1 = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(config.x1_inner, 1)
        A2 = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(config.x2_inner, 1)
        self.A1_log = nn.Parameter(torch.log(A1)) 
        self.A2_log = nn.Parameter(torch.log(A2)) 
        self.A1b_log = nn.Parameter(torch.log(A1)) 
        self.A2b_log = nn.Parameter(torch.log(A2)) 

        # projects block output from ED back to D
        self.out_proj1 = nn.Linear(config.x1_inner, config.d_model, bias=config.bias)
        self.out_proj2 = nn.Linear(config.x2_inner, config.d_model, bias=config.bias)

    def forward(self, x1, x2):
        # x : (B, L, D)
        
        # y : (B, L, D)

        _B, L, _ = x1.shape

        x1 = self.in_proj1(x1) # (B, L, 2*ED)
        x2 = self.in_proj2(x2) # (B, L, 2*ED)
        x1, t1, z1 = x1.chunk(3, dim=-1) # (B, L, ED), (B, L, ED)
        x2, t2, z2 = x2.chunk(3, dim=-1) # (B, L, ED), (B, L, ED)

        _, _D1, _ = x1.shape
        _, _D2, _ = x2.shape
        # x branch

        
        x1 = x1.transpose(1, 2) # (B, ED, L)
        x1 = self.conv1d1(x1)[:, :, :L] # depthwise convolution over time, with a short filter
        x1 = x1.transpose(1, 2) # (B, L, ED)

        x2 = x2.transpose(1, 2) # (B, ED, L)
        x2 = self.conv1d2(x2)[:, :, :L] # depthwise convolution over time, with a short filter
        x2 = x2.transpose(1, 2) # (B, L, ED)

        delta, B, C = torch.split(self.x2_proj(x2), [self.config.x2_dt_rank, self.config.d_state, self.config.d_state], dim=-1) # (B, L, dt_rank), (B, L, N), (B, L, N)
        delta = F.softplus(self.dt_proj2(delta)) # (B, L, ED)
        delta = delta.contiguous().float().transpose(1, 2)
        B = B.transpose(1, 2).float().view(_B, 1, self.config.d_state, L)
        C = C.transpose(1, 2).float().view(_B, 1, self.config.d_state, L)

        x1 = x1.transpose(1, 2)
        A1 = -torch.exp(self.A1_log.float()) # (ED, N)
        y1 = selective_scan_fn(x1, delta, A1, B, C, D=None, z=None, return_last_state=False,)

        y1 = y1.transpose(1, 2)
        del A1
        A1b = -torch.exp(self.A1b_log.float()) # (ED, N)
        y1b = selective_scan_fn(torch.flip(x1,dims=[-1]), delta, A1b, B, C, D=None, z=None, return_last_state=False,)
        y1b = torch.flip(y1b,dims=[-1])

        y1b = y1b.transpose(1, 2)

        y1 = (y1 + y1b + t1) * F.silu(z1)

        del z1
        del y1b

        x1 = x1.transpose(1, 2)
        delta, B, C = torch.split(self.x1_proj(x1), [self.config.x1_dt_rank, self.config.d_state, self.config.d_state], dim=-1) # (B, L, dt_rank), (B, L, N), (B, L, N)
        del x1
        delta = F.softplus(self.dt_proj1(delta)) # (B, L, ED)
        delta = delta.contiguous().float().transpose(1, 2)
        B = B.transpose(1, 2).float().view(_B, 1, self.config.d_state, L)
        C = C.transpose(1, 2).float().view(_B, 1, self.config.d_state, L)
        x2 = x2.transpose(1, 2)
        A2 = -torch.exp(self.A2_log.float()) # (ED, N)

        y2 = selective_scan_fn(x2, delta, A2, B, C, D=None, z=None, return_last_state=False,)
        y2 = y2.transpose(1, 2)
        del A2
        A2b = -torch.exp(self.A2b_log.float()) # (ED, N)

        y2b = selective_scan_fn(torch.flip(x2,dims=[-1]), delta, A2b, B, C, D=None, z=None, return_last_state=False,)

        del A2b
        del delta
        del B
        del C
        del x2

        y2b = torch.flip(y2b,dims=[-1])
        y2b = y2b.transpose(1, 2)

        y2 = (y2 + y2b + t2) * F.silu(z2)

        del z2
        del y2b

        return (self.out_proj1(y1)*self.Bias + self.out_proj2(y2)*(1-self.Bias)) # (B, L, D)
    
    def ssm(self, x):
        # x : (B, L, ED)

        # y : (B, L, ED)
        _B, _L, _D = x.shape
        A = -torch.exp(self.A_log.float()) # (ED, N)
        D = self.D.float()

        delta, B, C = torch.split(self.x_proj(x), [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1) # (B, L, dt_rank), (B, L, N), (B, L, N)
        delta = F.softplus(self.dt_proj(delta)) # (B, L, ED)
        delta = delta.contiguous().float().transpose(1, 2)
        B = B.transpose(1, 2).float().view(_B, 1, self.config.d_state, _L)
        C = C.transpose(1, 2).float().view(_B, 1, self.config.d_state, _L)
        x = x.transpose(1, 2)
        if self.config.pscan:
            y = selective_scan_fn(x, delta, A, B, C, D, z=None, return_last_state=False,)
        else:
            y = selective_scan_fn(x, delta, A, B, C, D, z=None, return_last_state=False,)

        return y.transpose(1, 2)
    
    def selective_scan(self, x, delta, A, B, C, D):
        # x : (B, L, ED)
        # Δ : (B, L, ED)
        # A : (ED, N)
        # B : (B, L, N)
        # C : (B, L, N)
        # D : (ED)

        # y : (B, L, ED)

        deltaA = torch.exp(delta.unsqueeze(-1) * A) # (B, L, ED, N)
        del A
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2) # (B, L, ED, N)

        BX = deltaB * (x.unsqueeze(-1)) # (B, L, ED, N)
        del B
        
        y = pscan(deltaA, BX)
        del deltaA
        del BX
        y = (y @ C.unsqueeze(-1)).squeeze(3) # (B, L, ED, N) @ (B, L, N, 1) -> (B, L, ED, 1)

        y = y + D * x

        return y
    
    def selective_scan_seq(self, x, delta, A, B, C, D):
        # x : (B, L, ED)
        # Δ : (B, L, ED)
        # A : (ED, N)
        # B : (B, L, N)
        # C : (B, L, N)
        # D : (ED)

        # y : (B, L, ED)

        _, L, _ = x.shape

        deltaA = torch.exp(delta.unsqueeze(-1) * A) # (B, L, ED, N)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2) # (B, L, ED, N)

        BX = deltaB * (x.unsqueeze(-1)) # (B, L, ED, N)

        h = torch.zeros(x.size(0), self.config.d_inner, self.config.d_state, device=deltaA.device) # (B, ED, N)
        hs = []

        for t in range(0, L):
            h = deltaA[:, t] * h + BX[:, t]
            hs.append(h)
            
        hs = torch.stack(hs, dim=1) # (B, L, ED, N)

        y = (hs @ C.unsqueeze(-1)).squeeze(3) # (B, L, ED, N) @ (B, L, N, 1) -> (B, L, ED, 1)

        y = y + D * x

        return y
    
    # -------------------------- inference -------------------------- #
    """
    Concerning auto-regressive inference

    The cool part of using Mamba : inference is constant wrt to sequence length
    We just have to keep in cache, for each layer, two things :
    - the hidden state h (which is (B, ED, N)), as you typically would when doing inference with a RNN
    - the last d_conv-1 inputs of the layer, to be able to compute the 1D conv which is a convolution over the time dimension
      (d_conv is fixed so this doesn't incur a growing cache as we progress on generating the sequence)
      (and d_conv is usually very small, like 4, so we just have to "remember" the last 3 inputs)

    Concretely, these two quantities are put inside a cache tuple, and are named h and inputs respectively.
    h is (B, ED, N), and inputs is (B, ED, d_conv-1)
    The MambaCrossBlock.step() receives this cache, and, along with outputing the output, alos outputs the updated cache for the next call.

    The cache object is initialized as follows : (None, torch.zeros()).
    When h is None, the selective scan function detects it and start with h=0.
    The torch.zeros() isn't a problem (it's same as just feeding the input, because the conv1d is padded)

    As we need one such cache variable per layer, we store a caches object, which is simply a list of cache object. (See mamba_lm.py)
    """
    
    def step(self, x, cache):
        # x : (B, D)
        # cache : (h, inputs)
                # h : (B, ED, N)
                # inputs : (B, ED, d_conv-1)
        
        # y : (B, D)
        # cache : (h, inputs)
        
        h, inputs = cache
        
        xz = self.in_proj(x) # (B, 2*ED)
        x, z = xz.chunk(2, dim=1) # (B, ED), (B, ED)

        # x branch
        x_cache = x.unsqueeze(2)
        x = self.conv1d(torch.cat([inputs, x_cache], dim=2))[:, :, self.config.d_conv-1] # (B, ED)

        x = F.silu(x)
        y, h = self.ssm_step(x, h)

        # z branch
        z = F.silu(z)

        output = y * z
        output = self.out_proj(output) # (B, D)

        # prepare cache for next call
        inputs = torch.cat([inputs[:, :, 1:], x_cache], dim=2) # (B, ED, d_conv-1)
        cache = (h, inputs)
        
        return output, cache

    def ssm_step(self, x, h):
        # x : (B, ED)
        # h : (B, ED, N)

        # y : (B, ED)
        # h : (B, ED, N)

        A = -torch.exp(self.A_log.float()) # (ED, N)
        D = self.D.float()

        deltaBC = self.x_proj(x) # (B, dt_rank+2*N)

        delta, B, C = torch.split(deltaBC, [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1) # (B, dt_rank), (B, N), (B, N)
        delta = F.softplus(self.dt_proj(delta)) # (B, ED)

        deltaA = torch.exp(delta.unsqueeze(-1) * A) # (B, ED, N)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(1) # (B, ED, N)

        BX = deltaB * (x.unsqueeze(-1)) # (B, ED, N)

        if h is None:
            h = torch.zeros(x.size(0), self.config.d_inner, self.config.d_state, device=deltaA.device) # (B, ED, N)

        h = deltaA * h + BX # (B, ED, N)

        y = (h @ C.unsqueeze(-1)).squeeze(2) # (B, ED, N) @ (B, N, 1) -> (B, ED, 1)

        y = y + D * x

        return y, h.squeeze(1)


# taken straight from https://github.com/johnma2006/mamba-minimal/blob/master/model.py
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()

        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

        return output


class GatedMLPBlock(nn.Module):
    """
    Gated MLP Block class.

    This class represents a gated MLP block, which consists of three linear layers.
    The input dimension is the size of the input tensor, and the hidden dimension is the size of the hidden layer.

    Args:
        input_dim (int): The size of the input tensor.
        hidden_dim (int): The size of the hidden layer.

    Attributes:
        linear1 (nn.Linear): The first linear layer.
        linear2 (nn.Linear): The second linear layer.
        linear3 (nn.Linear): The third linear layer.
    """

    def __init__(self, input_dim, hidden_dim):
        super(GatedMLPBlock, self).__init__()
        self.linear1 = nn.Linear(input_dim, hidden_dim)
        self.linear2 = nn.Linear(input_dim, hidden_dim)
        self.linear3 = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        """
        Forward pass of the GatedMLPBlock.

        Applies the gated MLP block to the input tensor.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            torch.Tensor: The output tensor after applying the gated MLP block.
        """
        output = torch.sigmoid(self.linear1(x))
        gate = F.gelu(output)
        combined = gate * self.linear2(x)
        return self.linear3(combined)