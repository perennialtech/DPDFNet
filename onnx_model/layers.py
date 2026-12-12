import math
import einops
import torch
import torch.nn as nn
from typing import Optional, Final, Callable, Tuple, Union, List
from torch import Tensor

from model import modules
from model.init_norms import InitMagNorm, InitSpecNorm


def get_mag(x: Tensor) -> Tensor:
    return get_pow(x).sqrt()


def get_pow(x: Tensor) -> Tensor:
    assert x.shape[-1] == 2
    return (x**2).sum(dim=-1)


def checked_state(layer, state):
    if state.numel() != layer.state_size():
        raise ValueError(
            f"State size mismatch in {type(layer).__name__}: "
            f"expected {layer.state_size()}, got {state.numel()}"
        )
    return state.reshape(-1)


class Stateful:
    """State order must follow execution order, including delayed spectra."""

    def state_size(self):
        return sum(layer.state_size() for layer in self.state_layers() if not isinstance(layer, nn.Identity))

    def initial_state(self, state=None, device=None, dtype=torch.float32):
        if state is not None:
            return checked_state(self, state)
        chunks = [
            layer.initial_state(device=device, dtype=dtype)
            for layer in self.state_layers()
            if not isinstance(layer, nn.Identity)
        ]
        return torch.cat(chunks) if chunks else torch.zeros(0, device=device, dtype=dtype)


class CyclicBuffer(nn.Module):
    def __init__(self, shape: list, time_steps: int, delay_frames: int = 0, time_dim: int = 2):
        super().__init__()
        if time_steps < 1:
            raise ValueError("time_steps must be >= 1")
        if delay_frames < 0:
            raise ValueError("delay_frames must be >= 0")

        self.time_steps = int(time_steps)
        self.delay_frames = int(delay_frames)
        self.time_dim = int(time_dim)
        self.capacity = self.time_steps + self.delay_frames

        shape = list(shape)

        if self.time_dim < 0:
            self.time_dim = len(shape) + self.time_dim
        if not (0 <= self.time_dim < len(shape)):
            raise ValueError(f"time_dim={time_dim} out of range for shape with {len(shape)} dims.")

        shape[self.time_dim] = self.capacity

        dims = list(range(len(shape)))
        dims.remove(self.time_dim)
        self.shape_tf = (self.capacity, *(shape[d] for d in dims))
        self._state_size = math.prod(self.shape_tf)

    def state_size(self) -> int:
        return self._state_size

    def initial_state(
        self,
        state: Optional[Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        if state is None:
            return torch.zeros(self._state_size, dtype=dtype, device=device)
        return checked_state(self, state)

    def reset(self):
        pass  # All history belongs to the caller.

    def forward(
        self, x: torch.Tensor, state: Optional[Tensor] = None, offset: int = 0
    ) -> Union[Tensor, Tuple[Tensor, Tensor, int]]:
        if x.dim() != len(self.shape_tf):
            raise ValueError(f"Expected input with {len(self.shape_tf)} dims, got {x.dim()} dims.")

        if x.shape[self.time_dim] != 1:
            raise ValueError(
                f"Input must have a single frame along time_dim={self.time_dim}; got {x.shape[self.time_dim]}."
            )

        x_tf = x.movedim(self.time_dim, 0)  # shape: [1, ...]
        if state is None:
            buf = x_tf.new_zeros(self.shape_tf)
        else:
            end = offset + self._state_size
            buf = checked_state(self, state[offset:end]).view(self.shape_tf)

        buf_next = torch.cat([buf[1:], x_tf], dim=0)

        out_tf = buf_next[: self.time_steps]
        out = out_tf.movedim(0, self.time_dim)
        if state is None:
            return out
        state_out = buf_next.reshape(-1)
        return out, state_out, offset + self._state_size


class DPRNNBlock(Stateful, nn.Module):
    """
    A single dual-path RNN block. Assumes input channels == hidden_dim.
    Input / output shape: (B=1, hidden_dim, T=1, F)
    """

    def __init__(
        self,
        num_feat: int,
        hidden_dim: int,
        stateful: bool = True,
    ):
        super(DPRNNBlock, self).__init__()
        self.num_feat = num_feat
        self.hidden_dim = hidden_dim
        self.stateful = stateful

        # Intra-chunk (feature) RNN: bidirectional
        self.intra_gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.fc_intra = nn.Linear(hidden_dim * 2, hidden_dim)
        self.ln_intra = nn.LayerNorm(hidden_dim)

        # Inter-chunk (time) RNN: unidirectional
        self.inter_gru = GRUCellInternalState(hidden_dim, hidden_dim, batch_size=num_feat)
        self.fc_inter = nn.Linear(hidden_dim, hidden_dim)
        self.ln_inter = nn.LayerNorm(hidden_dim)

    def state_layers(self):
        return (self.inter_gru,)

    def forward(
        self, inputs: torch.Tensor, state: Optional[Tensor] = None, offset: int = 0
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tensor, int]]:
        """
        Forward pass through one DPRNN block.
        Args:
            inputs: Tensor of shape (B=1, hidden_dim, T=1, F)
        Returns:
            Tensor of same shape
        """
        B, C, T, F = inputs.shape
        assert C == self.hidden_dim, f"Channel dim must equal hidden_dim ({self.hidden_dim}), got {C}"

        # Intra-chunk (feature) RNN
        x_intra = einops.rearrange(inputs, "b c t f -> (b t) f c")  # -> (B*T, F, C)
        x_intra, _ = self.intra_gru(x_intra)
        x_intra = self.ln_intra(self.fc_intra(x_intra))  # -> (B*T, F, hidden_dim)
        x_intra = einops.rearrange(x_intra, "(b t) f c -> b c t f", b=B, t=T, f=F)  # -> (B=1, C, T=1, F)
        x = inputs + x_intra  # residual

        # Inter-chunk (time) RNN
        x_inter = einops.rearrange(x, "b c t f -> (b f t) c")  # -> (B*F*T, C)
        if state is None:
            x_inter = self.inter_gru(x_inter)
            inter_state_out = None
        else:
            x_inter, inter_state_out, offset = self.inter_gru(x_inter, state=state, offset=offset)
        x_inter = self.ln_inter(self.fc_inter(x_inter))  # -> (B*F*T, hidden_dim)
        x_inter = einops.rearrange(x_inter, "(b f t) c -> b c t f", b=B, t=T, f=F)  # -> (B=1, C, T=1, F)
        y = x + x_inter  # residual
        if state is None:
            return y
        return y, inter_state_out, offset


class DPRNN(Stateful, nn.Module):
    """
    Stacks multiple DPRNNBlock modules, with input/output channel projection.
    Input shape:  (B, ch_in,  T, F)
    Output shape: (B, ch_out, T, F)
    """

    def __init__(
        self,
        num_feat: int,
        ch_in: int,
        hidden_dim: int,
        ch_out: int,
        num_blocks: int = 6,
        stateful: bool = True,
    ):
        super(DPRNN, self).__init__()
        # project input channels -> hidden_dim
        if ch_in == hidden_dim:
            self.input_proj = nn.Identity()
        else:
            self.input_proj = nn.Conv2d(ch_in, hidden_dim, kernel_size=1)

        # stack of DPRNN blocks (each expects hidden_dim channels)
        self.blocks = nn.ModuleList(
            [
                DPRNNBlock(
                    num_feat=num_feat,
                    hidden_dim=hidden_dim,
                    stateful=stateful,
                )
                for _ in range(num_blocks)
            ]
        )

        # project hidden_dim -> output channels
        if hidden_dim == ch_out:
            self.output_proj = nn.Identity()
        else:
            self.output_proj = nn.Conv2d(hidden_dim, ch_out, kernel_size=1)

    def state_layers(self):
        return self.blocks

    def forward(
        self, inputs: torch.Tensor, state: Optional[Tensor] = None, offset: int = 0
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Tensor, int]]:
        """
        Args:
            inputs: Tensor of shape (B, ch_in, T, F)
        Returns:
            Tensor of shape (B, ch_out, T, F)
        """
        x = self.input_proj(inputs)
        state_out_chunks: List[Tensor] = []
        for block in self.blocks:
            if state is None:
                x = block(x)
            else:
                x, block_state_out, offset = block(x, state=state, offset=offset)
                state_out_chunks.append(block_state_out)
        x = self.output_proj(x)
        if state is None:
            return x
        state_out = torch.cat(state_out_chunks, dim=0) if state_out_chunks else state.new_zeros(0)
        return x, state_out, offset


class MagnitudeMask(nn.Module):
    """The 8 and 48 kHz decoders already predict a mask per frequency bin."""

    def __init__(self, freq_bins: int):
        super().__init__()
        self.spec_buffer = CyclicBuffer([1, 1, 1, freq_bins, 2], 1, delay_frames=2)

    def state_size(self):
        return self.spec_buffer.state_size()

    def initial_state(self, state=None, device=None, dtype=torch.float32):
        return self.spec_buffer.initial_state(state, device, dtype)

    def forward(self, spec, mask, state=None, offset=0):
        if mask.shape[-1] != spec.shape[-2]:
            raise ValueError(
                f"Mask/spec frequency mismatch: mask F={mask.shape[-1]}, spec F={spec.shape[-2]}"
            )
        if state is None:
            return self.spec_buffer(spec) * mask.unsqueeze(-1)
        buffered, state_out, offset = self.spec_buffer(spec, state, offset)
        return buffered * mask.unsqueeze(-1), state_out, offset


class Mask(modules.Mask):
    def __init__(self, erb_inv_fb: Tensor, post_filter: bool = False, eps: float = 1e-12):
        super().__init__(erb_inv_fb, post_filter, eps)
        self.spec_buffer = CyclicBuffer([1, 1, 1, erb_inv_fb.shape[1], 2], 1, delay_frames=2)

    def state_size(self):
        return self.spec_buffer.state_size()

    def initial_state(self, state=None, device=None, dtype=torch.float32):
        return self.spec_buffer.initial_state(state, device, dtype)

    def forward(self, spec, mask, atten_lim=None, state=None, offset=0):
        if state is None:
            return super().forward(self.spec_buffer(spec), mask, atten_lim)
        buffered, state_out, offset = self.spec_buffer(spec, state, offset)
        return super().forward(buffered, mask, atten_lim), state_out, offset


class ErbNorm(nn.Module):
    empirical = False

    def __init__(self, num_feat, alpha, eps=1e-12, stateful=False, dynamic_var=False):
        super().__init__()
        self.num_feat = num_feat
        self.alpha = alpha
        self.eps = eps
        self.stateful = stateful
        # The 16 kHz state layout contains a mean only.
        self.dynamic_var = self.empirical and dynamic_var
        if self.empirical:
            mu = InitMagNorm().get_ampirical_mu_0(num_feat)
            self.register_buffer("var0", torch.full((1, 1, num_feat), 40**2), persistent=False)
        else:
            mu = InitMagNorm().get_heiuristic_mu_0(num_feat)
        self.register_buffer("mu0", mu.view(1, 1, num_feat), persistent=False)

    def state_size(self):
        return 2 * self.num_feat if self.dynamic_var else self.num_feat

    def initial_state(self, state=None, device=None, dtype=torch.float32):
        if state is not None:
            return checked_state(self, state)
        values = self.mu0.flatten()
        if self.dynamic_var:
            values = torch.cat((values, self.var0.flatten()))
        return values.to(device=device, dtype=dtype, copy=True)

    def reset(self):
        pass  # All history belongs to the caller.

    def forward(self, x, state=None, offset=0):
        assert x.ndim == 3, "Expected magnitude features [B, T, F]"
        end = offset + self.state_size()
        if state is None:
            mu = self.mu0
        else:
            history = checked_state(self, state[offset:end])
            mu = history[: self.num_feat].view_as(self.mu0)
        mu = self.alpha * mu + (1 - self.alpha) * x
        diff = x - mu
        if self.empirical:
            var = self.var0
            if self.dynamic_var:
                if state is not None:
                    var = history[self.num_feat :].view_as(mu)
                var = self.alpha * var + (1 - self.alpha) * diff.square()
            normalized = diff / (var.sqrt() + self.eps)
        else:
            normalized = diff / 40.0
        if state is None:
            return normalized
        out = torch.cat((mu.flatten(), var.flatten())) if self.dynamic_var else mu.flatten()
        return normalized, out, end


class MagNorm48(ErbNorm):
    empirical = True


class SpecNorm(nn.Module):
    empirical = False

    def __init__(self, num_feat, alpha, eps=1e-12, stateful=False):
        super().__init__()
        self.num_feat = num_feat
        self.alpha = alpha
        self.eps = eps
        self.stateful = stateful
        init = InitSpecNorm()
        scale = init.get_ampirical_s_0(num_feat) if self.empirical else init.get_heiuristic_s_0(num_feat)
        self.register_buffer("s0", scale.view(1, 1, num_feat), persistent=False)

    def state_size(self):
        return self.num_feat

    def initial_state(self, state=None, device=None, dtype=torch.float32):
        if state is not None:
            return checked_state(self, state)
        return self.s0.flatten().to(device=device, dtype=dtype, copy=True)

    def reset(self):
        pass  # All history belongs to the caller.

    def forward(self, x, state=None, offset=0):
        assert x.ndim == 4, "Expected spectral features [B, T, F, 2]"
        end = offset + self.num_feat
        prev = self.s0 if state is None else checked_state(self, state[offset:end]).view_as(self.s0)
        scale = self.alpha * prev + (1 - self.alpha) * get_mag(x)
        normalized = x / (scale + self.eps).sqrt().unsqueeze(-1)
        if state is None:
            return normalized
        return normalized, scale.flatten(), end


class SpecNorm48(SpecNorm):
    empirical = True


class Conv2dNormAct(modules.Conv2dNormAct):
    buffered = True


class GroupedLinearEinsum(modules.GroupedLinearEinsum):
    def forward(self, x: Tensor) -> Tensor:
        leading = x.shape[:-1]  # e.g. (B,) or (B, T)
        x = x.reshape(-1, self.groups, self.ws)  # [N, G, I/G]
        x = (x.unsqueeze(-2) @ self.weight).squeeze(-2)  # [N, G, H/G]
        x = x.reshape(leading + torch.Size([self.hidden_size]))  # [..., H]
        return x + self.bias


class GroupedLinear(modules.GroupedLinear):
    def forward(self, x: Tensor) -> Tensor:
        outputs: List[Tensor] = []
        input_splits = torch.split(x, self.input_size, dim=-1)
        for layer, x_split in zip(self.layers, input_splits):
            outputs.append(layer(x_split))
        output = torch.cat(outputs, dim=-1)
        if self.shuffle:
            orig_shape = output.shape
            output = output.view(-1, self.hidden_size, self.groups).transpose(-1, -2).reshape(orig_shape)
        return output


def convert_grouped_linear_to_einsum(module: nn.Module) -> nn.Module:
    """Recursively replace every GroupedLinear with a GroupedLinearEinsum.

    Stack weights for a single batched matrix multiplication.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, GroupedLinear):
            if child.shuffle:
                raise ValueError(
                    f"Cannot convert '{name}': GroupedLinear with shuffle=True "
                    "has no GroupedLinearEinsum equivalent."
                )
            G = child.groups
            I = child.input_size * G  # child.input_size is per-group
            H = child.hidden_size * G  # child.hidden_size is per-group
            einsum = GroupedLinearEinsum(I, H, G)
            with torch.no_grad():
                einsum.weight.copy_(torch.stack([l.weight.T for l in child.layers], dim=0))
                einsum.bias.copy_(torch.cat([l.bias for l in child.layers], dim=0))
            setattr(module, name, einsum)
        else:
            convert_grouped_linear_to_einsum(child)
    return module


class SqueezedGRU_S(Stateful, nn.Module):
    input_size: Final[int]
    hidden_size: Final[int]

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: Optional[int] = None,
        num_layers: int = 1,
        linear_groups: int = 8,
        gru_skip_op: Optional[Callable[..., torch.nn.Module]] = None,
        linear_act_layer: Callable[..., torch.nn.Module] = nn.Identity,
        group_linear_layer: Callable[..., torch.nn.Module] = GroupedLinearEinsum,
        stateful: bool = False,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.linear_in = nn.Sequential(
            group_linear_layer(input_size, hidden_size, linear_groups), linear_act_layer()
        )
        self.stateful = stateful
        self.gru = nn.ModuleList([GRUCellInternalState(hidden_size, hidden_size) for _ in range(num_layers)])
        self.gru_skip = gru_skip_op() if gru_skip_op is not None else None
        if output_size is not None:
            self.linear_out = nn.Sequential(
                group_linear_layer(hidden_size, output_size, linear_groups), linear_act_layer()
            )
        else:
            self.linear_out = nn.Identity()

    def state_layers(self):
        return self.gru

    def forward(
        self, inputs: Tensor, state: Optional[Tensor] = None, offset: int = 0
    ) -> Union[Tensor, Tuple[Tensor, Tensor, int]]:
        x = self.linear_in(inputs)
        state_out_chunks: List[Tensor] = []
        for gru_cell in self.gru:
            if state is None:
                x = gru_cell(x)
            else:
                x, gru_state_out, offset = gru_cell(x, state=state, offset=offset)
                state_out_chunks.append(gru_state_out)
        x = self.linear_out(x)
        if self.gru_skip is not None:
            x = x + self.gru_skip(inputs)
        if state is None:
            return x
        state_out = torch.cat(state_out_chunks, dim=0) if state_out_chunks else state.new_zeros(0)
        return x, state_out, offset


class GRUCellInternalState(nn.Module):
    def __init__(self, input_size: int, units: int, batch_size: int = 1):
        super().__init__()
        self.units = units
        self.batch_size = batch_size
        self.grucell = nn.GRUCell(input_size=input_size, hidden_size=units)

    def state_size(self) -> int:
        return self.batch_size * self.units

    def initial_state(
        self,
        state: Optional[Tensor] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        if state is not None:
            return checked_state(self, state)
        return torch.zeros(self.state_size(), dtype=dtype, device=device)

    def reset(self):
        pass  # All history belongs to the caller.

    def forward(
        self, inputs: Tensor, state: Optional[Tensor] = None, offset: int = 0
    ) -> Union[Tensor, Tuple[Tensor, Tensor, int]]:
        """
        inputs: (B=1, units)
        """
        if state is None:
            h_prev = inputs.new_zeros(inputs.shape[0], self.units)
            return self.grucell(inputs, h_prev)

        if inputs.shape[0] != self.batch_size:
            raise ValueError(
                f"GRUCellInternalState expected batch_size={self.batch_size}, got {inputs.shape[0]}"
            )
        end = offset + self.state_size()
        h_flat = state[offset:end]
        if h_flat.numel() != self.state_size():
            raise ValueError(
                f"Insufficient state size in GRUCellInternalState: need {self.state_size()}, got {h_flat.numel()}"
            )
        h_prev = h_flat.view(self.batch_size, self.units)
        y = self.grucell(inputs, h_prev)
        state_out = y.reshape(-1)
        return y, state_out, end
