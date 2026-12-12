from typing import Final, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor
from .layers import CyclicBuffer, Stateful


from model.multiframe import (
    MfMvdr,
    MfWf,
    MultiFrameModule,
    _tik_reg,
    df_real,
)


class DF(Stateful, MultiFrameModule):
    """Deep Filtering."""

    conj: Final[bool]

    def __init__(
        self, freq_bins: int, num_freqs: int, frame_size: int, lookahead: int = 0, conj: bool = False
    ):
        super().__init__(num_freqs, frame_size, lookahead)
        self.conj = conj
        self.spec_buffer = CyclicBuffer(
            shape=[1, 1, 1, freq_bins, 2], time_steps=frame_size, delay_frames=0, time_dim=2
        )
        self.coefs_buffer = CyclicBuffer(
            shape=[1, 5, 1, num_freqs, 2], time_steps=1, delay_frames=2, time_dim=2
        )

    def state_layers(self):
        return self.coefs_buffer, self.spec_buffer

    def initial_state(self, state=None, device=None, dtype=torch.float32):
        if state is not None:
            state = state.to(device=device, dtype=dtype)
        return super().initial_state(state, device, dtype)

    def forward(
        self, spec: Tensor, coefs: Tensor, state: Optional[Tensor] = None, offset: int = 0
    ) -> Union[Tensor, Tuple[Tensor, Tensor, int]]:
        if state is None:
            taps = self.coefs_buffer(coefs)
            history = self.spec_buffer(spec)
        else:
            taps, coef_state, offset = self.coefs_buffer(coefs, state, offset)
            history, spec_state, offset = self.spec_buffer(spec, state, offset)

        # Filter the low bands and retain the center frame above the cutoff.
        low = df_real(history[..., : self.num_freqs, :], taps.transpose(1, 2))
        high = history[:, :, 2:3, self.num_freqs :]
        enhanced = torch.cat((low.unsqueeze(1), high), dim=3)
        if state is None:
            return enhanced
        return enhanced, torch.cat((coef_state, spec_state)), offset


def compute_corr(X: Tensor, N: int):
    Xw = F.pad(X, (0, 0, N - 1, 0)).unfold(1, N, 1)
    Rxx = torch.einsum("...n,...m->...mn", Xw, Xw.conj())
    return Rxx


def compute_ideal_wf(
    rxx_via_rssrnn=True, cholesky_decomp=False, inverse=True, enforce_constraints=True, manual=False
):
    from icecream import ic, install

    import libdf
    from df.config import config
    from df.io import load_audio, save_audio
    from df.model import ModelParams

    torch.set_printoptions(linewidth=140)

    ORDER = 5
    DLOAD = 1e-7
    EPS = 1e-8
    if cholesky_decomp and inverse:
        DLOAD = 1e-4
        EPS = 1e-5

    install()
    ic.includeContext = True

    config.use_defaults(allow_reload=True)
    p = ModelParams()
    p.fft_size = 96
    p.hop_size = 24
    p.sr = 24000
    n_freqs = p.fft_size // 2 + 1

    df = libdf.DF(sr=p.sr, fft_size=p.fft_size, hop_size=p.hop_size, nb_bands=p.nb_erb)
    s = load_audio("assets/clean_freesound_33711.wav", p.sr, num_frames=5 * p.sr)[0].mean(0, keepdim=True)
    n = load_audio("assets/noise_freesound_2530.wav", p.sr, num_frames=5 * p.sr)[0].mean(0, keepdim=True)
    x = s + n
    save_audio("out/noisy.wav", x, p.sr)

    wf = MfWf(
        n_freqs,
        ORDER,
        cholesky_decomp=cholesky_decomp,
        inverse=inverse,
        enforce_constraints=enforce_constraints,
    )

    X, S, N = [torch.from_numpy(df.analysis(x.numpy())) for x in (x, s, n)]
    Xw = F.pad(X, (0, 0, ORDER - 1, 0)).unfold(1, ORDER, 1)
    Rss, Rnn, Rxx = [compute_corr(A, ORDER) for A in (S, N, X)]
    ifc = Rss[..., -1]
    Rnn = _tik_reg(Rnn, DLOAD, EPS)
    if rxx_via_rssrnn:
        # Adding these is slightly better compared to estimating Rxx from X
        Rxx = Rss + Rnn
    else:
        Rxx = _tik_reg(Rxx, DLOAD, EPS)
    A = Rxx
    if inverse:
        A = torch.linalg.inv(A)
    if cholesky_decomp:
        A, info = torch.linalg.cholesky_ex(A)
        print("Number of errors during cholesky_decomp:", torch.where(info > 0, 1, 0).sum())
    ic(A.abs().mean())
    # Manual way
    if manual:
        w = torch.einsum("...nm,...m->...n", A, ifc)
        Y = torch.einsum("...fn,...fn->...f", Xw, w)
    else:
        # Using torch module (which expects real valued flattened input)
        Y = torch.view_as_complex(
            wf(
                torch.view_as_real(X).unsqueeze(1),
                torch.view_as_real(ifc).flatten(3),
                torch.view_as_real(A).flatten(3),
            ).squeeze(1)
        )
    y = df.synthesis(Y.numpy())
    save_audio("out/ideal_mfwf_c{}_i{}.wav".format(int(cholesky_decomp), int(inverse)), y, p.sr)


def compute_ideal_mvdr(cholesky_decomp=False, inverse=True, enforce_constraints=True, manual=False):
    from icecream import ic, install

    import libdf
    from df.config import config
    from df.io import load_audio, save_audio
    from df.model import ModelParams

    ic.includeContext = True
    torch.set_printoptions(linewidth=120)

    ORDER = 5
    DLOAD = 1e-7
    EPS = 1e-8
    if cholesky_decomp and inverse:
        DLOAD = 1e-4
        EPS = 1e-5

    install()

    config.use_defaults(allow_reload=True)
    p = ModelParams()
    p.fft_size = 96
    p.hop_size = 24
    p.sr = 24000
    n_freqs = p.fft_size // 2 + 1

    df = libdf.DF(sr=p.sr, fft_size=p.fft_size, hop_size=p.hop_size, nb_bands=p.nb_erb)
    s = load_audio("assets/clean_freesound_33711.wav", p.sr, num_frames=5 * p.sr)[0].mean(0, keepdim=True)
    n = load_audio("assets/noise_freesound_2530.wav", p.sr, num_frames=5 * p.sr)[0].mean(0, keepdim=True)
    x = s + n
    save_audio("out/noisy.wav", x, p.sr)

    mvdr = MfMvdr(
        n_freqs,
        ORDER,
        cholesky_decomp=cholesky_decomp,
        inverse=inverse,
        enforce_constraints=enforce_constraints,
    )

    X, S, N = [torch.from_numpy(df.analysis(x.numpy())) for x in (x, s, n)]
    Xw = F.pad(X, (0, 0, ORDER - 1, 0)).unfold(1, ORDER, 1)
    Rss, Rnn = [compute_corr(x, ORDER) for x in (S, N)]

    # A: IFC, needs to be normalized later
    ifc = Rss[..., -1]

    # B: IFC via EVD
    _, v = torch.linalg.eigh(Rss)
    ifc = v[..., -1]  # Choose highest eigenvector

    A = _tik_reg(Rnn, DLOAD, EPS)
    if inverse:
        A = torch.linalg.inv(A)
    if cholesky_decomp:
        A, info = torch.linalg.cholesky_ex(A)
        print("Number of errors during cholesky_decomp:", torch.where(info > 0, 1, 0).sum())
    ic(A.abs().mean())
    # Manual way
    if manual:
        ifc0 = ifc[..., -1]
        ifc = ifc / (ifc0.unsqueeze(-1) + EPS)
        if cholesky_decomp:
            A = A.matmul(A.conj().transpose(-1, -2))
        if inverse:
            num = torch.einsum("...nm,...m->...n", A, ifc)
        else:
            num = torch.linalg.solve(Rnn, ifc)
        denum = torch.einsum("...n,...n->...", ifc.conj(), num)
        w = num / (denum.unsqueeze(-1) + EPS)
        Y = torch.einsum("...fn,...fn->...f", Xw, w)
    # Using torch module (which expects real valued flattened input)
    else:
        Y = torch.view_as_complex(
            mvdr(
                torch.view_as_real(X).unsqueeze(1),
                torch.view_as_real(ifc).flatten(3),
                torch.view_as_real(A).flatten(3),
            ).squeeze(1)
        )
    y = df.synthesis(Y.numpy())
    save_audio("out/ideal_mfmvdr_c{}_i{}.wav".format(int(cholesky_decomp), int(inverse)), y, p.sr)


def compute_all_mf(enforce_constraints=True):
    for m in (compute_ideal_wf, compute_ideal_mvdr):
        for c in (True, False):
            for i in (True, False):
                m(cholesky_decomp=c, inverse=i, enforce_constraints=enforce_constraints)
