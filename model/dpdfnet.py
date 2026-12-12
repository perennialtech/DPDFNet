from functools import partial
from typing import Tuple

import torch
from torch import nn, Tensor

if __package__:
    from . import modules, multiframe
    from .utils import as_real, get_magnitude, to_db, get_wnorm, vorbis_window, erb_filter_banks
else:  # Direct execution from the model directory.
    import modules, multiframe
    from utils import as_real, get_magnitude, to_db, get_wnorm, vorbis_window, erb_filter_banks


def embedding_gru(ops, linear, inputs, hidden, outputs, layers, groups, skip, stateful, group_gru):
    if skip == "none":
        skip_op = None
    elif skip == "identity":
        assert inputs == outputs, "Dimensions do not match"
        skip_op = nn.Identity
    elif skip == "groupedlinear":
        skip_op = partial(linear, outputs, outputs, groups=groups)
    else:
        raise NotImplementedError(skip)
    return ops.SqueezedGRU_S(
        inputs,
        hidden,
        output_size=outputs,
        num_layers=layers,
        gru_skip_op=skip_op,
        linear_groups=groups,
        linear_act_layer=partial(nn.ReLU, inplace=True),
        group_linear_layer=linear,
        stateful=stateful,
        **({"group_gru": group_gru} if ops is modules else {}),
    )


class Encoder(nn.Module):
    ops = modules

    def __init__(
        self,
        nb_erb: int,
        nb_df: int,
        conv_ch: int,
        conv_kernel_inp: Tuple[int, int],
        conv_kernel: Tuple[int, int],
        enc_concat: bool,
        emb_hidden_dim: int,
        enc_lin_groups: int,
        emb_num_layers: int,
        lin_groups: int,
        emb_gru_skip_enc: str = "none",
        stateful: bool = False,
        group_linear_type: str = "einsum",
        point_wise_type: str = "cnn",
        group_gru: int = 1,
        separable_first_conv: bool = True,
        lsnr_min: float = -15.0,
        lsnr_max: float = 35.0,
        dprnn_num_blocks: int = 0,
        *,
        strides=(2, 2, 1),
        freq_bins=None,
        emb_dim=None,
        erb_conv_bins=None,
    ):
        super().__init__()
        ops = self.ops
        assert nb_erb % 4 == 0, "erb_bins should be divisible by 4"

        self.per_bin = emb_dim is not None
        if ops is not modules:
            if conv_kernel_inp[0] > 1:
                self.erb_conv0_buffer = ops.CyclicBuffer(
                    [1, 1, 1, freq_bins if self.per_bin else nb_erb], conv_kernel_inp[0]
                )
                self.df_conv0_buffer = ops.CyclicBuffer([1, 2, 1, nb_df], conv_kernel_inp[0])
            else:
                self.erb_conv0_buffer = self.df_conv0_buffer = nn.Identity()

        self.erb_conv0 = ops.Conv2dNormAct(
            in_ch=1,
            out_ch=conv_ch,
            kernel_size=conv_kernel_inp,
            bias=False,
            separable=separable_first_conv,
            point_wise_type=point_wise_type,
        )
        conv_layer = partial(
            ops.Conv2dNormAct,
            in_ch=conv_ch,
            out_ch=conv_ch,
            kernel_size=conv_kernel,
            bias=False,
            separable=True,
            point_wise_type=point_wise_type,
        )
        self.erb_conv1 = conv_layer(fstride=strides[0])
        self.erb_conv2 = conv_layer(fstride=strides[1])
        self.erb_conv3 = conv_layer(fstride=strides[2])
        self.df_conv0 = ops.Conv2dNormAct(
            in_ch=2,
            out_ch=conv_ch,
            kernel_size=conv_kernel_inp,
            bias=False,
            separable=separable_first_conv,
            point_wise_type=point_wise_type,
        )
        self.df_conv1 = conv_layer(fstride=2)

        def recurrent(bins):
            if dprnn_num_blocks <= 0:
                return nn.Identity()
            return ops.DPRNN(
                ch_in=conv_ch,
                hidden_dim=conv_ch,
                ch_out=conv_ch,
                num_blocks=dprnn_num_blocks,
                stateful=stateful,
                **({"num_feat": bins} if ops is not modules else {}),
            )

        self.dprnn_erb = recurrent(erb_conv_bins)
        self.dprnn_df = recurrent(nb_df // 2)
        self.erb_bins = nb_erb
        self.emb_dim = emb_hidden_dim
        self.emb_out_dim = conv_ch * nb_erb // 4
        width = emb_dim if self.per_bin else self.emb_out_dim
        linear = ops.GroupedLinearEinsum if group_linear_type == "einsum" else ops.GroupedLinear
        if self.per_bin:
            self.erb_fc_emb = nn.Sequential(
                linear(conv_ch * erb_conv_bins, width, enc_lin_groups), nn.ReLU(inplace=True)
            )
        self.df_fc_emb = nn.Sequential(
            linear(conv_ch * nb_df // 2, width, enc_lin_groups), nn.ReLU(inplace=True)
        )
        self.concat = enc_concat
        self.emb_in_dim = width * 2 if enc_concat else width
        self.emb_n_layers = emb_num_layers
        self.emb_gru = embedding_gru(
            ops,
            linear,
            self.emb_in_dim,
            self.emb_dim,
            self.emb_out_dim,
            1,
            lin_groups,
            emb_gru_skip_enc,
            stateful,
            group_gru,
        )
        self.lsnr_fc = nn.Sequential(nn.Linear(self.emb_out_dim, 1), nn.Sigmoid())
        self.lsnr_scale = lsnr_max - lsnr_min
        self.lsnr_offset = lsnr_min

    def forward(
        self, feat_erb: Tensor, feat_spec: Tensor
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        e0 = self.erb_conv0(feat_erb[..., :-1] if self.per_bin else feat_erb)  # [B, C, T, F]
        e1 = self.erb_conv1(e0)
        e2 = self.erb_conv2(e1)
        e3 = self.erb_conv3(e2)
        e3_dprnn = self.dprnn_erb(e3)
        c0 = self.df_conv0(feat_spec)  # [B, C, T, Fc]
        c1 = self.df_conv1(c0)
        c1 = self.dprnn_df(c1)
        cemb = c1.permute(0, 2, 3, 1).flatten(2)  # [B, T, -1]
        cemb = self.df_fc_emb(cemb)  # [T, B, C * F/4]
        emb = e3_dprnn.permute(0, 2, 3, 1).flatten(2)  # [B, T, C * F]
        if self.per_bin:
            emb = self.erb_fc_emb(emb)
        emb = torch.cat((emb, cemb), dim=-1) if self.concat else emb + cemb
        emb, _ = self.emb_gru(emb)  # [B, T, -1]
        lsnr = self.lsnr_fc(emb).squeeze(-1) * self.lsnr_scale + self.lsnr_offset
        return e0, e1, e2, e3, emb, c0, lsnr


class ErbDecoder(nn.Module):
    ops = modules

    def __init__(
        self,
        nb_erb: int,
        conv_ch: int,
        conv_kernel: Tuple[int, int],
        convt_kernel: Tuple[int, int],
        emb_num_layers: int,
        emb_hidden_dim: int,
        lin_groups: int,
        emb_gru_skip: str = "none",
        stateful: bool = False,
        group_linear_type: str = "einsum",
        upsample_conv_type: str = "transpose",
        point_wise_type: str = "cnn",
        group_gru: int = 1,
        *,
        strides=(2, 2, 1),
        emb_dim=None,
        erb_conv_bins=None,
        enc_lin_groups=32,
    ):
        super().__init__()
        ops = self.ops
        assert nb_erb % 8 == 0, "erb_bins should be divisible by 8"
        self.per_bin = emb_dim is not None
        self.emb_in_dim = emb_dim if self.per_bin else conv_ch * nb_erb // 4
        self.emb_dim = emb_hidden_dim
        self.emb_out_dim = self.emb_in_dim
        linear = ops.GroupedLinearEinsum if group_linear_type == "einsum" else ops.GroupedLinear
        self.emb_gru = embedding_gru(
            ops,
            linear,
            self.emb_in_dim,
            self.emb_dim,
            self.emb_out_dim,
            emb_num_layers,
            lin_groups,
            emb_gru_skip,
            stateful,
            group_gru,
        )
        upsample_conv_layer = (
            modules.ConvTranspose2dNormAct
            if upsample_conv_type == "transpose"
            else modules.SubPixelConv2dNormAct
        )
        tconv_layer = partial(
            upsample_conv_layer,
            kernel_size=convt_kernel,
            bias=False,
            separable=True,
            point_wise_type=point_wise_type,
        )
        conv_layer = partial(
            ops.Conv2dNormAct,
            bias=False,
            separable=True,
            point_wise_type=point_wise_type,
        )
        # convt: TransposedConvolution, convp: Pathway (encoder to decoder) convolutions
        self.conv3p = conv_layer(conv_ch, conv_ch, kernel_size=1)
        self.convt3 = (
            conv_layer(conv_ch, conv_ch, kernel_size=conv_kernel)
            if strides[2] == 1
            else tconv_layer(conv_ch, conv_ch, fstride=strides[2])
        )
        self.conv2p = conv_layer(conv_ch, conv_ch, kernel_size=1)
        self.convt2 = tconv_layer(conv_ch, conv_ch, fstride=strides[1])
        self.conv1p = conv_layer(conv_ch, conv_ch, kernel_size=1)
        self.convt1 = tconv_layer(conv_ch, conv_ch, fstride=strides[0])
        self.conv0p = conv_layer(conv_ch, conv_ch, kernel_size=1)
        self.conv0_out = conv_layer(conv_ch, 1, kernel_size=conv_kernel, activation_layer=nn.Sigmoid)

        if self.per_bin:
            self.erb_fc_emb = nn.Sequential(
                linear(emb_dim, conv_ch * erb_conv_bins, enc_lin_groups), nn.ReLU(inplace=True)
            )

    def forward(self, emb, e3, e2, e1, e0):
        emb, _ = self.emb_gru(emb)
        return self.decode(emb, e3, e2, e1, e0)

    def decode(self, emb, e3, e2, e1, e0):
        b, _, t, f8 = e3.shape
        if self.per_bin:
            emb = self.erb_fc_emb(emb)
        emb = emb.view(b, t, f8, -1).permute(0, 3, 1, 2)
        e3 = self.convt3(self.conv3p(e3) + emb)
        e2 = self.convt2(self.conv2p(e2) + e3)
        e1 = self.convt1(self.conv1p(e1) + e2)  # [B, C, T, F]
        m = self.conv0_out(self.conv0p(e0) + e1)  # [B, 1, T, F]
        if self.per_bin:
            m = nn.functional.pad(m, (0, 1, 0, 0), mode="reflect")
        return m


def reshape_coefficients(coefs):
    # [B, T, F, order*2] -> [B, order, T, F, 2]
    return coefs.unflatten(-1, (-1, 2)).permute(0, 3, 1, 2, 4)


class DfDecoder(nn.Module):
    ops = modules

    def __init__(
        self,
        nb_erb: int,
        nb_df: int,
        conv_ch: int,
        df_hidden_dim: int,
        emb_hidden_dim: int,
        df_order: int,
        df_num_layers: int,
        df_pathway_kernel_size_t: int,
        lin_groups: int,
        df_gru_skip: str = "groupedlinear",
        stateful: bool = False,
        group_linear_type: str = "einsum",
        point_wise_type: str = "cnn",
        group_gru: int = 1,
    ):
        super().__init__()
        ops = self.ops

        self.emb_in_dim = conv_ch * nb_erb // 4
        self.emb_dim = df_hidden_dim

        self.df_order = df_order
        self.df_bins = nb_df
        self.df_out_ch = df_order * 2

        conv_layer = partial(
            ops.Conv2dNormAct,
            separable=True,
            bias=False,
            point_wise_type=point_wise_type,
        )
        kt = df_pathway_kernel_size_t
        if ops is not modules:
            self.df_convp_buffer = ops.CyclicBuffer([1, conv_ch, 1, nb_df], kt)
        self.df_convp = conv_layer(conv_ch, self.df_out_ch, fstride=1, kernel_size=(kt, 1))

        group_linear_layer = ops.GroupedLinearEinsum if group_linear_type == "einsum" else ops.GroupedLinear
        self.df_gru = ops.SqueezedGRU_S(
            self.emb_in_dim,
            self.emb_dim,
            num_layers=df_num_layers,
            gru_skip_op=None,
            linear_act_layer=partial(nn.ReLU, inplace=True),
            group_linear_layer=group_linear_layer,
            stateful=stateful,
            **({"group_gru": group_gru} if ops is modules else {}),
        )
        df_gru_skip = df_gru_skip.lower()
        assert df_gru_skip in ("none", "identity", "groupedlinear")
        if df_gru_skip == "none":
            self.df_skip = None
        elif df_gru_skip == "identity":
            assert emb_hidden_dim == df_hidden_dim, "Dimensions do not match"
            self.df_skip = nn.Identity()
        elif df_gru_skip == "groupedlinear":
            self.df_skip = group_linear_layer(self.emb_in_dim, self.emb_dim, groups=lin_groups)
        else:
            raise NotImplementedError()
        out_dim = self.df_bins * self.df_out_ch
        df_out = group_linear_layer(df_hidden_dim, out_dim, groups=lin_groups)
        self.df_out = nn.Sequential(df_out, nn.Tanh())

    def forward(self, emb: Tensor, c0: Tensor) -> Tensor:
        b, t, _ = emb.shape
        c, _ = self.df_gru(emb)  # [B, T, H], H: df_n_hidden
        if self.df_skip is not None:
            c = c + self.df_skip(emb)
        c0 = self.df_convp(c0).permute(0, 2, 3, 1)  # [B, T, F, O*2], channels_last
        c = self.df_out(c)  # [B, T, F*O*2], O: df_order
        c = c.view(b, t, self.df_bins, self.df_out_ch) + c0  # [B, T, F, O*2]
        return c


class DPDFNet(nn.Module):
    """Waveform model. Streaming subclasses supply stateful versions of the same layers."""

    ops = modules
    encoder = Encoder
    erb_decoder = ErbDecoder
    df_decoder = DfDecoder
    filter_type = multiframe.DF
    strides = (2, 2, 1)

    def __init__(
        self,
        n_fft: int = 320,
        win_length: float = 0.02,
        hop_length: float = 0.01,
        samplerate: int = 16000,
        freq_df: int = 4800,
        nb_erb: int = 32,
        min_nb_freqs: int = 1,
        erb_to_db: bool = True,
        alpha_norm: float = 0.98,
        conv_ch: int = 64,
        conv_kernel_inp: Tuple[int, int] = (3, 3),
        conv_kernel: Tuple[int, int] = (1, 3),
        convt_kernel: Tuple[int, int] = (1, 3),
        enc_gru_dim: int = 256,
        erb_dec_gru_dim: int = 256,
        df_dec_gru_dim: int = 256,
        enc_lin_groups: int = 32,
        emb_gru_skip_enc: str = "none",
        lin_groups: int = 16,
        df_order: int = 5,
        df_pathway_kernel_size_t: int = 5,
        df_gru_skip: str = "groupedlinear",
        df_lookahead: int = 2,
        conv_lookahead: int = 2,
        enc_concat: bool = True,
        emb_num_layers: int = 2,
        df_num_layers: int = 2,
        stateful: bool = False,
        mask_method: str = "before_df",
        erb_dynamic_var: bool = False,
        norm_stateful: bool = False,
        upsample_conv_type: str = "subpixel",  # transpose | subpixel
        group_linear_type: str = "loop",  # einsum | loop
        point_wise_type: str = "cnn",  # cnn | linear
        group_gru: int = 1,
        separable_first_conv: bool = True,
        lsnr_min: float = -15.0,
        lsnr_max: float = 35.0,
        dprnn_num_blocks: int | None = None,
        *,
        emb_dim=None,
        **kwargs,
    ):

        super().__init__()
        ops = self.ops
        if kwargs and ops is modules and emb_dim is None:
            raise TypeError(f"Unexpected argument {next(iter(kwargs))!r}")

        assert upsample_conv_type in ["transpose", "subpixel"]
        assert group_linear_type in ["einsum", "loop"]
        assert point_wise_type in ["cnn", "linear"]

        self.per_bin = emb_dim is not None
        if dprnn_num_blocks is None:
            dprnn_num_blocks = 2 if self.per_bin else 0
        self.sample_rate = samplerate
        self.mask_method = mask_method
        self.nb_erb = nb_erb
        self.erb_to_db = erb_to_db
        filters = torch.tensor(
            erb_filter_banks(
                nfft=n_fft, low_freq=0, fs=samplerate, n_filters=nb_erb, min_nb_freqs=min_nb_freqs
            ),
            dtype=torch.float32,
        )
        self.register_buffer("erb_fb", (filters / filters.sum(-1, keepdims=True)).t())
        self.register_buffer("erb_inv_fb", filters)

        window_size = int(win_length * samplerate)
        hop_size = int(hop_length * samplerate)
        window = vorbis_window(window_size)
        self.stft = modules.Stft(n_fft, window_size, hop_size, window, normalized=False)
        self.istft = modules.Istft(n_fft, window_size, hop_size, window.clone(), normalized=False)
        self.istft_norm = modules.Istft(n_fft, window_size, hop_size, window.clone(), normalized=True)
        self.wnorm = get_wnorm(window_size, hop_size)

        assert nb_erb % 8 == 0, "erb_bins should be divisible by 8"
        self.df_lookahead = df_lookahead
        self.freq_bins: int = n_fft // 2 + 1
        self.nb_df = int((freq_df / (samplerate // 2)) * self.freq_bins)
        self.emb_dim = emb_dim if self.per_bin and ops is not modules else conv_ch * nb_erb
        self.erb_bins: int = nb_erb
        if conv_lookahead > 0:
            assert conv_lookahead >= df_lookahead
            self.pad_feat = nn.ConstantPad2d((0, 0, -conv_lookahead, conv_lookahead), 0.0)
        else:
            self.pad_feat = nn.Identity()

        bins = self.freq_bins - 1 if self.per_bin else nb_erb
        for stride in self.strides:
            bins = (bins + stride - 1) // stride
        shared = dict(
            nb_erb=nb_erb,
            conv_ch=conv_ch,
            lin_groups=lin_groups,
            stateful=stateful,
            group_linear_type=group_linear_type,
            group_gru=group_gru,
        )
        erb_path = dict(
            **shared,
            strides=self.strides,
            emb_dim=emb_dim,
            erb_conv_bins=bins,
            enc_lin_groups=enc_lin_groups,
            conv_kernel=conv_kernel,
            point_wise_type=point_wise_type,
        )
        self.enc = self.encoder(
            **erb_path,
            freq_bins=self.freq_bins,
            nb_df=self.nb_df,
            conv_kernel_inp=conv_kernel_inp,
            enc_concat=enc_concat,
            emb_hidden_dim=enc_gru_dim,
            emb_num_layers=emb_num_layers - 1,
            emb_gru_skip_enc=emb_gru_skip_enc,
            separable_first_conv=separable_first_conv,
            lsnr_min=lsnr_min,
            lsnr_max=lsnr_max,
            dprnn_num_blocks=dprnn_num_blocks,
        )
        self.erb_dec = self.erb_decoder(
            **erb_path,
            convt_kernel=convt_kernel,
            emb_num_layers=emb_num_layers,
            emb_hidden_dim=erb_dec_gru_dim,
            emb_gru_skip=emb_gru_skip_enc,
            upsample_conv_type=upsample_conv_type,
        )
        self.mask = (
            ops.MagnitudeMask(self.freq_bins)
            if self.per_bin and ops is not modules
            else ops.Mask(self.erb_inv_fb)
        )

        self.df_order = df_order
        self.df_op = self.filter_type(
            num_freqs=self.nb_df,
            frame_size=df_order,
            lookahead=self.df_lookahead,
            **({"freq_bins": self.freq_bins} if ops is not modules else {}),
        )
        self.df_dec = self.df_decoder(
            **shared,
            nb_df=self.nb_df,
            df_hidden_dim=df_dec_gru_dim,
            emb_hidden_dim=erb_dec_gru_dim,
            df_order=df_order,
            df_num_layers=df_num_layers,
            df_pathway_kernel_size_t=df_pathway_kernel_size_t,
            df_gru_skip=df_gru_skip,
            point_wise_type="cnn",
        )
        empirical = self.per_bin and self.strides[2] == 2
        erb_norm = ops.MagNorm48 if empirical else ops.ErbNorm
        spec_norm = ops.SpecNorm48 if empirical else ops.SpecNorm
        self.erb_norm = erb_norm(
            alpha=alpha_norm,
            dynamic_var=erb_dynamic_var,
            stateful=norm_stateful,
            **({"num_feat": self.freq_bins if self.per_bin else nb_erb} if ops is not modules else {}),
        )
        self.spec_norm = spec_norm(
            alpha=alpha_norm,
            stateful=norm_stateful,
            **({"num_feat": self.nb_df} if ops is not modules else {}),
        )
        if ops is modules:
            for layer in self.modules():
                if isinstance(layer, nn.GRU):
                    for name, param in layer.named_parameters():
                        if "weight" in name:
                            nn.init.xavier_uniform_(param)
                        elif "bias" in name:
                            nn.init.zeros_(param)

        print("\n" + "-" * 50)
        print(self._count_parameters())
        print("-" * 50 + "\n")

    def forward(self, waveform: Tensor) -> Tuple[Tensor, Tensor]:
        spec, feat_erb, feat_spec = self._feature_extraction(waveform)

        feat_spec = feat_spec.squeeze(1).permute(0, 3, 1, 2)

        feat_erb = self.pad_feat(feat_erb)
        feat_spec = self.pad_feat(feat_spec)
        e0, e1, e2, e3, emb, c0, lsnr = self.enc(feat_erb, feat_spec)

        m = self.erb_dec(emb, e3, e2, e1, e0)

        df_coefs = reshape_coefficients(self.df_dec(emb, c0))

        if self.mask_method == "before_df":
            spec = self._mask(spec, m)
            spec_e = self.df_op(spec.clone(), df_coefs)
        elif self.mask_method == "separate":
            spec_m = self._mask(spec, m)
            spec_e = self.df_op(spec.clone(), df_coefs)
            spec_e[..., self.nb_df :, :] = spec_m[..., self.nb_df :, :]
        elif self.mask_method == "after_df":
            spec_e = self.df_op(spec.clone(), df_coefs)
            spec_e = self._mask(spec_e, m)
        else:
            raise ValueError(f"Unknown mask method {self.mask_method!r}")

        spec_e = torch.view_as_complex(spec_e).squeeze(1)
        waveform_e = self.apply_istft(spec_e)

        return waveform_e, lsnr

    def _mask(self, spec, mask):
        return spec * mask.unsqueeze(-1) if self.per_bin else self.mask(spec, mask)

    def _count_parameters(self):
        num_params = sum(p.numel() for p in self.parameters())
        return f"{self.__class__.__name__}: {num_params / 1e6:.3f}M"

    @torch.no_grad()
    def _feature_extraction(self, waveform: Tensor):
        """Extract normalized mask and complex features from a waveform batch."""
        spec = self.apply_stft(waveform)  # (B, T, F)
        feat_erb = get_magnitude(spec)
        if not self.per_bin:
            feat_erb = feat_erb.square() @ self.erb_fb
        if self.erb_to_db:
            feat_erb = to_db(feat_erb)
        feat_spec = as_real(spec[..., : self.nb_df])  # (B, T, F', 2)

        feat_erb = self.erb_norm(feat_erb)
        feat_spec = self.spec_norm(feat_spec)

        spec = as_real(spec.unsqueeze(1))  # [B, 1, T, F, 2]
        feat_erb = feat_erb.unsqueeze(1)  # [B, 1, T, E]
        feat_spec = feat_spec.unsqueeze(1)  # [B, 1, T, F', 2]

        return spec, feat_erb, feat_spec

    def apply_stft(self, audio: Tensor) -> Tensor:
        # input shape: float32 (B, #samples)
        # output shape: complex64 (B, T, F)
        spec = self.stft(audio).transpose(1, 2)
        spec *= self.wnorm
        return spec

    def apply_istft(self, spec: Tensor) -> Tensor:
        # input shape: complex64 (B, T, F)
        # output shape: float32 (B, #samples)

        if self.training:
            audio = self.istft_norm(spec.transpose(1, 2))
        else:
            audio = self.istft(spec.transpose(1, 2))
            audio /= self.wnorm

        return audio


if __name__ == "__main__":
    waveform_16k = torch.randn(16000, dtype=torch.float32)[None, :]
    model = DPDFNet(
        dprnn_num_blocks=2,  # `0` for Baseline | `N` for DPDFNet-N
    )
    sd = torch.load("../model_zoo/checkpoints/dpdfnet2.pth", weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    print(model)
    model(waveform_16k)
    print("DPDFNet forward passed!")
