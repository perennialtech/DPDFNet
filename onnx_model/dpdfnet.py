"""Streaming execution of the waveform graph with an explicit flat state."""

import torch
from torch import nn, Tensor
from typing import Optional, Tuple

from model import dpdfnet as waveform
from model.utils import to_db
from . import layers, multiframe
from .layers import Stateful, get_mag, get_pow


class Encoder(Stateful, waveform.Encoder):
    ops = layers

    def state_layers(self):
        return self.erb_conv0_buffer, self.dprnn_erb, self.df_conv0_buffer, self.dprnn_df, self.emb_gru

    def forward(self, feat_erb, feat_spec, state=None, offset=0):
        chunks = []

        def run(layer, x):
            nonlocal offset
            if state is None or isinstance(layer, nn.Identity):
                return layer(x)
            y, next_state, offset = layer(x, state=state, offset=offset)
            chunks.append(next_state)
            return y

        erb = run(self.erb_conv0_buffer, feat_erb)
        e0 = self.erb_conv0(erb[..., :-1] if self.per_bin else erb)
        e1 = self.erb_conv1(e0)
        e2 = self.erb_conv2(e1)
        e3 = self.erb_conv3(e2)
        erb = run(self.dprnn_erb, e3).permute(0, 2, 3, 1).flatten(1)
        c0 = self.df_conv0(run(self.df_conv0_buffer, feat_spec))
        df = run(self.dprnn_df, self.df_conv1(c0)).permute(0, 2, 3, 1).flatten(1)
        df = self.df_fc_emb(df)
        if self.per_bin:
            erb = self.erb_fc_emb(erb)
        emb = run(self.emb_gru, torch.cat((erb, df), dim=-1) if self.concat else erb + df)
        lsnr = self.lsnr_fc(emb).squeeze(-1) * self.lsnr_scale + self.lsnr_offset
        result = e0, e1, e2, e3, emb, c0, lsnr
        if state is None:
            return result
        return *result, torch.cat(chunks), offset


class ErbDecoder(Stateful, waveform.ErbDecoder):
    ops = layers

    def state_layers(self):
        return (self.emb_gru,)

    def forward(self, emb, e3, e2, e1, e0, state=None, offset=0):
        if state is None:
            return self.decode(self.emb_gru(emb), e3, e2, e1, e0)
        emb, hidden, offset = self.emb_gru(emb, state=state, offset=offset)
        return self.decode(emb, e3, e2, e1, e0), hidden, offset


class DfDecoder(Stateful, waveform.DfDecoder):
    ops = layers

    def state_layers(self):
        return self.df_gru, self.df_convp_buffer

    def forward(self, emb, c0, state=None, offset=0):
        if state is None:
            c = self.df_gru(emb)
            buffered = self.df_convp_buffer(c0)
        else:
            c, hidden, offset = self.df_gru(emb, state=state, offset=offset)
            buffered, history, offset = self.df_convp_buffer(c0, state=state, offset=offset)
        if self.df_skip is not None:
            c = c + self.df_skip(emb)
        c0 = self.df_convp(buffered).permute(0, 2, 3, 1)
        c = self.df_out(c)
        if c.dim() == 2 and c0.shape[1] != 1:
            raise ValueError(f"DfDecoder expected t=1 when df_out is 2D, got t={c0.shape[1]}")
        c = c.view(emb.shape[0], c0.shape[1], self.df_bins, self.df_out_ch) + c0
        if state is None:
            return c
        return c, torch.cat((hidden, history)), offset


class Streaming(Stateful):
    ops = layers
    encoder = Encoder
    erb_decoder = ErbDecoder
    df_decoder = DfDecoder
    filter_type = multiframe.DF

    def state_layers(self):
        return self.erb_norm, self.spec_norm, self.enc, self.erb_dec, self.df_dec, self.mask, self.df_op

    def forward(self, spec: Tensor, state: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        expected_state_size = self.state_size()
        if state is None:
            state = self.initial_state(device=spec.device, dtype=torch.float32)
        else:
            if state.ndim != 1:
                raise ValueError(f"state must be 1D [S], got shape {tuple(state.shape)}")
            if state.numel() != expected_state_size:
                raise ValueError(f"state size mismatch: expected {expected_state_size}, got {state.numel()}")
            if state.device != spec.device:
                raise ValueError(f"state device mismatch: expected {spec.device}, got {state.device}")
            if state.dtype != torch.float32:
                raise ValueError(f"state dtype mismatch: expected torch.float32, got {state.dtype}")

        spec, erb, df, features, offset = self._feature_extraction(spec, state)
        e0, e1, e2, e3, emb, c0, _, encoder, offset = self.enc(erb, df.permute(0, 3, 1, 2), state, offset)
        m, erb_decoder, offset = self.erb_dec(emb, e3, e2, e1, e0, state=state, offset=offset)
        coefs, df_decoder, offset = self.df_dec(emb, c0, state, offset)
        df_coefs = waveform.reshape_coefficients(coefs)
        state_out_chunks = [features, encoder, erb_decoder, df_decoder]

        if self.mask_method in ("before_df", "separate"):
            masked, mask_state, offset = self.mask(spec, m, state=state, offset=offset)
            df_input = masked if self.mask_method == "before_df" else spec
            spec_e, df_state, offset = self.df_op(df_input, df_coefs, state=state, offset=offset)
            state_out_chunks.extend((mask_state, df_state))
            if self.mask_method == "separate":
                spec_e[..., self.nb_df :, :] = masked[..., self.nb_df :, :]
        elif self.mask_method == "after_df":
            spec_e, df_state, offset = self.df_op(spec, df_coefs, state=state, offset=offset)
            spec_e, mask_state, offset = self.mask(spec_e, m, state=state, offset=offset)
            state_out_chunks.extend((df_state, mask_state))
        else:
            raise ValueError(f"Unknown mask method {self.mask_method!r}")
        if offset != expected_state_size:
            raise RuntimeError(f"State offset mismatch: consumed {offset}, expected {expected_state_size}")
        return spec_e.squeeze(1), torch.cat(state_out_chunks)

    @torch.no_grad()
    def _feature_extraction(self, spec, state=None, offset=0):
        erb = get_mag(spec) if self.per_bin else get_pow(spec) @ self.erb_fb
        if self.erb_to_db:
            erb = to_db(erb)
        df = spec[..., : self.nb_df, :]
        if state is None:
            return spec.unsqueeze(1), self.erb_norm(erb).unsqueeze(1), self.spec_norm(df)
        erb, mu, offset = self.erb_norm(erb, state=state, offset=offset)
        df, scale, offset = self.spec_norm(df, state=state, offset=offset)
        return spec.unsqueeze(1), erb.unsqueeze(1), df, torch.cat((mu, scale)), offset

    def apply_stft(self, audio):
        return super().apply_stft(nn.functional.pad(audio, (0, self.stft.win_len, 0, 0)))

    def apply_istft(self, spec):
        audio = super().apply_istft(spec)
        delay = self.stft.win_len * 2
        return nn.functional.pad(audio[:, delay:], (0, delay, 0, 0))


class DPDFNet(Streaming, waveform.DPDFNet):
    """16 kHz streaming model."""


def correct_state_dict(sd, *, per_bin=False):
    streaming = {}
    for key, value in sd.items():
        if per_bin and key == "mask.erb_inv_fb":
            continue
        if "inter_gru" in key:
            key = key.replace("_l0", "").replace("inter_gru.", "inter_gru.grucell.")
        elif "gru.gru" in key:
            key, layer = key.rsplit("_l", 1)
            key = key.replace(".gru.", f".gru.{layer}.grucell.")
        streaming[key] = value
    return streaming


def check_waveform(model, checkpoint, rate):
    import soundfile

    waveform, sr = soundfile.read(f"./noisy_{rate}.wav")
    reference_path = f"./enhanced_ref_{rate}.wav"
    output_path = f"./enhanced_flat_buffer_{rate}.wav"
    sd = torch.load(f"./model_zoo/checkpoints/{checkpoint}.pth", weights_only=True, map_location="cpu")
    model.load_state_dict(correct_state_dict(sd, per_bin=model.per_bin))
    model.eval()
    spec = torch.view_as_real(model.apply_stft(torch.tensor(waveform, dtype=torch.float32)[None, :]))
    frames = []
    state = model.initial_state()
    with torch.no_grad():
        for frame in spec.split(1, dim=1):
            out, state = model(frame, state)
            frames.append(out)
    enhanced = model.apply_istft(torch.cat(frames, dim=1)).detach().cpu().numpy().flatten()
    if rate == "48khz":
        enhanced = enhanced[: waveform.size]
    soundfile.write(output_path, enhanced, sr)
    waveform_est, est_sr = soundfile.read(output_path)
    waveform_ref, ref_sr = soundfile.read(reference_path)
    if sr != est_sr:
        raise RuntimeError(f"Sample-rate mismatch: output_file={est_sr}, expected={sr}")
    if sr != ref_sr:
        raise RuntimeError(f"Sample-rate mismatch: output={sr}, reference={ref_sr}")
    waveform_ref = torch.tensor(waveform_ref, dtype=torch.float32).flatten()
    waveform_est = torch.tensor(waveform_est, dtype=torch.float32).flatten()
    if waveform_ref.shape != waveform_est.shape:
        raise RuntimeError(
            f"Shape mismatch: output={tuple(waveform_est.shape)}, reference={tuple(waveform_ref.shape)}"
        )
    if not torch.allclose(waveform_est, waveform_ref, atol=1e-5, rtol=0.0):
        max_abs = torch.max(torch.abs(waveform_est - waveform_ref)).item()
        raise AssertionError(f"Regression check failed (atol=1e-5). max_abs_err={max_abs:.8f}")
    print("Test passed!")


if __name__ == "__main__":
    check_waveform(DPDFNet(dprnn_num_blocks=2), "dpdfnet2", "16khz")
