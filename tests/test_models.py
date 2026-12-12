"""Exercise the training and export graphs without downloading checkpoints."""

import pytest
import torch

from model import dpdfnet, dpdfnet_8khz, dpdfnet_48khz_hr
from onnx_model import dpdfnet as stream, dpdfnet_8khz as stream8, dpdfnet_48khz_hr as stream48
from onnx_model.layers import convert_grouped_linear_to_einsum


@pytest.mark.parametrize(
    "offline, streaming, depth, state_size",
    [
        (dpdfnet_8khz.DPDFNet8KHz, stream8, 2, 37860),
        (dpdfnet.DPDFNet, stream, 4, 52592),
        (dpdfnet_48khz_hr.DPDFNet48HR, stream48, 2, 56436),
    ],
)
def test_checkpoint_and_stream_state(offline, streaming, depth, state_size):
    torch.manual_seed(7)
    model = offline(dprnn_num_blocks=depth)
    enhanced, snr = model(torch.randn(1, model.stft.n_fft * 6))
    (enhanced.square().mean() + snr.mean()).backward()
    assert torch.isfinite(model.enc.lsnr_fc[0].weight.grad).all()

    online = getattr(streaming, offline.__name__)(dprnn_num_blocks=depth).eval()
    online.load_state_dict(streaming.correct_state_dict(model.state_dict()), strict=True)
    state = online.initial_state()
    assert state.shape == (state_size,)
    frame = torch.randn(1, 1, model.freq_bins, 2)
    with torch.no_grad():
        expected, next_state = online(frame, state)
        actual, implicit = online(frame)
        assert torch.equal(actual, expected)
        assert torch.equal(implicit, next_state)
        assert not torch.equal(state, next_state)
        expected, next_state = online(frame, next_state)
        convert_grouped_linear_to_einsum(online)
        actual, updated = online(frame, implicit)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(updated, next_state)


def test_legacy_8khz_checkpoint():
    model = dpdfnet_8khz.DPDFNet8KHz(legacy=True)
    assert "erb_dec.convt3.0.weight" in model.state_dict()
    with torch.no_grad():
        enhanced, _ = model.eval()(torch.randn(1, 960))
    assert enhanced.shape == (1, 960)
    assert torch.isfinite(enhanced).all()
