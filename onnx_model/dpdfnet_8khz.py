from functools import partial

import torch

from model.dpdfnet_8khz import DPDFNet8KHz as Waveform
from .dpdfnet import Streaming, correct_state_dict as convert


class DPDFNet8KHz(Streaming, Waveform):
    """Streaming version of the 8khz model."""


correct_state_dict = partial(convert, per_bin=True)


if __name__ == "__main__":
    model = DPDFNet8KHz(dprnn_num_blocks=2)
    print(model)
    model.eval()
    state = model.initial_state(dtype=torch.float32)
    spec = torch.randn(1, 1, model.freq_bins, 2, dtype=torch.float32)
    with torch.no_grad():
        out, state = model(spec, state)
    print(tuple(out.shape), tuple(state.shape))
    print("DPDFNet8KHz streaming forward passed!")
