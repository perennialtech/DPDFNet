from functools import partial

from model.dpdfnet_48khz_hr import DPDFNet48HR as Waveform
from .dpdfnet import Streaming, correct_state_dict as convert, check_waveform


class DPDFNet48HR(Streaming, Waveform):
    """Streaming version of the 48khz hr model."""


correct_state_dict = partial(convert, per_bin=True)


if __name__ == "__main__":
    check_waveform(DPDFNet48HR(), "dpdfnet2_48khz_hr", "48khz")
