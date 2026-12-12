import torch

if __package__:
    from .dpdfnet import DPDFNet
else:
    from dpdfnet import DPDFNet


class DPDFNet48HR(DPDFNet):
    strides = (3, 2, 2)

    def __init__(
        self,
        emb_dim=512,
        n_fft=960,
        win_length=0.02,
        hop_length=0.01,
        samplerate=48000,
        freq_df=4800,
        nb_erb=32,
        min_nb_freqs=2,
        *args,
        **kwargs,
    ):
        super().__init__(
            n_fft,
            win_length,
            hop_length,
            samplerate,
            freq_df,
            nb_erb,
            min_nb_freqs,
            *args,
            emb_dim=emb_dim,
            **kwargs,
        )


if __name__ == "__main__":
    waveform_48k = torch.randn(48000, dtype=torch.float32)[None, :]
    model = DPDFNet48HR(
        dprnn_num_blocks=2,
    )
    sd = torch.load("../model_zoo/checkpoints/dpdfnet2_48khz_hr.pth", weights_only=True)
    model.load_state_dict(sd)
    model.eval()
    print(model)
    model(waveform_48k)
    print("DPDFNet2-48kHz-HR forward passed!")
