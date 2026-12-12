import torch

if __package__:
    from .dpdfnet import DPDFNet
else:
    from dpdfnet import DPDFNet


class DPDFNet8KHz(DPDFNet):
    strides = (2, 2, 2)

    def __init__(
        self,
        emb_dim=512,
        n_fft=160,
        win_length=0.02,
        hop_length=0.01,
        samplerate=8000,
        freq_df=3951,
        nb_erb=32,
        min_nb_freqs=2,
        *args,
        legacy=False,
        **kwargs,
    ):
        # Older waveform checkpoints used only two downsampling stages.
        if legacy:
            self.strides = (2, 2, 1)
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
    waveform_8k = torch.randn(8000, dtype=torch.float32)[None, :]
    model = DPDFNet8KHz(dprnn_num_blocks=2)
    model.eval()
    print(model)
    model(waveform_8k)
    print("DPDFNet8KHz forward passed!")
