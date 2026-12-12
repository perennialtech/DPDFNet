import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .dpdfnet import DPDFNet, Streaming, correct_state_dict
from .export_utils import (
    finalize_onnx,
    validate_onnx_runtime,
)
from .layers import convert_grouped_linear_to_einsum


class DPDFNetOnnxWrapper(nn.Module):
    def __init__(self, model: Streaming):
        super().__init__()
        self.model = model
        self.register_buffer("wnorm", torch.tensor(float(model.wnorm), dtype=torch.float32))
        self.register_buffer("inv_wnorm", torch.tensor(1.0 / float(model.wnorm), dtype=torch.float32))

    def forward(self, spec: torch.Tensor, state_in: torch.Tensor):
        spec = spec * self.wnorm
        spec_e, state_out = self.model(spec, state_in)
        spec_e = spec_e * self.inv_wnorm
        return spec_e, state_out


def serialize_float_list(values: np.ndarray) -> str:
    return ",".join(format(float(v), ".9g") for v in values.reshape(-1))


def build_meta_data(model: Streaming, profile="dpdfnet_16khz") -> dict[str, Any]:
    erb_norm_init = model.erb_norm.initial_state(dtype=torch.float32).cpu().numpy()
    spec_norm_init = model.spec_norm.initial_state(dtype=torch.float32).cpu().numpy()

    return {
        "model_type": "dpdfnet",
        "version": 1,
        "profile": profile,
        "sample_rate": model.sample_rate,
        "n_fft": model.stft.n_fft,
        "hop_length": model.stft.hop,
        "window_length": model.stft.win_len,
        "window_type": "vorbis",
        "normalized": 0,
        "center": 1,
        "pad_mode": "reflect",
        "freq_bins": model.freq_bins,
        "erb_bins": model.erb_bins,
        "spec_bins": model.nb_df,
        "state_size": model.state_size(),
        "erb_norm_state_size": model.erb_norm.state_size(),
        "spec_norm_state_size": model.spec_norm.state_size(),
        "erb_norm_init": serialize_float_list(erb_norm_init),
        "spec_norm_init": serialize_float_list(spec_norm_init),
    }


def build_model(args, model_type=DPDFNet):
    model = model_type(dprnn_num_blocks=args.dprnn_num_blocks)
    if args.checkpoint is not None:
        try:
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        except Exception:
            checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        weights = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(correct_state_dict(weights, per_bin=model.per_bin), strict=True)
    return convert_grouped_linear_to_einsum(model).eval()


def export_onnx(
    model: Streaming,
    output_path: Path,
    opset: int,
    use_dynamic_axes: bool,
    exporter: str,
) -> DPDFNetOnnxWrapper:
    wrapper = DPDFNetOnnxWrapper(model).eval()
    spec = torch.randn(1, 1, model.freq_bins, 2, dtype=torch.float32)
    state_in = model.initial_state(dtype=torch.float32)

    export_kwargs = dict(
        f=str(output_path),
        input_names=["spec", "state_in"],
        output_names=["spec_e", "state_out"],
        opset_version=opset,
        do_constant_folding=True,
        external_data=False,
    )
    if use_dynamic_axes:
        export_kwargs["dynamic_axes"] = {
            "spec": {0: "batch", 1: "time"},
            "spec_e": {0: "batch", 1: "time"},
        }

    if exporter not in {"auto", "legacy", "dynamo"}:
        raise ValueError(f"Unknown exporter: {exporter}")
    try:
        torch.onnx.export(wrapper, (spec, state_in), dynamo=exporter != "legacy", **export_kwargs)
    except Exception as error:
        if exporter != "auto":
            raise
        print(f"Dynamo export failed ({error}). Retrying with the legacy exporter.")
        torch.onnx.export(wrapper, (spec, state_in), dynamo=False, **export_kwargs)
    return wrapper


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export a streaming DPDFNet model to ONNX.")
    parser.add_argument("--output", type=Path, required=True, help="Output ONNX path.")
    parser.add_argument("--checkpoint", type=Path, help="Trusted PyTorch checkpoint.")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version.")
    parser.add_argument(
        "--exporter",
        choices=("legacy", "dynamo", "auto"),
        default="legacy",
        help="PyTorch exporter. Auto tries dynamo first.",
    )
    parser.add_argument("--dynamic-axes", action="store_true", help="Use dynamic batch and time axes.")
    parser.add_argument("--dprnn-num-blocks", type=int, default=2, help="DPRNN blocks per encoder branch.")
    parser.add_argument("--skip-validation", action="store_true", help="Skip ONNX Runtime parity validation.")
    return parser.parse_args()


def main(model_type=DPDFNet, profile="dpdfnet_16khz") -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    model = build_model(args, model_type)
    wrapper = export_onnx(
        model,
        output,
        opset=args.opset,
        use_dynamic_axes=args.dynamic_axes,
        exporter=args.exporter,
    )
    finalize_onnx(output, build_meta_data(model, profile.format(args.dprnn_num_blocks)))
    if not args.skip_validation:
        validate_onnx_runtime(wrapper, model, output)
    print(f"[OK] Exported ONNX model to: {output}")
    print(f"[INFO] State vector size: {model.state_size()}")
    print(f"[INFO] Frequency bins: {model.freq_bins}")


if __name__ == "__main__":
    main()
