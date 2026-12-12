from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import external_data_helper


def finalize_onnx(path: Path, metadata: dict[str, Any]) -> None:
    model = onnx.load(path)
    onnx.helper.set_model_props(model, {key: str(value) for key, value in metadata.items()})
    try:
        import onnxsim
    except ImportError:
        print("Skipping optional graph simplification because onnxsim is unavailable.")
    else:
        simplified, ok = onnxsim.simplify(model)
        if ok:
            model = simplified
        else:
            print("ONNX simplification check failed. Keeping the original graph.")

    external_data_helper.convert_model_from_external_data(model)
    onnx.save_model(model, path, save_as_external_data=False)
    # Check the actual file before removing a stale sidecar. Loading external
    # data here would silently resolve a reference the check should reject.
    saved = onnx.load(path, load_external_data=False)
    if any(t.data_location == onnx.TensorProto.EXTERNAL or t.external_data for t in saved.graph.initializer):
        raise RuntimeError(f"Export still references external ONNX data next to {path}")
    onnx.checker.check_model(saved)
    path.with_name(path.name + ".data").unlink(missing_ok=True)


def validate_onnx_runtime(
    wrapper: Any,
    model: Any,
    path: Path,
    *,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> None:
    import onnxruntime as ort
    import torch

    torch.manual_seed(0)
    spec = torch.randn(1, 1, model.freq_bins, 2, dtype=torch.float32)
    state_in = model.initial_state(dtype=torch.float32)

    with torch.no_grad():
        ref_spec, ref_state = wrapper(spec, state_in)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    ort_spec, ort_state = session.run(
        ["spec_e", "state_out"],
        {
            "spec": np.ascontiguousarray(spec.cpu().numpy(), dtype=np.float32),
            "state_in": np.ascontiguousarray(state_in.cpu().numpy(), dtype=np.float32),
        },
    )

    np.testing.assert_allclose(
        ort_spec,
        ref_spec.cpu().numpy(),
        rtol=rtol,
        atol=atol,
        err_msg="ONNX Runtime spec_e output does not match PyTorch export wrapper.",
    )
    np.testing.assert_allclose(
        ort_state,
        ref_state.cpu().numpy(),
        rtol=rtol,
        atol=atol,
        err_msg="ONNX Runtime state_out output does not match PyTorch export wrapper.",
    )
    print("[INFO] ONNX Runtime validation matched PyTorch wrapper.")
