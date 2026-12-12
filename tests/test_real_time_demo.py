from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("single_thread", [False, True])
def test_hr_demo_without_audio_device(monkeypatch, single_thread):
    pytest.importorskip("pyqtgraph")
    pytest.importorskip("sounddevice")
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root / "package" / "src"))
    from dpdfnet_native.models import find_native_library

    if find_native_library() is None:
        pytest.skip(
            "Build optimized_inference (or set DPDFNET_NATIVE_LIBRARY) to run the GUI smoke test"
        )
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    import real_time_demo as demo

    app = demo.QtWidgets.QApplication.instance() or demo.QtWidgets.QApplication([])
    streams = []

    class DeviceFreeStream:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            streams.append(kwargs)

        def __enter__(self):
            assert self.kwargs["samplerate"] == 48000
            assert self.kwargs["blocksize"] == 480
            for _ in range(3):
                audio = np.full((480, 1), 0.1, dtype=np.float32)
                output = np.empty_like(audio)
                self.kwargs["callback"](audio, output, 480, None, None)
                assert np.isfinite(output).all()
            return self

        def __exit__(self, *_args):
            return False

    monkeypatch.setattr(demo.sd, "Stream", DeviceFreeStream)
    updates = []
    set_image = demo.pg.ImageItem.setImage

    def record_frame(image, data=None, **kwargs):
        if data is not None:
            updates.append(data.copy())
            if len(updates) == 4:
                app.quit()
        return set_image(image, data, **kwargs)

    monkeypatch.setattr(demo.pg.ImageItem, "setImage", record_frame)
    # Allow the real Qt timer to draw both queued spectrograms.
    timeout = demo.QtCore.QTimer()
    timeout.setSingleShot(True)
    timeout.timeout.connect(app.quit)
    timeout.start(2000)
    demo.main(["--model", "dpdfnet8_48khz_hr"] + (["--single-thread"] if single_thread else []))
    timeout.stop()
    assert len(streams) == 1
    assert len(updates) >= 4
    assert np.any(updates[-2][:, -3:] > updates[0][:, -3:])
    assert np.isfinite(updates[-1]).all()
    app.closeAllWindows()
