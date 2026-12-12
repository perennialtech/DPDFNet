import argparse
import queue
import time

import numpy as np
import pyqtgraph as pg
import sounddevice as sd
from pyqtgraph.Qt import QtCore, QtGui, QtWidgets
from dpdfnet_native import StreamEnhancer
from dpdfnet_native.audio import fit_length
from dpdfnet_native.models import find_native_library, supported_models

MODEL_NAME = "dpdfnet8_48khz_hr"

BUFFER_SECONDS = 5.0
PLAYBACK_MIX = 0.0
FRAME_MS_EMA_ALPHA = 0.02


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Real-time CPU speech enhancement")
    parser.add_argument("--model", choices=supported_models(), default=MODEL_NAME)
    parser.add_argument(
        "--single-thread",
        action="store_true",
        help="Run inference on the audio thread only, without the helper thread",
    )
    args = parser.parse_args(argv)
    # Must be set before creating ImageItem/plots so spectrogram arrays
    # shaped [freq, time] map to y=freq and x=time.
    pg.setConfigOptions(antialias=True, imageAxisOrder="row-major")

    enhancer = StreamEnhancer(args.model, single_thread=args.single_thread)
    sample_rate, hop_size = enhancer.sample_rate, enhancer.hop_size
    buffer_seconds = float(BUFFER_SECONDS)
    playback_mix = float(np.clip(PLAYBACK_MIX, 0.0, 1.0))

    spec_n_fft = 1024
    spec_max_freq = sample_rate / 2.0
    spec_cols = int(buffer_seconds * sample_rate / hop_size)
    spec_window = np.hanning(spec_n_fft).astype(np.float32)
    db_min, db_max = -80.0, 0.0
    eps = 1e-10

    # Keep the two plots together so each timer tick needs one history shift.
    bins = spec_n_fft // 2 + 1
    history = np.zeros((2, spec_n_fft), dtype=np.float32)
    db = np.full((2, bins, spec_cols), 20 * np.log10(eps), dtype=np.float32)
    spec_queue: queue.Queue[tuple[np.ndarray, np.ndarray]] = queue.Queue(maxsize=500)

    agc_enabled = True
    agc_target_rms = 0.12
    agc_rms_floor = 1e-3
    agc_min_gain = 0.25
    agc_max_gain = 8.0
    agc_attack_sec = 0.03
    agc_release_sec = 0.30
    agc_gain = 1.0

    frame_ms_ema = float("nan")

    def apply_output_agc(x: np.ndarray, frames: int) -> np.ndarray:
        nonlocal agc_gain
        x = np.asarray(x, dtype=np.float32)
        if (not agc_enabled) or x.size == 0:
            return np.clip(x, -1.0, 1.0)
        rms = float(np.sqrt(np.mean(x * x) + 1e-12))
        desired_gain = float(
            np.clip(agc_target_rms / max(rms, agc_rms_floor), agc_min_gain, agc_max_gain)
        )
        seconds = agc_attack_sec if desired_gain < agc_gain else agc_release_sec
        coeff = float(np.exp(-frames / max(1.0, seconds * sample_rate)))
        agc_gain = coeff * agc_gain + (1.0 - coeff) * desired_gain
        return np.clip(x * agc_gain, -1.0, 1.0)

    def on_mix_slider_changed(value: int) -> None:
        nonlocal playback_mix
        playback_mix = value / 10.0
        mix_value_label.setText(f"{playback_mix:.1f}")

    def on_agc_button_toggled(checked: bool) -> None:
        nonlocal agc_enabled
        agc_enabled = checked
        agc_button.setText("AGC on" if checked else "AGC off")

    try:
        cmap = pg.colormap.get("magma")
        cmap_lut = cmap.getLookupTable(0.0, 1.0, 256)
    except Exception:
        cmap_lut = None

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    win = QtWidgets.QWidget()
    win.setWindowTitle(f"DPDFNet {args.model}: real-time CPU enhancement")
    main_layout = QtWidgets.QVBoxLayout()
    win.setLayout(main_layout)
    glw = pg.GraphicsLayoutWidget()
    main_layout.addWidget(glw)

    transform = QtGui.QTransform().scale(buffer_seconds / spec_cols, spec_max_freq / bins)
    images = []
    for row, title in enumerate(("Noisy", "Enhanced")):
        plot = glw.addPlot(row=row, col=0, title=title)
        plot.setLabel("left", "Frequency", units="Hz")
        plot.setLabel("bottom", "Time", units="s")
        image = pg.ImageItem()
        plot.addItem(image)
        image.setTransform(transform)
        if cmap_lut is not None:
            image.setLookupTable(cmap_lut)
        image.setImage(db[row], autoLevels=False, levels=(db_min, db_max))
        plot.setRange(xRange=(0, buffer_seconds), yRange=(0, spec_max_freq))
        images.append(image)

    mix_layout = QtWidgets.QHBoxLayout()
    main_layout.addLayout(mix_layout)
    mix_title = QtWidgets.QLabel("Playback mix (noisy to enhanced)")
    lbl_noisy = QtWidgets.QLabel("Noisy")
    lbl_enh = QtWidgets.QLabel("Enhanced")

    mix_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    mix_slider.setRange(0, 10)  # 0.0 ... 1.0 in 0.1 steps
    mix_slider.setPageStep(1)
    mix_slider.setTickInterval(1)
    mix_slider.setTickPosition(QtWidgets.QSlider.TicksBelow)
    mix_slider.setValue(int(round(playback_mix * 10)))

    mix_value_label = QtWidgets.QLabel(f"{playback_mix:.1f}")
    mix_value_label.setAlignment(QtCore.Qt.AlignCenter)
    mix_value_label.setMinimumWidth(36)
    mix_layout.addWidget(mix_title)
    mix_layout.addWidget(lbl_noisy)
    mix_layout.addWidget(mix_slider, 1)
    mix_layout.addWidget(lbl_enh)
    mix_layout.addWidget(mix_value_label)
    mix_slider.valueChanged.connect(on_mix_slider_changed)

    agc_layout = QtWidgets.QHBoxLayout()
    main_layout.addLayout(agc_layout)
    agc_title = QtWidgets.QLabel("Output AGC")
    agc_button = QtWidgets.QPushButton()
    agc_button.setCheckable(True)
    agc_button.setChecked(agc_enabled)
    agc_button.toggled.connect(on_agc_button_toggled)
    on_agc_button_toggled(agc_enabled)
    agc_layout.addWidget(agc_title)
    agc_layout.addStretch(1)
    agc_layout.addWidget(agc_button)

    perf_layout = QtWidgets.QHBoxLayout()
    main_layout.addLayout(perf_layout)
    perf_title = QtWidgets.QLabel("Enhancement including STFT/ISTFT (EMA)")
    perf_value_label = QtWidgets.QLabel("-- ms/frame")
    perf_value_label.setAlignment(QtCore.Qt.AlignCenter)
    perf_value_label.setMinimumWidth(120)
    perf_layout.addWidget(perf_title)
    perf_layout.addStretch(1)
    perf_layout.addWidget(perf_value_label)

    def audio_callback(indata, outdata, frames, time_info, status):
        nonlocal frame_ms_ema
        noisy = fit_length(indata[:, 0], frames)
        start = time.perf_counter()
        enhanced = enhancer.process(noisy)
        elapsed = (time.perf_counter() - start) * 1000.0
        frame_ms_ema = (
            elapsed
            if np.isnan(frame_ms_ema)
            else (1.0 - FRAME_MS_EMA_ALPHA) * frame_ms_ema + FRAME_MS_EMA_ALPHA * elapsed
        )
        enhanced = fit_length(enhanced, frames)
        mixed = (1.0 - playback_mix) * noisy + playback_mix * enhanced
        outdata[:, 0] = apply_output_agc(mixed, frames)

        # Only copy the small audio blocks here; plotting FFTs belong on the UI
        # thread so a slow display cannot delay playback.
        try:
            spec_queue.put_nowait((noisy.copy(), enhanced))
        except queue.Full:
            pass

    def update_plot():
        columns = []
        while True:
            try:
                noisy, enhanced = spec_queue.get_nowait()
            except queue.Empty:
                break
            n = min(noisy.size, spec_n_fft)
            history[:, :-n] = history[:, n:]
            history[0, -n:] = noisy[-n:]
            history[1, -n:] = enhanced[-n:]
            magnitude = np.abs(np.fft.rfft(history * spec_window)).astype(np.float32)
            columns.append(20 * np.log10(magnitude + eps))

        if columns:
            n = min(len(columns), spec_cols)
            db[:, :, :-n] = db[:, :, n:]
            db[:, :, -n:] = np.stack(columns[-n:], axis=-1)
            for image, data in zip(images, db):
                image.setImage(data, autoLevels=False, levels=(db_min, db_max))
        if not np.isnan(frame_ms_ema):
            perf_value_label.setText(f"{frame_ms_ema:.3f} ms/frame")

    threads = "single-threaded" if args.single_thread else "two threads"
    print(f"[INFO] Native runtime ({threads}): {find_native_library()}")
    print(f"[INFO] Model: {args.model}")
    print(f"[INFO] Audio params: sr={sample_rate}, hop={hop_size}")
    print("Streaming... speak into the mic. Close the window to stop.")

    timer = QtCore.QTimer()
    timer.timeout.connect(update_plot)
    timer.start(30)

    try:
        with sd.Stream(
            samplerate=sample_rate,
            blocksize=hop_size,
            dtype="float32",
            channels=1,
            callback=audio_callback,
        ):
            win.show()
            app.exec()
    finally:
        timer.stop()
        enhancer.close()


if __name__ == "__main__":
    main()
