from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from . import native_backend
from .models import DEFAULT_MODEL, available_model_entries as available_models


__all__ = ["available_models", "enhance", "enhance_file"]


def enhance(
    audio: np.ndarray,
    sample_rate: int,
    *,
    model: str = DEFAULT_MODEL,
    attn_limit_db: float | None = None,
    single_thread: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    with native_backend.NativeFrameRunner(model, single_thread=single_thread) as runner:
        return _enhance_with_runner(
            audio,
            sample_rate,
            runner=runner,
            attn_limit_db=attn_limit_db,
            progress_callback=progress_callback,
        )


def _enhance_with_runner(
    audio: np.ndarray,
    sample_rate: int,
    *,
    runner,
    attn_limit_db: float | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Offline enhancement of one recording on an existing frame runner.

    The runner's state is reset first, so one runner can serve many files.
    """
    from .audio import (
        apply_attn_limit,
        ensure_sample_rate,
        fit_length,
        make_stft_config,
        postprocess_spec,
        preprocess_waveform,
        to_mono,
    )

    waveform = to_mono(audio)
    sr_in = int(sample_rate)
    model_sr = runner.sample_rate

    waveform_model_sr = ensure_sample_rate(waveform, sr_in, model_sr)
    cfg = make_stft_config(runner.win_len)

    # Keep alignment behavior from the original scripts.
    waveform_padded = np.pad(waveform_model_sr, (0, cfg.win_len), mode="constant")
    spec_r = preprocess_waveform(waveform_padded, cfg)

    runner.reset()
    total_frames = int(spec_r.shape[1])
    if progress_callback is not None:
        progress_callback(0, total_frames)
    if total_frames == 0:
        return waveform.copy()
    spec_e = np.empty_like(spec_r)
    for t in range(total_frames):
        runner.spec[0, 0] = spec_r[0, t]
        spec_e[0, t] = runner.run()[0, 0]
        if progress_callback is not None:
            progress_callback(t + 1, total_frames)

    spec_e = apply_attn_limit(spec_r, spec_e, attn_limit_db)
    enhanced_model_sr = postprocess_spec(spec_e, cfg)
    enhanced = ensure_sample_rate(enhanced_model_sr, model_sr, sr_in)
    return fit_length(enhanced, waveform.shape[0])


# Extensions handled natively by soundfile (libsndfile)
_SF_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".ogg", ".aiff", ".aif", ".au", ".snd"})
# Extensions that require pydub + ffmpeg
_PYDUB_EXTENSIONS: frozenset[str] = frozenset({".mp3", ".m4a", ".aac", ".wma", ".opus"})
# All supported input extensions
SUPPORTED_EXTENSIONS: frozenset[str] = _SF_EXTENSIONS | _PYDUB_EXTENSIONS


def _read_audio(path: Path) -> tuple[np.ndarray, int]:
    """Return (audio float32, sample_rate) for any supported audio format."""
    suffix = path.suffix.lower()
    if suffix in _SF_EXTENSIONS:
        import soundfile as sf

        return sf.read(path, dtype="float32")
    if suffix in _PYDUB_EXTENSIONS:
        try:
            from pydub import AudioSegment
        except ImportError:
            raise ImportError(
                f"Reading {suffix!r} files requires the 'pydub' package and ffmpeg.\n"
                f"Install them with:  pip install 'dpdfnet-native[mp3]'\n"
                f"and ensure ffmpeg is available on your PATH."
            ) from None
        seg = AudioSegment.from_file(str(path))
        sr = seg.frame_rate
        samples = np.array(seg.get_array_of_samples(), dtype=np.float32)
        samples /= float(1 << (seg.sample_width * 8 - 1))
        if seg.channels > 1:
            samples = samples.reshape(-1, seg.channels)
        return samples, sr
    supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
    raise ValueError(
        f"Unsupported audio format {suffix!r} for file: {path}\nSupported extensions: {supported}"
    )


def enhance_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    model: str = DEFAULT_MODEL,
    attn_limit_db: float | None = None,
    single_thread: bool = False,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Path:
    return _enhance_file_with_runner(
        input_path,
        output_path,
        model=model,
        single_thread=single_thread,
        attn_limit_db=attn_limit_db,
        progress_callback=progress_callback,
    )


def _enhance_file_with_runner(input_path, output_path, *, runner=None, **options) -> Path:
    """Directory workers reuse one runner. A single file owns its runner via enhance()."""
    import soundfile as sf
    from .audio import pcm16_safe

    source = Path(input_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")

    audio, sr = _read_audio(source)
    if runner is None:
        enhanced = enhance(audio=audio, sample_rate=sr, **options)
    else:
        enhanced = _enhance_with_runner(audio=audio, sample_rate=sr, runner=runner, **options)
    target = (
        source.with_name(f"{source.stem}_enhanced.wav")
        if output_path is None
        else Path(output_path).expanduser().resolve()
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    sf.write(target, pcm16_safe(enhanced), sr, subtype="PCM_16")
    return target
