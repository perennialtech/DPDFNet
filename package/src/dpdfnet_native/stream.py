from __future__ import annotations

import numpy as np

from . import native_backend
from .audio import ensure_sample_rate, make_stft_config, to_mono
from .models import DEFAULT_MODEL


class StreamEnhancer:
    """Process audio chunk-by-chunk while preserving RNN state across calls.

    Maintains an internal input buffer and overlap-add output buffer so that
    arbitrary chunk sizes can be passed without introducing boundary artefacts.

    The STFT is causal (``center=False``). One model window (20 ms) is buffered
    before the first output hop; subsequent complete input hops produce one
    output hop each (10 ms). This does not include inference time, the model's
    internal lookahead, or audio-device buffering.

    .. note::
        This path uses a hand-rolled causal STFT / ISTFT and will **not**
        produce bit-identical output to :func:`dpdfnet_native.enhance`, which uses
        ``center=True`` reflection padding.  Both are algorithmically correct;
        the causal variant is necessary for real-time use.

    Args:
        model: ``"dpdfnet2_48khz_hr"`` (default) or ``"dpdfnet8_48khz_hr"``.
        single_thread: Run inference on the calling thread only. By default
            the context has one helper thread that runs the model's two
            branches concurrently: output is identical and each hop finishes
            sooner, for some extra CPU time.

    Construction loads the native runtime, warms inference and resets its
    state, so construct the enhancer outside the audio callback.
    """

    def __init__(self, model: str = DEFAULT_MODEL, *, single_thread: bool = False) -> None:
        self._runner = native_backend.NativeFrameRunner(model, single_thread=single_thread)
        self._model_sr = self._runner.sample_rate
        self._win_len = self._runner.win_len
        cfg = make_stft_config(self._win_len)
        self._hop_size: int = cfg.hop_size
        self._window: np.ndarray = cfg.window
        self._windowed = np.empty(self._win_len, dtype=np.float32)
        self._in_buf = np.empty_like(self._windowed)
        self._overlap = np.empty(self._hop_size, dtype=np.float32)
        self._spectrum = self._runner.spec.view(np.complex64).reshape(-1)

        # Pay lazy kernel/allocation costs before the audio callback. Warmup
        # must not advance the state of the user's stream.
        self._runner.run()

        self.reset()

    @property
    def sample_rate(self) -> int:
        """Native model sample rate; use it to avoid per-chunk resampling."""
        return self._model_sr

    @property
    def hop_size(self) -> int:
        """Samples per model hop at :attr:`sample_rate` (10 ms)."""
        return self._hop_size

    def close(self) -> None:
        """Release the native context and its helper thread now.

        Garbage collection does this too; afterwards the enhancer is unusable.
        """
        self._runner.close()

    def reset(self) -> None:
        """Reset RNN state and internal buffers.

        Call this between independent audio segments (e.g. between speakers or
        separate recordings) so that the RNN hidden state does not leak across
        streams.
        """
        self._runner.reset()
        self._in_len = 0
        self._overlap.fill(0)
        self._input_sr = None

    def process(
        self,
        chunk: np.ndarray,
        sample_rate: int | None = None,
    ) -> np.ndarray:
        """Enhance a chunk of audio, returning enhanced samples.

        Returns an empty array when not enough data has accumulated for the
        first model frame.  Thereafter each call returns enhanced audio whose
        length (at the input sample rate) is proportional to the number of
        complete model frames processed.

        Args:
            chunk: Float32 audio samples.  Stereo input is averaged to mono.
            sample_rate: Sample rate of *chunk*.  May be different from the
                model's native rate; resampling is handled internally.  Omit
                (or pass ``None``) to use the model's native sample rate.
                Must be consistent across calls on the same stream; call
                :meth:`reset` before switching sample rates.

        Returns:
            Enhanced float32 mono samples at *sample_rate* (or model SR if
            *sample_rate* was ``None``).  May have length 0.
        """
        chunk = to_mono(chunk)
        if chunk.size == 0:
            return np.zeros(0, dtype=np.float32)

        sr_in = sample_rate if sample_rate is not None else self._model_sr

        if self._input_sr is None:
            self._input_sr = sr_in
        elif self._input_sr != sr_in:
            raise ValueError(
                f"Sample rate changed from {self._input_sr} to {sr_in} between "
                "process() calls.  Call reset() before processing a new stream."
            )

        if sr_in != self._model_sr:
            chunk = ensure_sample_rate(chunk, sr_in, self._model_sr)
        hop = self._hop_size
        frames = max(0, (self._in_len + chunk.size - self._win_len) // hop + 1)
        output = np.empty(frames * hop, dtype=np.float32)
        for start in range(0, output.size, hop):
            needed = self._win_len - self._in_len
            self._in_buf[self._in_len :] = chunk[:needed]
            chunk = chunk[needed:]
            self._frame(output[start : start + hop])
            self._in_buf[:hop] = self._in_buf[hop:]
            self._in_len = hop

        self._in_buf[self._in_len : self._in_len + chunk.size] = chunk
        self._in_len += chunk.size
        if sr_in != self._model_sr and output.size:
            return ensure_sample_rate(output, self._model_sr, sr_in)
        return output

    def _frame(self, output: np.ndarray) -> None:
        np.multiply(self._in_buf, self._window, out=self._windowed)
        self._spectrum[:] = np.fft.rfft(self._windowed)
        enhanced = self._runner.run().view(np.complex64).reshape(-1)
        time_frame = np.fft.irfft(enhanced, n=self._win_len)
        np.multiply(time_frame, self._window, out=self._windowed, casting="unsafe")

        # At 50% overlap, only the second half contributes to the next hop.
        hop = self._hop_size
        np.add(self._overlap, self._windowed[:hop], out=output)
        self._overlap[:] = self._windowed[hop:]

    def flush(self) -> np.ndarray:
        """Drain any remaining buffered audio by zero-padding to a full frame.

        Call this at the end of a stream to retrieve enhanced audio for the
        last partial window.  The output length equals one hop interval at the
        most-recently-used sample rate (or the model's native rate if
        :meth:`process` was never called).

        Does **not** call :meth:`reset`; call that explicitly if you want to
        reuse the instance for a new stream.

        This pads one STFT frame, not all of the model's internal lookahead.
        It does not guarantee that output length equals the recording length.

        Returns:
            Enhanced float32 samples for the final partial window, or an empty
            array if the input buffer is already empty.
        """
        if self._in_len == 0:
            return np.zeros(0, dtype=np.float32)

        self._in_buf[self._in_len :] = 0
        out = np.empty(self._hop_size, dtype=np.float32)
        self._frame(out)
        self._in_len = 0
        return ensure_sample_rate(out, self._model_sr, self._input_sr or self._model_sr)
