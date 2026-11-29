"""Audio input abstraction: microphone, WAV files, and simple endpointing.

The rest of the pipeline only talks to :class:`AudioSource`, so moving from
the laptop mic to the glasses' mic (or a USB mic on the Pi) means writing one
new subclass and changing one line of config.
"""

from __future__ import annotations

import warnings
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from .config import AudioConfig
from .vad import VADError, VoiceActivityDetector, create_vad


class AudioError(RuntimeError):
    """No microphone, unreadable audio file, or PortAudio failure."""


# --------------------------------------------------------------------------- #
# Level helpers
# --------------------------------------------------------------------------- #
def frame_rms(frame: np.ndarray) -> float:
    """Root-mean-square level of one frame (0.0 = digital silence)."""
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))


def resample(signal: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resampling, good enough for command audio.

    Whisper/endpointing only look at speech-band energy; we avoid pulling in
    scipy/librosa for this. Input files are expected to be 16 kHz or higher.
    """
    if src_rate == dst_rate or signal.size == 0:
        return signal.astype(np.float32, copy=False)
    duration = signal.size / float(src_rate)
    out_len = max(1, int(round(duration * dst_rate)))
    src_t = np.arange(signal.size, dtype=np.float64) / float(src_rate)
    dst_t = np.arange(out_len, dtype=np.float64) / float(dst_rate)
    return np.interp(dst_t, src_t, signal).astype(np.float32)


@dataclass(frozen=True)
class Utterance:
    """One captured chunk of audio plus why it ended."""

    audio: np.ndarray
    sample_rate: int
    speech_detected: bool
    duration_s: float
    peak_rms: float

    @property
    def is_empty(self) -> bool:
        return self.audio.size == 0


# --------------------------------------------------------------------------- #
# Sources
# --------------------------------------------------------------------------- #
class AudioSource(ABC):
    """Mono float32 audio at a fixed sample rate, yielded in small frames."""

    def __init__(self, sample_rate: int = 16_000, frame_ms: int = 30) -> None:
        if sample_rate <= 0 or frame_ms <= 0:
            raise ValueError("sample_rate and frame_ms must be positive")
        self.sample_rate = int(sample_rate)
        self.frame_ms = int(frame_ms)
        self.frame_samples = max(1, int(self.sample_rate * self.frame_ms / 1000))

    @abstractmethod
    def frames(self) -> Iterator[np.ndarray]:
        """Yield consecutive float32 frames of ``frame_samples`` samples."""

    def close(self) -> None:
        """Release the device or file handle. Safe to call twice."""

    def __enter__(self) -> "AudioSource":
        return self

    def __exit__(self, *exc_info: Any) -> bool:
        self.close()
        return False


class MicSource(AudioSource):
    """Default system microphone (or an explicit device index/name)."""

    def __init__(self, cfg: AudioConfig | None = None, device: int | str | None = None) -> None:
        cfg = cfg or AudioConfig()
        super().__init__(cfg.sample_rate, cfg.frame_ms)
        self._device = cfg.device if device is None else device
        self._stream: Any = None

    def frames(self) -> Iterator[np.ndarray]:
        sd = _import_sounddevice()
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.frame_samples,
                device=self._device,
            )
            self._stream.start()
        except Exception as exc:  # PortAudioError, ValueError (bad device), OSError
            raise AudioError(
                f"Cannot open the microphone (device={self._device!r}). "
                "Check Windows sound settings, or run list_input_devices() to "
                f"pick another index. Details: {exc}"
            ) from exc
        try:
            while True:
                data, overflowed = self._stream.read(self.frame_samples)
                if overflowed:
                    # Dropped samples: skip this frame rather than splice in garbage.
                    continue
                yield np.ascontiguousarray(data[:, 0], dtype=np.float32)
        finally:
            self.close()

    def close(self) -> None:
        stream, self._stream = self._stream, None
        if stream is None:
            return
        for action in (stream.stop, stream.close):
            try:
                action()
            except Exception:
                pass


class FileSource(AudioSource):
    """Read a WAV/FLAC file as 16 kHz mono frames (tests, benchmarks, demos)."""

    def __init__(self, path: str | Path, cfg: AudioConfig | None = None) -> None:
        cfg = cfg or AudioConfig()
        super().__init__(cfg.sample_rate, cfg.frame_ms)
        self.path = Path(path)
        if not self.path.exists():
            raise AudioError(f"Audio file not found: {self.path}")
        sf = _import_soundfile()
        try:
            data, file_rate = sf.read(str(self.path), dtype="float32", always_2d=True)
        except Exception as exc:
            raise AudioError(f"Cannot read audio file {self.path}: {exc}") from exc
        if data.size == 0:
            raise AudioError(f"Audio file is empty: {self.path}")
        mono = data.mean(axis=1)
        self._audio = resample(mono, int(file_rate), self.sample_rate)
        self.duration_s = self._audio.size / float(self.sample_rate)

    def frames(self) -> Iterator[np.ndarray]:
        step = self.frame_samples
        for start in range(0, self._audio.size, step):
            chunk = self._audio[start : start + step]
            if chunk.size < step:
                chunk = np.pad(chunk, (0, step - chunk.size))
            yield chunk


def list_input_devices() -> list[dict[str, Any]]:
    """Capture devices sounddevice can see, for picking ``audio.device``."""
    sd = _import_sounddevice()
    try:
        raw = sd.query_devices()
    except Exception as exc:
        raise AudioError(f"Cannot query audio devices: {exc}") from exc
    devices: list[dict[str, Any]] = []
    for index, dev in enumerate(raw):
        if int(dev["max_input_channels"]) <= 0:
            continue
        devices.append(
            {
                "index": index,
                "name": dev["name"],
                "input_channels": int(dev["max_input_channels"]),
                "default_samplerate": float(dev["default_samplerate"]),
            }
        )
    return devices


# --------------------------------------------------------------------------- #
# Endpointing
# --------------------------------------------------------------------------- #
def record_utterance(
    source: AudioSource,
    cfg: AudioConfig | None = None,
    frames: Iterator[np.ndarray] | None = None,
    vad: VoiceActivityDetector | None = None,
) -> Utterance:
    """Record one utterance and stop when the speaker goes quiet.

    Endpointing uses Silero VAD by default: speech starts after
    ``cfg.vad_confirm_frames`` consecutive speech frames and ends after
    ``cfg.vad_min_silence_ms`` of *non-speech* (content-based, so this mic's
    loud noise bursts no longer prevent stopping). ``vad`` lets a caller reuse
    one loaded model, and ``frames`` lets a caller that already owns a stream
    record without opening the mic twice.

    If the Silero model or onnxruntime is missing, it falls back to the energy
    gate (``cfg.vad_backend="energy"`` forces that path) unless
    ``cfg.vad_fallback_to_energy`` is false, in which case the :class:`VADError`
    is raised so the problem is visible.
    """
    cfg = cfg or AudioConfig()

    if vad is not None:
        return _record_with_vad(source, cfg, frames, vad)

    if (cfg.vad_backend or "energy").strip().lower() == "silero":
        try:
            detector = create_vad(cfg, load=True)  # load before consuming audio
        except VADError as exc:
            if not cfg.vad_fallback_to_energy:
                raise
            warnings.warn(
                f"Silero VAD unavailable ({exc}); using energy endpointing instead",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            return _record_with_vad(source, cfg, frames, detector)

    return _record_with_energy(source, cfg, frames)


def _record_with_vad(
    source: AudioSource,
    cfg: AudioConfig,
    frames: Iterator[np.ndarray] | None,
    vad: VoiceActivityDetector,
) -> Utterance:
    """Endpointing driven by speech probability instead of loudness."""
    iterator = frames if frames is not None else source.frames()
    frame_ms = max(1, int(source.frame_ms))

    silence_frames = max(1, int(cfg.vad_min_silence_ms / frame_ms))
    max_frames = max(1, int(cfg.max_utterance_s * 1000 / frame_ms))
    min_frames = max(1, int(cfg.min_utterance_s * 1000 / frame_ms))
    timeout_frames = max(1, int(cfg.no_speech_timeout_s * 1000 / frame_ms))
    pre_roll_frames = max(1, int(cfg.pre_roll_ms / frame_ms))
    confirm_frames = max(1, cfg.vad_confirm_frames)

    pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
    collected: list[np.ndarray] = []
    speaking = False
    speech_streak = 0
    quiet_run = 0
    peak = 0.0
    frames_seen = 0
    last_probability: float | None = None

    vad.reset()
    for frame in iterator:
        frames_seen += 1
        level = frame_rms(frame)
        probability = vad.probability(frame)
        if probability is not None:
            last_probability = probability
        # Until the first 512 samples arrive, treat the audio as non-speech.
        is_speech = (
            last_probability is not None and last_probability >= cfg.vad_threshold
        )

        if not speaking:
            pre_roll.append(frame)
            if is_speech:
                speech_streak += 1
                if speech_streak >= confirm_frames:
                    speaking = True
                    collected.extend(pre_roll)  # includes the onset frames
                    peak = max(frame_rms(chunk) for chunk in collected)
                    quiet_run = 0
            else:
                speech_streak = 0
                if frames_seen >= timeout_frames:
                    break  # user said nothing
            continue

        collected.append(frame)
        peak = max(peak, level)
        quiet_run = quiet_run + 1 if not is_speech else 0
        if quiet_run >= silence_frames or len(collected) >= max_frames:
            break

    if not collected:
        return _empty_utterance(source)
    audio = np.concatenate(collected).astype(np.float32, copy=False)
    return Utterance(
        audio=audio,
        sample_rate=source.sample_rate,
        speech_detected=len(collected) >= min_frames,
        duration_s=audio.size / float(source.sample_rate),
        peak_rms=peak,
    )


def _record_with_energy(
    source: AudioSource,
    cfg: AudioConfig,
    frames: Iterator[np.ndarray] | None,
) -> Utterance:
    """Fallback endpointing: adaptive noise floor + loudness threshold.

    Works when no VAD model is available, but is fragile in a room whose noise
    floor is bursty (exactly this project's microphone).
    """
    iterator = frames if frames is not None else source.frames()
    frame_ms = max(1, int(source.frame_ms))

    silence_frames = max(1, int(cfg.silence_ms / frame_ms))
    max_frames = max(1, int(cfg.max_utterance_s * 1000 / frame_ms))
    min_frames = max(1, int(cfg.min_utterance_s * 1000 / frame_ms))
    timeout_frames = max(1, int(cfg.no_speech_timeout_s * 1000 / frame_ms))
    pre_roll_frames = max(1, int(cfg.pre_roll_ms / frame_ms))
    calibration_frames = max(1, int(cfg.noise_calibration_ms / frame_ms))
    confirm_frames = max(1, cfg.speech_confirm_frames)

    noise_levels: deque[float] = deque(maxlen=max(5, cfg.noise_window))
    level_window: deque[float] = deque(maxlen=max(1, cfg.level_smoothing_frames))
    pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
    collected: list[np.ndarray] = []
    speaking = False
    speech_streak = 0
    quiet_run = 0
    peak = 0.0
    frames_seen = 0

    for frame in iterator:
        frames_seen += 1
        level_window.append(frame_rms(frame))
        # Median (not mean) so a single click cannot masquerade as 3 loud frames.
        level = float(np.median(level_window))

        # Measure the room first; never "detect" during calibration.
        if not speaking and frames_seen <= calibration_frames:
            pre_roll.append(frame)
            noise_levels.append(level)
            continue

        floor = float(np.median(noise_levels)) if noise_levels else cfg.energy_floor_abs
        noise = min(floor, cfg.noise_floor_max)
        threshold = max(noise * cfg.noise_multiplier, cfg.energy_floor_abs)

        if not speaking:
            pre_roll.append(frame)
            if level > threshold:
                speech_streak += 1
                if speech_streak >= confirm_frames:
                    speaking = True
                    collected.extend(pre_roll)  # includes the onset frames
                    peak = level
                    quiet_run = 0
            else:
                speech_streak = 0
                noise_levels.append(level)
                if frames_seen >= timeout_frames:
                    break  # user said nothing
            continue

        collected.append(frame)
        peak = max(peak, level)
        quiet_run = quiet_run + 1 if level <= threshold else 0
        if quiet_run >= silence_frames or len(collected) >= max_frames:
            break

    if not collected:
        return _empty_utterance(source)

    audio = np.concatenate(collected).astype(np.float32, copy=False)
    return Utterance(
        audio=audio,
        sample_rate=source.sample_rate,
        speech_detected=len(collected) >= min_frames,
        duration_s=audio.size / float(source.sample_rate),
        peak_rms=peak,
    )


def _empty_utterance(source: AudioSource) -> Utterance:
    """A result for "nobody spoke": no samples, no speech flag."""
    return Utterance(
        audio=np.zeros(0, dtype=np.float32),
        sample_rate=source.sample_rate,
        speech_detected=False,
        duration_s=0.0,
        peak_rms=0.0,
    )


def record_seconds(
    source: AudioSource,
    seconds: float,
    frames: Iterator[np.ndarray] | None = None,
) -> Utterance:
    """Record a fixed duration (mic calibration, wake-word evaluation)."""
    iterator = frames if frames is not None else source.frames()
    wanted = max(1, int(seconds * 1000 / max(1, source.frame_ms)))
    chunks: list[np.ndarray] = []
    for _ in range(wanted):
        try:
            chunks.append(next(iterator))
        except StopIteration:
            break
    if not chunks:
        return _empty_utterance(source)
    audio = np.concatenate(chunks).astype(np.float32, copy=False)
    return Utterance(
        audio=audio,
        sample_rate=source.sample_rate,
        speech_detected=True,
        duration_s=audio.size / float(source.sample_rate),
        peak_rms=max((frame_rms(c) for c in chunks), default=0.0),
    )


def save_wav(path: str | Path, audio: np.ndarray, sample_rate: int = 16_000) -> Path:
    """Write float32 audio as 16-bit PCM WAV; returns the final path."""
    sf = _import_soundfile()
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(str(target), np.asarray(audio, dtype=np.float32), sample_rate, subtype="PCM_16")
    except Exception as exc:
        raise AudioError(f"Cannot write audio file {target}: {exc}") from exc
    return target


# --------------------------------------------------------------------------- #
# Lazy imports keep these errors readable instead of traceback-only
# --------------------------------------------------------------------------- #
def _import_sounddevice() -> Any:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise AudioError(
            "sounddevice / PortAudio is not available. Install it with "
            f"'pip install sounddevice'. Details: {exc}"
        ) from exc
    return sd


def _import_soundfile() -> Any:
    try:
        import soundfile as sf
    except (ImportError, OSError) as exc:
        raise AudioError(
            "soundfile / libsndfile is not available. Install it with "
            f"'pip install soundfile'. Details: {exc}"
        ) from exc
    return sf
