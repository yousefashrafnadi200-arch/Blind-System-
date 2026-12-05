"""Single place for every tunable value: paths, models, thresholds, audio.

No other module in ``voice/`` should contain magic numbers. Values here are
starting points that get tuned in the step where they are measured (the
benchmarks and unit tests in this project).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

# --- Project layout (all paths absolute, independent of the current dir) ---
ROOT = Path(__file__).resolve().parent.parent
VOICE_DIR = ROOT / "voice"
MODELS_DIR = VOICE_DIR / "models"
COMMANDS_FILE = VOICE_DIR / "commands.json"
TESTS_DIR = ROOT / "tests"
SAMPLES_DIR = TESTS_DIR / "audio_samples"
BENCHMARK_DIR = ROOT / "benchmarks"


@dataclass(frozen=True)
class AudioConfig:
    """Capture and endpointing settings (16 kHz mono is what Whisper wants)."""

    sample_rate: int = 16_000
    frame_ms: int = 30  # 480 samples per frame
    silence_ms: int = 800  # this much quiet ends an utterance
    no_speech_timeout_s: float = 5.0  # give up if the user says nothing
    max_utterance_s: float = 8.0  # hard stop for a single command
    min_utterance_s: float = 0.35  # shorter than this = noise, ask again
    pre_roll_ms: int = 300  # audio kept from before speech onset
    noise_window: int = 50  # frames used for the adaptive noise floor
    noise_multiplier: float = 2.5  # speech must be this much above the floor
    noise_calibration_ms: int = 300  # measure the room before listening
    noise_floor_max: float = 0.03  # cap, so a noisy first second cannot block speech
    energy_floor_abs: float = 0.004  # absolute RMS floor (~-48 dBFS)
    speech_confirm_frames: int = 3  # consecutive loud frames = real speech onset
    level_smoothing_frames: int = 3  # median filter width before thresholding
    device: int | str | None = None  # None = system default input

    # --- Endpointing with Silero VAD (on by default; energy is the fallback) ---
    # Energy endpointing fails on this mic: its noise bursts every 200-300 ms
    # sit above any fixed threshold. Silero decides from speech content.
    vad_backend: str = "silero"  # "silero" | "energy"
    vad_model: Path = MODELS_DIR / "vad" / "silero_vad.onnx"
    vad_threshold: float = 0.5  # speech probability threshold
    vad_min_silence_ms: int = 1000  # non-speech this long ends the utterance
    vad_confirm_frames: int = 3  # consecutive speech frames = onset
    vad_threads: int = 1  # one core is plenty for the Pi
    vad_fallback_to_energy: bool = True  # keep working if the model is missing


@dataclass(frozen=True)
class STTConfig:
    """faster-whisper settings (CPU, int8)."""

    model_size: str = "base"  # measured: base WER 0.37 vs tiny 0.47, RTF 0.13
    device: str = "cpu"
    compute_type: str = "int8"
    beam_size: int = 1  # 1 = greedy, fastest; the benchmark compares it with 5
    language: str | None = None  # None = auto-detect; short clips need an explicit "ar"/"en"
    # The recorder already trims with Silero, so a second VAD inside
    # faster-whisper only adds latency (and downloads another model).
    vad_filter: bool = False
    vad_min_silence_ms: int = 300
    input_peak: float = 0.9  # peak-normalize every utterance before the model
    min_confidence: float = 0.45  # below this -> status="uncertain", never guess
    # Domain priming: a short list of the fixed commands, built from
    # commands.json on first use.  Measured on the 10-clip benchmark: WER
    # 0.272 -> 0.099 (base) and 0.185 -> 0.074 (small), with 0 false accepts
    # on the assistant's own replies.  ``initial_prompt`` overrides it.
    initial_prompt: str | None = None  # explicit prompt (None = auto-build)
    auto_prompt: bool = True  # build the prompt from commands.json
    prompt_max_per_command: int = 6  # phrases per command per language (measured: 6 > 3)
    # Commands whose vocabulary is deliberately kept out of the prompt. The
    # emotion command uses everyday words ("feel", "mood") that made Whisper
    # hallucinate on unrelated speech when the prompt grew past ~450 chars.
    # The teach/correct commands are common words and would grow the prompt
    # again, so they are left out too; WER stays at the measured value.
    prompt_exclude: tuple[str, ...] = (
        "describe_emotion",
        "teach_person",
        "correct_person",
    )
    cpu_threads: int = 4  # Pi 5 has 4 cores; 4 is fine on the laptop too
    download_root: Path = MODELS_DIR / "stt"
    local_files_only: bool = False  # True on the Pi when models are pre-copied


@dataclass(frozen=True)
class TTSConfig:
    """Speech output settings. Backend can be swapped without touching callers."""

    backend: str = "onecore"  # "onecore" (offline) | "edge" (online) | "phone"
    # OneCore picks the installed voice whose name/culture contains this.
    voice_ar: str = "ar-EG"
    voice_en: str = "en-US"
    rate: float = 1.0  # 1.0 = normal speed
    volume: float = 1.0  # 0.0 .. 1.0 playback volume
    target_peak: float = 0.9  # normalize every engine to this peak (0 disables)
    # edge-tts voices (used only when backend == "edge").
    edge_voice_ar: str = "ar-EG-SalmaNeural"
    edge_voice_en: str = "en-US-AriaNeural"
    # Piper voices (offline, cross-platform; the Pi uses the same files).
    piper_voice_ar: Path = MODELS_DIR / "tts" / "ar_JO-kareem-medium.onnx"
    piper_voice_en: Path = MODELS_DIR / "tts" / "en_US-lessac-medium.onnx"
    piper_use_gpu: bool = False
    use_cache: bool = True
    cache_dir: Path = VOICE_DIR / "cache" / "tts"


@dataclass(frozen=True)
class WakeWordConfig:
    """Wake word ("يا مساعد") detector settings."""

    backend: str = "openwakeword"  # "openwakeword" | "porcupine"
    # Locally trained custom model for the chosen phrase "Hey Vision" (no
    # Picovoice account needed). Trained by ``python -m voice.train_wake``.
    # The pretrained "hey jarvis" model stays in models/wake for comparison.
    model_name: str = "hey_vision"
    model_path: Path | None = MODELS_DIR / "wake" / "hey_vision.onnx"
    melspec_model: Path = MODELS_DIR / "wake" / "melspectrogram.onnx"
    embedding_model: Path = MODELS_DIR / "wake" / "embedding_model.onnx"
    # The phrase actually spoken by the user: the custom model above.
    phrase: str = "Hey Vision"
    # The custom logistic scores saturate near 1.0; 0.5 would accept ordinary
    # English speech. Measured separation: positives >= 0.999, held-out
    # negatives <= 0.99 with this threshold (benchmarks/wake_custom.json).
    threshold: float = 0.99
    # A single 80 ms hop can spike above 0.99 on room noise. Live detection
    # therefore requires N consecutive hops above the threshold. Default 3
    # (~240 ms) works for the old saturated head; raising to 6 (~480 ms)
    # filters short noise spikes while still fitting inside a ~600-800 ms
    # "Hey Vision" utterance. File benchmarks still use a single frame, so the
    # published FRR/FAR numbers stay comparable.
    wake_sustain_frames: int = 6
    # Energy gate: only run the wake model when RMS is above this floor. This
    # stops room noise / fan hum from ever triggering the model. Measured in
    # float32 [-1, 1]; 0.015 is a starting point for a quiet room, raise it if
    # the assistant keeps waking on background noise.
    wake_min_rms: float = 0.015
    frame_ms: int = 80  # openWakeWord expects 80 ms chunks (1280 samples)
    cooldown_s: float = 1.0  # ignore re-triggers right after a detection
    # Immediate spoken confirmation played right after a verified wake word,
    # so the blind user knows the assistant heard them ("yes I'm here").
    wake_response_ar: str = "على السمع، أمرك؟"
    wake_response_en: str = "Yes, I'm here. What can I do for you?"
    download_root: Path = MODELS_DIR / "wake"
    # Generated benchmark material (noise clips, TTS positives) lives in the
    # cache, not in tests/, so the repo stays small and reproducible.
    cache_dir: Path = VOICE_DIR / "cache" / "wake"
    recordings_dir: Path = SAMPLES_DIR / "wake"  # real recordings of the current phrase
    negative_dir: Path = SAMPLES_DIR / "wake_negative"  # same speaker, other phrases
    # Porcupine fallback: a .ppn file from the Picovoice console + access key.
    # For the chosen "Hey Vision" phrase, the Picovoice console must generate a
    # Windows .ppn and a Raspberry Pi .ppn, then set in this config:
    #   backend="porcupine", phrase="Hey Vision", keyword_paths=(win_ppn,)
    # and set PICOVOICE_ACCESS_KEY in the environment.
    access_key_env: str = "PICOVOICE_ACCESS_KEY"
    keyword_paths: tuple[Path, ...] = ()
    # Built-in Porcupine keywords ("jarvis", "computer", ...) work without a
    # .ppn file, which makes the backend testable before the custom keyword.
    keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class FeatureConfig:
    """Adapters to the other modules in the Blind-System repo.

    The defaults assume ``voice-assistant/`` lives next to ``face-recognition/``
    and ``emotion/`` in the same repository. Nothing in those modules is changed.
    """

    repo_root: Path = ROOT.parent
    face_module: Path = ROOT.parent / "face-recognition"
    emotion_module: Path = ROOT.parent / "emotion"
    faces_dir: Path = ROOT.parent / "face-recognition" / "Faces"
    face_cache: Path = VOICE_DIR / "cache" / "face" / "embeddings.npz"
    emotion_model: Path = MODELS_DIR / "emotion" / "enet_b0_8_best_vgaf.onnx"
    camera_index: int = 0
    det_size: tuple[int, int] = (320, 320)
    face_threshold: float = 0.5
    face_margin: float = 0.05
    # Teaching/correcting a person: several frames are averaged, and at least
    # this many must contain a face before anything is written to Faces/.
    enroll_frames: int = 5
    enroll_min_samples: int = 2
    enroll_warmup_frames: int = 2
    # "No, this is X" relabels an existing folder only when most of its
    # stored embeddings are this same face at the recognition threshold.
    # Older images are moved to Faces/_archive/<name>_<time>/ (never deleted).
    # Measured on Youssef's data: same person 0.41-0.69, different people <= 0.17.
    relabel_min_similarity: float = 0.5
    relabel_min_fraction: float = 0.75


@dataclass(frozen=True)
class IntentConfig:
    """Matching settings for the fixed command list."""

    commands_file: Path = COMMANDS_FILE
    threshold: float = 0.78  # below this -> "uncertain", never a guess
    min_margin: float = 0.05  # best must beat runner-up by this much
    # A name-taking command also matches when its cue is one ASR typo away
    # ("احفض الشخص" -> "احفظ الشخص"); the rest of the sentence is the name.
    argument_prefix_min_score: float = 0.88
    # Phrases that mean "never mind" and should not become an intent.
    cancel_phrases: tuple[str, ...] = ("الغاء", "إلغاء", "cancel", "stop", "توقف")
    # Non-commands the assistant may hear (its own greeting, thanks, small
    # talk).  If a transcript is closer to one of these than to any command the
    # reply is "uncertain" - this is what keeps "what do you need" from being
    # accepted as "what do you see".
    reject_phrases: tuple[str, ...] = (
        "i am your assistant",
        "i am your assistant what do you need",
        "what do you need",
        "hello",
        "hi",
        "thank you",
        "thanks",
        "how are you",
        "good morning",
        "انا المساعد بتاعك",
        "ايه اللي محتاجه",
        "اهلا",
        "ازيك",
        "شكرا",
        "صباح الخير",
    )


@dataclass(frozen=True)
class PipelineConfig:
    """End-to-end voice pipeline behaviour (wake -> STT -> intent -> TTS)."""

    wake_timeout_s: float | None = None  # None = listen forever in run_loop()
    language: str | None = None  # "ar" / "en" / None (auto-detect)
    max_retries: int = 1  # re-record once when STT or intent is uncertain
    # When language is None and auto-detection is uncertain, try both supported
    # languages and keep the highest-confidence transcription. Never lowers the
    # safety threshold: a low-confidence result still becomes "not sure".
    language_fallback: bool = True
    speak_replies: bool = True  # play the reply; False = text only (tests/Pi dry run)
    # The mic stays muted while the reply plays, so the assistant cannot hear
    # itself.  Implemented by skipping wake detection during playback.
    mute_during_playback: bool = True
    min_stt_confidence: float = 0.45  # below this -> "not sure", never a guess


@dataclass(frozen=True)
class VoiceConfig:
    """Everything the voice pipeline needs, in one object."""

    audio: AudioConfig = field(default_factory=AudioConfig)
    stt: STTConfig = field(default_factory=STTConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    wake: WakeWordConfig = field(default_factory=WakeWordConfig)
    intents: IntentConfig = field(default_factory=IntentConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)

    def with_overrides(self, **overrides: Any) -> "VoiceConfig":
        """Return a copy with fields replaced, e.g. ``cfg.with_overrides(tts=...)``.

        Kept for CLI scripts (``--model base``), so nothing mutates the global.
        """
        return replace(self, **overrides)


CONFIG = VoiceConfig()
