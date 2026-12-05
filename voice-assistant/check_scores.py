"""Print score distribution on recorded negative clips to confirm head saturation."""
from pathlib import Path
import numpy as np
from voice.config import CONFIG
from voice.stt import load_audio
from voice.wake import WakeWordDetector, SAMPLE_RATE, FRAME_SAMPLES

det = WakeWordDetector(CONFIG.wake, model_path="voice/models/wake/hey_vision.onnx").load()

for env in ["quiet", "fan", "tv", "walking"]:
    neg_dir = Path(f"eval/{env}/negative")
    if not neg_dir.exists():
        print(f"{env}: no negative dir")
        continue
    for wav in sorted(neg_dir.glob("*.wav")):
        audio = load_audio(wav, SAMPLE_RATE)
        scores = []
        for i in range(0, audio.size - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            scores.append(det.score(audio[i:i + FRAME_SAMPLES]))
        scores = np.array(scores)
        print(
            f"{env}/{wav.name}: "
            f"max={scores.max():.4f}  mean={scores.mean():.4f}  "
            f"p99={np.percentile(scores, 99):.4f}  "
            f">0.99={(scores > 0.99).mean() * 100:.1f}%  "
            f">0.5={(scores > 0.5).mean() * 100:.1f}%"
        )

det.close()
