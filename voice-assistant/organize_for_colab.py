from pathlib import Path
import shutil

src = Path("eval")
dst = Path("hey_vision_colab/hey_vision_model/hey_vision/positive_train")
dst.mkdir(parents=True, exist_ok=True)

envs = ["quiet", "fan", "tv", "walking"]
count = 0
for env in envs:
    pos_dir = src / env / "positive"
    if not pos_dir.exists():
        print(f"Missing: {pos_dir}")
        continue
    for wav in sorted(pos_dir.glob("*.wav")):
        new_name = f"{env}_{wav.name}"
        shutil.copy2(wav, dst / new_name)
        count += 1
        print(f"  {env}/{wav.name} -> {new_name}")

print(f"\nTotal positives copied: {count}")

# Copy backgrounds
bg_dst = Path("hey_vision_colab/hey_vision_model/hey_vision/background_train")
bg_dst.mkdir(parents=True, exist_ok=True)
count_bg = 0
for env in envs:
    neg_dir = src / env / "negative"
    if not neg_dir.exists():
        continue
    for wav in sorted(neg_dir.glob("*.wav")):
        new_name = f"{env}_{wav.name}"
        shutil.copy2(wav, bg_dst / new_name)
        count_bg += 1
        print(f"  {env}/{wav.name} -> {new_name}")

print(f"\nTotal backgrounds copied: {count_bg}")
