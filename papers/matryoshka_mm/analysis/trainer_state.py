"""공개 체크포인트 저장소(Hugging Face mucai/llava-v1.5-7b-m3, mucai/llava-next-vicuna-7b-m3)의 작은 파일(config.json, trainer_state.json, 각 2 KB와 0.6-0.7 MB)로 학습 설정을 논문과 대조한다. 가중치는 받지 않는다.

받는 법(저장소 루트):
  for m in llava-v1.5-7b-m3 llava-next-vicuna-7b-m3; do mkdir -p matryoshka_mm/data/$m; for f in config.json trainer_state.json; do
    curl -sL "https://huggingface.co/mucai/$m/resolve/main/$f" -o matryoshka_mm/data/$m/$f; done; done
실행: python3 -I analysis/trainer_state.py   -> analysis/trainer_state_results.json
"""
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE / "trainer_state_results.json"
R = {}
GLOBAL_BATCH = 128  # 논문 §4.1과 README: 8 GPU x 장치당 4 x 누적 4 (1.5), NeXT는 장치당 2


def stats(x):
    m = sum(x) / len(x)
    sd = math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))
    return {"mean": round(m, 4), "sd": round(sd, 4), "n": len(x)}


for m in ["llava-v1.5-7b-m3", "llava-next-vicuna-7b-m3"]:
    cfg = json.loads((DATA / m / "config.json").read_text())
    ts = json.loads((DATA / m / "trainer_state.json").read_text())
    lh = ts["log_history"]
    steps = [e for e in lh if "loss" in e and "learning_rate" in e]
    final = [e for e in lh if "train_runtime" in e][0]
    losses = [e["loss"] for e in steps]
    lrs = [e["learning_rate"] for e in steps]
    peak_i = max(range(len(lrs)), key=lambda i: lrs[i])
    d = {
        "name_or_path": cfg["_name_or_path"],
        "scales": cfg["matryoshka_vis_token_scale"],
        "sample_mode": cfg.get("matryoshka_vis_token_sample"),
        "unfreeze_vision_tower": cfg["unfreeze_mm_vision_tower"],
        "vision_tower_lr": cfg["mm_vision_tower_lr"],
        "mm_vision_select_layer": cfg["mm_vision_select_layer"],
        "projector": cfg["mm_projector_type"],
        "aspect": cfg["image_aspect_ratio"],
        "patch_merge": cfg["mm_patch_merge_type"],
        "grid_pinpoints": cfg["image_grid_pinpoints"],
        "max_steps": ts["max_steps"],
        "per_device_batch": ts["train_batch_size"],
        "samples_if_global_batch_128": ts["max_steps"] * GLOBAL_BATCH,
        "samples_from_throughput": round(final["train_samples_per_second"] * final["train_runtime"]),
        "train_runtime_s": round(final["train_runtime"], 1),
        "train_runtime_h": round(final["train_runtime"] / 3600, 2),
        "samples_per_s": round(final["train_samples_per_second"], 3),
        "reported_train_loss": round(final["train_loss"], 4),
        "mean_of_logged_losses": round(sum(losses) / len(losses), 4),
        "first_100": stats(losses[:100]),
        "last_500": stats(losses[-500:]),
        "n_logged": len(losses),
        "nan_or_nonpositive": sum(1 for v in losses if not (v > 0)),
        "max_loss_after_step_200": round(max(losses[200:]), 3),
        "warmup_peak_lr": lrs[peak_i],
        "warmup_peak_step": steps[peak_i]["step"],
        "warmup_steps_if_ratio_0.03": math.ceil(0.03 * ts["max_steps"]),
        "seed_keys_in_trainer_state": [k for k in ts if "seed" in k],
    }
    if d["grid_pinpoints"]:
        tiles = [(h // 336) * (w // 336) for h, w in d["grid_pinpoints"]]
        d["tiles_per_pinpoint_plus_base"] = [t + 1 for t in tiles]
    R[m] = d
R["note"] = "logging_steps=1 이므로 logged loss 는 스케일 5개 평균 손실(코드: loss/len(scales)를 더함)의 스텝별 값이다. 스케일별 손실은 기록되지 않는다."
OUT.write_text(json.dumps(R, indent=1, ensure_ascii=False))
print(json.dumps(R, indent=1, ensure_ascii=False))
