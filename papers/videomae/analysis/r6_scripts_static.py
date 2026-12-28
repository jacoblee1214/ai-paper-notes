"""R6: 공식 `scripts/` 전체(사전학습 9개, 미세조정 9개)를 정적으로 읽어 논문 표 9(사전학습)·표 10(미세조정)과 대조한다. 실행·학습 없음.

계산 규칙은 공식 코드에서 읽은 것이다(run_mae_pretraining.py 162, 193행: total_batch_size = batch_size * world_size, lr = lr * total_batch_size / 256;
run_class_finetuning.py 404, 406행: total_batch_size = batch_size * update_freq * world_size, 같은 lr 규칙). 인자 기본값(사전학습 lr 1.5e-4, 미세조정 lr 1e-3, layer_decay 0.75, drop_path 0.1, warmup 5 / 40, epochs)은 아래 DEFAULTS로 적었다.
world_size = nproc_per_node x nnodes(없으면 1). 스크립트의 `--num_sample 2`(반복 증강)는 배치당 표본이 아니라 한 영상에서 증강 둘을 만드는 설정이라 총 배치 계산에는 곱하지 않고 따로 적는다.
논문 값은 paper.txt의 표 9, 표 10에서 옮겼다(표 10: 배치 512, K400 lr 1e-3, SSv2 lr 1e-3(S)/5e-4(B,L), 에폭 SSv2 40(S,B)/30(L), K400 150(S)/75(B)/50(L,H), layer decay SSv2 0.7(S)/0.75(B,L), K400 0.7(S)/0.75(B,L,H), drop path 0.1(S,B)/0.2(L,H), 반복 증강 2).
실행: python r6_scripts_static.py -> r6_scripts_static_results.json
"""
import json
import re
import shlex
from pathlib import Path

HERE = Path(__file__).parent
SCR = HERE.parent / "repo" / "scripts"
OUT = HERE / "r6_scripts_static_results.json"

PRE_DEFAULT = dict(lr=1.5e-4, warmup_epochs=40, mask_ratio=0.75)
FT_DEFAULT = dict(lr=1e-3, warmup_epochs=5, layer_decay=0.75, drop_path=0.1, fc_drop_rate=0.0, num_sample=2, update_freq=1, epochs=30)
PAPER_PRE = dict(batch=1024, base_lr=1.5e-4, warmup_epochs=40)
PAPER_FT = {  # (dataset, size) -> dict
    ("ssv2", "small"): dict(lr=1e-3, epochs=40, layer_decay=0.7, drop_path=0.1),
    ("ssv2", "base"): dict(lr=5e-4, epochs=40, layer_decay=0.75, drop_path=0.1),
    ("kinetics", "small"): dict(lr=1e-3, epochs=150, layer_decay=0.7, drop_path=0.1),
    ("kinetics", "base"): dict(lr=1e-3, epochs=75, layer_decay=0.75, drop_path=0.1),
    ("kinetics", "large"): dict(lr=1e-3, epochs=50, layer_decay=0.75, drop_path=0.2),
    ("kinetics", "huge"): dict(lr=1e-3, epochs=50, layer_decay=0.75, drop_path=0.2),
}
PAPER_FT_BATCH = 512


def parse(path):
    txt = "\n".join(l for l in path.read_text().splitlines() if not l.strip().startswith("#") and l.strip())
    txt = txt.replace("\\\n", " ")
    a = shlex.split(txt)
    d, i = {}, 0
    while i < len(a):
        if a[i].startswith("--") and "=" in a[i]:
            k, v = a[i][2:].split("=", 1)
            d[k] = v
            i += 1
        elif a[i].startswith("--"):
            k = a[i][2:]
            j = i + 1
            vals = []
            while j < len(a) and not a[j].startswith("--"):
                vals.append(a[j])
                j += 1
            d[k] = vals[0] if len(vals) == 1 else (vals or True)
            i = j
        else:
            i += 1
    return d


def num(x, cast=float):
    return cast(x)


rows = {"pretrain": [], "finetune": []}
for d in sorted(SCR.glob("*/*")):
    ds = d.parent.name
    m = re.search(r"videomae_vit_(\w+?)_patch16_224_tubemasking_ratio_([\d.]+)_epoch_(\d+)", d.name)
    size, ratio, ep = m.group(1), float(m.group(2)), int(m.group(3))
    p = parse(d / "pretrain.sh")
    world = int(p.get("nproc_per_node", 1)) * int(p.get("nnodes", 1))
    bs = int(p["batch_size"])
    gb = bs * world
    base_lr = float(p.get("lr", PRE_DEFAULT["lr"]))
    rows["pretrain"].append(dict(dataset=ds, size=size, mask_ratio=float(p["mask_ratio"]), epochs_flag=int(p["epochs"]), epochs_in_name=ep, per_gpu_batch=bs, world_size=world,
                                 global_batch=gb, base_lr=base_lr, effective_lr=base_lr * gb / 256, warmup_epochs=int(p.get("warmup_epochs", 40)), decoder_depth=int(p["decoder_depth"]),
                                 sampling_rate=int(p["sampling_rate"]) if "sampling_rate" in p else None))
    f = parse(d / "finetune.sh")
    world = int(f.get("nproc_per_node", 1)) * int(f.get("nnodes", 1))
    bs = int(f["batch_size"])
    gb = bs * int(f.get("update_freq", 1)) * world
    base_lr = float(f.get("lr", FT_DEFAULT["lr"]))
    rows["finetune"].append(dict(dataset=ds, size=size, epochs=int(f["epochs"]), per_gpu_batch=bs, world_size=world, global_batch=gb, num_sample=int(f.get("num_sample", 2)),
                                 base_lr=base_lr, effective_lr=base_lr * gb / 256, layer_decay=float(f.get("layer_decay", 0.75)), drop_path=float(f.get("drop_path", 0.1)),
                                 fc_drop_rate=float(f.get("fc_drop_rate", 0.0)), warmup_epochs=int(f.get("warmup_epochs", 5)), test_clips=f"{f.get('test_num_segment')}x{f.get('test_num_crop')}"))

# 논문 표 9와 비교
pre_diff = []
for r in rows["pretrain"]:
    pre_diff.append(dict(dataset=r["dataset"], size=r["size"], epochs=r["epochs_flag"], global_batch=r["global_batch"], paper_batch=PAPER_PRE["batch"],
                         batch_ratio=r["global_batch"] / PAPER_PRE["batch"], effective_lr=r["effective_lr"], paper_effective_lr=PAPER_PRE["base_lr"] * PAPER_PRE["batch"] / 256,
                         iterations_per_epoch_ratio_vs_paper=PAPER_PRE["batch"] / r["global_batch"], same_warmup=r["warmup_epochs"] == PAPER_PRE["warmup_epochs"]))
ft_diff = []
for r in rows["finetune"]:
    key = (r["dataset"], r["size"])
    if key in PAPER_FT:
        p = PAPER_FT[key]
        ft_diff.append(dict(dataset=r["dataset"], size=r["size"], epochs=(r["epochs"], p["epochs"]), base_lr=(r["base_lr"], p["lr"]), layer_decay=(r["layer_decay"], p["layer_decay"]),
                            drop_path=(r["drop_path"], p["drop_path"]), global_batch=(r["global_batch"], PAPER_FT_BATCH), global_batch_with_repeated_aug=r["global_batch"] * r["num_sample"],
                            same=dict(epochs=r["epochs"] == p["epochs"], lr=r["base_lr"] == p["lr"], layer_decay=r["layer_decay"] == p["layer_decay"], drop_path=r["drop_path"] == p["drop_path"],
                                      batch=r["global_batch"] == PAPER_FT_BATCH)))
res = {"rows": rows, "pretrain_vs_table9": pre_diff, "finetune_vs_table10": ft_diff, "paper_table10_batch": PAPER_FT_BATCH,
       "pretrain_epochs_flag_vs_name": [(r["dataset"], r["size"], r["epochs_flag"], r["epochs_in_name"]) for r in rows["pretrain"]]}
OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False))
for r in rows["pretrain"]:
    print("pre", r["dataset"], r["size"], f"ep {r['epochs_flag']} ratio {r['mask_ratio']} batch {r['global_batch']} base_lr {r['base_lr']} eff_lr {r['effective_lr']:.2e}")
for r in rows["finetune"]:
    print("ft ", r["dataset"], r["size"], f"ep {r['epochs']} batch {r['global_batch']} x{r['num_sample']} lr {r['base_lr']} eff {r['effective_lr']:.2e} ld {r['layer_decay']} dp {r['drop_path']} fc {r['fc_drop_rate']}")
for d in ft_diff:
    print(d["dataset"], d["size"], {k: v for k, v in d["same"].items()})
