"""R2 (2027-01-02): U-Net MAC의 연산 종류별 분해와 표집 비용의 복호기 비중(NFE, 유도, 해상도별). 닫힌 식 산술만(학습·추론 없음).

`minimal_impl.unet_cost`와 같은 순회를 하되 MAC을 종류별로 쌓는다(합은 unet_cost와 정확히 같아야 하고 test_followup.py가 확인한다).
  conv3     : 3x3 합성곱(입력·출력·잔차 블록·다운샘플), conv1: 건너뛰기 1x1, emb: 시간 임베딩 선형
  proj      : SpatialTransformer의 proj_in/out (1x1)
  sa_lin    : 자기 어텐션의 q, k, v, 출력 선형(4 inner^2 n)   sa_attn: 자기 어텐션 점수와 가중합(2 n^2 inner)
  ca_lin    : 교차 어텐션의 q, 출력 선형(2 inner^2 n)  ca_kv: k, v 사영(2 ctx inner m)  ca_attn: 점수와 가중합(2 n m inner)
  ffn       : GEGLU 피드포워드(12 inner^2 n)
실행: OMP_NUM_THREADS=1 ... tools/memguard.sh 1024 python r2_mac_breakdown.py"""
import json
from collections import defaultdict
from pathlib import Path

import minimal_impl as M

HERE = Path(__file__).parent
CATS = ("conv3", "conv1", "emb", "proj", "sa_lin", "sa_attn", "ca_lin", "ca_kv", "ca_attn", "ffn")


def unet_breakdown(s: M.UNetSpec, side: int) -> dict:
    acc = defaultdict(float)
    emb = 4 * s.mc
    n = side * side

    def conv3(cin, cout, npix):
        acc["conv3"] += 9 * cin * cout * npix

    def res(cin, cout, npix):
        conv3(cin, cout, npix)
        conv3(cout, cout, npix)
        acc["emb"] += emb * cout
        if cin != cout:
            acc["conv1"] += cin * cout * npix

    def st(ch, npix):
        inner = ch
        ctx = inner if s.ctx_dim is None else s.ctx_dim
        m = npix if s.ctx_dim is None else s.ctx_len
        acc["proj"] += 2 * ch * inner * npix
        for _ in range(s.depth):
            acc["sa_lin"] += 4 * inner * inner * npix
            acc["sa_attn"] += 2 * npix * npix * inner
            acc["ca_lin"] += 2 * inner * inner * npix
            acc["ca_kv"] += 2 * ctx * inner * m
            acc["ca_attn"] += 2 * npix * m * inner
            acc["ffn"] += npix * inner * 8 * inner + npix * 4 * inner * inner

    acc["emb"] += s.mc * emb + emb * emb
    conv3(s.in_ch, s.mc, n)
    chans, ch, ds = [s.mc], s.mc, 1
    for lvl, m in enumerate(s.mult):
        for _ in range(s.nres):
            res(ch, m * s.mc, n)
            ch = m * s.mc
            if ds in s.attn_ds:
                st(ch, n)
            chans.append(ch)
        if lvl != len(s.mult) - 1:
            n //= 4
            conv3(ch, ch, n)
            chans.append(ch)
            ds *= 2
    res(ch, ch, n); st(ch, n); res(ch, ch, n)
    for lvl, m in list(enumerate(s.mult))[::-1]:
        for i in range(s.nres + 1):
            ich = chans.pop()
            res(ch + ich, m * s.mc, n)
            ch = m * s.mc
            if ds in s.attn_ds:
                st(ch, n)
            if lvl and i == s.nres:
                n *= 4
                conv3(ch, ch, n)
                ds //= 2
    conv3(s.mc, s.out_ch, n)
    return {k: acc[k] for k in CATS}


def decoder_breakdown(s: M.DecSpec, side: int) -> dict:
    """복호기를 어텐션(전부 자기 어텐션: 4c^2 n + 2 n^2 c)과 나머지(합성곱·잔차)로 나눈다. 합은 decoder_cost와 같다."""
    total = M.decoder_cost(s, side)["macs"]
    attn = 0
    n = side * side
    c_top = s.ch * s.mult[-1]
    attn += 4 * c_top * c_top * n + 2 * n * n * c_top      # 중간 블록의 어텐션
    res = side
    for lvl in reversed(range(len(s.mult))):
        out = s.ch * s.mult[lvl]
        for _ in range(s.nres + 1):
            if res in s.attn_res:
                attn += 4 * out * out * n + 2 * n * n * out
        if lvl:
            n *= 4
            res *= 2
    return {"total": total, "attn": attn, "conv_res": total - attn}


DEC = {
    4: (M.DecSpec(128, (1, 2, 4), 2, 3), 64),
    8: (M.DecSpec(128, (1, 2, 4, 4), 2, 4), 32),
    16: (M.DecSpec(128, (1, 1, 2, 2, 4), 2, 16, attn_res=(16,)), 16),
    32: (M.DecSpec(128, (1, 1, 2, 2, 4, 4), 2, 64, attn_res=(16, 8)), 8),
}


def main():
    R = {"table13_unet_breakdown_256px": {}, "sd1_shape_unet_breakdown": {}, "decoder_breakdown": {}, "decoder_share": {}}
    unet_macs = {}
    for f, cfg in M.TABLE13.items():
        h, w, c = M.latent_shape(256, 256, f, cfg["c"])
        spec = M.UNetSpec(c, c, cfg["mc"], cfg["mult"], 2, M.attn_levels(h, cfg["ca_res"]), ctx_dim=512, ctx_len=1, depth=1)
        b = unet_breakdown(spec, h)
        tot = sum(b.values())
        unet_macs[f] = tot
        R["table13_unet_breakdown_256px"][str(f)] = {"gmacs": tot / 1e9, "share": {k: v / tot for k, v in b.items()},
                                                    "closed_form_gmacs": M.unet_cost(spec, h)["macs"] / 1e9}
    # Stable Diffusion v1 형태(512x512 이미지 = 잠재 64x64, 문맥 77 x 768)
    sd1 = M.UNetSpec(4, 4, 320, (1, 2, 4, 4), 2, (1, 2, 4), ctx_dim=768, ctx_len=77, depth=1)
    b = unet_breakdown(sd1, 64)
    tot = sum(b.values())
    R["sd1_shape_unet_breakdown"] = {"gmacs": tot / 1e9, "share": {k: v / tot for k, v in b.items()},
                                     "closed_form_gmacs": M.unet_cost(sd1, 64)["macs"] / 1e9,
                                     "cross_attn_total_share": (b["ca_lin"] + b["ca_kv"] + b["ca_attn"]) / tot,
                                     "self_attn_total_share": (b["sa_lin"] + b["sa_attn"]) / tot}
    dec = {}
    for f, (spec, side) in DEC.items():
        d = decoder_breakdown(spec, side)
        dec[f] = d["total"]
        R["decoder_breakdown"][str(f)] = {"gmacs": d["total"] / 1e9, "attn_share": d["attn"] / d["total"]}
    sd_dec = decoder_breakdown(DEC[8][0], 64)     # f = 8 복호기를 512x512 이미지(잠재 64x64)에서
    R["decoder_breakdown"]["f8_at_512px"] = {"gmacs": sd_dec["total"] / 1e9, "attn_share": sd_dec["attn"] / sd_dec["total"]}
    # 표집 비용의 복호기 비중: NFE x (유도면 2배)
    cases = {f"table13_f{f}_256px": (unet_macs[f], dec[f]) for f in (4, 8, 16, 32)}
    cases["sd1_shape_512px"] = (tot, sd_dec["total"])
    for name, (u, d) in cases.items():
        rows = {}
        for nfe in (1, 2, 4, 8, 20, 50, 100, 200):
            rows[str(nfe)] = {"no_cfg": d / (nfe * u + d), "cfg": d / (2 * nfe * u + d)}
        rows["nfe_for_50pct_no_cfg"] = d / u
        rows["nfe_for_50pct_cfg"] = d / (2 * u)
        rows["decoder_over_unet_macs"] = d / u
        R["decoder_share"][name] = rows
    (HERE / "r2_mac_breakdown_results.json").write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
