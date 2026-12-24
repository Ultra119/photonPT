"""Objective 4-scene numerical evaluator & comparison sheet builder for UCLA-LES."""
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
W_Y = np.array([0.2627, 0.6780, 0.0593])

REF_FILES = {
    "close": RESULTS / "reference.npz",
    "backlit": RESULTS / "ref_backlit.npz",
    "lowsun": RESULTS / "ref_lowsun.npz",
    "overhead": RESULTS / "ref_overhead.npz",
}


def load_lin_rgb(npz_path: Path):
    d = np.load(npz_path)
    lin = d["lin"]
    rgb = np.rint(np.clip(d["rgb"][..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
    return lin, rgb


def eval_scene(name: str, ref_path: Path, rt128_path: Path, rt1_path: Path | None = None):
    ref_lin, ref_rgb = load_lin_rgb(ref_path)
    rt_lin, rt_rgb = load_lin_rgb(rt128_path)
    assert ref_lin.shape == rt_lin.shape and np.isfinite(rt_lin).all()

    ref_y = ref_lin[..., :3] @ W_Y
    rt_y = rt_lin[..., :3] @ W_Y

    m_solid = ref_lin[..., 3] > 0.985
    m_edge = (ref_lin[..., 3] > 0.05) & (ref_lin[..., 3] <= 0.985)
    m_any = ref_lin[..., 3] > 0.05
    m_bot = m_any.copy()
    m_bot[:420, :] = False

    mean_y_solid = ref_y[m_solid].mean()
    y_solid = np.abs(rt_y[m_solid] - ref_y[m_solid]).mean() / mean_y_solid
    y_bias = (rt_y[m_solid] - ref_y[m_solid]).mean() / mean_y_solid
    y_edge = np.abs(rt_y[m_edge] - ref_y[m_edge]).mean() / ref_y[m_edge].mean()
    y_bot = np.abs(rt_y[m_bot] - ref_y[m_bot]).mean() / ref_y[m_bot].mean() if m_bot.any() else 0.0
    a_edge = np.abs(rt_lin[m_edge, 3] - ref_lin[m_edge, 3]).mean()
    a_bias = (rt_lin[..., 3] - ref_lin[..., 3]).mean()
    ch_bias = (rt_lin[m_solid, :3] - ref_lin[m_solid, :3]).mean(axis=0) / ref_lin[m_solid, :3].mean(axis=0)
    disp_mae = np.abs(rt_rgb[m_any].astype(float) - ref_rgb[m_any].astype(float)).mean()

    ref_p10, ref_p90 = np.percentile(ref_y[m_solid], [10, 90])
    rt_p10, rt_p90 = np.percentile(rt_y[m_solid], [10, 90])
    ref_ratio = ref_p10 / max(ref_p90, 1e-6)
    rt_ratio = rt_p10 / max(rt_p90, 1e-6)

    out = dict(
        name=name,
        y_solid=y_solid,
        y_bias=y_bias,
        y_edge=y_edge,
        y_bot=y_bot,
        a_edge=a_edge,
        a_bias=a_bias,
        ch_bias=ch_bias,
        disp_mae=disp_mae,
        ref_ratio=ref_ratio,
        rt_ratio=rt_ratio,
        ref_rgb=ref_rgb,
        rt_rgb=rt_rgb,
    )

    if name == "close":
        r_top, r_mid, r_base = [ref_y[r - 7:r + 7, 720:734].mean() for r in (201, 221, 388)]
        t_top, t_mid, t_base = [rt_y[r - 7:r + 7, 720:734].mean() for r in (201, 221, 388)]
        out["patches"] = ((r_top, r_mid, r_base, r_base / r_top), (t_top, t_mid, t_base, t_base / t_top))

    if rt1_path is not None and rt1_path.exists():
        one_lin, one_rgb = load_lin_rgb(rt1_path)
        assert one_lin.shape == ref_lin.shape and np.isfinite(one_lin).all()
        one_y = one_lin[..., :3] @ W_Y
        out["y_solid_1"] = np.abs(one_y[m_solid] - ref_y[m_solid]).mean() / mean_y_solid
        out["y_edge_1"] = np.abs(one_y[m_edge] - ref_y[m_edge]).mean() / ref_y[m_edge].mean()
        diff_1 = one_y - rt_y
        out["noise_solid"] = diff_1[m_solid].std() / mean_y_solid
        out["noise_edge"] = diff_1[m_edge].std() / ref_y[m_edge].mean()
        out["noise_bot"] = diff_1[m_bot].std() / ref_y[m_bot].mean() if m_bot.any() else 0.0
        out["p99_1spp"] = np.percentile(np.abs(diff_1[m_any]), 99) / ref_y[m_any].mean()
        out["p99_bot"] = np.percentile(np.abs(diff_1[m_bot]), 99) / ref_y[m_bot].mean() if m_bot.any() else 0.0
        out["one_rgb"] = one_rgb
    return out


def make_sheet(records, out_png: Path, title_suffix=""):
    col_w, row_h = 960, 504
    gap, hdr_h, sub_h = 16, 40, 26
    has_one = all("one_rgb" in r for r in records)
    ncols = 4 if has_one else 3
    W_img = gap + col_w * ncols + gap * ncols
    H_img = gap + hdr_h + len(records) * (sub_h + row_h + gap)

    canvas = Image.new("RGB", (W_img, H_img), (20, 22, 26))
    draw = ImageDraw.Draw(canvas)
    font_big = ImageFont.load_default()
    font_sm = ImageFont.load_default()
    for p in ("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(p).exists():
            font_big = ImageFont.truetype(p, 20)
            break
    for p in ("/usr/share/fonts/TTF/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            font_sm = ImageFont.truetype(p, 14)
            break

    headers = ["PT Reference (16k/32k spp)", f"RT 128 spp {title_suffix}".strip()]
    if has_one:
        headers.append(f"RT 1 spp {title_suffix}".strip())
    headers.append("|RT 128 - PT| x5 (display RGB)")
    for c, h in enumerate(headers):
        draw.text((gap + c * (col_w + gap), gap), h, fill=(240, 244, 248), font=font_big)

    for row, rec in enumerate(records):
        y_top = gap + hdr_h + row * (sub_h + row_h + gap)
        label = (
            f"{rec['name']}: Y_solid={rec['y_solid']:.2%} (bias {rec['y_bias']:+.2%}), "
            f"Y_edge={rec['y_edge']:.2%}, p10/p90={rec['rt_ratio']:.3f} (PT {rec['ref_ratio']:.3f}), "
            f"RGB_bias=({rec['ch_bias'][0]:+.1%},{rec['ch_bias'][1]:+.1%},{rec['ch_bias'][2]:+.1%})"
        )
        draw.text((gap, y_top), label, fill=(200, 212, 228), font=font_sm)
        if has_one:
            n_label = (
                f"1 spp: Y_solid={rec['y_solid_1']:.2%}, std(solid/edge/bot)="
                f"{rec['noise_solid']:.2%}/{rec['noise_edge']:.2%}/{rec['noise_bot']:.2%}, "
                f"p99_bot={rec['p99_bot']:.2%}"
            )
            draw.text((gap + 2 * (col_w + gap), y_top), n_label, fill=(200, 212, 228), font=font_sm)

        y_img = y_top + sub_h
        diff_img = np.clip(
            np.abs(rec["rt_rgb"].astype(float) - rec["ref_rgb"].astype(float)) * 5.0, 0, 255
        ).astype(np.uint8)
        imgs = [rec["ref_rgb"], rec["rt_rgb"]]
        if has_one:
            imgs.append(rec["one_rgb"])
        imgs.append(diff_img)
        for c, arr in enumerate(imgs):
            canvas.paste(Image.fromarray(arr), (gap + c * (col_w + gap), y_img))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, optimize=True)
    print(f"Saved sheet: {out_png} ({W_img}x{H_img})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, type=Path, help="Directory with <scene>_rt128.npz and optional <scene>_rt1.npz")
    ap.add_argument("--sheet", type=Path, default=None)
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    records = []
    for name, ref_path in REF_FILES.items():
        rt128 = args.dir / f"{name}_rt128.npz"
        rt1 = args.dir / f"{name}_rt1.npz"
        if name == "close" and not rt128.exists():
            rt128 = RESULTS / "new-rt.npz"
            rt1 = RESULTS / "one.npz"
        rec = eval_scene(name, ref_path, rt128, rt1 if rt1.exists() else None)
        records.append(rec)

    print(f"{'Scene':9s} | {'Y_sol':6s} {'Bias':7s} | {'Y_edg':6s} {'|da|':6s} | {'Y_bot':6s} | "
          f"{'p10/p90 (PT)':14s} | {'RGB bias':20s} | {'1spp std (s/e/b) p99b':25s}")
    print("-" * 124)
    for r in records:
        rgb_s = f"{r['ch_bias'][0]:+.1%}/{r['ch_bias'][1]:+.1%}/{r['ch_bias'][2]:+.1%}"
        one_s = (
            f"{r['noise_solid']:.2%}/{r['noise_edge']:.2%}/{r['noise_bot']:.2%} ({r['p99_bot']:.1%})"
            if "noise_solid" in r else "-"
        )
        print(f"{r['name']:9s} | {r['y_solid']:5.2%} {r['y_bias']:+6.2%} | {r['y_edge']:5.2%} {r['a_edge']:6.4f} | "
              f"{r['y_bot']:5.2%} | {r['rt_ratio']:.3f} ({r['ref_ratio']:.3f}) | {rgb_s:20s} | {one_s}")
        if "patches" in r:
            p_ref, p_rt = r["patches"]
            print(f"  close patches (top/mid/base b/t): PT={p_ref[0]:.3f}/{p_ref[1]:.3f}/{p_ref[2]:.3f} ({p_ref[3]:.3f}) | "
                  f"RT={p_rt[0]:.3f}/{p_rt[1]:.3f}/{p_rt[2]:.3f} ({p_rt[3]:.3f})")

    mean_sol = np.mean([r["y_solid"] for r in records])
    mean_edg = np.mean([r["y_edge"] for r in records])
    mean_p99b = np.mean([r.get("p99_bot", 0.0) for r in records])
    print(f"\n4-scene mean: Y_solid={mean_sol:.2%}, Y_edge={mean_edg:.2%}, 1spp_p99_bot={mean_p99b:.2%}")

    if args.sheet:
        make_sheet(records, args.sheet, args.title)


if __name__ == "__main__":
    main()
