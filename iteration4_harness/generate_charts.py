"""Generate publication-grade PNG charts from outputs/summary_metrics.json using Pillow."""
from __future__ import annotations

import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

WORK_DIR = Path(__file__).resolve().parent
SUMMARY_PATH = WORK_DIR / "outputs" / "summary_metrics.json"
CHARTS_DIR = WORK_DIR / "outputs" / "charts"

FONT_ZH = "C:/Windows/Fonts/msyh.ttc"
FONT_MONO = "C:/Windows/Fonts/consola.ttf"


def get_fonts():
    try:
        return {
            "title": ImageFont.truetype(FONT_ZH, 26),
            "sub": ImageFont.truetype(FONT_ZH, 15),
            "h2": ImageFont.truetype(FONT_ZH, 19),
            "label": ImageFont.truetype(FONT_ZH, 14),
            "small": ImageFont.truetype(FONT_ZH, 12),
            "mono": ImageFont.truetype(FONT_MONO, 13),
            "mono_b": ImageFont.truetype(FONT_MONO, 14),
        }
    except OSError:
        d = ImageFont.load_default()
        return {k: d for k in ("title", "sub", "h2", "label", "small", "mono", "mono_b")}


def draw_bar_panel(
    draw: ImageDraw.ImageDraw,
    fonts: dict,
    x0: int,
    y0: int,
    w: int,
    h: int,
    panel_title: str,
    groups: list[tuple[str, dict, dict]],
    y_max: int,
    y_ticks: list[int],
) -> None:
    card_bg = (255, 255, 255)
    border = (203, 213, 225)
    grid = (226, 232, 240)
    text_dark = (15, 23, 42)
    text_muted = (71, 85, 105)
    c_std_in = (59, 130, 246)
    c_std_out = (147, 197, 253)
    c_ptc_in = (13, 148, 136)
    c_ptc_out = (94, 234, 212)
    c_save = (22, 163, 74)

    draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=12, fill=card_bg, outline=border, width=2)
    draw.text((x0 + 24, y0 + 18), panel_title, fill=text_dark, font=fonts["h2"])

    px0 = x0 + 82
    py0 = y0 + 68
    pw = w - 110
    ph = h - 155

    # Grid lines & Y ticks
    for val in y_ticks:
        yy = py0 + ph - int(round(val / y_max * ph))
        draw.line([px0, yy, px0 + pw, yy], fill=grid, width=1)
        lbl = f"{val:,}"
        bbox = draw.textbbox((0, 0), lbl, font=fonts["mono"])
        draw.text((px0 - 10 - (bbox[2] - bbox[0]), yy - 7), lbl, fill=text_muted, font=fonts["mono"])
    draw.line([px0, py0, px0, py0 + ph], fill=border, width=2)
    draw.line([px0, py0 + ph, px0 + pw, py0 + ph], fill=border, width=2)

    n_grp = len(groups)
    slot_w = pw / n_grp
    bar_w = min(68, int(slot_w * 0.28))
    gap = 18

    for idx, (label, std, ptc) in enumerate(groups):
        cx = px0 + int((idx + 0.5) * slot_w)
        std_x = cx - bar_w - gap // 2
        ptc_x = cx + gap // 2

        for bx, rec, c_in, c_out, mode_lbl in (
            (std_x, std, c_std_in, c_std_out, "Standard"),
            (ptc_x, ptc, c_ptc_in, c_ptc_out, "PTC"),
        ):
            in_h = int(round(rec["prompt_tokens"] / y_max * ph))
            out_h = int(round(rec["completion_tokens"] / y_max * ph))
            tot_h = in_h + out_h
            base_y = py0 + ph
            if in_h > 0:
                draw.rectangle([bx, base_y - in_h, bx + bar_w, base_y], fill=c_in)
            if out_h > 0:
                draw.rectangle([bx, base_y - tot_h, bx + bar_w, base_y - in_h], fill=c_out)

            tot_str = f"{rec['total_tokens']:,}"
            tb = draw.textbbox((0, 0), tot_str, font=fonts["mono_b"])
            draw.text((bx + (bar_w - (tb[2] - tb[0])) // 2, base_y - tot_h - 20), tot_str, fill=text_dark, font=fonts["mono_b"])

            mb = draw.textbbox((0, 0), mode_lbl, font=fonts["small"])
            draw.text((bx + (bar_w - (mb[2] - mb[0])) // 2, base_y + 8), mode_lbl, fill=text_muted, font=fonts["small"])

        # Savings badge
        save_pct = (std["total_tokens"] - ptc["total_tokens"]) / std["total_tokens"] * 100.0
        save_str = f"PTC 节省 {save_pct:.1f}%"
        sb = draw.textbbox((0, 0), save_str, font=fonts["label"])
        draw.text((cx - (sb[2] - sb[0]) // 2, py0 + ph + 32), save_str, fill=c_save, font=fonts["label"])

        lb = draw.textbbox((0, 0), label, font=fonts["label"])
        draw.text((cx - (lb[2] - lb[0]) // 2, py0 + ph + 56), label, fill=text_dark, font=fonts["label"])


def make_token_comparison(summary: dict, out_path: Path) -> None:
    fonts = get_fonts()
    by_key = {(e["task_id"], e["mode"]): e for e in summary["experiments"]}

    width, height = 1480, 680
    bg = (248, 250, 252)
    header_bg = (30, 41, 59)
    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, width, 96], fill=header_bg)
    draw.text((36, 18), "8 组对照实验 Token 消耗对比 (deepseek-v4-flash)", fill=(255, 255, 255), font=fonts["title"])
    draw.text(
        (36, 56),
        "左侧：专项任务 (1 类)；右侧：批量任务 (10 类)。柱体下方为 Input Token，上方浅色为 Output Token。",
        fill=(203, 213, 225),
        font=fonts["sub"],
    )

    # Legend
    lx = 980
    ly = 56
    for color, name in (
        ((59, 130, 246), "Std Input"),
        ((147, 197, 253), "Std Output"),
        ((13, 148, 136), "PTC Input"),
        ((94, 234, 212), "PTC Output"),
    ):
        draw.rectangle([lx, ly + 2, lx + 14, ly + 16], fill=color)
        draw.text((lx + 20, ly), name, fill=(226, 232, 240), font=fonts["small"])
        lx += 116

    single_groups = [
        ("任务 2.1：专项降维 (Action)", by_key[("2.1", "standard")], by_key[("2.1", "ptc")]),
        ("任务 3.1：专项聚类 (Action)", by_key[("3.1", "standard")], by_key[("3.1", "ptc")]),
    ]
    batch_groups = [
        ("任务 2.2：批量降维 (10 类)", by_key[("2.2", "standard")], by_key[("2.2", "ptc")]),
        ("任务 3.2：批量聚类 (10 类)", by_key[("3.2", "standard")], by_key[("3.2", "ptc")]),
    ]

    draw_bar_panel(
        draw, fonts, 36, 118, 686, 530,
        "专项任务 Token 消耗 (1 类，规模小)",
        single_groups, y_max=7500, y_ticks=[0, 1500, 3000, 4500, 6000, 7500],
    )
    draw_bar_panel(
        draw, fonts, 758, 118, 686, 530,
        "批量任务 Token 消耗 (10 类，规模大)",
        batch_groups, y_max=260000, y_ticks=[0, 50000, 100000, 150000, 200000, 250000],
    )

    img.save(out_path)


def make_context_growth(summary: dict, out_path: Path) -> None:
    fonts = get_fonts()
    by_key = {(e["task_id"], e["mode"]): e for e in summary["experiments"]}

    width, height = 1480, 640
    bg = (248, 250, 252)
    header_bg = (30, 41, 59)
    card_bg = (255, 255, 255)
    border = (203, 213, 225)
    grid = (226, 232, 240)
    text_dark = (15, 23, 42)
    text_muted = (71, 85, 105)
    c_std = (37, 99, 235)
    c_ptc = (13, 148, 136)

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, width, 96], fill=header_bg)
    draw.text((36, 18), "批量任务（10 类）每轮上下文 Prompt Token 演化轨迹", fill=(255, 255, 255), font=fonts["title"])
    draw.text(
        (36, 56),
        "展示 Standard 串行滚雪球 (2.2)、Standard 单轮并行大回传 (3.2) 与 PTC 固定 2 轮聚合的上下文差异",
        fill=(203, 213, 225),
        font=fonts["sub"],
    )

    def draw_line_panel(x0: int, y0: int, w: int, h: int, title: str, std_rec: dict, ptc_rec: dict, y_max: int, y_ticks: list[int], note: str):
        draw.rounded_rectangle([x0, y0, x0 + w, y0 + h], radius=12, fill=card_bg, outline=border, width=2)
        draw.text((x0 + 24, y0 + 18), title, fill=text_dark, font=fonts["h2"])
        draw.text((x0 + 24, y0 + 46), note, fill=text_muted, font=fonts["small"])

        px0 = x0 + 86
        py0 = y0 + 82
        pw = w - 120
        ph = h - 155

        for val in y_ticks:
            yy = py0 + ph - int(round(val / y_max * ph))
            draw.line([px0, yy, px0 + pw, yy], fill=grid, width=1)
            lbl = f"{val:,}"
            tb = draw.textbbox((0, 0), lbl, font=fonts["mono"])
            draw.text((px0 - 10 - (tb[2] - tb[0]), yy - 7), lbl, fill=text_muted, font=fonts["mono"])
        draw.line([px0, py0, px0, py0 + ph], fill=border, width=2)
        draw.line([px0, py0 + ph, px0 + pw, py0 + ph], fill=border, width=2)

        max_turns = max(len(std_rec["per_turn_usage"]), len(ptc_rec["per_turn_usage"]))
        for t in range(1, max_turns + 1):
            xx = px0 + int((t - 1) / max(1, max_turns - 1) * pw) if max_turns > 1 else px0 + pw // 2
            tl = f"T{t}"
            tb = draw.textbbox((0, 0), tl, font=fonts["mono"])
            draw.text((xx - (tb[2] - tb[0]) // 2, py0 + ph + 10), tl, fill=text_muted, font=fonts["mono"])

        def plot_series(rec: dict, color: tuple[int, int, int], label_offset_y: int, name: str):
            pts = []
            for row in rec["per_turn_usage"]:
                t = row["turn"]
                xx = px0 + int((t - 1) / max(1, max_turns - 1) * pw) if max_turns > 1 else px0 + pw // 2
                yy = py0 + ph - int(round(row["prompt_tokens"] / y_max * ph))
                pts.append((xx, yy, row["prompt_tokens"]))
            for i in range(len(pts) - 1):
                draw.line([pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]], fill=color, width=3)
            for idx, (xx, yy, ptok) in enumerate(pts):
                draw.ellipse([xx - 5, yy - 5, xx + 5, yy + 5], fill=color, outline=(255, 255, 255), width=2)
                if idx == 0 or idx == len(pts) - 1 or (len(pts) > 5 and idx % 3 == 0):
                    s = f"{ptok:,}"
                    sb = draw.textbbox((0, 0), s, font=fonts["mono"])
                    if idx == 0:
                        tx = xx + 10
                        ty = yy - (20 if label_offset_y < 0 else 2)
                    else:
                        tx = min(px0 + pw - (sb[2] - sb[0]), max(px0, xx - (sb[2] - sb[0]) // 2))
                        ty = min(py0 + ph - 18, yy + label_offset_y)
                    draw.text((tx, ty), s, fill=color, font=fonts["mono"])

        plot_series(std_rec, c_std, -22, "Standard")
        plot_series(ptc_rec, c_ptc, 10, "PTC")

        # Legend inside panel
        draw.line([px0 + 16, py0 + 14, px0 + 44, py0 + 14], fill=c_std, width=3)
        draw.text((px0 + 52, py0 + 6), f"Standard (共 {std_rec['llm_calls']} 次 LLM 请求, 累计 Prompt {std_rec['prompt_tokens']:,})", fill=text_dark, font=fonts["small"])
        draw.line([px0 + 16, py0 + 36, px0 + 44, py0 + 36], fill=c_ptc, width=3)
        draw.text((px0 + 52, py0 + 28), f"PTC (共 {ptc_rec['llm_calls']} 次 LLM 请求, 累计 Prompt {ptc_rec['prompt_tokens']:,})", fill=text_dark, font=fonts["small"])

    draw_line_panel(
        36, 118, 686, 490,
        "任务 2.2：批量降维（Standard 串行 11 轮 vs PTC 2 轮）",
        by_key[("2.2", "standard")], by_key[("2.2", "ptc")],
        y_max=48000, y_ticks=[0, 12000, 24000, 36000, 48000],
        note="Standard 逐轮追加约 8KB 完整 JSON，上下文每轮线性增长 ~4,200 Token，导致总 Input 呈平方级膨胀。",
    )
    draw_line_panel(
        758, 118, 686, 490,
        "任务 3.2：批量聚类（Standard 并行 2 轮 vs PTC 2 轮）",
        by_key[("3.2", "standard")], by_key[("3.2", "ptc")],
        y_max=25000, y_ticks=[0, 5000, 10000, 15000, 20000, 25000],
        note="Standard 即使第 1 轮并行发起 10 个调用，第 2 轮仍须接收全部 10 份完整明细 (20,935 vs 7,659)。",
    )

    img.save(out_path)


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    p1 = CHARTS_DIR / "token_comparison.png"
    p2 = CHARTS_DIR / "context_growth.png"
    make_token_comparison(summary, p1)
    make_context_growth(summary, p2)
    print("Generated:", p1, p2)


if __name__ == "__main__":
    main()
