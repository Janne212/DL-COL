"""Demo Gradio — phân loại mức độ tổn thương khoang miệng (Normal / OPMD / OC) từ ảnh lâm sàng.

Tự chọn MÔ HÌNH TỐT NHẤT trong checkpoints/ (F1 macro trung bình trên test qua các seed cao nhất;
trong mô hình đó lấy seed có F1 macro trên val cao nhất) và trực quan hoá từng bước dự đoán.

Chạy tại thư mục gốc dự án (sau khi đã chạy scripts/run_experiments.py):
    python demo/app.py                       # http://127.0.0.1:7860
    python demo/app.py --run densenet121     # chỉ định mô hình (hoặc densenet121/seed_43)
    python demo/app.py --metric lesion_sensitivity
Chi tiết: demo/README.md
"""

from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DEMO_DIR))
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8", errors="replace")

import gradio as gr  # noqa: E402

from predictor import CLASS_INFO, PROJECT_ROOT, Predictor, RunInfo, example_images, select_best_run  # noqa: E402

GROUP_VI = {"handcrafted": "Đặc trưng thủ công", "cnn": "CNN tự thiết kế", "transfer": "Transfer Learning"}
STATUS_ICON = {"good": "✓", "warning": "⚠", "critical": "⛔"}
STATUS_TEXT = {"good": "Không phát hiện tổn thương", "warning": "Cần theo dõi", "critical": "Cần khám sớm"}

WAVES_SVG = (
    '<svg class="waves" viewBox="0 0 300 300" xmlns="http://www.w3.org/2000/svg">'
    + "".join(
        f'<path d="M{x},{y + 95} C{x + 4},{y + 62} {x + 56},{y + 33} {x + 60},{y}" '
        f'stroke="#fff" stroke-width="24" stroke-linecap="round" fill="none"/>'
        for y in (0, 100, 200) for x in (20 + (y // 100) * 12, 120 + (y // 100) * 12, 220 + (y // 100) * 12))
    + "</svg>")


# ============================================================================ khối HTML
def section(num: str, label: str, title: str, desc: str = "") -> str:
    return (f'<div class="section"><div class="label"><span class="num">{num}</span><span class="rule"></span>'
            f'<span class="txt">{label}</span></div><h2>{title}</h2>'
            + (f"<p>{desc}</p>" if desc else "") + "</div>")


def card_head(num: str, title: str, desc: str) -> str:
    return (f'<div class="card-title"><span class="badge">{num}</span>{title}</div>'
            f'<div class="card-desc">{desc}</div>')


def hero_html(info: RunInfo) -> str:
    test = info.metrics["test"]
    row = info.leaderboard[info.leaderboard["model"] == info.model].iloc[0]
    std = 0 if row["rank_std"] != row["rank_std"] else row["rank_std"]
    return f"""
<div class="topbar"></div>
<div class="hero">{WAVES_SVG}
  <div class="org"><b>Nhập môn Thị giác máy tính</b><br>CS231 · Đồ án môn học</div>
  <div class="kicker"><span>Demo</span><span class="rule"></span></div>
  <h1>Học sâu trong phân loại mức độ tổn thương khoang miệng từ ảnh lâm sàng</h1>
  <div class="sub">Deep-Learning-Based Multi-Class Classification of Oral Lesions in Clinical Images</div>
  <div class="chips">
    <span class="chip">Mô hình <b>{html.escape(info.display)}</b></span>
    <span class="chip">Seed <b>{info.seed}</b></span>
    <span class="chip">F1 macro test (TB {int(row['n_seeds'])} seed) <b>{row['macro_f1_mean']:.3f} ± {std:.3f}</b></span>
    <span class="chip">AUC-ROC seed này <b>{test.get('auc_macro', float('nan')):.3f}</b></span>
    <span class="chip">Nhãn <b>Normal · OPMD · OC</b></span>
  </div>
</div>"""


def result_html(res: dict | None) -> str:
    if res is None:
        return ('<div class="result empty"><div><div class="icon">⬆</div><div class="hint">Tải một ảnh lâm sàng khoang '
                'miệng lên (hoặc chọn ảnh mẫu bên dưới) để mô hình phân loại.</div></div></div>')
    label, conf = res["label"], res["confidence"]
    info = CLASS_INFO[label]
    bars = "".join(
        f'<div class="bar-row{" top" if c == label else ""}"><span>{c}</span>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{p * 100:.1f}%"></div></div>'
        f'<span class="v">{p * 100:.1f}%</span></div>'
        for c, p in res["probs"].items())
    unsure = ('<div class="note">Độ tin cậy dưới 60% — mô hình chưa chắc chắn, nên xem kỹ các lớp còn lại.</div>'
              if conf < 0.6 else "")
    return f"""
<div class="result">
  <div class="eyebrow">KẾT QUẢ PHÂN LOẠI</div>
  <div class="cls">{label}</div>
  <div class="vi">{info['vi']}</div>
  <div class="conf"><span class="pct">{conf * 100:.1f}%</span><span class="cap">xác suất (softmax) của nhãn dự đoán</span></div>
  <div class="bars">{bars}</div>
  <div class="advice">
    <span class="status {info['level']}">{STATUS_ICON[info['level']]} {STATUS_TEXT[info['level']]}</span><br>
    {info['desc']} {info['advice']}
  </div>
  {unsure}
  <div class="note">Kết quả chỉ hỗ trợ sàng lọc, không thay thế chẩn đoán và sinh thiết của bác sĩ.</div>
</div>"""


def light_bars(res: dict | None) -> str:
    if res is None:
        return '<div class="card-desc">Chưa có dự đoán.</div>'
    rows = "".join(
        f'<div class="bar-row{" top" if c == res["label"] else ""}"><span>{c}</span>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{p * 100:.1f}%"></div></div>'
        f'<span class="v">{p * 100:.1f}%</span></div>' for c, p in res["probs"].items())
    return f'<div class="bars light">{rows}</div>'


class Texts:
    """Mô tả từng bước, phụ thuộc loại mô hình đang dùng."""

    def __init__(self, predictor: Predictor):
        p, info = predictor, predictor.info
        size = p.img_size
        self.steps = [
            ("Ảnh đầu vào", "Đọc ảnh, xoay đúng hướng EXIF"),
            ("Tiền xử lý", "Letterbox 512×512: giữ tỉ lệ, đệm viền đen"),
            ("Chuẩn hoá", f"Thu nhỏ {size}×{size}, chuẩn hoá điểm ảnh"),
        ]
        if p.is_image:
            shape = "×".join(map(str, p.backbone_out_shape))
            if info.group == "transfer":
                self.steps.append(("Trích đặc trưng", f"Backbone {info.display} (ImageNet) → {shape}"))
                self.steps.append(("Phân loại", "GAP → Dropout → Dense(3) → Softmax"))
            else:
                self.steps.append(("Trích đặc trưng", f"5 khối Conv–BN–ReLU–MaxPool → {shape}"))
                self.steps.append(("Phân loại", "Flatten → FC 64 → Dense(3) → Softmax"))
        else:
            fs = p.spec["feature_set"]
            self.steps.append(("Trích đặc trưng", f"Đặc trưng thủ công ({fs.upper() if fs != 'combined' else 'HSV + Lab + HOG'})"))
            self.steps.append(("Phân loại", "Chuẩn hoá z-score → Dense(3) → "
                               + ("Softmax" if p.spec["classifier"] == "softmax" else "điểm SVM → Softmax")))
        self.steps.append(("Kết quả", "Nhãn + xác suất, giải thích bằng Grad-CAM" if p.is_image else "Nhãn + xác suất"))

    def stepper(self, res: dict | None) -> str:
        ms = [""] * 6
        if res is not None:
            t = res["timings"]
            fmt = lambda v: f"{v * 1000:.0f} ms"  # noqa: E731
            ms[:3] = [fmt(t["read"]), fmt(t["letterbox"]), fmt(t["resize"])]
            if "features" in t:                  # thủ công: trích đặc trưng và phân loại tách rời
                ms[3], ms[4] = fmt(t["features"]), fmt(t["model"])
            else:                                # CNN: một lượt lan truyền (kèm gradient Grad-CAM)
                ms[3], ms[4] = fmt(t["model"]), "gộp ở bước 4"
            ms[5] = fmt(t["explain"])
        items = []
        for i, (title, desc) in enumerate(self.steps):
            cls = "step" + (" done" if res is not None else "") + (" final" if res is not None and i == 5 else "")
            tag = f'<span class="ms">{ms[i]}</span>' if ms[i] else ""
            items.append(f'<div class="{cls}"><div class="dot">{i + 1}</div><div class="t">{title}</div>'
                         f'<div class="d">{html.escape(desc)}</div>{tag}</div>')
        return f'<div class="stepper">{"".join(items)}</div>'


def leaderboard_html(info: RunInfo) -> str:
    board = info.leaderboard
    rows = []
    for i, r in board.iterrows():
        best = ' class="best"' if r["model"] == info.model else ""
        std = "" if r["rank_std"] != r["rank_std"] else f" ± {r['rank_std']:.3f}"
        rows.append(
            f"<tr{best}><td class='num'>{i + 1}</td><td>{html.escape(r['display'])}</td>"
            f"<td><span class='grp'>{GROUP_VI.get(r['group'], r['group'])}</span></td>"
            f"<td class='num'>{r['rank_mean']:.3f}{std}</td><td class='num'>{r['accuracy_mean']:.3f}</td>"
            f"<td class='num'>{r['auc_macro_mean']:.3f}</td><td class='num'>{r['recall_OPMD_mean']:.3f}</td>"
            f"<td class='num'>{r['recall_OC_mean']:.3f}</td><td class='num'>{r['lesion_sensitivity_mean']:.3f}</td></tr>")
    metric = info.rank_metric
    rel = info.run_dir.relative_to(PROJECT_ROOT) if info.run_dir.is_relative_to(PROJECT_ROOT) else info.run_dir
    return f"""
<p style="color:var(--muted);margin:4px 0 10px">Cách chọn: {html.escape(info.reason)}<br>
Mô hình đang dùng: <code>{rel.as_posix()}/model.keras</code> — trung bình qua các seed trên tập test.</p>
<table class="board"><thead><tr><th class="num">#</th><th>Mô hình</th><th>Nhóm</th>
<th class="num">{html.escape(metric)}</th><th class="num">Accuracy</th><th class="num">AUC-ROC</th>
<th class="num">Recall OPMD</th><th class="num">Recall OC</th><th class="num">Độ nhạy tổn thương</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>"""


# ============================================================================ giao diện
def build_ui(predictor: Predictor) -> gr.Blocks:
    info = predictor.info
    texts = Texts(predictor)
    examples = example_images(info)

    def run(path):
        empty = (result_html(None), texts.stepper(None), None, None, None, None, None, None, light_bars(None))
        if not path:
            return empty
        try:
            res = predictor.predict(path)
        except Exception as exc:  # noqa: BLE001
            raise gr.Error(f"Không xử lý được ảnh: {exc}") from exc
        if predictor.is_image:
            fourth, cam_orig, cam_in = res.get("feature_maps"), res.get("cam_original"), res.get("cam_input")
        else:
            fourth, cam_orig, cam_in = res.get("hog_image"), res.get("color_chart"), None
        return (result_html(res), texts.stepper(res), res["original"], res["letterbox"], res["model_input"],
                fourth, cam_orig, cam_in, light_bars(res))

    img_kw = {"show_label": False, "interactive": False, "buttons": ["fullscreen", "download"], "container": False}
    with gr.Blocks(title="Demo — Phân loại tổn thương khoang miệng") as demo:
        gr.HTML(hero_html(info))

        gr.HTML(section("01", "Phân loại ảnh", "Tải ảnh lâm sàng lên để phân loại",
                        "Ảnh màu chụp trong khoang miệng (điện thoại / máy ảnh). Kết quả gồm nhãn và xác suất của từng lớp."))
        with gr.Row(equal_height=True):
            with gr.Column(scale=5, elem_classes="card"):
                image = gr.Image(type="filepath", sources=["upload", "clipboard"], label="Ảnh lâm sàng", height=380)
                with gr.Row():
                    clear = gr.Button("Xoá", variant="secondary")
                    submit = gr.Button("Phân loại", variant="primary")
            with gr.Column(scale=4):
                result = gr.HTML(result_html(None))
        if examples:
            gr.Examples(examples=[[p] for p, _ in examples], inputs=[image],
                        example_labels=[f"Ảnh mẫu {lab}" for _, lab in examples],
                        label=f"Ảnh mẫu — thuộc tập TEST của seed {info.seed} (mô hình chưa thấy khi huấn luyện)")

        gr.HTML(section("02", "Quy trình dự đoán", "Từ ảnh đầu vào đến nhãn dự đoán",
                        "Mỗi bước dưới đây là đúng quy trình đã dùng khi huấn luyện và đánh giá mô hình."))
        stepper = gr.HTML(texts.stepper(None))
        size = predictor.img_size
        with gr.Row(equal_height=True):
            with gr.Column(elem_classes="card", min_width=200):
                gr.HTML(card_head("1", "Ảnh đầu vào", "Ảnh gốc sau khi xoay đúng hướng theo EXIF."))
                out_original = gr.Image(height=230, **img_kw)
            with gr.Column(elem_classes="card", min_width=200):
                gr.HTML(card_head("2", "Letterbox 512×512", "Thu/phóng giữ tỉ lệ, đệm viền đen — không cắt, không méo tổn thương."))
                out_letter = gr.Image(height=230, **img_kw)
            with gr.Column(elem_classes="card", min_width=200):
                gr.HTML(card_head("3", f"Đầu vào mô hình {size}×{size}",
                                  "Thu nhỏ (area + antialias); điểm ảnh được chuẩn hoá bên trong mô hình."))
                out_input = gr.Image(height=230, **img_kw)
            with gr.Column(elem_classes="card", min_width=200):
                if predictor.is_image:
                    gr.HTML(card_head("4", "Bản đồ đặc trưng",
                                      "8 kênh có cấu trúc rõ nhất ở tầng giữa của mạng (đậm = kích hoạt mạnh)."))
                else:
                    gr.HTML(card_head("4a", "HOG", "Hướng cạnh trội của từng ô 16×16 (sáng = gradient mạnh)."))
                out_fourth = gr.Image(height=230, **img_kw)
        with gr.Row(equal_height=True):
            with gr.Column(scale=2, elem_classes="card"):
                gr.HTML(card_head("5", "Phân loại — xác suất Softmax", "Nhãn dự đoán = lớp có xác suất cao nhất."))
                out_bars = gr.HTML(light_bars(None))
                if predictor.is_image:
                    gr.HTML(card_head("6", f"Grad-CAM trên đầu vào {size}×{size}",
                                      f"Bản đồ {'×'.join(map(str, predictor.backbone_out_shape[:2]))} của lớp dự đoán, "
                                      "nội suy lên ảnh vào."))
                    out_cam_in = gr.Image(height=230, **img_kw)
                else:
                    out_cam_in = gr.Image(visible=False)
            with gr.Column(scale=3, elem_classes="card"):
                if predictor.is_image:
                    gr.HTML(card_head("6", "Giải thích — Grad-CAM trên ảnh gốc",
                                      "Vùng tô xanh là nơi mô hình dựa vào nhiều nhất để ra nhãn dự đoán; "
                                      "đường viền trắng bao vùng có mức ảnh hưởng ≥ 50%."))
                else:
                    gr.HTML(card_head("4b", "Đặc trưng màu", "Phân bố Hue của vùng ảnh thật và 9 moment màu Lab."))
                out_cam = gr.Image(height=430, **img_kw)

        gr.HTML(section("03", "Mô hình", "Vì sao dùng mô hình này?"))
        with gr.Accordion(f"Bảng xếp hạng {len(info.leaderboard)} mô hình đã thực nghiệm", open=False):
            gr.HTML(leaderboard_html(info))

        gr.HTML('<div class="footer"><span>Nhập môn Thị giác máy tính · Học sâu trong phân loại mức độ tổn thương '
                'khoang miệng</span><span class="warn">Chỉ hỗ trợ sàng lọc — không thay thế chẩn đoán của bác sĩ</span></div>')

        outputs = [result, stepper, out_original, out_letter, out_input, out_fourth, out_cam, out_cam_in, out_bars]
        submit.click(run, inputs=image, outputs=outputs)
        image.change(run, inputs=image, outputs=outputs)
        clear.click(lambda: None, outputs=image)
    return demo


def make_theme() -> gr.themes.Base:
    blue = gr.themes.Color(c50="#F2F6FB", c100="#E8F0FB", c200="#CFE0F7", c300="#8CCFFF", c400="#3A9BD9",
                           c500="#1F5FBF", c600="#1A51A3", c700="#163F82", c800="#0F2E63", c900="#0B1F4B",
                           c950="#071433", name="slide_blue")
    return gr.themes.Base(
        primary_hue=blue, secondary_hue=blue, neutral_hue=gr.themes.colors.slate, radius_size=gr.themes.sizes.radius_lg,
        font=[gr.themes.GoogleFont("Montserrat"), "Segoe UI", "sans-serif"],
    ).set(
        body_background_fill="#FFFFFF", body_text_color="#1F2937", body_text_color_subdued="#6B7280",
        block_background_fill="#FFFFFF", block_border_color="#E3E8EF", border_color_primary="#E3E8EF",
        block_label_text_color="#6B7280", block_title_text_color="#0B1F4B",
        button_primary_background_fill="#1F5FBF", button_primary_background_fill_hover="#0B1F4B",
        button_primary_text_color="#FFFFFF", button_secondary_background_fill="#F2F6FB",
        button_secondary_background_fill_hover="#E8F0FB", button_secondary_text_color="#0B1F4B",
        button_secondary_border_color="#E3E8EF", color_accent="#1F5FBF", color_accent_soft="#E8F0FB",
        input_background_fill="#FFFFFF", background_fill_secondary="#F2F6FB",
    )


# Luôn hiển thị giao diện sáng giống slide.
FORCE_LIGHT_JS = """
() => {
  const url = new URL(window.location);
  if (url.searchParams.get('__theme') !== 'light') {
    url.searchParams.set('__theme', 'light');
    window.location.href = url.href;
  }
}
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", default=str(PROJECT_ROOT / "checkpoints"), help="thư mục kết quả thực nghiệm")
    parser.add_argument("--run", default=None, help="chỉ định mô hình: <model> hoặc <model>/seed_<seed>")
    parser.add_argument("--metric", default="macro_f1",
                        help="độ đo để chọn mô hình tốt nhất (macro_f1, auc_macro, lesion_sensitivity, accuracy, ...)")
    parser.add_argument("--split", default="test", choices=["test", "val"], help="tập dùng để xếp hạng mô hình")
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 để máy khác trong mạng LAN truy cập")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="tạo link công khai tạm thời của Gradio")
    args = parser.parse_args()

    try:
        info = select_best_run(Path(args.checkpoints), args.metric, args.split, args.run)
    except (FileNotFoundError, ValueError) as exc:
        print(exc)
        return 1
    print(f"Mô hình: {info.display} (seed {info.seed}) — {info.run_dir}")
    print(f"Lý do chọn: {info.reason}")
    predictor = Predictor(info)
    predictor.warmup()
    demo = build_ui(predictor)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host, server_port=args.port, share=args.share, inbrowser=False,
        theme=make_theme(), css_paths=[DEMO_DIR / "style.css"], js=FORCE_LIGHT_JS,
        allowed_paths=[str(PROJECT_ROOT / "data")])
    return 0


if __name__ == "__main__":
    sys.exit(main())
