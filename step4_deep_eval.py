"""Bước 4: Đánh giá chuyên sâu trên 1.000 ảnh (biểu đồ đánh đổi clipLimit và phân tích PA vs AP)."""

import csv
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import matplotlib.pyplot as plt
import numpy as np

from dicom_preprocess import load_and_preprocess_dicom
from step1_eda import DATA_DIR, collect_sample_dcm_paths
from step3_enhance_and_eval import METHODS, METRIC_KEYS, apply_method, evaluate_image

STEP3_SUMMARY_CSV = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "step3_output",
    "metrics_summary_1000.csv",
)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step4_output")
SAMPLE_SIZE = 1000


def load_summary_csv(path: str) -> dict[str, dict[str, float]]:
    """Đọc bảng kết quả trung bình từ Bước 3 (metrics_summary_1000.csv)."""
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            method = row["Method"]
            data[method] = {k: float(v) for k, v in row.items() if k != "Method"}
    return data


def plot_ablation_tradeoff(summary: dict[str, dict[str, float]], out_path: str) -> None:
    """Vẽ biểu đồ đánh đổi khi thay đổi clipLimit của CLAHE so với đường chuẩn Global HE."""
    clips = [1.5, 2.0, 3.0, 4.0]
    keys = ["CLAHE_c1.5_g8", "CLAHE_c2.0_g8", "CLAHE_c3.0_g8", "CLAHE_c4.0_g8"]
    he = summary["Global_HE"]
    orig = summary["Original"]

    panels = [
        ("Entropy", "Entropy (H) - cao hon la tot", "tab:blue"),
        ("EME", "EME (Tuong phan cuc bo) - cao hon la tot", "tab:green"),
        ("SSIM", "SSIM (Bao toan cau truc) - gan 1.0 la tot", "tab:purple"),
        ("AMBE", "AMBE (Lech do sang) - thap hon la tot", "tab:orange"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    for ax, (metric, title, color) in zip(axes.ravel(), panels):
        means = [summary[k][f"{metric}_mean"] for k in keys]
        stds = [summary[k][f"{metric}_std"] for k in keys]

        # Vẽ đường trung bình kèm thanh sai số (± std) theo từng mức clipLimit
        ax.errorbar(
            clips, means, yerr=stds, marker="o", linewidth=2, capsize=4,
            color=color, label="CLAHE (8x8)",
        )
        # Vẽ đường nét đứt làm mốc đối chiếu của Global HE
        ax.axhline(
            he[f"{metric}_mean"], color="crimson", linestyle="--", linewidth=1.6,
            label=f"Global HE ({he[f'{metric}_mean']:.2f})",
        )
        if metric in ("Entropy", "EME"):
            ax.axhline(
                orig[f"{metric}_mean"], color="gray", linestyle=":", linewidth=1.4,
                label=f"Original ({orig[f'{metric}_mean']:.2f})",
            )
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("clipLimit")
        ax.set_xticks(clips)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=9)

    fig.suptitle(
        f"Danh doi tham so clipLimit cua CLAHE (8x8) tren {SAMPLE_SIZE} anh DICOM",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def eval_view_worker(path: str) -> tuple[str, dict[str, dict[str, float]]]:
    """Hàm xử lý song song: đánh giá toàn bộ thuật toán và trả về tư thế chụp (PA/AP)."""
    orig, meta = load_and_preprocess_dicom(path)
    res_map = {name: evaluate_image(orig, apply_method(orig, spec)) for name, spec in METHODS}
    return meta["view_position"], res_map


def evaluate_by_view_position(out_csv: str, out_fig: str) -> None:
    """So sánh hiệu quả thuật toán tách riêng theo 2 nhóm tư thế chụp PA và AP."""
    paths = collect_sample_dcm_paths(DATA_DIR, SAMPLE_SIZE)
    workers = max(1, (os.cpu_count() or 4) - 1)
    print(f"Running PA vs AP evaluation on {len(paths)} images using {workers} workers...")

    view_counts = Counter()
    view_agg = {
        vp: {name: {k: [] for k in METRIC_KEYS} for name, _ in METHODS}
        for vp in ("PA", "AP")
    }

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(eval_view_worker, p) for p in paths]
        for fut in as_completed(futures):
            vp, res_map = fut.result()
            view_counts[vp] += 1
            if vp in view_agg:
                for method_name, _ in METHODS:
                    for k in METRIC_KEYS:
                        val = res_map[method_name][k]
                        if np.isfinite(val):
                            view_agg[vp][method_name][k].append(val)

    # Tổng hợp bảng số liệu theo từng tư thế PA và AP
    rows = []
    grouped = {"PA": {}, "AP": {}}
    print(f"\n=== PHAN TICH THEO TU THE CHUP ({SAMPLE_SIZE} ANH) ===")
    for vp in ("PA", "AP"):
        for method_name, _ in METHODS:
            row = {"ViewPosition": vp, "Method": method_name, "Count": view_counts[vp]}
            for k in METRIC_KEYS:
                vals = view_agg[vp][method_name][k]
                row[f"{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
                row[f"{k}_std"] = float(np.std(vals)) if vals else float("nan")
            grouped[vp][method_name] = row
            rows.append(row)
            if method_name in ("Original", "Global_HE", "CLAHE_c2.0_g8"):
                print(
                    f"{vp} (n={view_counts[vp]}) | {method_name:<14} | "
                    f"H={row['Entropy_mean']:.3f} | AMBE={row['AMBE_mean']:.2f} | "
                    f"EME={row['EME_mean']:.2f} | SSIM={row['SSIM_mean']:.3f}"
                )

    fieldnames = ["ViewPosition", "Method", "Count"] + [
        f"{k}_{s}" for k in METRIC_KEYS for s in ("mean", "std")
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Vẽ biểu đồ cột đối chiếu PA vs AP trên 4 chỉ số chính
    eval_methods = ["Original", "Global_HE", "CLAHE_c2.0_g8"]
    plot_metrics = ["Entropy", "EME", "AMBE", "SSIM"]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.5))
    x = np.arange(len(eval_methods))
    width = 0.35

    for ax, metric in zip(axes, plot_metrics):
        pa_vals = [grouped["PA"][m][f"{metric}_mean"] for m in eval_methods]
        ap_vals = [grouped["AP"][m][f"{metric}_mean"] for m in eval_methods]
        ax.bar(x - width / 2, pa_vals, width, label=f"PA (n={view_counts['PA']})", color="steelblue")
        ax.bar(x + width / 2, ap_vals, width, label=f"AP (n={view_counts['AP']})", color="coral")
        ax.set_title(metric, fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(["Original", "Global HE", "CLAHE 2.0"], rotation=15)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5)

    fig.suptitle(
        f"So sanh hieu qua theo tu the chup PA vs AP (tong {view_counts['PA'] + view_counts['AP']} anh)",
        fontsize=13, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_fig, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    summary = load_summary_csv(STEP3_SUMMARY_CSV)

    ablation_fig = os.path.join(OUTPUT_DIR, "ablation_tradeoff_chart_1000.png")
    plot_ablation_tradeoff(summary, ablation_fig)

    view_csv = os.path.join(OUTPUT_DIR, "metrics_by_view_position_1000.csv")
    view_fig = os.path.join(OUTPUT_DIR, "pa_vs_ap_comparison_1000.png")
    evaluate_by_view_position(view_csv, view_fig)

    print(f"\nSaved Step 4 outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
