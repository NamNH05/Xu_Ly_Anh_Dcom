"""Bước 3: So sánh Global HE và CLAHE trên 4 ca đại diện và đánh giá trên 1.000 ảnh DICOM."""

import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from dicom_preprocess import load_and_preprocess_dicom
from step1_eda import DATA_DIR, collect_sample_dcm_paths

STEP2_MANIFEST = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "step2_output",
    "representative_cases.json",
)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step3_output")
SAMPLE_SIZE = 1000
METRIC_KEYS = ["Entropy", "AMBE", "StdDev", "EME", "SSIM", "PSNR"]

# Danh sách 7 cấu hình cần thử nghiệm: Ảnh gốc, Global HE và 5 bộ tham số CLAHE
METHODS = [
    ("Original", None),
    ("Global_HE", ("he",)),
    ("CLAHE_c1.5_g8", ("clahe", 1.5, (8, 8))),
    ("CLAHE_c2.0_g8", ("clahe", 2.0, (8, 8))),
    ("CLAHE_c3.0_g8", ("clahe", 3.0, (8, 8))),
    ("CLAHE_c4.0_g8", ("clahe", 4.0, (8, 8))),
    ("CLAHE_c2.0_g16", ("clahe", 2.0, (16, 16))),
]


def apply_method(img: np.ndarray, spec) -> np.ndarray:
    """Áp dụng cân bằng histogram toàn cục (Global HE) hoặc cục bộ (CLAHE)."""
    if spec is None:
        return img.copy()
    if spec[0] == "he":
        return cv2.equalizeHist(img)
    if spec[0] == "clahe":
        _, clip_limit, grid_size = spec
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=grid_size)
        return clahe.apply(img)
    raise ValueError(f"Cấu hình thuật toán không hợp lệ: {spec}")


def compute_entropy(img: np.ndarray) -> float:
    """Tính Entropy Shannon (bit) để đo lượng thông tin chi tiết trên ảnh 8-bit."""
    hist = np.bincount(img.ravel(), minlength=256).astype(np.float64)
    probs = hist / hist.sum()
    probs = probs[probs > 0]
    return float(-np.sum(probs * np.log2(probs)))


def compute_eme(img: np.ndarray, block_size: int = 32) -> float:
    """Tính chỉ số EME (Measure of Enhancement) đo độ tương phản cục bộ trên từng khối 32x32."""
    h, w = img.shape
    rows = h // block_size
    cols = w // block_size
    cropped = img[: rows * block_size, : cols * block_size].astype(np.float64)
    blocks = cropped.reshape(rows, block_size, cols, block_size).transpose(0, 2, 1, 3)
    # Cộng thêm 1.0 để tránh chia cho 0 hoặc log(0) ở các khối nền đen hoàn toàn
    b_min = blocks.min(axis=(2, 3)) + 1.0
    b_max = blocks.max(axis=(2, 3)) + 1.0
    return float(np.mean(20.0 * np.log(b_max / b_min)))


def evaluate_image(orig: np.ndarray, enh: np.ndarray) -> dict[str, float]:
    """Tính bộ 6 chỉ số đánh giá định lượng: Entropy, AMBE, StdDev, EME, SSIM và PSNR."""
    entropy = compute_entropy(enh)
    ambe = float(abs(float(enh.mean()) - float(orig.mean())))
    std_dev = float(enh.std())
    eme = compute_eme(enh)
    if np.array_equal(orig, enh):
        ssim_val = 1.0
        psnr_val = float("inf")
    else:
        ssim_val = float(structural_similarity(orig, enh, data_range=255))
        psnr_val = float(peak_signal_noise_ratio(orig, enh, data_range=255))
    return {
        "Entropy": entropy,
        "AMBE": ambe,
        "StdDev": std_dev,
        "EME": eme,
        "SSIM": ssim_val,
        "PSNR": psnr_val,
    }


def evaluate_single_dicom(path: str) -> dict[str, dict[str, float]]:
    """Hàm xử lý song song: chạy toàn bộ 7 cấu hình và tính chỉ số cho 1 file DICOM."""
    orig, _ = load_and_preprocess_dicom(path)
    return {name: evaluate_image(orig, apply_method(orig, spec)) for name, spec in METHODS}


def save_case_comparison(case_name: str, orig: np.ndarray, out_path: str) -> None:
    """Vẽ lưới so sánh trực quan (ảnh + histogram) cho 1 ca đại diện qua các thuật toán."""
    selected = [
        ("Original", None),
        ("Global_HE", ("he",)),
        ("CLAHE (1.5, 8x8)", ("clahe", 1.5, (8, 8))),
        ("CLAHE (2.0, 8x8)", ("clahe", 2.0, (8, 8))),
        ("CLAHE (4.0, 8x8)", ("clahe", 4.0, (8, 8))),
        ("CLAHE (2.0, 16x16)", ("clahe", 2.0, (16, 16))),
    ]

    fig, axes = plt.subplots(2, len(selected), figsize=(22, 7.5))
    for idx, (label, spec) in enumerate(selected):
        res = apply_method(orig, spec)
        m = evaluate_image(orig, res)

        ax_img = axes[0, idx]
        ax_img.imshow(res, cmap="gray", vmin=0, vmax=255)
        ax_img.set_title(
            f"{label}\nH={m['Entropy']:.2f} | AMBE={m['AMBE']:.1f} | SSIM={m['SSIM']:.3f}",
            fontsize=9.5,
        )
        ax_img.axis("off")

        ax_hist = axes[1, idx]
        ax_hist.hist(res.ravel(), bins=256, range=(0, 255), color="teal", alpha=0.85)
        ax_hist.set_xlim(0, 255)
        ax_hist.set_xlabel("Muc xam")
        if idx == 0:
            ax_hist.set_ylabel("So diem anh")
        ax_hist.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(f"So sanh tang cuong tuong phan: {case_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def save_zoom_comparison(orig: np.ndarray, out_path: str) -> None:
    """Cắt phóng đại vùng nhu mô phổi để quan sát rõ độ sắc nét và nhiễu hạt."""
    h, w = orig.shape
    y1, y2 = int(h * 0.25), int(h * 0.65)
    x1, x2 = int(w * 0.18), int(w * 0.48)

    items = [
        ("Original (Crop phoi)", apply_method(orig, None)),
        ("Global HE (Crop phoi)", apply_method(orig, ("he",))),
        ("CLAHE clip=2.0, 8x8", apply_method(orig, ("clahe", 2.0, (8, 8)))),
        ("CLAHE clip=4.0, 8x8", apply_method(orig, ("clahe", 4.0, (8, 8)))),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax, (title, img) in zip(axes, items):
        ax.imshow(img[y1:y2, x1:x2], cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    fig.suptitle("Phong dai vung nhu mo phoi (ca tuong phan thap)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(STEP2_MANIFEST, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Phần 1: Đánh giá và xuất hình ảnh đối chiếu cho 4 ca đại diện
    rep_rows = []
    for case_name, info in manifest.items():
        orig, _ = load_and_preprocess_dicom(info["path"])
        save_case_comparison(case_name, orig, os.path.join(OUTPUT_DIR, f"compare_{case_name}.png"))
        if case_name == "low_contrast_std":
            save_zoom_comparison(orig, os.path.join(OUTPUT_DIR, "zoom_low_contrast.png"))
        for method_name, spec in METHODS:
            res = apply_method(orig, spec)
            rep_rows.append({"Case": case_name, "Method": method_name, **evaluate_image(orig, res)})

    rep_csv = os.path.join(OUTPUT_DIR, "metrics_representative.csv")
    with open(rep_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Case", "Method"] + METRIC_KEYS)
        writer.writeheader()
        writer.writerows(rep_rows)

    # Phần 2: Chạy đa tiến trình tính chỉ số trung bình trên 1.000 ảnh DICOM
    sample_paths = collect_sample_dcm_paths(DATA_DIR, SAMPLE_SIZE)
    workers = max(1, (os.cpu_count() or 4) - 1)
    print(f"Evaluating {len(sample_paths)} DICOM images using {workers} workers...")

    agg = {name: {k: [] for k in METRIC_KEYS} for name, _ in METHODS}
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(evaluate_single_dicom, p) for p in sample_paths]
        for fut in as_completed(futures):
            res_map = fut.result()
            done += 1
            for method_name, _ in METHODS:
                for k in METRIC_KEYS:
                    val = res_map[method_name][k]
                    if np.isfinite(val):
                        agg[method_name][k].append(val)
            if done % 200 == 0 or done == len(sample_paths):
                print(f"Progress: {done}/{len(sample_paths)} images completed")

    # Tính trung bình và độ lệch chuẩn cho từng phương pháp rồi lưu CSV
    summary_rows = []
    print(f"\n=== TRUNG BINH TREN {len(sample_paths)} ANH DICOM ===")
    header = f"{'Method':<16} | {'Entropy':>8} | {'AMBE':>7} | {'StdDev':>7} | {'EME':>7} | {'SSIM':>7} | {'PSNR':>7}"
    print(header)
    print("-" * len(header))
    for method_name, _ in METHODS:
        row = {"Method": method_name}
        for k in METRIC_KEYS:
            vals = agg[method_name][k]
            row[f"{k}_mean"] = float(np.mean(vals)) if vals else float("nan")
            row[f"{k}_std"] = float(np.std(vals)) if vals else float("nan")
        summary_rows.append(row)
        psnr_str = f"{row['PSNR_mean']:7.2f}" if np.isfinite(row["PSNR_mean"]) else "    inf"
        print(
            f"{method_name:<16} | "
            f"{row['Entropy_mean']:8.3f} | "
            f"{row['AMBE_mean']:7.2f} | "
            f"{row['StdDev_mean']:7.2f} | "
            f"{row['EME_mean']:7.2f} | "
            f"{row['SSIM_mean']:7.3f} | "
            f"{psnr_str}"
        )

    sum_csv = os.path.join(OUTPUT_DIR, "metrics_summary_1000.csv")
    fieldnames = ["Method"] + [f"{k}_{s}" for k in METRIC_KEYS for s in ("mean", "std")]
    with open(sum_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\nSaved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
