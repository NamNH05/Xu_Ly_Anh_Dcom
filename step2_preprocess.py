"""Bước 2: Tiền xử lý chuẩn DICOM trên 1.000 ảnh và trích xuất 4 ca đại diện."""

import json
import os
import cv2
import matplotlib.pyplot as plt

from dicom_preprocess import load_and_preprocess_dicom
from step1_eda import DATA_DIR, collect_sample_dcm_paths

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step2_output")
SAMPLE_SIZE = 1000


def select_representative_cases(records: list[dict]) -> dict[str, dict]:
    """Chọn 4 ảnh đại diện: tối nhất, sáng nhất, tương phản thấp nhất và tương phản trung bình."""
    by_mean = sorted(records, key=lambda r: r["mean"])
    by_std = sorted(records, key=lambda r: r["std"])

    return {
        "dark_low_mean": by_mean[0],
        "bright_high_mean": by_mean[-1],
        "low_contrast_std": by_std[0],
        "normal_median_std": by_std[len(by_std) // 2],
    }


def save_overview_figure(cases: dict[str, dict], out_path: str) -> None:
    """Vẽ lưới 2x4 gồm 4 ảnh đại diện sau tiền xử lý và biểu đồ histogram tương ứng."""
    titles = {
        "dark_low_mean": "Anh toi (Low Mean)",
        "bright_high_mean": "Anh sang (High Mean)",
        "low_contrast_std": "Tuong phan thap (Low Std)",
        "normal_median_std": "Trung binh (Median Std)",
    }

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for idx, (key, meta) in enumerate(cases.items()):
        img, _ = load_and_preprocess_dicom(meta["path"])

        # Hàng trên: hiển thị ảnh X-quang
        ax_img = axes[0, idx]
        ax_img.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax_img.set_title(
            f"{titles[key]}\nView={meta['view_position']} | Mean={meta['mean']:.1f}, Std={meta['std']:.1f}",
            fontsize=10,
        )
        ax_img.axis("off")

        # Hàng dưới: hiển thị phân bố histogram mức xám [0, 255]
        ax_hist = axes[1, idx]
        ax_hist.hist(img.ravel(), bins=256, range=(0, 255), color="steelblue", alpha=0.85)
        ax_hist.set_xlim(0, 255)
        ax_hist.set_xlabel("Muc xam (0-255)")
        if idx == 0:
            ax_hist.set_ylabel("So diem anh")
        ax_hist.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    dcm_paths = collect_sample_dcm_paths(DATA_DIR, SAMPLE_SIZE)
    print(f"Preprocessing {len(dcm_paths)} DICOM files...")

    # Tiền xử lý toàn bộ 1.000 ảnh để lấy thông số Mean và Std
    records = []
    for path in dcm_paths:
        _, meta = load_and_preprocess_dicom(path)
        records.append(meta)

    cases = select_representative_cases(records)

    # Xuất 4 ảnh đại diện ra PNG và lưu metadata vào JSON cho Bước 3
    manifest = {}
    for label, meta in cases.items():
        img, _ = load_and_preprocess_dicom(meta["path"])
        png_path = os.path.join(OUTPUT_DIR, f"{label}.png")
        cv2.imwrite(png_path, img)
        manifest[label] = {**meta, "preprocessed_png": png_path}
        print(
            f"[{label}] View={meta['view_position']}, "
            f"Mean={meta['mean']:.1f}, Std={meta['std']:.1f}, "
            f"Min={meta['min']}, Max={meta['max']} -> saved {os.path.basename(png_path)}"
        )

    manifest_path = os.path.join(OUTPUT_DIR, "representative_cases.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    fig_path = os.path.join(OUTPUT_DIR, "representative_samples.png")
    save_overview_figure(cases, fig_path)
    print(f"\nSaved overview figure: {fig_path}")
    print(f"Saved case manifest : {manifest_path}")


if __name__ == "__main__":
    main()
