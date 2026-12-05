"""Bước 1: Khảo sát dữ liệu (EDA) trên 1.000 ảnh X-quang ngực DICOM (tập RSNA)."""

import json
import os
from collections import Counter
import numpy as np
import pydicom

DATA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "mdai_rsna_project_x9N20BZa_images_2018-07-20-153330",
)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step1_output")
SAMPLE_SIZE = 1000


def collect_sample_dcm_paths(root_dir: str, sample_size: int) -> list[str]:
    """Lấy mẫu đều theo bước nhảy cố định để thu thập đường dẫn các file .dcm đại diện."""
    study_dirs = sorted(
        entry.path for entry in os.scandir(root_dir) if entry.is_dir()
    )
    if not study_dirs:
        raise FileNotFoundError(f"Không tìm thấy thư mục ca chụp nào trong {root_dir}")

    # Chia bước nhảy đều nhau trên toàn bộ 30.000 thư mục ca chụp
    step = max(1, len(study_dirs) // sample_size)
    sampled_studies = study_dirs[::step][:sample_size]

    dcm_paths = []
    for study_dir in sampled_studies:
        for dirpath, _, filenames in os.walk(study_dir):
            for fname in filenames:
                if fname.lower().endswith(".dcm"):
                    dcm_paths.append(os.path.join(dirpath, fname))
                    break
            if len(dcm_paths) >= len(sampled_studies):
                break
    return dcm_paths[:sample_size]


def format_tag(ds: pydicom.Dataset, attr: str):
    """Đọc an toàn giá trị thẻ DICOM, chuyển MultiValue thành tuple nếu cần."""
    val = getattr(ds, attr, None)
    if val is None:
        return "Missing"
    if isinstance(val, pydicom.multival.MultiValue):
        return tuple(float(x) for x in val)
    return str(val)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Scanning dataset directory: {DATA_DIR}")
    dcm_paths = collect_sample_dcm_paths(DATA_DIR, SAMPLE_SIZE)
    print(f"Sampled {len(dcm_paths)} DICOM files.\n")

    # Bộ đếm thống kê các thẻ metadata quan trọng của DICOM
    counters = {
        "Modality": Counter(),
        "PhotometricInterpretation": Counter(),
        "BitsAllocated": Counter(),
        "BitsStored": Counter(),
        "PixelRepresentation": Counter(),
        "Shape": Counter(),
        "HasWindowCenter": Counter(),
        "HasWindowWidth": Counter(),
        "HasRescaleSlope": Counter(),
        "HasRescaleIntercept": Counter(),
        "BodyPartExamined": Counter(),
        "ViewPosition": Counter(),
    }

    min_vals, max_vals, mean_vals, std_vals = [], [], [], []

    for path in dcm_paths:
        ds = pydicom.dcmread(path)
        arr = ds.pixel_array

        counters["Modality"][format_tag(ds, "Modality")] += 1
        counters["PhotometricInterpretation"][format_tag(ds, "PhotometricInterpretation")] += 1
        counters["BitsAllocated"][format_tag(ds, "BitsAllocated")] += 1
        counters["BitsStored"][format_tag(ds, "BitsStored")] += 1
        counters["PixelRepresentation"][format_tag(ds, "PixelRepresentation")] += 1
        counters["Shape"][f"{arr.shape[0]}x{arr.shape[1]}"] += 1
        counters["BodyPartExamined"][format_tag(ds, "BodyPartExamined")] += 1
        counters["ViewPosition"][format_tag(ds, "ViewPosition")] += 1

        counters["HasWindowCenter"][
            "Present" if getattr(ds, "WindowCenter", None) is not None else "Missing"
        ] += 1
        counters["HasWindowWidth"][
            "Present" if getattr(ds, "WindowWidth", None) is not None else "Missing"
        ] += 1
        counters["HasRescaleSlope"][
            "Present" if getattr(ds, "RescaleSlope", None) is not None else "Missing"
        ] += 1
        counters["HasRescaleIntercept"][
            "Present" if getattr(ds, "RescaleIntercept", None) is not None else "Missing"
        ] += 1

        # Lưu thống kê cường độ điểm ảnh của từng ảnh
        min_vals.append(int(arr.min()))
        max_vals.append(int(arr.max()))
        mean_vals.append(float(arr.mean()))
        std_vals.append(float(arr.std()))

    print("=== DICOM METADATA SUMMARY ===")
    for key, cnt in counters.items():
        print(f"{key}: {dict(cnt)}")

    print("\n=== PIXEL INTENSITY STATISTICS ===")
    print(f"Pixel Min  : min={min(min_vals)}, median={np.median(min_vals):.1f}, max={max(min_vals)}")
    print(f"Pixel Max  : min={min(max_vals)}, median={np.median(max_vals):.1f}, max={max(max_vals)}")
    print(f"Pixel Mean : min={min(mean_vals):.1f}, median={np.median(mean_vals):.1f}, max={max(mean_vals):.1f}")
    print(f"Pixel Std  : min={min(std_vals):.1f}, median={np.median(std_vals):.1f}, max={max(std_vals):.1f}")

    # Lưu kết quả khảo sát ra file JSON để dùng cho báo cáo
    summary = {
        "sample_size": len(dcm_paths),
        "metadata": {k: dict(v) for k, v in counters.items()},
        "pixel_min": {"min": min(min_vals), "median": float(np.median(min_vals)), "max": max(min_vals)},
        "pixel_max": {"min": min(max_vals), "median": float(np.median(max_vals)), "max": max(max_vals)},
        "pixel_mean": {"min": min(mean_vals), "median": float(np.median(mean_vals)), "max": max(mean_vals)},
        "pixel_std": {"min": min(std_vals), "median": float(np.median(std_vals)), "max": max(std_vals)},
    }
    out_json = os.path.join(OUTPUT_DIR, "eda_1000.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nSaved EDA summary: {out_json}")


if __name__ == "__main__":
    main()
