"""Module tiền xử lý ảnh y tế DICOM chuẩn hóa trước khi tăng cường độ tương phản."""

import numpy as np
import pydicom


def _first_numeric(val):
    """Lấy giá trị số thực đầu tiên nếu thẻ DICOM chứa danh sách (MultiValue)."""
    if isinstance(val, pydicom.multival.MultiValue):
        return float(val[0])
    return float(val)


def apply_windowing(img: np.ndarray, center: float, width: float) -> np.ndarray:
    """Áp dụng cửa sổ hiển thị DICOM (WindowCenter / WindowWidth) và chuẩn hóa về [0, 255]."""
    low = center - width / 2.0
    high = center + width / 2.0
    clipped = np.clip(img, low, high)
    if high == low:
        return np.zeros_like(img, dtype=np.uint8)
    scaled = (clipped - low) / (high - low) * 255.0
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def normalize_to_uint8(
    img: np.ndarray,
    percentile_clip: tuple[float, float] | None = None,
) -> np.ndarray:
    """Chuẩn hóa mảng ảnh xám 2D về kiểu uint8 [0, 255], có thể cắt nhiễu ngoại lai theo phân vị."""
    if img.dtype == np.uint8 and percentile_clip is None:
        return img.copy()

    arr = img.astype(np.float32)
    if percentile_clip is not None:
        p_low, p_high = np.percentile(arr, percentile_clip)
        arr = np.clip(arr, p_low, p_high)

    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val <= min_val:
        return np.zeros(arr.shape, dtype=np.uint8)

    scaled = (arr - min_val) / (max_val - min_val) * 255.0
    return np.clip(np.round(scaled), 0, 255).astype(np.uint8)


def load_and_preprocess_dicom(
    dcm_path: str,
    percentile_clip: tuple[float, float] | None = None,
) -> tuple[np.ndarray, dict]:
    """Đọc file DICOM và tiền xử lý chuẩn về ảnh 8-bit (uint8).

    Các bước thực hiện:
    1. Đọc mảng điểm ảnh thô (pixel_array).
    2. Quy đổi giá trị theo RescaleSlope và RescaleIntercept nếu file có chứa 2 thẻ này.
    3. Áp dụng WindowCenter / WindowWidth nếu có; ngược lại chuẩn hóa về dải [0, 255].
    4. Đảo ngược mức xám nếu PhotometricInterpretation là 'MONOCHROME1' (tránh ảnh bị âm bản).
    """
    ds = pydicom.dcmread(dcm_path)
    raw = ds.pixel_array
    arr = raw.astype(np.float32)

    # Bước 2: Quy đổi đơn vị tuyến tính nếu có RescaleSlope / RescaleIntercept
    slope = getattr(ds, "RescaleSlope", None)
    intercept = getattr(ds, "RescaleIntercept", None)
    has_rescale = slope is not None or intercept is not None
    if has_rescale:
        s = _first_numeric(slope) if slope is not None else 1.0
        b = _first_numeric(intercept) if intercept is not None else 0.0
        arr = arr * s + b

    # Bước 3: Áp dụng Windowing hoặc chuẩn hóa về 8-bit
    wc = getattr(ds, "WindowCenter", None)
    ww = getattr(ds, "WindowWidth", None)
    has_window = wc is not None and ww is not None

    if has_window:
        img_u8 = apply_windowing(arr, _first_numeric(wc), _first_numeric(ww))
    elif raw.dtype == np.uint8 and not has_rescale and percentile_clip is None:
        # Ảnh RSNA đã ở sẵn định dạng 8-bit nên giữ nguyên giá trị gốc
        img_u8 = raw.copy()
    else:
        img_u8 = normalize_to_uint8(arr, percentile_clip=percentile_clip)

    # Bước 4: Đảm bảo quy ước 0 = đen, 255 = trắng (MONOCHROME2)
    photometric = str(getattr(ds, "PhotometricInterpretation", "MONOCHROME2"))
    inverted = False
    if photometric.upper() == "MONOCHROME1":
        img_u8 = 255 - img_u8
        inverted = True

    meta = {
        "path": dcm_path,
        "sop_uid": str(getattr(ds, "SOPInstanceUID", "")),
        "view_position": str(getattr(ds, "ViewPosition", "Unknown")),
        "photometric": photometric,
        "inverted": inverted,
        "has_rescale": has_rescale,
        "has_window": has_window,
        "raw_dtype": str(raw.dtype),
        "shape": raw.shape,
        "mean": float(img_u8.mean()),
        "std": float(img_u8.std()),
        "min": int(img_u8.min()),
        "max": int(img_u8.max()),
    }
    return img_u8, meta
