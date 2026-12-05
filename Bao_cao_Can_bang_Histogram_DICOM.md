# Tìm hiểu thuật toán cân bằng Histogram ứng dụng trong tăng cường độ tương phản của ảnh Y tế (DICOM)

---

## Chương 1: Cơ sở lý thuyết về thuật toán Cân bằng Histogram

### 1.1. Khái niệm Histogram của ảnh số
Đối với một ảnh xám có kích thước $M \times N$ điểm ảnh với $L$ mức xám rời rạc $r_k \in [0, L-1]$ (ví dụ $L = 256$ với ảnh 8-bit):
- **Histogram** biểu diễn tần suất xuất hiện $n_k$ của từng mức xám $r_k$ trong ảnh.
- **Hàm khối xác suất (PMF)** của mức xám $r_k$ được định nghĩa là:
  $$p_r(r_k) = \frac{n_k}{M \times N}, \quad k = 0, 1, \dots, L-1$$

Nếu histogram co cụm trong một khoảng hẹp, ảnh sẽ có độ tương phản thấp (quá tối, quá sáng hoặc xám mờ). Mục tiêu của cân bằng histogram là biến đổi phân bố mức xám sao cho trải đều hơn trên toàn bộ dải động $[0, L-1]$.

### 1.2. Cân bằng Histogram toàn cục (Global Histogram Equalization - Global HE)
Global HE sử dụng **hàm phân bố tích lũy (CDF)** làm hàm ánh xạ mức xám phi tuyến:
$$CDF(r_k) = \sum_{j=0}^{k} p_r(r_j)$$

Mức xám mới $s_k$ sau biến đổi được tính theo công thức:
$$s_k = \text{round}\big((L - 1) \cdot CDF(r_k)\big)$$

**Ưu điểm:** Đơn giản, tốc độ xử lý nhanh, không cần tham số đầu vào.  
**Hạn chế trên ảnh y tế:**
- Do tính CDF trên toàn ảnh, các vùng có diện tích lớn (như nền đen hoặc viền padding của ảnh X-quang) làm giá trị CDF tăng vọt, kéo các vùng mô cần quan sát bị cháy sáng hoặc tối đen.
- Dễ xảy ra hiện tượng gộp các mức xám gần nhau thành một mức, tạo khoảng trống "răng cưa" trên histogram và làm giảm lượng thông tin chi tiết (Entropy).

### 1.3. Cân bằng Histogram thích nghi giới hạn tương phản (CLAHE)
Để khắc phục nhược điểm của Global HE, thuật toán **AHE (Adaptive HE)** chia ảnh thành các ô lưới nhỏ (tiles) và cân bằng riêng từng ô. Tuy nhiên, AHE lại khuếch đại nhiễu rất mạnh ở các vùng đồng nhất.

**CLAHE (Contrast Limited Adaptive Histogram Equalization)** cải tiến AHE qua 3 bước chính:
1. **Chia lưới cục bộ (`tileGridSize`):** Chia ảnh thành $m \times n$ ô chữ nhật (ví dụ $8 \times 8$ hoặc $16 \times 16$) và tính histogram riêng cho từng ô.
2. **Giới hạn độ tương phản (`clipLimit`):** Cắt phần đỉnh histogram vượt quá ngưỡng `clipLimit` trong mỗi ô, sau đó phân phối đều phần diện tích bị cắt xuống toàn bộ các bin của ô đó trước khi tính CDF. Cơ chế này giúp giới hạn độ dốc hàm biến đổi, tránh khuếch đại nhiễu hạt.
3. **Nội suy song tuyến (Bilinear Interpolation):** Tính giá trị điểm ảnh dựa trên nội suy hàm biến đổi của 4 ô lân cận gần nhất, giúp triệt tiêu hiện tượng đường biên ô vuông (blocking artifacts) trên ảnh kết quả.

---

## Chương 2: Tìm hiểu về ảnh Y tế định dạng DICOM

### 2.1. Tổng quan chuẩn DICOM
**DICOM (Digital Imaging and Communications in Medicine)** (`.dcm`) là chuẩn quốc tế cho lưu trữ, truyền tải và hiển thị hình ảnh y tế (X-quang kỹ thuật số CR/DX, CT, MRI, siêu âm...). Khác với ảnh thông thường (`.jpg`, `.png`), một file `.dcm` bao gồm 2 phần gắn liền:
- **Header (Metadata):** Lưu thông tin bệnh nhân, thiết bị chụp, tư thế chụp, thông số vật lý và quy ước hiển thị.
- **Pixel Data:** Ma trận dữ liệu điểm ảnh thô.

### 2.2. Các thẻ Metadata quan trọng trong xử lý ảnh DICOM
Khi đọc và tiền xử lý ảnh DICOM, cần đặc biệt kiểm tra các thẻ sau:

| Thẻ DICOM | Ý nghĩa và tác động đến xử lý ảnh |
| :--- | :--- |
| `Modality` | Phương thức chẩn đoán hình ảnh (ví dụ: `CR` – X-quang điện toán, `CT`, `MR`). |
| `BitsAllocated` / `BitsStored` | Độ sâu bit lưu trữ (thường là 8-bit, 12-bit hoặc 16-bit). Quyết định dải giá trị gốc trước khi chuẩn hóa. |
| `PhotometricInterpretation` | Quy ước hiển thị mức xám: `MONOCHROME2` (giá trị nhỏ = đen, giá trị lớn = trắng) và `MONOCHROME1` (ngược lại). Nếu gặp `MONOCHROME1` mà không đảo mức xám thì ảnh sẽ bị âm bản. |
| `RescaleSlope` & `RescaleIntercept` | Hệ số quy đổi tuyến tính $y = \text{slope} \cdot x + \text{intercept}$ từ giá trị lưu trữ thô sang đơn vị vật lý chuẩn. |
| `WindowCenter` & `WindowWidth` | Tham số cửa sổ hiển thị (VOI Windowing) giúp tập trung dải xám vào vùng mô quan tâm (phổi, xương, mô mềm). |
| `ViewPosition` | Tư thế chụp (với X-quang ngực thường là `PA` – sau-trước hoặc `AP` – trước-sau). |

### 2.3. Đặc thù độ tương phản trên ảnh X-quang ngực (Chest X-ray)
Trên ảnh X-quang ngực, vùng khí ngoài lồng ngực và khí trong phổi hấp thụ tia X ít nên có mức xám thấp (tối); xương sườn, cột sống và bóng tim hấp thụ tia X mạnh nên có mức xám cao (sáng). Trong khi đó, **vân phổi, mạch máu và các tổn thương thâm nhiễm/viêm phổi** nằm ở dải trung gian với chênh lệch cường độ nhỏ. Do đó, tăng cường độ tương phản cục bộ đóng vai trò quan trọng giúp tách bạch ranh giới mô phổi mà không làm mất chi tiết ở vùng sáng/tối cực trị.

---

## Chương 3: Ứng dụng, xây dựng, cài đặt thực nghiệm và đánh giá kết quả

### 3.1. Bộ dữ liệu thực nghiệm và Khảo sát dữ liệu (EDA)

#### a) Mô tả dữ liệu
Đề tài sử dụng tập ảnh X-quang ngực định dạng `.dcm` từ cuộc thi **RSNA Pneumonia Detection Challenge (2018)** lưu trữ trong thư mục `mdai_rsna_project_x9N20BZa_images_2018-07-20-153330` gồm tổng cộng **30.000 file `.dcm`** được tổ chức theo cấu trúc UID (`StudyUID/SeriesUID/SOPInstanceUID.dcm`).

Để đảm bảo tính đại diện thống kê và tốc độ thực nghiệm, chương trình trích mẫu đều **1.000 ảnh DICOM** (bước nhảy cố định trên toàn bộ 30.000 ca) thông qua script `step1_eda.py`.

#### b) Kết quả khảo sát trên 1.000 ảnh mẫu (`step1_output/eda_1000.json`)

| Thuộc tính khảo sát | Kết quả trên 1.000 ảnh | Nhận xét |
| :--- | :--- | :--- |
| `Modality` / `BodyPartExamined` | `CR` (1.000) / `CHEST` (1.000) | Đồng nhất 100% ảnh X-quang lồng ngực. |
| `Shape` | `1024 x 1024` (1.000/1.000) | Kích thước đồng nhất, chia hết cho lưới `8x8` và `16x16`. |
| `BitsAllocated` / `BitsStored` | `8` / `8` (`uint8`) | Dữ liệu RSNA đã được chuẩn hóa sẵn về 8-bit (`0–255`). |
| `PhotometricInterpretation` | `MONOCHROME2` (1.000/1.000) | Quy ước chuẩn (`0` = đen, `255` = trắng). |
| `WindowCenter` / `WindowWidth` / `Rescale` | `Missing` (1.000/1.000) | Không có thẻ Windowing/Rescale kèm theo. |
| `ViewPosition` | `PA`: **534** (53.4%), `AP`: **466** (46.6%) | Phân bố cân bằng giữa 2 tư thế chụp `PA` và `AP`. |
| `Pixel Mean` (Độ sáng trung bình) | Min = `41.7`, Trung vị = `119.2`, Max = `191.1` | Độ sáng giữa các ảnh chênh lệch rất lớn. |
| `Pixel Std` (Độ lệch chuẩn) | Min = `26.5`, Trung vị = `60.3`, Max = `90.1` | Nhiều ảnh có độ tương phản rất thấp (`Std ~ 26.5`). |

Từ tập 1.000 ảnh, Bước 2 (`step2_preprocess.py`) tự động chọn ra **4 ca đại diện** cho các tình huống cực trị về độ sáng và độ tương phản:

![4 ca ảnh đại diện sau tiền xử lý và histogram tương ứng](step2_output/representative_samples.png)

---

### 3.2. Xây dựng Pipeline xử lý và Cài đặt thực nghiệm

#### a) Kiến trúc mã nguồn (4 bước tuần tự)
Hệ thống thực nghiệm được cài đặt bằng Python (sử dụng `pydicom`, `opencv-python`, `scikit-image`, `numpy`, `matplotlib`) và tổ chức thành các module rõ ràng:
1. **`dicom_preprocess.py`:** Hàm `load_and_preprocess_dicom` thực hiện đọc `pixel_array`, áp dụng `RescaleSlope`/`RescaleIntercept` (nếu có), `WindowCenter`/`WindowWidth` (nếu có), chuẩn hóa về `uint8` và tự động đảo ngược mức xám nếu gặp `MONOCHROME1`.
2. **`step1_eda.py`:** Quét và thống kê metadata trên 1.000 ảnh DICOM (`step1_output/eda_1000.json`).
3. **`step2_preprocess.py`:** Tiền xử lý 1.000 ảnh, chọn 4 ca đại diện và vẽ tổng quan histogram (`step2_output/`).
4. **`step3_enhance_and_eval.py`:** Thực thi song song (đa tiến trình `ProcessPoolExecutor`) 7 cấu hình thử nghiệm trên 1.000 ảnh và xuất ảnh đối chiếu trực quan (`step3_output/`):
   - `Original` (Ảnh gốc sau tiền xử lý chuẩn)
   - `Global_HE` (`cv2.equalizeHist`)
   - `CLAHE` với 5 bộ tham số khảo sát: `(clipLimit=1.5, 8x8)`, `(2.0, 8x8)`, `(3.0, 8x8)`, `(4.0, 8x8)`, và `(2.0, 16x16)`.
5. **`step4_deep_eval.py`:** Vẽ biểu đồ đánh đổi tham số `clipLimit` và phân tích hiệu quả tách riêng theo 2 nhóm tư thế `PA` vs `AP` trên toàn bộ 1.000 ảnh (`step4_output/`).

#### b) Các chỉ số đánh giá định lượng
Do bài toán tăng cường ảnh y tế không có ảnh chuẩn tuyệt đối (ground truth), đề tài sử dụng đồng thời 6 chỉ số bổ trợ nhau:
- **Entropy ($H$):** $H = -\sum_{k=0}^{255} p(k) \log_2 p(k)$ — đo lượng thông tin chi tiết trên ảnh ($H$ cao hơn chứng tỏ dải mức xám phong phú hơn).
- **AMBE (Absolute Mean Brightness Error):** $\text{AMBE} = |\mu_{\text{out}} - \mu_{\text{in}}|$ — đo độ lệch độ sáng trung bình so với ảnh gốc (**càng nhỏ càng tốt**).
- **StdDev ($\sigma$):** Độ lệch chuẩn cường độ sáng, phản ánh độ trải rộng tương phản toàn cục.
- **EME (Measure of Enhancement):** Chia ảnh thành các khối $32 \times 32$ và tính $\text{EME} = \frac{1}{k_1 k_2} \sum 20 \ln \frac{I_{\max} + 1}{I_{\min} + 1}$ — đo độ tương phản cục bộ (**càng cao càng rõ chi tiết**).
- **SSIM & PSNR** *(tính so với ảnh gốc)*: Kiểm soát mức độ bảo toàn cấu trúc giải phẫu và phát hiện suy giảm chất lượng do nhiễu hạt khi tăng tương phản quá mức.

---

### 3.3. Kết quả đánh giá định tính (Trực quan)

#### a) So sánh trên ca tương phản thấp (`low_contrast_std`) và ảnh tối (`dark_low_mean`)

![So sánh các thuật toán trên ca tương phản thấp](step3_output/compare_low_contrast_std.png)

- **Ảnh gốc (`Original`):** Histogram co cụm hẹp ở vùng giữa (`50–150`), bỏ trống hoàn toàn dải sáng `155–255`, dẫn đến ảnh xám mờ, khó quan sát vân phổi.
- **Global HE:** Kéo dãn histogram ra toàn dải `[0, 255]` nhưng xuất hiện các **khoảng trống răng cưa** do gộp bin mức xám, làm `Entropy` **giảm** từ `6.71` xuống `6.61` và độ lệch sáng `AMBE = 20.6`. Vùng đỉnh phổi trái bị kéo tối đen trong khi vùng bụng dưới bị lóa sáng.
- **CLAHE (`clipLimit=2.0, 8x8`):** Histogram phân bố liên tục, mượt mà hơn (`H = 7.10`), làm rõ hệ thống xương sườn và mạch máu phổi mà vẫn giữ cấu trúc tự nhiên (`SSIM = 0.866`).

![So sánh các thuật toán trên ca ảnh tối có padding đen lớn](step3_output/compare_dark_low_mean.png)

Trên ca **`dark_low_mean`** có vùng viền đen lớn (`> 500.000` pixel ở mức `0`), Global HE bị cột `0` chi phối mạnh làm vùng phổi bị đẩy sáng gắt. Trong khi đó, CLAHE giới hạn chiều cao histogram tại từng ô nên giữ được độ tương phản cân đối trong lồng ngực.

#### b) So sánh vùng phóng đại nhu mô phổi

![Phóng đại vùng nhu mô phổi so sánh độ nét và nhiễu hạt](step3_output/zoom_low_contrast.png)

Khi phóng đại vùng nhu mô phổi:
- **`Global HE`** làm mất chi tiết vùng tối ở góc trên trái và đẩy sáng quá mức ở phần trung thất.
- **`CLAHE (clip=2.0, 8x8)`** tái hiện rõ mạng lưới vân phổi và bờ xương sườn với độ mịn tốt.
- **`CLAHE (clip=4.0, 8x8)`** làm nét rất mạnh nhưng bắt đầu xuất hiện **nhiễu hạt** rõ rệt trên nền nhu mô phổi.

---

### 3.4. Kết quả đánh giá định lượng trên 1.000 ảnh DICOM

#### a) Bảng tổng hợp 7 cấu hình (`step3_output/metrics_summary_1000.csv`)

| Phương pháp | Entropy ($H$) $\uparrow$ | AMBE $\downarrow$ | StdDev | EME $\uparrow$ | SSIM $\uparrow$ | PSNR (dB) $\uparrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original** | `7.412 ± 0.369` | `0.00` | `58.64 ± 10.88` | `13.20 ± 4.13` | `1.000` | `inf` |
| **Global HE** | `7.263 ± 0.370` | `16.61 ± 11.72` | `75.08 ± 2.43` | `17.61 ± 3.34` | `0.893 ± 0.065` | `19.96 ± 4.33` |
| **CLAHE (`1.5, 8x8`)** | `7.474 ± 0.331` | `7.58 ± 3.73` | `59.40 ± 9.82` | `16.09 ± 3.86` | `0.917 ± 0.026` | `23.23 ± 1.34` |
| **CLAHE (`2.0, 8x8`)** | **`7.521 ± 0.313`** | **`8.77 ± 4.48`** | `59.78 ± 9.30` | **`17.27 ± 3.93`** | **`0.878 ± 0.036`** | **`21.47 ± 1.30`** |
| **CLAHE (`3.0, 8x8`)** | `7.586 ± 0.293` | `10.25 ± 5.63` | `60.36 ± 8.27` | `19.35 ± 4.01` | `0.810 ± 0.045` | `19.29 ± 1.20` |
| **CLAHE (`4.0, 8x8`)** | `7.636 ± 0.276` | `11.09 ± 6.49` | `60.64 ± 7.36` | `21.10 ± 4.05` | `0.755 ± 0.049` | `17.97 ± 1.11` |
| **CLAHE (`2.0, 16x16`)** | `7.455 ± 0.335` | `6.94 ± 3.35` | `56.36 ± 9.65` | `17.53 ± 4.22` | `0.857 ± 0.041` | `22.94 ± 1.50` |

**Phân tích từ bảng số liệu 1.000 ảnh:**
1. **Global HE** làm **giảm Entropy** (`7.412` $\rightarrow$ `7.263`) và gây **lệch độ sáng lớn nhất** (`AMBE = 16.61`, gấp gần 2 lần so với CLAHE).
2. Toàn bộ các cấu hình **CLAHE** đều cải thiện đồng thời `Entropy` (`7.455 – 7.636`) và `EME` (`16.09 – 21.10`), đồng thời giữ `AMBE` thấp (`6.94 – 11.09`).
3. Khi so sánh `tileGridSize`: lưới `(8, 8)` đạt `Entropy` (`7.521` vs `7.455`) và `SSIM` (`0.878` vs `0.857`) cao hơn lưới `(16, 16)` ở cùng `clipLimit = 2.0`.

#### b) Phân tích đánh đổi siêu tham số `clipLimit`

![Biểu đồ đánh đổi clipLimit của CLAHE trên 1.000 ảnh DICOM](step4_output/ablation_tradeoff_chart_1000.png)

Biểu đồ cho thấy quy luật đánh đổi rõ rệt:
- Khi tăng `clipLimit` từ `1.5` lên `4.0`, độ tương phản cục bộ `EME` tăng tuyến tính từ `16.09` lên `21.10` và `Entropy` tăng từ `7.474` lên `7.636`.
- Tuy nhiên, `SSIM` giảm nhanh từ `0.917` xuống `0.755` và `AMBE` tăng từ `7.58` lên `11.09` do nhiễu cục bộ tăng mạnh ở ngưỡng cao.
- Vì vậy, **`CLAHE (clipLimit = 2.0, tileGridSize = (8, 8))`** (hoặc `1.5` nếu ưu tiên bảo toàn cấu trúc tối đa) là cấu hình tối ưu cho bài toán tăng cường ảnh X-quang ngực.

#### c) Phân tích hiệu quả theo tư thế chụp (`PA` vs `AP`)

![So sánh hiệu quả thuật toán theo tư thế chụp PA vs AP](step4_output/pa_vs_ap_comparison_1000.png)

| Tư thế | Phương pháp | Entropy ($H$) $\uparrow$ | AMBE $\downarrow$ | EME $\uparrow$ | SSIM $\uparrow$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **PA** *(n=534)* | Original | `7.479` | `0.00` | `13.40` | `1.000` |
| **PA** *(n=534)* | Global HE | `7.336` | `17.89` | `17.60` | `0.895` |
| **PA** *(n=534)* | CLAHE (`2.0, 8x8`) | **`7.623`** | **`8.19`** | **`17.79`** | `0.873` |
| **AP** *(n=466)* | Original | `7.335` | `0.00` | `12.98` | `1.000` |
| **AP** *(n=466)* | Global HE | `7.179` | `15.13` | `17.62` | `0.891` |
| **AP** *(n=466)* | CLAHE (`2.0, 8x8`) | **`7.405`** | **`9.44`** | `16.67` | `0.883` |

Ảnh chụp tư thế **`AP`** (thường chụp tại giường cho bệnh nhân nặng) có `Entropy` và `EME` ban đầu thấp hơn ảnh **`PA`**. Khi áp dụng **CLAHE (`2.0, 8x8`)**, cả hai nhóm đều tăng mạnh lượng thông tin (`Entropy`) và giữ sai lệch độ sáng `AMBE` thấp hơn gần một nửa so với `Global HE` (`8.19` vs `17.89` ở `PA`; `9.44` vs `15.13` ở `AP`).

---

### 3.5. Kết luận và Hướng phát triển

#### Kết luận
- Đề tài đã xây dựng hoàn chỉnh pipeline đọc, kiểm tra metadata, chuẩn hóa ảnh DICOM và thực nghiệm đối chứng **Global HE** với **CLAHE** trên **1.000 ảnh X-quang ngực** thuộc bộ dữ liệu RSNA.
- Kết quả định tính và định lượng chứng minh **CLAHE** vượt trội hoàn toàn so với **Global HE** trong xử lý ảnh y tế: khắc phục hiện tượng cháy sáng/tối đen do vùng padding nền, bảo toàn độ sáng tổng thể (`AMBE` giảm ~47%), tăng lượng thông tin chi tiết (`Entropy` tăng) và cải thiện rõ độ tương phản vùng nhu mô phổi.
- Cấu hình khuyến nghị cho ảnh X-quang ngực `1024x1024` là **`CLAHE(clipLimit=2.0, tileGridSize=(8, 8))`**.

#### Hướng phát triển
- Kết hợp bước lọc nhiễu bảo toàn biên (như Bilateral Filter hoặc Non-Local Means) trước hoặc sau CLAHE khi dùng `clipLimit >= 3.0` để triệt tiêu nhiễu hạt.
- Đánh giá tác động của bước tiền xử lý CLAHE như một tầng tăng cường dữ liệu đầu vào cho các mô hình Deep Learning (CNN/Vision Transformer) trong bài toán phát hiện và phân vùng tổn thương viêm phổi.
