# Data card

## Nguồn

42.689 bình luận có nhãn, thu thập tháng 5/2026 từ đánh giá của 11 ứng dụng trên Google Play (30.281 câu) và 10 video YouTube (12.408 câu). Cách thu thập và lọc nằm trong [bản nộp môn học](COURSEWORK.md#-dữ-liệu).

## Nhãn

LLaMA 3.1 8B gán nhãn theo [guideline của nhóm](Labeling_Guideline.md). Hai thành viên gán lại độc lập 500 câu, mỗi nhãn LLM 125 câu:

| Nhãn LLM | Người thứ nhất đồng ý | Người thứ hai đồng ý |
|---|:-:|:-:|
| `clean` | 109/125 | 124/125 |
| `spam` | 95/125 | 75/125 |
| `offensive` | 109/125 | 46/125 |
| `hate_speech` | 28/125 | 3/125 |

Kappa giữa hai người là 0,335. Trong những câu hai người thống nhất, LLM đúng 86%.

## Cách chia tập

[`data/4_leakfree_v3/splits.csv`](../data/4_leakfree_v3/splits.csv) có ba cột `STT, label, split`, ghép với `DATA_LABELED.csv` qua `STT`.

| Tập | Số câu | Ghi chú |
|---|--:|---|
| `train` | 32.984 |  |
| `val` | 4.101 | Chọn mô hình |
| `test` | 4.101 | Phân bố nhãn tự nhiên |
| `human` | 500 | Có nhãn của hai người, không dùng để huấn luyện hay chọn mô hình |
| `dropped` | 1.003 | Trùng hoặc gần trùng giữa các tập, hoặc không còn chữ sau chuẩn hóa |

Các câu chỉ khác nhau ở dấu câu, emoji, chữ hoa hoặc ký tự lặp được gộp thành một nhóm và luôn nằm cùng một tập. Câu train có độ tương đồng Jaccard theo từ 0,8 trở lên với bất kỳ câu nào trong val, test hoặc human đều bị bỏ. Val, test và human giữ nguyên từ phiên bản 3 để điểm các phiên bản so được với nhau. `tests/test_data.py` kiểm tra những điều này.

## Dữ liệu bên ngoài

| Bộ | Vai trò | Giấy phép |
|---|---|---|
| [ViHOS](https://huggingface.co/datasets/phusroyal/ViHOS) | Huấn luyện, chọn ngưỡng, đánh giá | MIT |
| [ViHSD](https://huggingface.co/datasets/visolex/ViHSD) | Huấn luyện, chọn cấu hình, đánh giá | Chỉ dùng cho nghiên cứu |
| [ViCTSD](https://huggingface.co/datasets/tarudesu/ViCTSD) | Chỉ đánh giá | Chỉ dùng cho nghiên cứu |

Các bộ này được tải khi chạy, không phân phối lại trong repo.

ViHOS lấy câu từ chính ViHSD, nên hai bộ trùng nhau nhiều. Câu có ở cả hai được gộp làm một, giữ cả cụm từ đánh dấu lẫn mức độc hại. Mọi câu dùng để dạy trò, lấy từ nhóm hay từ hai bộ này, đều không gần trùng với câu nào trong các đề thi.

Riêng thầy a được huấn luyện trước khi có bước lọc này nên đã học trọn ViHOS train. Để điểm không bị ảnh hưởng:

- 30 câu ViHOS test gần trùng với phần đó bị loại khỏi đề, còn 1.076 câu.
- Trên ViHSD test, dòng "Hai thầy" chỉ dùng thầy b. Đề giữ nguyên 6.680 câu để tỷ lệ độc hại đúng như thực tế.
- Trò có học nhãn mềm của thầy a, nên được chấm thêm trên 5.442 câu ViHSD test không gần trùng với ViHOS train: AUROC 0,905, so với 0,917 trên cả đề. Phần so sánh với bản 3 dùng 5.442 câu này.

## Quyền riêng tư

Dữ liệu thô không có tên người đăng, nhưng nội dung bình luận có thể nhắc tài khoản hoặc số điện thoại, nhiều nhất là lời nhắc `@tài khoản` trong bình luận YouTube. Mô hình thay các phần này bằng `<user>` và `<phone>` trước khi học.

Trang web hiện 96 câu ở mục Thi chấm và 1.500 câu ở mục Trực lớp, Bản đồ. Các câu này:

1. Chỉ lấy từ đánh giá ứng dụng trên Google Play, không lấy bình luận YouTube.
2. Đã qua bộ lọc tự động: bỏ câu có tài khoản, số điện thoại, đường dẫn, email, dãy số dài, cụm giống tên người, tuổi hoặc lớp học ([`build_site_data.py`](../scripts/build_site_data.py)).
3. Đã được trợ lý AI đọc lại toàn bộ ngày 25/12/2026. Bảy câu bị loại thêm vì có tên riêng, nhắm vào một người cụ thể hoặc lộ tuổi trẻ em; mã băm của chúng nằm trong [`withheld.txt`](../scripts/withheld.txt).

`tests/test_public_comments.py` kiểm tra lại bước 2 ở mỗi lần đẩy code. Nếu bạn thấy bình luận của mình trên trang và muốn gỡ, hãy mở một issue.
