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

## Cách chia tập phiên bản 3

[`data/4_leakfree_v3/splits.csv`](../data/4_leakfree_v3/splits.csv) có ba cột `STT, label, split`, ghép với `DATA_LABELED.csv` qua `STT`.

| Tập | Số câu | Ghi chú |
|---|--:|---|
| `train` | 32.989 | |
| `val` | 4.101 | Chọn mô hình |
| `test` | 4.101 | Phân bố nhãn tự nhiên |
| `human` | 500 | Có nhãn của hai người, không dùng để huấn luyện hay chọn mô hình |
| `dropped` | 998 | Trùng hoặc gần trùng giữa các tập, hoặc không còn chữ sau chuẩn hóa |

Các câu chỉ khác nhau ở dấu câu, emoji, chữ hoa hoặc ký tự lặp được gộp thành một nhóm và luôn nằm cùng một tập. Câu train có độ tương đồng Jaccard theo từ 0,8 trở lên với bất kỳ câu nào trong val, test hoặc human đều bị bỏ. `tests/test_data.py` kiểm tra điều này.

## Dữ liệu bên ngoài

| Bộ | Vai trò | Giấy phép |
|---|---|---|
| [ViHOS](https://huggingface.co/datasets/phusroyal/ViHOS) | Huấn luyện, chọn ngưỡng, đánh giá | MIT |
| [ViCTSD](https://huggingface.co/datasets/tarudesu/ViCTSD) | Chỉ đánh giá | Chỉ dùng cho nghiên cứu |

Hai bộ này được tải khi chạy, không phân phối lại trong repo.

## Quyền riêng tư

Dữ liệu thô không có tên người đăng, nhưng nội dung bình luận có thể nhắc tên tài khoản hoặc số điện thoại. Mô hình thay các phần này bằng `<user>` và `<phone>` trước khi học. Trang web chỉ công bố số liệu tổng hợp, không có bình luận gốc. Khi dùng lại dữ liệu cho việc khác, hãy che các phần này trước; hàm `vitoxic.normalize` làm sẵn việc đó.
