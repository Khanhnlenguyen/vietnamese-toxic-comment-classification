# Model card: ViToxicCNN 3.0

| | |
|---|---|
| Nhiệm vụ | Phân loại bình luận tiếng Việt thành 4 nhãn, chỉ ra token độc hại |
| Kiến trúc | Embedding từ + n-gram ký tự (96 chiều), 3 nhánh tích chập (1, 3, 5), 1 tầng trộn, 2 đầu ra |
| Kích thước | 2.586.633 tham số, 2,7 MB sau khi nén int8 |
| Từ vựng | 7.080 từ, 16.384 ô băm n-gram |
| Đầu vào | Tối đa 400 token; phần dư vẫn hiển thị nhưng không được chấm |
| Huấn luyện | Chưng cất từ ViSoBERT, 14 epoch, chọn theo val của nhóm và ViHOS dev |
| Tệp | [`web/model/model.json`](../web/model/model.json), [`web/model/model.bin`](../web/model/model.bin) |

## Dùng vào việc gì

**Phù hợp:** sắp thứ tự bình luận cho người kiểm duyệt, che từ tục trước khi hiển thị, học và nghiên cứu.

**Không phù hợp:** tự động xóa bình luận hay khóa tài khoản, kết luận ai đó phát ngôn thù ghét, dùng cho văn bản pháp lý hoặc tuyển dụng.

## Dữ liệu huấn luyện

| Nguồn | Số câu | Nhãn |
|---|--:|---|
| Bình luận của nhóm (Google Play, YouTube) | 32.989 | LLaMA 3.1 8B gán 4 nhãn |
| ViHOS, tập train | 8.844 | Người đánh dấu cụm từ độc hại |
| Bình luận thô bị loại ở bước lọc của môn học | 4.537 | Không có, dùng nhãn mềm của thầy |

30% số câu trong mỗi epoch được bỏ dấu ở đầu vào của trò.

## Hiệu năng

| Thước đo | Kết quả | Khoảng tin cậy 95% |
|---|:-:|:-:|
| Test của nhóm, F1-macro (nhãn trọng số ngang nhau) | 0,513 | 0,491 đến 0,532 |
| Test của nhóm, F1-macro (phân bố tự nhiên) | 0,525 | |
| Test của nhóm, accuracy (phân bố tự nhiên) | 0,628 | |
| ViHOS test, AUROC | 0,957 | 0,946 đến 0,967 |
| ViHOS test, F1-macro | 0,888 | |
| ViCTSD, AUROC (không học) | 0,680 | 0,663 đến 0,697 |
| Kappa trung bình với hai người gán | 0,281 | 0,23 đến 0,32 |
| Tìm token độc hại trên ViHOS test | F1 0,615 | precision 0,830, recall 0,488 |

F1 theo nhãn trên test của nhóm (trọng số ngang nhau): `clean` 0,58, `offensive` 0,47, `hate_speech` 0,47, `spam` 0,53.

## Quy tắc che từ

Một token bị che khi điểm độc hại từ 0,6 trở lên, hoặc từ 0,5 trở lên trong một câu có xác suất độc hại từ 0,5. Ngưỡng dưới được chọn theo F0,5 trên ViHOS dev, tức là ưu tiên không che nhầm.

## Lỗi thường gặp

- Lời phàn nàn về đăng nhập, cập nhật hay quảng cáo có thể bị đoán là `spam`, vì LLM gán nhãn như vậy.
- Từ có nghĩa thường nhưng hay đi với lời chửi ("chó", "lũ") có thể làm tăng điểm độc hại của câu bình thường.
- Mỉa mai và ám chỉ thường bị bỏ sót.
- `offensive` và `hate_speech` hay lẫn vào nhau. Khi chỉ cần biết có độc hại hay không, nên cộng hai xác suất này (trường `toxicity`).
