# Model card: ViToxicCNN 4.0

| | |
|---|---|
| Nhiệm vụ | Phân loại bình luận tiếng Việt thành 4 nhãn, chỉ ra token độc hại |
| Kiến trúc | Embedding từ + n-gram ký tự (96 chiều), 3 nhánh tích chập (1, 3, 5), 1 tầng trộn, 2 tầng giãn cách có đường tắt, 2 đầu ra |
| Kích thước | 2.876.169 tham số, 3,0 MB sau khi nén int8 |
| Từ vựng | 7.788 từ, 16.384 ô băm n-gram |
| Đầu vào | Tối đa 400 token; phần dư vẫn hiển thị nhưng không được chấm |
| Huấn luyện | Chưng cất từ trung bình hai ViSoBERT, 14 epoch, chọn theo val của nhóm và ViHOS dev |
| Tệp | [`web/model/model.json`](../web/model/model.json), [`web/model/model.bin`](../web/model/model.bin) |

## Dùng vào việc gì

**Phù hợp:** sắp thứ tự bình luận cho người kiểm duyệt, che từ tục trước khi hiển thị, học và nghiên cứu.

**Không phù hợp:** tự động xóa bình luận hay khóa tài khoản, kết luận ai đó phát ngôn thù ghét, dùng cho văn bản pháp lý hoặc tuyển dụng.

## Dữ liệu huấn luyện

| Nguồn | Số câu | Nhãn |
|---|--:|---|
| Bình luận của nhóm (Google Play, YouTube) | 32.853 | LLaMA 3.1 8B gán 4 nhãn |
| ViHOS và ViHSD, tập train | 20.600 | Người gán; cụm từ độc hại và ba mức CLEAN, OFFENSIVE, HATE |
| Bình luận thô bị loại ở bước lọc của môn học | 4.535 | Không có, dùng nhãn mềm của thầy |

Trong mỗi epoch, 30% số câu được bỏ dấu ở đầu vào của trò, và 20% số câu bị viết né: 80% từ độc hại cùng 8% từ bình thường trong câu bị bẻ chữ. Thầy luôn đọc câu gốc.

## Hai thầy

| | Thầy a | Thầy b |
|---|---|---|
| Dữ liệu người gán | ViHOS | ViHOS và ViHSD |
| Epoch | 2 | 3 |
| Tỷ trọng | 0,6 | 0,4 |

Tỷ trọng được chọn theo tổng F1 trên ba tập dev. Thầy b học thêm đầu ra ba mức của ViHSD, đạt F1-macro 0,666 trên ViHSD test gốc (6.680 câu). Để tham khảo, bài báo ViSoBERT công bố 0,688 cho cùng tập test, nhưng ở đây mọi câu train gần trùng với test đã bị bỏ, nên hai con số không so được trực tiếp.

## Chỉnh độ lệch

Học nhãn mềm làm mô hình rụt rè với nhãn hiếm. Sau khi huấn luyện, mỗi mô hình (trừ danh sách từ cấm và Logistic Regression) được cộng một độ lệch cố định vào điểm từng nhãn. Độ lệch được tìm trên val của nhóm, ViHOS dev và ViHSD dev: trong những lựa chọn làm accuracy trên val giảm không quá 1 điểm, lấy lựa chọn có tổng F1 cao nhất. Bản web dùng `offensive` −0,1, `hate_speech` +0,3, `spam` −0,1. Khi thử tiêu chí chọn này, kết quả trên test của nhóm cũng đã được nhìn thấy, nên F1 trên tập đó có thể hơi lạc quan.

## Hiệu năng

| Thước đo | Kết quả | Khoảng tin cậy 95% |
|---|:-:|:-:|
| Test của nhóm, F1-macro (nhãn trọng số ngang nhau) | 0,515 | 0,495 đến 0,535 |
| Test của nhóm, F1-macro (phân bố tự nhiên) | 0,527 | 0,511 đến 0,545 |
| Test của nhóm, accuracy (phân bố tự nhiên) | 0,629 | |
| ViHOS test, AUROC | 0,951 | 0,940 đến 0,962 |
| ViHOS test, F1-macro | 0,889 | |
| ViHSD test, AUROC | 0,917 | 0,908 đến 0,926 |
| ViHSD test, F1-macro (độc hại hay không) | 0,770 | |
| ViCTSD, AUROC (không học) | 0,680 | 0,665 đến 0,697 |
| Kappa trung bình với hai người gán | 0,286 | 0,234 đến 0,329 |
| Tìm token độc hại trên ViHOS test | F1 0,650 | precision 0,790, recall 0,551 |

F1 theo nhãn trên test của nhóm (trọng số ngang nhau): `clean` 0,57, `offensive` 0,50, `hate_speech` 0,45, `spam` 0,54.

### So với bản 3

Cùng các tập đánh giá, cùng cách chỉnh độ lệch, cùng ngưỡng mặc định 0,5. ViHSD ở bảng này gồm 5.442 câu không gần trùng với dữ liệu mà bản 3 đã học:

| | Bản 3 | Bản 4 |
|---|:-:|:-:|
| Test của nhóm, F1-macro (nhãn LLM) | 0,512 | 0,515 |
| Kappa trung bình với hai người gán | 0,296 | 0,286 |
| ViHOS test, AUROC | 0,956 | 0,951 |
| ViHOS test, F1-macro | 0,893 | 0,889 |
| ViHSD test, AUROC | 0,896 | 0,905 |
| ViHSD test, F1-macro | 0,564 | 0,604 |
| ViHSD test, câu độc hại bắt được | 86,1% | 80,5% |
| ViHSD test, câu thường bị chặn nhầm (thấp hơn là tốt hơn) | 21,9% | 15,9% |
| ViCTSD, AUROC | 0,681 | 0,680 |
| Tìm cụm từ, F1 | 0,613 | 0,650 |
| Viết né, trung bình 9 kiểu | 79% | 78% |

Bản 4 chặn nhầm ít hơn và tìm từ độc hại chuẩn hơn, đổi lại bắt được ít câu độc hại hơn ở cùng ngưỡng. AUROC, F1 trên nhãn LLM và kappa chênh nhau trong phạm vi sai số.

## Quy tắc che từ

Một token bị che khi điểm độc hại từ 0,6 trở lên, hoặc từ 0,45 trở lên trong một câu có xác suất độc hại từ 0,5. Các ngưỡng được chọn theo F0,5 trên ViHOS dev, tức là ưu tiên không che nhầm.

## Lỗi thường gặp

- Lời phàn nàn về đăng nhập, cập nhật hay quảng cáo có thể bị đoán là `spam`, vì LLM gán nhãn như vậy.
- Từ có nghĩa thường nhưng hay đi với lời chửi ("chó", "lũ") có thể làm tăng điểm độc hại của câu bình thường.
- Mỉa mai và ám chỉ thường bị bỏ sót.
- `offensive` và `hate_speech` hay lẫn vào nhau. Khi chỉ cần biết có độc hại hay không, nên cộng hai xác suất này (trường `toxicity`).
- Đảo thứ tự chữ cái trong từ là cách viết né khó bắt nhất.
