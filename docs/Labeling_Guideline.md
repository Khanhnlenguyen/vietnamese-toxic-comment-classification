
## Đề tài: Phân loại comment độc hại tiếng Việt
**Môn:** Deep Learning  
## 1. Giới thiệu

Tài liệu này mô tả cách nhóm định nghĩa và phân loại các nhãn trong bộ dữ liệu comment độc hại tiếng Việt. Mục đích là để đảm bảo tất cả thành viên trong nhóm và công cụ gán nhãn tự động đều hiểu và áp dụng nhãn theo cùng một cách, tránh trường hợp mỗi người hiểu một kiểu dẫn đến nhãn không nhất quán.

Bộ dữ liệu của nhóm gồm comment thu thập từ Google Play Store và YouTube, được phân thành 4 nhãn.

## 2. Định nghĩa 4 nhãn

### Nhãn 1: clean

Comment bình thường, không có gì tiêu cực đáng kể. Người dùng có thể khen, chê, hoặc góp ý — miễn là cách diễn đạt văn minh, không có từ tục, không xúc phạm ai, không quảng cáo.

Ví dụ:
- "App học tiếng Anh này khá hay, mình dùng được 3 tháng rồi"
- "Giao diện đẹp nhưng hay bị lag, mong được cải thiện"
- "Tại sao update xong lại mất tính năng cũ vậy?"
- "Dịch vụ hơi chậm nhưng nhìn chung vẫn ổn"

### Nhãn 2: offensive

Comment có chứa từ tục, chửi thề, hoặc xúc phạm trực tiếp vào cá nhân hay tổ chức cụ thể. Điểm khác biệt so với hate_speech là offensive không nhắm vào một nhóm người dựa trên đặc điểm chung (vùng miền, giới tính...) mà chỉ xúc phạm đối tượng cụ thể.

Các từ phổ biến dễ nhận ra: đm, vcl, cc, ngu, óc chó, khốn nạn, mất dạy, vô học...

Ví dụ:
- "App ngu vl, bug hoài mà không chịu fix"
- "Đm mấy thằng dev làm ăn kiểu gì vậy"
- "Bỏ tiền mua vip mà app cứt thế này"
- "Thứ rác rưởi, xóa ngay"

Lưu ý: nếu comment chê bai, phàn nàn nhưng không có từ tục thì vẫn là clean, không phải offensive.

### Nhãn 3: hate_speech

Comment có nội dung kỳ thị, phân biệt đối xử hoặc thể hiện sự thù ghét nhắm vào một nhóm người dựa trên đặc điểm chung như vùng miền, giới tính, dân tộc, tôn giáo, quốc tịch...

Điểm khác biệt chính so với offensive: hate_speech gán đặc điểm xấu cho cả một nhóm, không chỉ xúc phạm một cá nhân.

Ví dụ:
- "Dân miền X toàn lừa đảo"
- "Con gái mà chơi game, não không có"
- "Mấy đứa quốc tịch Y sang đây làm bẩn đất nước"
- "Cút khỏi Việt Nam đi"


### Nhãn 4: spam

Comment không có nội dung liên quan, được đăng với mục đích quảng cáo, tự quảng bá, hoặc lặp lại vô nghĩa.

Ví dụ:
- "Mua acc game giá rẻ, liên hệ zalo 09xxxxxxxx"
- "Sub kênh mình nha mọi người"
- "hahahahahaha"
- "Alo test test 1 2 3"


## 3. Thứ tự ưu tiên khi một comment có nhiều yếu tố

Trong thực tế có nhiều comment vừa chửi thề vừa kỳ thị, hoặc vừa spam vừa offensive. Nhóm quy định thứ tự ưu tiên như sau:

```
hate_speech > offensive > spam > clean
```

Ví dụ: comment "Đm mấy đứa miền X lừa đảo" vừa có từ tục (offensive) vừa kỳ thị vùng miền (hate_speech) thì gán là hate_speech.

---

## 4. Các trường hợp hay bị nhầm

Đây là phần nhóm tổng hợp lại sau khi human review 500 mẫu, những trường hợp mà hai người trong nhóm hay gán khác nhau.

| Comment | Nhãn đúng | Lý do |
|---|---|---|
| "App tệ thật, chán quá" | clean | Không có từ tục, chỉ là phàn nàn bình thường |
| "App tệ vl" | offensive | Có "vl" là từ tục |
| "Bó tay với mấy ông dev này" | clean | Thất vọng nhưng không có từ tục |
| "Người miền Bắc thì không hiểu được" | clean | Nhận xét nhưng không mang tính thù ghét |
| "Dân miền Bắc toàn chơi xấu" | hate_speech | Gán đặc điểm xấu cho cả nhóm |
| "aaaaaa app lỗi rồi" | clean | Lặp ký tự để nhấn mạnh cảm xúc, không phải spam |
| "Hay lắm 5 sao" | clean | Ngắn nhưng vẫn có nghĩa, không phải spam |
| "Sub kênh mình nha" | spam | Tự quảng bá |


## 5. Prompt dùng để gán nhãn bằng LLM

Nhóm sử dụng LLaMA 3.1 thông qua OpenRouter API để gán nhãn tự động. Prompt được thiết kế dựa trên guideline trên, cụ thể như sau:

```
Bạn là chuyên gia gán nhãn nội dung độc hại tiếng Việt.

NHIỆM VỤ: Phân loại mỗi comment vào đúng 1 trong 4 nhãn.

ĐỊNH NGHĨA NHÃN:
- clean: Bình luận bình thường, văn minh, dù tích cực hay tiêu cực. 
  Không có từ tục, không kỳ thị nhóm người, không spam.
- offensive: Có từ tục/chửi thề/xúc phạm cá nhân (đm, vcl, ngu, cc...) 
  nhưng KHÔNG kỳ thị nhóm người.
- hate_speech: Kỳ thị, thù ghét nhắm vào nhóm người 
  (vùng miền, giới tính, dân tộc, tôn giáo...).
- spam: Quảng cáo, tự quảng bá, lặp vô nghĩa, có link/số điện thoại.

QUY TẮC ƯU TIÊN: hate_speech > offensive > spam > clean

Chỉ trả về JSON array. Ví dụ: ["clean","offensive","spam","hate_speech","clean"]
KHÔNG giải thích, KHÔNG thêm text nào khác.

## 6. Kiểm tra chất lượng nhãn (Cohen's Kappa)

Sau khi LLM gán nhãn xong toàn bộ 42,826 comments, nhóm rút ngẫu nhiên 500 mẫu (125 mẫu mỗi nhãn) để 2 thành viên tự gán nhãn lại thủ công, độc lập, không xem nhãn của nhau và không xem nhãn LLM.

Kết quả Cohen's Kappa:

| Cặp so sánh | Kappa |
|---|---|
| Người 1 vs Người 2 | 0.3352 |
| LLM vs Người 1 | 0.5760 |
| LLM vs Người 2 | 0.3280 |

Kappa giữa 2 người còn thấp (0.335) chủ yếu do ranh giới giữa clean và offensive chưa rõ ở bước đầu — cụ thể là trường hợp phàn nàn dịch vụ, một người cho là offensive, người kia cho là clean. Sau khi xem lại và thống nhất rule "phàn nàn không có từ tục = clean", nhóm quyết định giữ nhãn LLM làm ground truth vì LLM được cung cấp guideline chi tiết hơn và nhất quán hơn, đồng thời đạt Kappa 0.576 với Người 1.

## 7. Lịch sử chỉnh sửa

| Phiên bản | Thay đổi |
|---|---|
| 1.0 | Tạo guideline ban đầu với 4 nhãn |
| 1.1 | Bổ sung rule sau human review: phàn nàn không có từ tục = clean |
