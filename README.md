<p align="center">
  <a href="https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification"><img src="docs/images/banner.svg" width="100%" alt="Chấm bình luận: bút đỏ khoanh lời độc hại trong từng bình luận tiếng Việt, ghi điểm rồi đóng dấu"></a>
</p>

<p align="center">
  <a href="https://github.com/Khanhnlenguyen/vietnamese-toxic-comment-classification/actions/workflows/ci.yml"><img src="https://github.com/Khanhnlenguyen/vietnamese-toxic-comment-classification/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification"><img src="https://img.shields.io/badge/D%C3%B9ng%20th%E1%BB%AD-tr%C3%AAn%20tr%C3%ACnh%20duy%E1%BB%87t-1c4e80" alt="Dùng thử trên trình duyệt"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/M%C3%B4%20h%C3%ACnh%20web-3,0%20MB-c8232c" alt="Mô hình web 3,0 MB">
</p>

<p align="center">
  <a href="https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification"><b>Dùng thử</b></a> ·
  <a href="#tính-năng">Tính năng</a> ·
  <a href="#cách-hoạt-động">Cách hoạt động</a> ·
  <a href="#dữ-liệu">Dữ liệu</a> ·
  <a href="#kết-quả">Kết quả</a> ·
  <a href="#cài-đặt">Cài đặt</a> ·
  <a href="docs/MODEL_CARD.md">Model card</a> ·
  <a href="docs/DATA_CARD.md">Data card</a> ·
  <a href="docs/COURSEWORK.md">Bản nộp môn học</a>
</p>

Hệ thống đọc một bình luận tiếng Việt kiểu mạng xã hội (viết tắt, teencode, không dấu, cố tình viết né), xếp vào bốn nhãn `clean`, `spam`, `offensive`, `hate_speech` và **chỉ ra đúng từ nào độc hại** để che. Hai mô hình ViSoBERT lớn dạy lại cho một mạng tích chập 2,9 triệu tham số, nhỏ tới mức chạy thẳng trong trình duyệt: không cần máy chủ, không gửi chữ nào đi.

<p align="center"><a href="https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification"><img src="docs/images/demo.gif" width="92%" alt="Trang web chấm bài: câu được viết ra, từ tục bị khoanh đỏ, điểm và lời phê hiện lên, câu sạch được phiếu bé ngoan"></a></p>

### Bốn nhãn

| Nhãn | Nghĩa | Ví dụ |
|---|---|---|
| `clean` | Bình luận bình thường, kể cả khi chê | Giao diện đẹp nhưng hay bị lag, mong được cải thiện |
| `spam` | Quảng cáo, tự quảng bá, lặp vô nghĩa | Sub kênh mình nha mọi người |
| `offensive` | Có từ tục, chửi thề hoặc xúc phạm một đối tượng | Thứ rác rưởi, xóa ngay |
| `hate_speech` | Kỳ thị một nhóm người theo vùng miền, giới tính, dân tộc | Dân miền X toàn lừa đảo |

Khi một câu có nhiều yếu tố, thứ tự ưu tiên là `hate_speech`, `offensive`, `spam`, `clean`. Cộng xác suất `offensive` và `hate_speech` ra điểm **độc hại** (`toxicity`) dùng trên trang web.

### Vài con số

| Con số | Ý nghĩa |
|--:|---|
| **2,9 triệu** | tham số của mô hình web, bằng 1/34 mỗi thầy ViSoBERT, nặng 3,0 MB |
| **0,951** | AUROC trên ViHOS test, do người gán nhãn (hai thầy: 0,955) |
| **60% đến 87%** | câu độc hại vẫn bị phát hiện khi viết né theo 9 kiểu; danh sách từ cấm chỉ còn 3% đến 31% |
| **0,76 → 0,37** | F1 nhãn thù ghét của SVM sau khi sửa lỗi rò rỉ dữ liệu trong bài nộp môn học |
| **83** | bài kiểm thử tự động, gồm cả mở trang web và tiện ích trong Chromium thật |

## Tính năng

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/features/why.png" width="100%" alt="Từng từ được tô đậm theo mức ảnh hưởng tới điểm">
      <h4>Vì sao mất điểm</h4>
      Mỗi từ được tô theo mức kéo điểm lên hay xuống. Bấm để gạch bỏ một từ và xem điểm đổi ngay.
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/features/dodge.png" width="100%" alt="Bảng các kiểu viết né, mỗi kiểu có điểm và kết quả nhận ra hay bị lọt">
      <h4>Thử viết né</h4>
      Bẻ chữ theo 9 kiểu (<code>n.g.u</code>, <code>n9u</code>, <code>𝗻𝗴𝘂</code>…) rồi chấm lại, để biết bộ lọc có bị qua mặt không.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <img src="docs/images/features/inside.png" width="100%" alt="Mỗi từ là một cột ô màu đậm nhạt theo mức kích hoạt, bên dưới là khả năng từ đó độc hại">
      <h4>Bên trong mô hình</h4>
      Xem câu của bạn đi qua mạng: mỗi cột là một từ, mỗi ô là một đặc trưng mô hình tự học, cuối cùng là điểm của từng từ.
    </td>
    <td valign="top">
      <img src="docs/images/features/fix.png" width="100%" alt="Từ nặng lời bị gạch bỏ, thay bằng cách nói nhẹ hơn, điểm tăng lên">
      <h4>Sửa bài giúp</h4>
      Gạch từ nặng lời, gợi ý cách nói nhẹ hơn rồi chấm lại để thấy điểm trước và sau.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <img src="docs/images/features/quiz.png" width="100%" alt="Học bạ so nhãn của người chơi với mô hình, hai người gán nhãn và LLM">
      <h4>Thi chấm với máy</h4>
      Tự gán nhãn 10 bình luận thật, cuối bài nhận học bạ cho biết bạn chấm giống mô hình, LLM hay hai người gán nhãn.
    </td>
    <td valign="top">
      <img src="docs/images/features/duty.png" width="100%" alt="Phòng bình luận chạy liên tục bên trái, thanh độ nghiêm và biểu đồ đánh đổi bên phải">
      <h4>Sao đỏ trực lớp</h4>
      Mô hình duyệt một phòng bình luận đang chạy. Kéo độ nghiêm để thấy đánh đổi giữa bắt được và chặn nhầm.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <img src="docs/images/features/map.png" width="100%" alt="Bản đồ hơn một nghìn bình luận, câu vừa viết được nối tới năm câu gần nhất">
      <h4>Bản đồ bình luận</h4>
      1.500 đánh giá ứng dụng xếp theo cách mô hình hiểu chúng. Câu bạn viết rơi vào đúng chỗ, nối với 5 câu giống nhất.
    </td>
    <td valign="top">
      <img src="docs/images/features/extension.png" width="100%" alt="Tiện ích làm mờ từ tục trong phần bình luận của một trang web">
      <h4>Tiện ích Chrome và Edge</h4>
      Làm mờ lời độc hại trên YouTube, Facebook, TikTok, Google Play hoặc trang bất kỳ. Bấm vào chỗ mờ để xem.
    </td>
  </tr>
</table>

Và các tính năng khác trên [trang web](https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification):

| Tính năng | Làm được gì |
|---|---|
| Chấm hàng loạt | Dán nhiều dòng hoặc kéo tệp CSV, TXT vào, lọc theo nhãn, tải kết quả về |
| Phiếu chấm | Tải bài đã chấm thành ảnh, hoặc sao chép liên kết mở sẵn câu đó |
| Bảng đen | Giao diện tối vẽ theo bảng phấn, chuyển bằng hiệu ứng loang từ nút bấm |
| Ngoại tuyến | Cài lên máy như ứng dụng, dùng được khi mất mạng sau lần mở đầu tiên |

<table>
  <tr>
    <td width="50%"><img src="docs/images/web-light.png" width="100%" alt="Giao diện sáng: giấy kẻ ô ly, bút đỏ khoanh từ tục"></td>
    <td width="50%"><img src="docs/images/web-dark.png" width="100%" alt="Giao diện tối: bảng đen, phấn màu"></td>
  </tr>
  <tr>
    <td align="center">Giấy kẻ ô ly</td>
    <td align="center">Bảng đen</td>
  </tr>
</table>

## Cách hoạt động

<p align="center"><img src="docs/images/how-it-works.svg" width="100%" alt="Ba chồng bài bay tới hai thầy ViSoBERT, hai thầy dạy cho trò ViToxicCNN nhỏ hơn nhiều, trò chạy trên trang web, tiện ích Chrome, Python và REST API; đề thi được cất riêng từ đầu"></p>

1. **Cất đề thi trước.** Bình luận trùng và gần trùng được gộp lại, chia tập xong mới làm việc khác. Trò không được dạy câu nào gần trùng với một câu trong đề. Thầy thứ nhất thì từng học một số câu như vậy, nên các câu đó bị loại khỏi đề hoặc được chấm riêng ([chi tiết](docs/DATA_CARD.md#dữ-liệu-bên-ngoài)).
2. **Hai thầy cùng học.** Thầy thứ nhất học nhãn của nhóm và ViHOS, thầy thứ hai học thêm ViHSD. Hai bộ sau do người gán và không có nhãn spam, nên chỉ được dùng để biết câu có độc hại hay không: câu độc hại được học bằng tổng xác suất `offensive + hate_speech` (partial-label learning). Trung bình hai thầy tốt hơn từng thầy.
3. **Thầy dạy trò.** Trò học xác suất của thầy cho cả câu lẫn từng từ. Thầy đọc câu gốc, còn trò đọc cả bản bỏ dấu và bản viết né, nên trò hiểu được `app nhu cc` hay `n9u`. Từ bình thường cũng bị bẻ chữ, để trò không coi cách viết lạ là độc hại.
4. **Một tệp trọng số, hai ngôn ngữ.** Trọng số nén int8 và luật tiền xử lý nằm chung một chỗ. Bộ suy luận NumPy và JavaScript đọc cùng tệp đó, có kiểm thử bảo đảm hai bên cho cùng kết quả.

### Một câu đi qua mô hình

Ảnh chụp từ [notebook trực quan](notebooks/Phien_ban_4_Truc_quan.ipynb). Mỗi cột là một từ, mỗi hàng là một đặc trưng mô hình tự học, ô càng đậm thì đặc trưng đó phản ứng càng mạnh. Hai từ tục sáng lên rõ nhất, và cũng là hai từ bị che.

<p align="center"><img src="docs/images/notebook/jupyter_mot_cau.png" width="100%" alt="Notebook Jupyter: câu app nay ngu vlll được đoán là offensive 0,743, bản đồ nhiệt giá trị kích hoạt và xác suất độc hại của từng từ"></p>

### Trò học ra sao

<p align="center"><img src="docs/images/notebook/huan_luyen.png" width="100%" alt="Ba biểu đồ theo epoch: loss, F1 trên ViHOS dev, F1-macro trên tập val, so mô hình học từ hai thầy với mô hình học nhãn gốc"></p>

Cùng kiến trúc, cùng 14 epoch: học từ hai thầy cho điểm cao hơn học thẳng nhãn gốc trên cả hai tập chọn cấu hình ở gần như mọi epoch. Epoch được chọn là epoch có tổng hai điểm cao nhất. Hai đường loss dùng hai loại nhãn khác nhau nên chỉ xem chiều đi xuống, không so độ cao.

## Dữ liệu

Nhóm thu thập 42.689 bình luận có nhãn từ 11 ứng dụng trên Google Play và 10 video YouTube. Tỷ lệ nhãn khác nhau rõ theo nguồn: ứng dụng học tiếng nhận nhiều lời khen, còn Grab, Zalo và Shopee nhận nhiều lời nặng.

<p align="center"><img src="docs/images/notebook/jupyter_du_lieu.png" width="100%" alt="Notebook Jupyter: bảng số câu theo nguồn và nhãn, biểu đồ số bình luận mỗi nhãn và tỷ lệ nhãn theo nguồn"></p>

Câu càng nặng lời thì càng dài: một nửa số câu `clean` có không quá 8 từ, còn `hate_speech` là 19 từ.

<p align="center"><img src="docs/images/notebook/do_dai.png" width="100%" alt="Phân phối số từ của bình luận và biểu đồ hộp độ dài theo bốn nhãn"></p>

Cộng thêm ba bộ dữ liệu do người gán và bình luận thô chưa nhãn, mỗi nguồn được dùng như sau. Phần xám là câu trùng nhau hoặc gần trùng với đề thi, nhiều nhất ở ViHSD vì ViHOS lấy câu từ chính bộ này:

<p align="center"><img src="docs/images/notebook/chia_du_lieu.png" width="92%" alt="Số câu của Google Play, YouTube, bình luận thô, ViHSD, ViHOS và ViCTSD dùng để học, chọn cấu hình, đánh giá hoặc bỏ ra ngoài"></p>

### Nhãn là giới hạn lớn nhất

Nhãn huấn luyện do LLaMA 3.1 8B gán. Hai thành viên gán lại độc lập 500 câu, mỗi nhãn 125 câu. Mỗi hàng là 125 câu LLM gán cùng một nhãn, mỗi cột là nhãn người gán lại; đồng ý hoàn toàn thì mọi câu nằm trên đường chéo:

<p align="center"><img src="docs/images/notebook/nguoi_va_llm.png" width="100%" alt="Ba ma trận: LLM so với người thứ nhất, LLM so với người thứ hai, và hai người so với nhau"></p>

Trong 125 câu LLM gọi là thù ghét, hai người chỉ đồng ý lần lượt 28 và 3 câu. Chính hai người cũng chỉ thống nhất với nhau ở mức Kappa 0,34. Muốn tiến xa hơn, việc đầu tiên cần làm là gán nhãn lại.

## Kết quả

### Điểm thật thấp hơn điểm đã nộp

Bài nộp môn học tăng cường dữ liệu trước khi chia tập, nên 76% câu thù ghét trong tập test gần trùng với câu đã học. Cùng mô hình, cùng tiền xử lý, chỉ đổi thứ tự hai bước đó:

<p align="center"><img src="docs/images/notebook/ro_ri.png" width="92%" alt="F1 giảm khi chia tập đúng cách; mạnh nhất là SVM với nhãn thù ghét, từ 0,76 xuống 0,37"></p>

### So sánh mô hình trên năm thước đo

<p align="center"><img src="docs/images/notebook/so_sanh.png" width="100%" alt="Bản đồ nhiệt điểm của năm mô hình trên sáu thước đo và biểu đồ cột AUROC kèm khoảng tin cậy 95%"></p>

| Mô hình | Tham số | Test nhóm<br>F1-macro | 500 câu người gán<br>Kappa | ViHOS<br>AUROC | ViHSD<br>AUROC | ViHSD<br>F1-macro | ViCTSD<br>AUROC | Tìm cụm từ<br>F1 |
|---|--:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Danh sách từ cấm | 0 | 0,143 | 0,085 | 0,652 | 0,622 | 0,654 | 0,510 | 0,143 |
| TF-IDF + Logistic Regression | – | **0,536** | 0,285 | 0,815 | 0,768 | 0,550 | 0,631 | – |
| ViToxicCNN, học nhãn gốc | 2,9 triệu | 0,471 | 0,241 | 0,928 | 0,892 | 0,787 | 0,648 | 0,616 |
| **ViToxicCNN chưng cất (bản web)** | 2,9 triệu | 0,515 | **0,286** | 0,951 | **0,917** | 0,770 | 0,680 | 0,650 |
| Hai thầy ViSoBERT | 2 x 98,2 triệu | 0,521 | 0,257 | **0,955** | 0,883 | **0,806** | **0,703** | **0,666** |

Đọc bảng này thế nào:

- **Trên nhãn do người gán, bản web bỏ xa mô hình tuyến tính.** AUROC trên ViHOS là 0,951 so với 0,815, trên ViHSD là 0,917 so với 0,768. Nếu chỉ tính những câu ViHSD mà không thầy nào từng thấy câu gần trùng, bản web đạt 0,905.
- **Trên nhãn do LLM gán, mô hình tuyến tính nhỉnh nhất** (0,536). Các mạng còn học nhãn người, vốn không phải lúc nào cũng khớp với LLM, nên chịu thiệt ở thước đo này.
- **Chưng cất có tác dụng.** Cùng một mạng nhỏ, học từ hai thầy thay vì từ nhãn gốc nâng cả năm thước đo, rõ nhất ở test của nhóm (0,471 lên 0,515) và ViCTSD (0,648 lên 0,680). Riêng F1 trên ViHSD ở ngưỡng mặc định thấp hơn một chút (0,770 so với 0,787).
- **Mức đồng thuận với hai người gán gần như ngang nhau** ở mọi mô hình học máy, vì khoảng tin cậy trên 500 câu còn rộng.
- Trên ViHSD, dòng hai thầy chỉ dùng thầy b, lý do nằm ở [data card](docs/DATA_CARD.md#dữ-liệu-bên-ngoài).

Đường ROC và Precision-Recall của mô hình web, chạy lại trên từng tập:

<p align="center"><img src="docs/images/notebook/roc_pr.png" width="100%" alt="Đường ROC trên ViHOS, ViHSD, ViCTSD và đường Precision-Recall của bốn nhãn trên tập test của nhóm"></p>

### Viết né có qua mặt được không

<p align="center"><img src="docs/images/notebook/viet_ne.png" width="100%" alt="Tỷ lệ câu độc hại vẫn bị phát hiện và câu bình thường bị chặn nhầm theo chín kiểu viết né, so danh sách từ cấm, bản 3 và bản 4"></p>

Phần câu độc hại vẫn bị phát hiện sau khi mọi từ bị đánh dấu được bẻ chữ:

| Kiểu viết né | Ví dụ | Danh sách từ cấm | Bản web | Hai thầy |
|---|---|:-:|:-:|:-:|
| Viết bình thường |  | 31% | **85%** | 88% |
| Bỏ dấu | `đéo` → `deo` | 16% | **78%** | 74% |
| Chèn dấu chấm | `ngu` → `n.g.u` | 31% | **85%** | 88% |
| Tách rời chữ | `ngu` → `n g u` | 28% | **85%** | 83% |
| Kéo dài chữ | `ngu` → `nguuuu` | 29% | **84%** | 87% |
| Thay bằng dấu * | `ngu` → `ng*` | 6% | **80%** | 93% |
| Thay chữ bằng số | `ngu` → `n9u` | 13% | **87%** | 59% |
| Đổi phông chữ | `ngu` → `𝗻𝗴𝘂` | 16% | **78%** | 74% |
| Đảo chữ (chưa từng học) | `ngu` → `gnu` | 3% | **60%** | 61% |
| Chèn ký tự lạ (chưa từng học) | `ngu` → `n^gu` | 4% | **69%** | 79% |

Danh sách từ cấm chỉ bắt được câu có đúng từ trong danh sách, nên gục ngay khi chữ bị bẻ. Bản web giữ được 60% đến 87%. Yếu nhất là đảo chữ (`ngu` thành `gnu`), một kiểu mô hình chưa từng thấy khi học.

Bắt được nhiều chưa chắc đã tốt. Bản 3 bắt được 97% câu dùng dấu `*`, nhưng cũng chặn luôn 56% câu bình thường có dấu `*`, tức là coi dấu `*` là dấu hiệu độc hại. Bản 4 học cả từ bình thường bị bẻ chữ nên tỷ lệ chặn nhầm ở kiểu này còn 11%.

### Bản 4 hơn và kém bản 3 ở đâu

<p align="center"><img src="docs/images/notebook/hai_ban.png" width="88%" alt="Tám thước đo của bản 3 và bản 4 đặt cạnh nhau, cả những chỗ bản 4 kém hơn"></p>

Bản 4 không hơn ở mọi mặt. Khả năng xếp hạng câu (AUROC) và điểm trên nhãn LLM gần như giữ nguyên. Khác biệt nằm ở chỗ **đáng tin hơn**: chặn nhầm câu bình thường giảm từ 21,9% xuống 15,9% trên ViHSD, từ 19% xuống 10% khi câu bình thường có từ bị bẻ chữ, và tìm đúng từ độc hại tốt hơn (F1 0,61 lên 0,65). Cái giá phải trả là bắt được ít hơn: 80,5% so với 86,1% câu độc hại trên ViHSD.

Hàng ViHSD ở biểu đồ này chỉ gồm 5.442 câu không gần trùng với dữ liệu bản 3 đã học, nên khó hơn và điểm thấp hơn bảng ở trên.

### Nghiêm tới đâu thì vừa

<p align="center"><img src="docs/images/notebook/nguong.png" width="100%" alt="Phân phối điểm độc hại của câu bình thường và câu độc hại, và tỷ lệ bắt được, chặn nhầm khi đổi ngưỡng, đo trên ViHSD test"></p>

Ngưỡng mặc định là 0,5. Muốn ít chặn nhầm, đặt ngưỡng 0,7: chỉ còn 5% câu bình thường bị chặn, nhưng bắt được 63% câu độc hại. Muốn không bỏ sót, đặt 0,3: bắt được 94%, đổi lại chặn nhầm 32%. Kéo thử ở mục [Sao đỏ trực lớp](https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification/#truc-lop).

### Mô hình nhầm ở đâu

<p align="center"><img src="docs/images/notebook/jupyter_nham_lan.png" width="100%" alt="Notebook Jupyter: ma trận nhầm lẫn của mô hình web trên 4.101 câu test, theo số câu và theo tỷ lệ từng hàng"></p>

Nhãn thù ghét bị đoán thành sạch nhiều nhất. Một phần là do nhãn gốc: hai người gán lại chỉ đồng ý với 28 và 3 trong 125 câu mà LLM gọi là thù ghét. Phần còn lại nằm ở ranh giới mờ giữa spam với câu bình thường, giữa xúc phạm với thù ghét. Số liệu đầy đủ kèm khoảng tin cậy nằm ở [`reports/metrics/results.json`](reports/metrics/results.json).

### Mô hình nhìn các bình luận ra sao

<p align="center"><img src="docs/images/notebook/tsne.png" width="80%" alt="Biểu đồ t-SNE của 1.500 đánh giá ứng dụng, bốn màu theo nhãn mô hình đoán"></p>

Mỗi chấm là một đánh giá ứng dụng trong tập test, câu được mô hình hiểu giống nhau thì nằm gần nhau. `clean` và `spam` tách khá rõ, còn `hate_speech` nằm sát `offensive`, đúng chỗ mô hình hay nhầm. Bản bấm được có trên [trang web](https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification/#ban-do).

## Cài đặt

```bash
git clone https://github.com/Khanhnlenguyen/vietnamese-toxic-comment-classification.git
cd vietnamese-toxic-comment-classification
pip install -e ".[api]"
```

**Python** chỉ cần NumPy và `regex`, không cần PyTorch hay GPU:

```python
from vitoxic import ToxicClassifier

clf = ToxicClassifier.load()
r = clf.predict("App này ngu vl, bug hoài mà không chịu sửa")

r.label                       # 'offensive'
r.probabilities["offensive"]  # 0.79
r.masked                      # 'App này n** v*, bug hoài mà không chịu sửa'
```

**Dòng lệnh**

```bash
vitoxic "Đ.m làm ăn kiểu gì v.c.l"
vitoxic --file binh_luan.txt --json > ket_qua.jsonl
```

**JavaScript**, trong trình duyệt hoặc Node.js. Chép `web/js/model.js` và thư mục `web/model/` vào dự án của bạn:

```js
import { ToxicClassifier } from "./js/model.js";

const clf = await ToxicClassifier.load("model/");
clf.predict("App này ngu vl").toxicity;
```

**REST API và trang web**

```bash
uvicorn api.main:app            # web ở http://localhost:8000, tài liệu API ở /docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "đồ ngu"}'
```

Mỗi câu trả về như sau:

```json
{
  "label": "offensive",
  "toxicity": 0.986,
  "probabilities": {"clean": 0.009, "offensive": 0.908, "hate_speech": 0.078, "spam": 0.005},
  "masked": "đồ n**",
  "tokens": [
    {"text": "đồ", "start": 0, "end": 2, "toxicity": 0.315, "flagged": false},
    {"text": "ngu", "start": 3, "end": 6, "toxicity": 0.992, "flagged": true}
  ]
}
```

| Đường dẫn | Việc |
|---|---|
| `POST /predict` | Chấm một câu, tối đa 5.000 ký tự |
| `POST /predict/batch` | Chấm tối đa 500 câu một lần |
| `GET /health` | Kiểm tra mô hình đã nạp, xem phiên bản |

**Docker**

```bash
docker build -t vitoxic . && docker run -p 8000:8000 vitoxic
```

Ảnh nặng khoảng 320 MB, chạy bằng người dùng thường và cần chừng 60 MB RAM. Mở `http://localhost:8000` để dùng web, `/docs` để thử API. CI build và gọi thử container ở mỗi lần đẩy code.

**Tiện ích trình duyệt**: tải từ [trang web](https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification/#mang-ve), hoặc tự đóng gói rồi nạp ở `chrome://extensions` (bật Chế độ dành cho nhà phát triển, bấm Tải tiện ích đã giải nén):

```bash
python scripts/build_extension.py --dir extension-dist
```

**Đưa trang web lên mạng**: trang hoàn toàn tĩnh nên đặt ở đâu cũng chạy. Mỗi lần đẩy lên `main`, [`pages.yml`](.github/workflows/pages.yml) tự đóng gói tiện ích rồi cập nhật GitHub Pages. Muốn dùng Netlify thì [`netlify.toml`](netlify.toml) đã có sẵn cấu hình.

## Chạy lại từ đầu

```bash
pip install -e ".[api,dev,train,figures]"
make train    # chia tập, đo rò rỉ, huấn luyện, đánh giá, dựng số liệu và hình
make test     # kiểm thử thư viện, mô hình, API, Python khớp JavaScript
make e2e      # mở trang web và tiện ích trong Chromium
```

Chỉ muốn xem lại biểu đồ thì không cần huấn luyện, mở notebook rồi bấm Run All, mất một đến hai phút:

```bash
jupyter lab notebooks/Phien_ban_4_Truc_quan.ipynb
```

Huấn luyện lại toàn bộ mất khoảng 4 giờ trên CPU 2 nhân có AMX, nhanh hơn nhiều nếu có GPU. ViHOS, ViHSD, ViCTSD và ViSoBERT được tải từ Hugging Face khi chạy, không đi kèm repo.

| Bước | Script | Kết quả |
|---|---|---|
| Chia tập | [`make_splits.py`](scripts/make_splits.py) | `data/4_leakfree_v3/splits.csv` |
| Đo rò rỉ | [`audit_leakage.py`](scripts/audit_leakage.py) | `reports/metrics/audit.json` |
| Huấn luyện hai thầy | [`train_teacher.py`](scripts/train_teacher.py) | `models/teacher/{a,b}.pt` |
| Dạy trò | [`train_student.py`](scripts/train_student.py) | `models/teacher/student.pt` |
| Đánh giá, xuất mô hình | [`evaluate_all.py`](scripts/evaluate_all.py) | `reports/metrics/results.json`, `web/model/` |
| Dữ liệu cho web | [`build_site_data.py`](scripts/build_site_data.py) | `web/data/*.json` |
| Biểu đồ | [`Phien_ban_4_Truc_quan.ipynb`](notebooks/Phien_ban_4_Truc_quan.ipynb) | `docs/images/notebook/*.png` |
| Sơ đồ, banner | [`make_diagrams.py`](scripts/make_diagrams.py), [`make_banner.py`](scripts/make_banner.py) | `docs/images/{how-it-works,banner}.svg` |
| Ảnh và GIF trang web | [`make_screens.py`](scripts/make_screens.py) | `docs/images/` |

Biểu đồ trong README là kết quả chạy notebook bằng Matplotlib và Seaborn, ba hình có khung cửa sổ là ảnh chụp JupyterLab. Notebook đọc số liệu của các bước trên nên chạy lại là hình tự cập nhật.

## Cấu trúc thư mục

```text
├── src/vitoxic/          Thư viện: tiền xử lý, chia dữ liệu, mô hình, viết né, đánh giá, suy luận
├── scripts/              Các bước thực nghiệm và vẽ hình, chạy được độc lập
├── web/                  Trang web tĩnh, mô hình int8 và bộ suy luận JavaScript
├── extension/            Tiện ích Chrome và Edge
├── api/                  REST API (FastAPI)
├── tests/                Kiểm thử thư viện, API, Python khớp JavaScript; e2e/ chạy trong Chromium
├── reports/metrics/      Số liệu của mọi lần đánh giá
├── data/                 Dữ liệu thô, đã gán nhãn, các cách chia tập
├── docs/                 Model card, data card, guideline gán nhãn, báo cáo, hình
└── notebooks/, results/  Notebook trực quan của bản 4; notebook và kết quả của bản nộp môn học
```

## Giới hạn

- Nhãn `hate_speech` kém tin cậy nhất. Không dùng để kết luận về một người hay tự động xử phạt.
- Trên bình luận báo điện tử (ViCTSD), nơi lời độc hại hiếm khi có từ tục, AUROC chỉ đạt 0,68. Nên gán nhãn thêm dữ liệu trước khi dùng cho miền mới.
- Khó nhận ra mỉa mai và lời xúc phạm không dùng từ tục.
- Chỉ có hai người gán 500 câu, nên thước đo này có khoảng tin cậy rộng.
- Dữ liệu chứa ngôn từ tục tĩu và thù ghét do người dùng Internet viết, chỉ dùng cho học tập và nghiên cứu.

## Lịch sử phiên bản

| | Bản nộp môn học | Phiên bản 3 | Phiên bản 4 |
|---|---|---|---|
| Thời gian | 05/2026 | 12/2026 | 12/2026 |
| Chia tập | Tăng cường rồi mới chia, 76% câu thù ghét trong test bị rò rỉ | Gộp trùng và chia trước | Lọc thêm theo cả ba bộ bên ngoài |
| Dữ liệu người gán | Không | ViHOS | ViHOS và ViHSD |
| Mô hình | 7 mô hình trong notebook | Một thầy ViSoBERT, một trò CNN | Hai thầy, trò học cả cách viết né |
| Đánh giá | Một tập test, nhãn LLM | Bốn thước đo | Năm thước đo, thêm độ bền khi viết né |
| Đầu ra | Nhãn của câu | Nhãn và cụm từ cần che | Thêm giải thích từng từ, gợi ý sửa |
| Triển khai | Notebook | Web, API, dòng lệnh, Docker, CI | Thêm tiện ích trình duyệt, dùng ngoại tuyến, kiểm thử trong Chromium, tự cập nhật lên GitHub Pages |

## Nhóm thực hiện

Nhóm 8, lớp DHKHMT19A, Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp TP.HCM: **Huỳnh Quốc Anh**, **Trần Quang Hưng**, **Nguyễn Lê Nguyên Khánh**. Giảng viên hướng dẫn: TS. Đặng Thị Phúc.

## Tài liệu tham khảo

- Luu và cộng sự (2021), [A Large-scale Dataset for Hate Speech Detection on Vietnamese Social Media Texts](https://arxiv.org/abs/2103.11528) (ViHSD)
- Hoang và cộng sự (2023), [ViHOS: Hate Speech Spans Detection for Vietnamese](https://aclanthology.org/2023.eacl-main.47/)
- Nguyen và cộng sự (2023), [ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing](https://aclanthology.org/2023.emnlp-main.315/)
- Nguyen và cộng sự (2021), [Constructive and Toxic Speech Detection for Open-domain Social Media Comments in Vietnamese](https://arxiv.org/abs/2103.10069) (ViCTSD)
- Wei và Zou (2019), [EDA: Easy Data Augmentation Techniques](https://aclanthology.org/D19-1670/)

Cách trình bày sơ đồ tham khảo bộ quy tắc mã nguồn mở [diagram-design](https://github.com/cathrynlavery/diagram-design). Phông chữ: Be Vietnam Pro và Playwrite VN. Tài liệu của các mô hình dùng ở môn học nằm trong [bản nộp](docs/COURSEWORK.md#-tài-liệu-tham-khảo).
