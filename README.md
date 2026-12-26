<p align="center">
  <a href="https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification"><img src="docs/images/banner.svg" width="100%" alt="Chấm bình luận: từng bình luận tiếng Việt được gõ ra rồi hóa thành 100 chấm rơi vào bốn cột sạch, spam, xúc phạm, thù ghét"></a>
</p>

<p align="center">
  <a href="https://github.com/Khanhnlenguyen/vietnamese-toxic-comment-classification/actions/workflows/ci.yml"><img src="https://github.com/Khanhnlenguyen/vietnamese-toxic-comment-classification/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification"><img src="https://img.shields.io/badge/D%C3%B9ng%20th%E1%BB%AD-tr%C3%AAn%20tr%C3%ACnh%20duy%E1%BB%87t-1f77b4" alt="Dùng thử trên trình duyệt"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/M%C3%B4%20h%C3%ACnh%20web-3,0%20MB-ff7f0e" alt="Mô hình web 3,0 MB">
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

<p align="center"><a href="https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification"><img src="docs/images/demo.gif" width="92%" alt="Trang web: câu được gõ ra, từ tục bị tô đỏ, 100 chấm rơi vào bốn cột nhãn, nền và chữ lớn đổi theo nhãn, điểm và lời phê hiện lên"></a></p>

### Bốn nhãn

| Nhãn | Nghĩa | Ví dụ |
|---|---|---|
| `clean` | Bình luận bình thường, kể cả khi chê | Giao diện đẹp nhưng hay bị lag, mong được cải thiện |
| `spam` | Quảng cáo, tự quảng bá, lặp vô nghĩa | Sub kênh mình nha mọi người |
| `offensive` | Có từ tục, chửi thề hoặc xúc phạm một đối tượng | Thứ rác rưởi, xóa ngay |
| `hate_speech` | Kỳ thị một nhóm người theo vùng miền, giới tính, dân tộc | Dân miền X toàn lừa đảo |

Tách xúc phạm khỏi thù ghét là phần khó nhất của bài toán này, cả với người lẫn với máy [[1]](#tài-liệu-tham-khảo). Khi một câu có nhiều yếu tố, thứ tự ưu tiên là `hate_speech`, `offensive`, `spam`, `clean`. Cộng xác suất `offensive` và `hate_speech` ra điểm **độc hại** (`toxicity`) dùng trên trang web.

### Vài con số

| Con số | Ý nghĩa |
|--:|---|
| **2,9 triệu** | tham số của mô hình web, bằng 1/34 mỗi thầy ViSoBERT [[2]](#tài-liệu-tham-khảo), nặng 3,0 MB |
| **0,951** | AUROC trên ViHOS test [[3]](#tài-liệu-tham-khảo), do người gán nhãn (hai thầy: 0,955) |
| **60% đến 87%** | câu độc hại vẫn bị phát hiện khi viết né theo 9 kiểu; danh sách từ cấm chỉ còn 3% đến 31% |
| **0,76 → 0,37** | F1 nhãn thù ghét của SVM sau khi sửa lỗi rò rỉ dữ liệu trong bài nộp môn học |
| **85** | bài kiểm thử tự động, gồm cả mở trang web và tiện ích trong Chromium thật |

## Tính năng

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="docs/images/features/why.png" width="100%" alt="Từng từ to nhỏ theo mức ảnh hưởng tới điểm">
      <h4>Vì sao mất điểm</h4>
      Từ nào càng ảnh hưởng tới điểm thì chữ càng to. Bấm để gạch bỏ một từ và xem điểm đổi ngay.
    </td>
    <td width="50%" valign="top">
      <img src="docs/images/features/dodge.png" width="100%" alt="Bảng các kiểu viết né, mỗi kiểu có điểm và kết quả nhận ra hay bị lọt">
      <h4>Thử viết né</h4>
      Bẻ chữ theo 9 kiểu (<code>n.g.u</code>, <code>n9u</code>, <code>𝗻𝗴𝘂</code>…) rồi chấm lại, để biết bộ lọc có bị qua mặt không.
    </td>
  </tr>
  <tr>
    <td valign="top">
      <img src="docs/images/features/inside.png" width="100%" alt="Mỗi từ là một cột chấm to nhỏ theo mức kích hoạt, bên dưới là khả năng từ đó độc hại">
      <h4>Bên trong mô hình</h4>
      Xem câu của bạn đi qua mạng: mỗi cột là một từ, mỗi chấm là một đặc trưng mô hình tự học, cuối cùng là điểm của từng từ.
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
      <img src="docs/images/features/duty.png" width="100%" alt="Phòng bình luận chạy liên tục bên trái, thanh độ nghiêm, đường đánh đổi và 1.000 chấm bên phải">
      <h4>Sao đỏ trực lớp</h4>
      Mô hình duyệt một phòng bình luận đang chạy. Kéo độ nghiêm rồi nhìn 1.000 chấm đổi màu: bao nhiêu câu độc hại bị bắt, bao nhiêu người vô tội bị chặn nhầm.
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
| 100 chấm | Mỗi chấm là 1% xác suất. Gõ tới đâu chấm nhảy sang cột nhãn mới tới đó, rê chuột vào thì chấm dạt ra |
| Phiếu chấm | Tải bài đã chấm thành ảnh, hoặc sao chép liên kết mở sẵn câu đó |
| Nền tối | Tự theo cài đặt của máy, chuyển bằng hiệu ứng loang từ nút bấm |
| Ngoại tuyến | Cài lên máy như ứng dụng, dùng được khi mất mạng sau lần mở đầu tiên |

<table>
  <tr>
    <td width="50%"><img src="docs/images/web-light.png" width="100%" alt="Giao diện sáng: chữ Xúc phạm khổng lồ ở nền, 79 trong 100 chấm nằm ở cột xúc phạm"></td>
    <td width="50%"><img src="docs/images/web-dark.png" width="100%" alt="Giao diện tối của cùng câu đó"></td>
  </tr>
  <tr>
    <td align="center">Nền sáng</td>
    <td align="center">Nền tối</td>
  </tr>
</table>

## Cách hoạt động

<p align="center"><img src="docs/images/notebook/cach_hoat_dong.svg" width="100%" alt="Tám bước: gom bình luận, cất đề thi, hai thầy ViSoBERT học, thầy dạy trò, trò ViToxicCNN, thi trên đề cất riêng, nén int8, đưa ra dùng; một viên bi chạy theo mũi tên qua từng bước"></p>

Viên bi đi theo đúng thứ tự các bước, tới bước nào thì ô đó sáng viền đỏ. Hình nhỏ trong ô vẽ từ số liệu thật của dự án.

1. **Gom bình luận.** Bình luận của nhóm, hai bộ ViHSD [[4]](#tài-liệu-tham-khảo) và ViHOS [[3]](#tài-liệu-tham-khảo) do người gán, thêm 4.535 câu thô chưa có nhãn.
2. **Cất đề thi trước.** Câu trùng và gần trùng được gộp lại, chia tập xong mới làm việc khác. Trò không được dạy câu nào gần trùng với một câu trong đề. Thầy thứ nhất thì từng học một số câu như vậy, nên các câu đó bị loại khỏi đề hoặc được chấm riêng ([chi tiết](docs/DATA_CARD.md#dữ-liệu-bên-ngoài)).
3. **Hai thầy cùng học.** Cả hai là ViSoBERT [[2]](#tài-liệu-tham-khảo) tinh chỉnh: thầy thứ nhất học nhãn của nhóm và ViHOS, thầy thứ hai học thêm ViHSD. Hai bộ sau không có nhãn spam, nên chỉ được dùng để biết câu có độc hại hay không: câu độc hại được học bằng tổng xác suất `offensive + hate_speech`, tức là học từ nhãn không đầy đủ [[5]](#tài-liệu-tham-khảo). Trung bình hai thầy tốt hơn từng thầy.
4. **Thầy dạy trò.** Trò học xác suất của thầy cho cả câu lẫn từng từ, cách làm gọi là chưng cất tri thức [[6]](#tài-liệu-tham-khảo). Thầy đọc câu gốc, còn trò đọc cả bản bỏ dấu và bản viết né, nên trò hiểu được `app nhu cc` hay `n9u`. Từ bình thường cũng bị bẻ chữ, để trò không coi cách viết lạ là độc hại.
5. **Trò là một mạng tích chập nhỏ**, có các bộ lọc rộng 1, 3 và 5 từ đặt cạnh nhau như TextCNN [[7]](#tài-liệu-tham-khảo). Mỗi từ được cộng thêm trung bình các mẩu 2 đến 4 ký tự của nó [[8]](#tài-liệu-tham-khảo), nhờ vậy từ chưa từng gặp vẫn có nghĩa.
6. **Thi trên đề cất riêng.** Năm bộ, trong đó ViCTSD [[9]](#tài-liệu-tham-khảo) là bình luận báo điện tử mà mô hình chưa từng thấy.
7. **Nén int8.** Trọng số được làm tròn về số nguyên 8 bit [[10]](#tài-liệu-tham-khảo), còn 3,0 MB.
8. **Đưa ra dùng.** Bộ suy luận JavaScript và NumPy đọc cùng một tệp trọng số và cùng luật tiền xử lý, có kiểm thử bảo đảm hai bên cho cùng kết quả.

### Một câu đi qua mô hình

<p align="center"><img src="docs/images/notebook/trong_mo_hinh.svg" width="100%" alt="Câu App này n9u vl, bug hoài k chịu sửa đi qua năm bước: chuẩn hóa, cắt mẩu ký tự, tích chập, chấm từng từ, gán nhãn câu"></p>

Mọi con số trong hình lấy thẳng từ mô hình khi đọc câu này. Ở bước 2, `n9u` chưa có trong từ điển nhưng các mẩu ký tự của nó vẫn kéo nó lại gần `ngu` nhất, cách xa `đẹp`. Ở bước 4, hai từ đỏ bị che.

Xem kỹ hơn bước 3 trong [notebook trực quan](notebooks/Phien_ban_4_Truc_quan.ipynb), với cách viết khác của cùng câu. Mỗi cột là một từ, mỗi hàng là một đặc trưng mô hình tự học, ô càng đậm thì đặc trưng đó phản ứng càng mạnh:

<p align="center"><img src="docs/images/notebook/jupyter_mot_cau.png" width="100%" alt="Notebook Jupyter: câu app nay ngu vlll được đoán là offensive 0,743, bản đồ nhiệt giá trị kích hoạt và xác suất độc hại của từng từ"></p>

### Nhỏ và nhanh tới đâu

<p align="center"><img src="docs/images/notebook/nang_nhanh.png" width="100%" alt="Một thầy nặng 392,6 MB, trò 11,5 MB, nén int8 còn 3,0 MB; thời gian chấm một câu tăng đều theo số từ"></p>

Trò nhẹ hơn mỗi thầy khoảng 130 lần. Chấm một câu bằng NumPy trên CPU thường mất chưa tới một mili giây, câu 80 từ mất khoảng 2 mili giây.

### Trò học ra sao

<p align="center"><img src="docs/images/notebook/huan_luyen.png" width="100%" alt="Ba biểu đồ theo epoch: loss, F1 trên ViHOS dev, F1-macro trên tập val, so mô hình học từ hai thầy với mô hình học nhãn gốc"></p>

Cùng kiến trúc, cùng 14 epoch: học từ hai thầy cho điểm cao hơn học thẳng nhãn gốc trên cả hai tập chọn cấu hình ở gần như mọi epoch. Epoch được chọn là epoch có tổng hai điểm cao nhất. Hai đường loss dùng hai loại nhãn khác nhau nên chỉ xem chiều đi xuống, không so độ cao.

## Dữ liệu

Nhóm thu thập 42.689 bình luận có nhãn từ 11 ứng dụng trên Google Play và 10 video YouTube. Tỷ lệ nhãn khác nhau rõ theo nguồn: ứng dụng học tiếng nhận nhiều lời khen, còn Grab, Zalo và Shopee nhận nhiều lời nặng.

<p align="center"><img src="docs/images/notebook/jupyter_du_lieu.png" width="100%" alt="Notebook Jupyter: bảng số câu theo nguồn và nhãn, biểu đồ số bình luận mỗi nhãn và tỷ lệ nhãn theo nguồn"></p>

Mô hình không dùng số sao, nhưng số sao trên Google Play khớp khá rõ với nhãn: đánh giá 1 sao có 36% câu xúc phạm và 13% thù ghét, còn đánh giá 5 sao thì 74% là câu sạch. Dù vậy, cứ 100 đánh giá 5 sao vẫn có khoảng 10 câu mang nhãn xúc phạm hoặc thù ghét.

<p align="center"><img src="docs/images/notebook/so_sao.png" width="100%" alt="Số đánh giá theo số sao và tỷ lệ bốn nhãn ở từng mức sao"></p>

Câu càng nặng lời thì càng dài: một nửa số câu `clean` có không quá 8 từ, còn `hate_speech` là 19 từ.

<p align="center"><img src="docs/images/notebook/do_dai.png" width="100%" alt="Phân phối số từ của bình luận và biểu đồ hộp độ dài theo bốn nhãn"></p>

### Từ ngữ của từng nhãn

Mười cụm từ đặc trưng nhất của mỗi nhãn. Từ tục được che bớt. Nhãn thù ghét toàn từ bình thường như `việt nam`, `khách hàng`, `bảo vệ`, một dấu hiệu cho thấy nhãn này nhiễu:

<p align="center"><img src="docs/images/notebook/jupyter_tu.png" width="100%" alt="Notebook Jupyter: mười cụm từ đặc trưng của clean, spam, offensive và hate_speech"></p>

Cụm hai từ gặp nhiều nhất trong những cụm nghiêng hẳn về một nhãn:

<p align="center"><img src="docs/images/notebook/dam_may_tu.png" width="100%" alt="Đám mây từ của bốn nhãn: rất hay, rất tốt; quảng cáo, tài khoản; tài xế, hủy đơn; không có, khách hàng"></p>

Cùng một lời chửi nhưng mỗi người viết một kiểu. Hai cụm viết tắt dưới đây có tới 17 và 14 cách viết, và danh sách từ cấm thì không bao giờ liệt kê hết:

<p align="center"><img src="docs/images/notebook/cach_viet.png" width="100%" alt="Các cách viết của hai cụm viết tắt đm và vl kèm số lần gặp"></p>

### Mỗi nguồn dùng vào việc gì

Cộng thêm ba bộ dữ liệu do người gán và bình luận thô chưa nhãn, mỗi nguồn được dùng như sau. Phần xám là câu trùng nhau hoặc gần trùng với đề thi, nhiều nhất ở ViHSD vì ViHOS lấy câu từ chính bộ này:

<p align="center"><img src="docs/images/notebook/chia_du_lieu.png" width="85%" alt="Số câu của Google Play, YouTube, bình luận thô, ViHSD, ViHOS và ViCTSD dùng để học, chọn cấu hình, đánh giá hoặc bỏ ra ngoài"></p>

### Nhãn là giới hạn lớn nhất

Nhãn huấn luyện do LLaMA 3.1 8B gán. Hai thành viên gán lại độc lập 500 câu, mỗi nhãn 125 câu. Mỗi hàng là 125 câu LLM gán cùng một nhãn, mỗi cột là nhãn người gán lại; đồng ý hoàn toàn thì mọi câu nằm trên đường chéo:

<p align="center"><img src="docs/images/notebook/nguoi_va_llm.png" width="100%" alt="Ba ma trận: LLM so với người thứ nhất, LLM so với người thứ hai, và hai người so với nhau"></p>

Trong 125 câu LLM gọi là thù ghét, hai người chỉ đồng ý lần lượt 28 và 3 câu. Chính hai người cũng chỉ thống nhất với nhau ở mức Kappa 0,34. Muốn tiến xa hơn, việc đầu tiên cần làm là gán nhãn lại.

## Kết quả

### Điểm thật thấp hơn điểm đã nộp

Bài nộp môn học tăng cường dữ liệu bằng EDA [[11]](#tài-liệu-tham-khảo) trước khi chia tập, nên 76% câu thù ghét trong tập test gần trùng với câu đã học. Đây là kiểu rò rỉ dữ liệu rất hay gặp trong nghiên cứu [[12]](#tài-liệu-tham-khảo). Cùng mô hình, cùng tiền xử lý, chỉ đổi thứ tự hai bước đó:

<p align="center"><img src="docs/images/notebook/ro_ri.png" width="92%" alt="F1 giảm khi chia tập đúng cách; mạnh nhất là SVM với nhãn thù ghét, từ 0,76 xuống 0,37"></p>

### So sánh mô hình trên năm thước đo

<p align="center"><img src="docs/images/notebook/so_sanh.png" width="80%" alt="Bản đồ nhiệt điểm của năm mô hình trên sáu thước đo và biểu đồ cột AUROC kèm khoảng tin cậy 95%"></p>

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

Tách riêng từng nhãn thì `hate_speech` là nhãn khó nhất với bản web, còn danh sách từ cấm không bao giờ gán được nhãn này:

<p align="center"><img src="docs/images/notebook/f1_theo_nhan.png" width="100%" alt="F1 từng nhãn của năm mô hình trên tập test của nhóm, dạng bản đồ nhiệt và biểu đồ cột"></p>

Đường ROC và Precision-Recall của mô hình web, chạy lại trên từng tập:

<p align="center"><img src="docs/images/notebook/roc_pr.png" width="100%" alt="Đường ROC trên ViHOS, ViHSD, ViCTSD và đường Precision-Recall của bốn nhãn trên tập test của nhóm"></p>

### Viết né có qua mặt được không

Gõ sai, tách chữ hay chèn ký tự từ lâu đã được chỉ ra là đủ để qua mặt nhiều mô hình phát hiện lời thù ghét [[13]](#tài-liệu-tham-khảo). Dự án đo điều này trên 521 câu độc hại của ViHOS test, với chín kiểu viết né:

<p align="center"><img src="docs/images/notebook/viet_ne.png" width="85%" alt="Tỷ lệ câu độc hại vẫn bị phát hiện và câu bình thường bị chặn nhầm theo chín kiểu viết né, so danh sách từ cấm, bản 3 và bản 4"></p>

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

Nhìn từng từ thì rõ hơn. Mỗi ô là xác suất độc hại mô hình cho một từ đã bị bẻ chữ, đặt trong câu "app này … quá". Sáu hàng trên là từ tục, càng đậm càng tốt; sáu hàng dưới là từ bình thường, càng nhạt càng tốt. Cột đảo chữ nhạt gần hết, còn `cảm` khi bị tách rời thì bị nghi oan:

<p align="center"><img src="docs/images/notebook/viet_ne_tung_tu.png" width="92%" alt="Xác suất độc hại của sáu từ tục và sáu từ bình thường theo mười cách viết"></p>

Vì sao đảo chữ qua mặt được mô hình? Hình dưới so hai cách viết xem mô hình thấy chúng giống nhau tới đâu. `n9u` gần như trùng với `ngu` (0,96), còn `gnu` lại giống `app`, `xinh` (khoảng 0,7) hơn là giống `ngu` (0,30):

<p align="center"><img src="docs/images/notebook/jupyter_gan_nhau.png" width="88%" alt="Notebook Jupyter: ma trận độ giống nhau giữa ngu, n9u, n^gu, ng*, gnu, ngốc và các từ bình thường"></p>

### Bản hiện tại hơn và kém bản trước ở đâu

Bản 3 là mô hình trước đó của nhóm: chỉ có một thầy, chưa học ViHSD và chưa học từ bình thường bị bẻ chữ. Bản 4 là mô hình hiện tại.

<p align="center"><img src="docs/images/notebook/hai_ban.png" width="75%" alt="Tám thước đo của bản 3 và bản 4 đặt cạnh nhau, cả những chỗ bản 4 kém hơn"></p>

Bản 4 không hơn ở mọi mặt. Khả năng xếp hạng câu (AUROC) và điểm trên nhãn LLM gần như giữ nguyên. Khác biệt nằm ở chỗ **đáng tin hơn**: chặn nhầm câu bình thường giảm từ 21,9% xuống 15,9% trên ViHSD, từ 19% xuống 10% khi câu bình thường có từ bị bẻ chữ, và tìm đúng từ độc hại tốt hơn (F1 0,61 lên 0,65). Cái giá phải trả là bắt được ít hơn: 80,5% so với 86,1% câu độc hại trên ViHSD.

Hàng ViHSD ở biểu đồ này chỉ gồm 5.442 câu không gần trùng với dữ liệu bản 3 đã học, nên khó hơn và điểm thấp hơn bảng ở trên.

### Nghiêm tới đâu thì vừa

<p align="center"><img src="docs/images/notebook/nguong.png" width="100%" alt="Phân phối điểm độc hại của câu bình thường và câu độc hại, và tỷ lệ bắt được, chặn nhầm khi đổi ngưỡng, đo trên ViHSD test"></p>

Ngưỡng mặc định là 0,5. Muốn ít chặn nhầm, đặt ngưỡng 0,7: chỉ còn 5% câu bình thường bị chặn, nhưng bắt được 63% câu độc hại. Muốn không bỏ sót, đặt 0,3: bắt được 94%, đổi lại chặn nhầm 32%. Kéo thử ở mục [Sao đỏ trực lớp](https://khanhnlenguyen.github.io/vietnamese-toxic-comment-classification/#truc-lop).

Điểm của mô hình đáng tin tới đâu? Bên trái, câu sạch dồn xuống đáy, còn câu xúc phạm và thù ghét trải rộng. Bên phải, trên ViHOS mô hình hơi rụt rè, còn trên ViHSD và nhất là ViCTSD nó quá tay: chấm 0,9 thì trên ViCTSD chưa tới một nửa số câu thật sự độc hại. Vì vậy nên chỉnh lại ngưỡng khi dùng cho nguồn mới.

<p align="center"><img src="docs/images/notebook/do_tin_cay.png" width="100%" alt="Phân phối điểm độc hại theo bốn nhãn và đường hiệu chỉnh trên ViHOS, ViHSD, ViCTSD"></p>

### Mô hình nhầm ở đâu

<p align="center"><img src="docs/images/notebook/jupyter_nham_lan.png" width="100%" alt="Notebook Jupyter: ma trận nhầm lẫn của mô hình web trên 4.101 câu test, theo số câu và theo tỷ lệ từng hàng"></p>

Nhãn thù ghét bị đoán thành sạch nhiều nhất. Một phần là do nhãn gốc: hai người gán lại chỉ đồng ý với 28 và 3 trong 125 câu mà LLM gọi là thù ghét. Phần còn lại nằm ở ranh giới mờ giữa spam với câu bình thường, giữa xúc phạm với thù ghét. Số liệu đầy đủ kèm khoảng tin cậy nằm ở [`reports/metrics/results.json`](reports/metrics/results.json).

Câu càng dài càng khó: câu tối đa 5 từ đúng 73%, câu trên 20 từ chỉ đúng 52%. Theo nguồn thì đánh giá ứng dụng học tiếng dễ nhất, Facebook, Zalo và Grab khó nhất:

<p align="center"><img src="docs/images/notebook/theo_nguon.png" width="100%" alt="Tỷ lệ đoán đúng theo 12 nguồn và theo độ dài câu, kèm khoảng tin cậy 95%"></p>

### Mô hình nhìn các bình luận ra sao

<p align="center"><img src="docs/images/notebook/tsne.png" width="75%" alt="Biểu đồ t-SNE của 1.500 đánh giá ứng dụng, bốn màu theo nhãn mô hình đoán"></p>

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

**Đưa trang web lên mạng**: trang hoàn toàn tĩnh nên đặt ở đâu cũng chạy. Mỗi lần đẩy lên `main`, [`pages.yml`](.github/workflows/pages.yml) tự đóng gói tiện ích rồi cập nhật GitHub Pages.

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
| Sơ đồ, biểu đồ | [`Phien_ban_4_Truc_quan.ipynb`](notebooks/Phien_ban_4_Truc_quan.ipynb) | `docs/images/notebook/` |
| Banner | [`make_banner.py`](scripts/make_banner.py) | `docs/images/banner.svg` |
| Ảnh và GIF trang web | [`make_screens.py`](scripts/make_screens.py) | `docs/images/` |

Mọi sơ đồ và biểu đồ trong README là kết quả chạy notebook bằng Matplotlib và Seaborn, năm hình có khung cửa sổ là ảnh chụp JupyterLab. Hai sơ đồ có viên bi cũng do Matplotlib vẽ, xuất ra SVG rồi thêm vài dòng CSS cho bi chạy.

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

## Nhóm thực hiện

Nhóm 8, lớp DHKHMT19A, Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp TP.HCM

- Huỳnh Quốc Anh
- Trần Quang Hưng
- Nguyễn Lê Nguyên Khánh

Giảng viên hướng dẫn: TS. Đặng Thị Phúc

Môn: Học sâu

## Tài liệu tham khảo

1. Davidson, T., Warmsley, D., Macy, M., & Weber, I. (2017). Automated Hate Speech Detection and the Problem of Offensive Language. *Proceedings of ICWSM 2017*, 512–515. [arXiv:1703.04009](https://arxiv.org/abs/1703.04009)
2. Nguyen, N., Phan, T., Nguyen, D.-V., & Nguyen, K. (2023). ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing. *Proceedings of EMNLP 2023*, 5191–5207. [doi:10.18653/v1/2023.emnlp-main.315](https://doi.org/10.18653/v1/2023.emnlp-main.315)
3. Hoang, P. G., Luu, C. D., Tran, K. Q., Nguyen, K. V., & Nguyen, N. L.-T. (2023). ViHOS: Hate Speech Spans Detection for Vietnamese. *Proceedings of EACL 2023*, 652–669. [doi:10.18653/v1/2023.eacl-main.47](https://doi.org/10.18653/v1/2023.eacl-main.47)
4. Luu, S. T., Nguyen, K. V., & Nguyen, N. L.-T. (2021). A Large-Scale Dataset for Hate Speech Detection on Vietnamese Social Media Texts. *Advances and Trends in Artificial Intelligence. Artificial Intelligence Practices (IEA/AIE 2021)*, 415–426. [doi:10.1007/978-3-030-79457-6_35](https://doi.org/10.1007/978-3-030-79457-6_35)
5. Cour, T., Sapp, B., & Taskar, B. (2011). Learning from Partial Labels. *Journal of Machine Learning Research*, 12, 1501–1536. [jmlr.org/papers/v12/cour11a](https://jmlr.org/papers/v12/cour11a.html)
6. Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
7. Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification. *Proceedings of EMNLP 2014*, 1746–1751. [doi:10.3115/v1/D14-1181](https://doi.org/10.3115/v1/D14-1181)
8. Bojanowski, P., Grave, E., Joulin, A., & Mikolov, T. (2017). Enriching Word Vectors with Subword Information. *Transactions of the Association for Computational Linguistics*, 5, 135–146. [doi:10.1162/tacl_a_00051](https://doi.org/10.1162/tacl_a_00051)
9. Nguyen, L. T., Nguyen, K. V., & Nguyen, N. L.-T. (2021). Constructive and Toxic Speech Detection for Open-Domain Social Media Comments in Vietnamese. *Advances and Trends in Artificial Intelligence. Artificial Intelligence Practices (IEA/AIE 2021)*, 572–583. [arXiv:2103.10069](https://arxiv.org/abs/2103.10069)
10. Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. *Proceedings of CVPR 2018*, 2704–2713. [doi:10.1109/CVPR.2018.00286](https://doi.org/10.1109/CVPR.2018.00286)
11. Wei, J., & Zou, K. (2019). EDA: Easy Data Augmentation Techniques for Boosting Performance on Text Classification Tasks. *Proceedings of EMNLP-IJCNLP 2019*, 6382–6388. [doi:10.18653/v1/D19-1670](https://doi.org/10.18653/v1/D19-1670)
12. Kapoor, S., & Narayanan, A. (2023). Leakage and the Reproducibility Crisis in Machine-Learning-Based Science. *Patterns*, 4(9), 100804. [doi:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804)
13. Gröndahl, T., Pajola, L., Juuti, M., Conti, M., & Asokan, N. (2018). All You Need is "Love": Evading Hate Speech Detection. [arXiv:1808.09115](https://arxiv.org/abs/1808.09115)
