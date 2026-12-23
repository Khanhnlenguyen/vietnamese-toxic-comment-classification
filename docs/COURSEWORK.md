<div align="center">

# Bản nộp môn học (phiên bản 1 và 2)

**Phân loại bình luận từ Google Play và YouTube thành 4 nhãn bằng các mô hình học sâu và Transformer**

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-FFD21E)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-T4%20GPU-F9AB00?logo=googlecolab&logoColor=white)

`clean` · `offensive` · `hate_speech` · `spam`

[Kết quả](#-kết-quả) · [Dữ liệu](#-dữ-liệu) · [Mô hình](#-mô-hình) · [Cách chạy](#-cách-chạy) · [Hạn chế](#%EF%B8%8F-hạn-chế) · [Báo cáo PDF](Nhom8_BaoCaoCuoiKy.pdf)

</div>

> Đây là tài liệu của bản đã nộp, giữ nguyên để đối chiếu. Phiên bản 3 (sửa rò rỉ dữ liệu, mô hình mới, web demo) ở [README chính](../README.md).
>
> Đồ án cuối kỳ môn **Học sâu (Deep Learning)**, Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp TP.HCM (IUH), tháng 5/2026.

---

## 📌 Tổng quan

Cho một bình luận tiếng Việt, hệ thống dự đoán một trong bốn nhãn:

| Nhãn | Ý nghĩa | Ví dụ |
|---|---|---|
| 🟢 `clean` | Bình luận bình thường, kể cả khi chê hoặc phàn nàn | "Giao diện đẹp nhưng hay bị lag, mong được cải thiện" |
| 🟠 `offensive` | Có từ tục, chửi thề hoặc xúc phạm một đối tượng cụ thể | "Thứ rác rưởi, xóa ngay" |
| 🔴 `hate_speech` | Kỳ thị, thù ghét một nhóm người (vùng miền, giới tính, dân tộc...) | "Dân miền X toàn lừa đảo" |
| ⚪ `spam` | Quảng cáo, tự quảng bá, lặp vô nghĩa | "Sub kênh mình nha mọi người" |

Khi một bình luận có nhiều yếu tố, nhãn được chọn theo thứ tự ưu tiên `hate_speech > offensive > spam > clean`. Định nghĩa đầy đủ và các trường hợp dễ nhầm nằm trong [Labeling Guideline](Labeling_Guideline.md).

**Điểm chính**

- Tự thu thập **58.561** bình luận, còn **42.826** sau khi lọc.
- Gán nhãn bằng **LLaMA 3.1 8B** theo guideline, đối chiếu với 2 người trên 500 mẫu.
- So sánh **7 mô hình**: Logistic Regression, SVM, LSTM, BiLSTM, TextCNN, PhoBERT, XLM-RoBERTa.
- Tốt nhất là **TextCNN**: F1-macro **0,6289**, chỉ huấn luyện khoảng 3,6 phút trên Tesla T4.

## 🔄 Quy trình

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/toxic-dataflow-dark.svg">
  <img src="images/toxic-dataflow.svg" alt="Từ 58.561 bình luận thô, qua lọc, gán nhãn và tiền xử lý còn 42.689, cân bằng về 4 nhãn, mỗi nhãn 7.500, rồi huấn luyện 7 mô hình" width="100%">
</picture>

## 🏆 Kết quả

Đánh giá trên tập test 3.000 bình luận (750 mẫu mỗi nhãn), xếp theo F1-macro:

| # | Mô hình | Nhóm | Accuracy | F1-macro | Precision | Recall | Thời gian huấn luyện |
|:-:|---|---|:-:|:-:|:-:|:-:|:-:|
| 🥇 | **TextCNN** | CNN | **0,6263** | **0,6289** | **0,6348** | **0,6263** | 214,8 giây |
| 🥈 | XLM-RoBERTa | Transformer đa ngữ | 0,6067 | 0,6063 | 0,6063 | 0,6067 | 51,8 phút |
| 🥉 | Logistic Regression † | TF-IDF | 0,6043 | 0,6036 | 0,6037 | 0,6043 | 24,2 giây |
| 4 | SVM † | TF-IDF | 0,5940 | 0,5937 | 0,5937 | 0,5940 | 3,7 giây |
| 5 | BiLSTM | RNN hai chiều | 0,5930 | 0,5916 | 0,5910 | 0,5930 | 21,1 phút |
| 6 | PhoBERT | Transformer tiếng Việt | 0,5907 | 0,5913 | 0,5937 | 0,5907 | 31,7 phút |
| 7 | LSTM | RNN | 0,5477 | 0,5476 | 0,5590 | 0,5477 | 478,3 giây |

<sub>† Logistic Regression và SVM chạy ở phiên bản 1 (`data/3_processed_data_v1`), các mô hình còn lại ở phiên bản 2. Hai tập test có chung 2.621 bình luận gốc nhưng khác cách tiền xử lý và khác 379 mẫu tăng cường, nên so sánh giữa hai nhóm chỉ mang tính tham khảo.</sub>

<p align="center"><img src="../results/so_sanh_model.png" alt="So sánh Accuracy và F1-macro của 5 mô hình học sâu" width="90%"></p>

### F1-score theo từng nhãn

| Mô hình | `clean` | `offensive` | `hate_speech` | `spam` |
|---|:-:|:-:|:-:|:-:|
| **TextCNN** | 0,58 | **0,55** | **0,83** | 0,55 |
| XLM-RoBERTa | **0,63** | 0,53 | 0,69 | **0,58** |
| BiLSTM | 0,58 | 0,49 | 0,76 | 0,54 |
| PhoBERT | 0,61 | 0,51 | 0,68 | 0,56 |
| LSTM | 0,59 | 0,44 | 0,64 | 0,53 |

- **TextCNN dẫn đầu** nhờ bắt tốt các cụm từ ngắn mang tính phân loại mạnh.
- **`offensive` khó nhất** với mọi mô hình học sâu, do ranh giới mờ với `clean` và `spam`.
- **`hate_speech` cao bất thường** một phần vì dữ liệu tăng cường. Hãy đọc phần [Hạn chế](#%EF%B8%8F-hạn-chế) trước khi trích dẫn con số này.

### Ma trận nhầm lẫn và đường Precision-Recall của TextCNN

<p align="center"><img src="../results/eval_TextCNN.png" alt="Ma trận nhầm lẫn và đường Precision-Recall của TextCNN" width="95%"></p>

<details>
<summary><b>Xem biểu đồ của các mô hình khác</b></summary>

| Mô hình | Đánh giá trên tập test | Quá trình huấn luyện |
|---|---|---|
| TextCNN | (hình ở trên) | ![](../results/history_TextCNN.png) |
| XLM-RoBERTa | ![](../results/eval_XLM-RoBERTa.png) | ![](../results/history_XLM-RoBERTa.png) |
| BiLSTM | ![](../results/eval_BiLSTM.png) | ![](../results/history_BiLSTM.png) |
| PhoBERT | ![](../results/eval_PhoBERT.png) | ![](../results/history_PhoBERT.png) |
| LSTM | ![](../results/eval_LSTM.png) | ![](../results/history_LSTM.png) |

Với PhoBERT và XLM-RoBERTa, đường "Train Acc" bằng 0 vì Hugging Face Trainer không ghi lại chỉ số này.

</details>

## 📊 Dữ liệu

| Nguồn | Thu thập | Sau khi lọc | Có nhãn hợp lệ |
|---|--:|--:|--:|
| Google Play | 43.649 | 30.354 | 30.281 |
| YouTube | 14.912 | 12.472 | 12.408 |
| **Tổng** | **58.561** | **42.826** | **42.689** |

**Ứng dụng:** Shopee, Duolingo, Grab, Facebook, LingoDeer, Zalo, ELSA Speak, YouTube, Cake, Memrise, ZaloPay.

Bước lọc bỏ bình luận trùng, không có ký tự tiếng Việt, ngắn hơn 3 từ hoặc dài hơn 300 từ. Có 137 bình luận bị loại vì LLM không trả về nhãn hợp lệ.

### Cân bằng nhãn

| Nhãn | Trước | Sau | Cách xử lý |
|---|--:|--:|---|
| `clean` | 22.831 (53,5%) | 7.500 | Undersampling |
| `offensive` | 8.479 (19,9%) | 7.500 | Undersampling |
| `spam` | 7.769 (18,2%) | 7.500 | Undersampling |
| `hate_speech` | 3.610 (8,5%) | 7.500 | Thêm 3.890 mẫu bằng EDA |

<p align="center"><img src="../data/3_processed_data/can_bang_du_lieu.png" alt="Phân bố nhãn trước và sau khi cân bằng" width="85%"></p>

Dữ liệu cân bằng được chia phân tầng thành train 24.000, validation 3.000 và test 3.000.

### Chất lượng nhãn

500 mẫu (125 mẫu mỗi nhãn) được hai thành viên gán lại độc lập:

| Cặp so sánh | Cohen's Kappa |
|---|:-:|
| Người 1 và Người 2 | 0,3352 |
| LLM và Người 1 | 0,5760 |
| LLM và Người 2 | 0,3280 |

Bất đồng chủ yếu nằm ở ranh giới `clean` và `offensive`. Sau bước này, nhóm bổ sung quy tắc "phàn nàn không có từ tục thì là `clean`" và dùng nhãn của LLM làm nhãn chuẩn.

## 🧠 Mô hình

| Mô hình | Cấu hình | Huấn luyện |
|---|---|---|
| LSTM | Embedding 256, hidden 512, 2 lớp, dropout 0,4 | 15 epoch, batch 64, AdamW, lr 5e-4 |
| BiLSTM | Như LSTM, đọc hai chiều | 15 epoch, batch 64, AdamW, lr 5e-4 |
| TextCNN | Embedding 256, 256 filter cho mỗi kích thước 2, 3, 4, 5, dropout 0,4 | 15 epoch, batch 64, AdamW, lr 5e-4 |
| PhoBERT | `vinai/phobert-base` | 10 epoch, batch 32, lr 1e-5, warmup 500 bước |
| XLM-RoBERTa | `xlm-roberta-base` | 10 epoch, batch 32, lr 1e-5, warmup 500 bước |
| Logistic Regression, SVM | TF-IDF unigram + bigram, tối đa 50.000 đặc trưng | `C=1.0`, `class_weight='balanced'` |

Độ dài chuỗi tối đa của các mô hình học sâu là 128 token. Trọng số tốt nhất được chọn theo F1-macro trên tập validation.

<sub>Cấu hình lấy từ notebook `Tuan4_v2.ipynb`, là lần chạy tạo ra kết quả ở trên. Báo cáo PDF ghi learning rate của PhoBERT là 2e-5; đó là cấu hình của phiên bản 1.</sub>

## 📁 Cấu trúc thư mục

```text
.
├── notebooks/
│   ├── Tuan1_Crawl_Data.ipynb        # Thu thập và lọc dữ liệu
│   ├── Tuan2_Gan_Nhan.ipynb          # Gán nhãn bằng LLM, tính Cohen's Kappa
│   ├── Tuan3_v2.ipynb                # Tiền xử lý, cân bằng, chia dữ liệu (bản cuối)
│   ├── Tuan4_v2.ipynb                # Huấn luyện 5 mô hình học sâu (bản cuối)
│   ├── Tuan3_Tien_Xu_Ly.ipynb        # Phiên bản 1
│   └── Tuan4_Train_Models.ipynb      # Phiên bản 1, có Logistic Regression và SVM
├── data/
│   ├── 1_raw_data/                   # Dữ liệu thô
│   ├── 2_labeled_data/               # Dữ liệu đã gán nhãn, 500 mẫu kiểm tra, Kappa
│   ├── 3_processed_data/             # Train / val / test bản cuối
│   └── 3_processed_data_v1/          # Train / val / test phiên bản 1
├── results/                          # Bảng so sánh và biểu đồ bản cuối
│   └── v1/                           # Kết quả phiên bản 1
├── docs/
│   ├── Labeling_Guideline.md
│   └── Nhom8_BaoCaoCuoiKy.pdf, .docx
└── requirements.txt
```

## 🚀 Cách chạy

Các notebook được viết cho **Google Colab** và đọc dữ liệu từ Google Drive.

1. Tải repo về (**Code → Download ZIP**) và giải nén.
2. Tạo thư mục `DeepLearning_CuoiKy` trong **My Drive**, rồi chép toàn bộ nội dung của `data/` vào đó.
3. Mở notebook bằng Colab, chọn **Runtime → Change runtime type → T4 GPU**.
4. Chạy phần bạn cần:

| Mục đích | Notebook | Cần có |
|---|---|---|
| Huấn luyện lại mô hình học sâu | `Tuan4_v2.ipynb` | `3_processed_data/` |
| Chạy lại Logistic Regression và SVM | `Tuan4_Train_Models.ipynb` | Đổi `PROC_DIR` thành `3_processed_data_v1` |
| Tạo lại tập train / val / test | `Tuan3_v2.ipynb` | `2_labeled_data/`, sửa `BASE_DIR` thành đường dẫn Drive của bạn |
| Gán nhãn lại từ đầu | `Tuan2_Gan_Nhan.ipynb` | Khóa OpenRouter trong Colab Secrets, tên `OPENROUTER_API_KEY` |
| Thu thập dữ liệu mới | `Tuan1_Crawl_Data.ipynb` | Kết quả sẽ khác vì bình luận thay đổi theo thời gian |

Muốn dùng riêng dữ liệu trên máy:

```python
import pandas as pd

train = pd.read_csv("data/3_processed_data/train.csv")
X, y = train["text_clean"].fillna(""), train["label"]
```

> Repo không kèm trọng số mô hình vì checkpoint vượt giới hạn 100 MB mỗi tệp của GitHub. TextCNN có thể huấn luyện lại trong vài phút.

## ⚠️ Hạn chế

- **Rò rỉ dữ liệu ở lớp `hate_speech`.** Mẫu EDA được sinh *trước* khi chia tập, nên biến thể của cùng một câu có thể nằm ở cả train và test. Khi đối chiếu, **570/750 (76%)** mẫu `hate_speech` trong tập test trùng từ 80% trở lên với một câu cùng nhãn trong tập train; ở ba nhãn còn lại, tỷ lệ này dưới 3%. Vì vậy F1 của `hate_speech` và F1-macro chung nhiều khả năng cao hơn thực tế. Cách khắc phục là chia tập trước, rồi chỉ tăng cường trên tập train.
- **Nhãn còn nhiễu.** Kappa giữa hai người chỉ đạt 0,3352, và nhãn huấn luyện do LLM gán.
- **Lỗi chuẩn hóa từ tục.** Phép thay chuỗi trong `Tuan3_v2.ipynb` không xét ranh giới từ, nên làm dính hoặc biến đổi sai một số từ bình thường ("lúc chụp" thành "lúcchụp"). Lỗi này ảnh hưởng **2.003/20.883 (9,6%)** bình luận gốc trong tập train.
- **Chưa vượt 0,7 F1-macro**, nên mô hình chưa phù hợp để kiểm duyệt tự động trong thực tế.
- **Phạm vi hẹp**: chỉ có Google Play và YouTube, mỗi bình luận chỉ một nhãn.

### Hướng phát triển

- Sửa bước chuẩn hóa, chia tập trước khi tăng cường, rồi đánh giá lại toàn bộ mô hình.
- Gán nhãn với ít nhất 3 người và biểu quyết.
- Thử back-translation hoặc paraphrasing thay cho EDA.
- Thử focal loss và các mô hình tiếng Việt mới hơn.
- Xây dựng demo hoặc API.

## 👥 Nhóm thực hiện

**Nhóm 8, lớp DHKHMT19A**

- Huỳnh Quốc Anh
- Trần Quang Hưng
- Nguyễn Lê Nguyên Khánh

**Giảng viên hướng dẫn:** TS. Đặng Thị Phúc

## 📚 Tài liệu tham khảo

- Nguyen et al. (2021), [Constructive and Toxic Speech Detection for Open-domain Social Media Comments in Vietnamese](https://arxiv.org/abs/2103.10069)
- Nguyen & Nguyen (2020), [PhoBERT: Pre-trained Language Models for Vietnamese](https://aclanthology.org/2020.findings-emnlp.92/)
- Conneau et al. (2020), [Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116)
- Kim (2014), [Convolutional Neural Networks for Sentence Classification](https://aclanthology.org/D14-1181/)
- Wei & Zou (2019), [EDA: Easy Data Augmentation Techniques](https://aclanthology.org/D19-1670/)

Danh sách đầy đủ nằm trong [báo cáo](Nhom8_BaoCaoCuoiKy.pdf).

---

<sub>**Lưu ý về nội dung:** dữ liệu chứa ngôn từ tục tĩu, xúc phạm và thù ghét do người dùng Internet viết, chỉ dùng cho học tập và nghiên cứu, không thể hiện quan điểm của nhóm.</sub>
