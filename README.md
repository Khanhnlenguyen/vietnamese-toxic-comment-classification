<div align="center">

# Chấm bình luận

**Phân loại bình luận độc hại tiếng Việt và che đúng cụm từ độc hại, chạy ngay trong trình duyệt**

[![CI](https://github.com/Khanhnlenguyen/vietnamese-toxic-comment-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/Khanhnlenguyen/vietnamese-toxic-comment-classification/actions/workflows/ci.yml)
[![Dùng thử](https://img.shields.io/badge/D%C3%B9ng%20th%E1%BB%AD-cham--binh--luan.netlify.app-3b2492)](https://cham-binh-luan.netlify.app)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Mô hình](https://img.shields.io/badge/M%C3%B4%20h%C3%ACnh%20web-2%2C7%20MB-cc1b36)

[Dùng thử](https://cham-binh-luan.netlify.app) · [Kết quả](#kết-quả) · [Cài đặt](#cài-đặt) · [Chạy lại thực nghiệm](#chạy-lại-thực-nghiệm) · [Model card](docs/MODEL_CARD.md) · [Data card](docs/DATA_CARD.md) · [Bản nộp môn học](docs/COURSEWORK.md)

<a href="https://cham-binh-luan.netlify.app">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/web-dark.png">
  <img src="docs/images/web-light.png" alt="Trang web chấm một bình luận: cho điểm văn minh, lời phê, gạch chân từ độc hại và xác suất bốn nhãn" width="88%">
</picture>
</a>

</div>

## Tổng quan

Hệ thống nhận một bình luận tiếng Việt kiểu mạng xã hội (viết tắt, teencode, không dấu, viết né) và trả về:

- **Nhãn của câu**: `clean`, `offensive`, `hate_speech` hoặc `spam`, kèm xác suất.
- **Vị trí từng cụm từ độc hại** và bản văn bản đã che.

Đồ án bắt đầu từ môn Học sâu tại IUH ([bản nộp tháng 5/2026](docs/COURSEWORK.md)). Phiên bản 3 rà soát lại bản đó, sửa hai lỗi ảnh hưởng tới kết quả, rồi xây tiếp thành một sản phẩm dùng được:

| | Bản nộp môn học | Phiên bản 3 |
|---|---|---|
| Chia tập | Tăng cường dữ liệu rồi mới chia, 76% câu `hate_speech` trong test gần trùng với train | Gộp trùng và chia trước, không còn cặp nào giống nhau từ 80% trở lên |
| Chuẩn hóa | Thay chuỗi, làm hỏng 9,5% bình luận ("lúc chụp" thành "lúcchụp") | Xét ranh giới từ, có test cho từng trường hợp |
| Dữ liệu học | 42.689 bình luận, nhãn LLM | Thêm 8.844 câu ViHOS do người gán và 4.537 câu chưa nhãn |
| Đánh giá | Một tập test, nhãn LLM | Bốn thước đo, ba trong số đó dùng nhãn người, có khoảng tin cậy |
| Đầu ra | Nhãn của câu | Nhãn của câu và cụm từ cần che |
| Triển khai | Notebook | Trang web, REST API, dòng lệnh, Docker, CI |

## Cách hoạt động

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/v3-pipeline-dark.svg">
  <img src="docs/images/v3-pipeline.svg" alt="Dữ liệu được chia tập trước; ViSoBERT học từ dữ liệu của nhóm và ViHOS, rồi dạy lại cho ViToxicCNN, mạng nhỏ chạy trên web, API và Python" width="100%">
</picture>

**Thầy** là ViSoBERT, mô hình ngôn ngữ huấn luyện sẵn trên mạng xã hội Việt Nam. ViHOS chỉ cho biết câu có độc hại hay không, nên phần này được học bằng tổng xác suất `offensive + hate_speech` (partial-label learning), song song với việc học vị trí cụm từ.

**Trò** là ViToxicCNN, mạng tích chập 2,6 triệu tham số. Mỗi từ được biểu diễn bằng embedding của nó cộng với các n-gram ký tự, nên từ viết sai vẫn đọc được. Thầy đọc câu có dấu còn trò đọc câu không dấu, nhờ vậy trò hiểu cả "app nhu cc".

**Một tệp trọng số, hai bộ suy luận.** Trọng số int8 dùng chung cho Python (NumPy) và JavaScript, luật tiền xử lý cũng nằm trong tệp đó. Test kiểm tra hai bên cho cùng token, cùng xác suất và cùng văn bản đã che.

## Kết quả

### Điểm thật thấp hơn điểm đã nộp

Cùng mô hình, cùng cách tiền xử lý, chỉ đổi thứ tự chia tập và tăng cường dữ liệu:

<p align="center"><img src="reports/figures/leakage_impact.png" alt="F1 giảm khi chia tập đúng cách: SVM từ 0,60 xuống 0,46, riêng nhãn thù ghét từ 0,76 xuống 0,37" width="82%"></p>

### So sánh mô hình

<p align="center"><img src="reports/figures/model_comparison.png" alt="So sánh năm mô hình trên bốn thước đo" width="100%"></p>

| Mô hình | Tham số | Test nhóm, F1-macro | 500 mẫu người gán, Kappa | ViHOS, F1 / AUROC | ViCTSD, AUROC | Tìm cụm từ, F1 |
|---|--:|:-:|:-:|:-:|:-:|:-:|
| Danh sách từ cấm | 0 | 0,143 | 0,085 | 0,613 / 0,652 | 0,510 | 0,144 |
| TF-IDF + Logistic Regression | | **0,538** | **0,285** | 0,716 / 0,814 | 0,631 | |
| ViToxicCNN, học nhãn gốc | 2,6 triệu | 0,481 | 0,253 | 0,877 / 0,947 | 0,682 | 0,634 |
| **ViToxicCNN chưng cất (bản web)** | 2,6 triệu | 0,513 | 0,281 | **0,888** / **0,957** | 0,680 | 0,615 |
| ViSoBERT tinh chỉnh | 98,2 triệu | 0,522 | 0,271 | 0,882 / **0,957** | **0,705** | **0,669** |

- **Mô hình web ngang ViSoBERT với khoảng 1/38 số tham số.** Chênh lệch giữa hai mô hình nằm trong khoảng tin cậy ở ba thước đo đầu; ViSoBERT nhỉnh hơn ở ViCTSD và ở việc tìm cụm từ.
- **Trên nhãn LLM, mô hình tuyến tính vẫn cao nhất.** Nó chỉ học nhãn LLM, còn các mạng phải dung hòa với nhãn người của ViHOS. Khi chấm bằng nhãn người trên ViHOS, thứ tự đảo ngược rõ rệt. Lưu ý mô hình tuyến tính không được học ViHOS.
- **Chưng cất có ích**: cùng kiến trúc, F1 trên test tăng từ 0,481 lên 0,513.
- **Che từ ưu tiên chính xác**: 83% token bị che là đúng, đổi lại chỉ tìm được 49% số token được đánh dấu.

F1-macro ở cột đầu tính trên phân bố tự nhiên với trọng số để mỗi nhãn đóng góp ngang nhau, nên so được với tập test cân bằng của môn học. Số liệu đầy đủ, gồm khoảng tin cậy và ma trận nhầm lẫn, ở [`reports/metrics/results.json`](reports/metrics/results.json).

### Nhãn là giới hạn lớn nhất

<p align="center"><img src="reports/figures/confusion.png" alt="Trong 125 câu LLM gán thù ghét, hai người gán lại chỉ đồng ý 22% và 2%" width="92%"></p>

Trong 125 câu LLM gán `hate_speech`, hai thành viên chỉ đồng ý lần lượt 28 và 3 câu; hai người cũng chỉ đồng thuận với nhau ở mức Kappa 0,34. Từ tiêu biểu của nhãn `offensive` là "hủy đơn", "đặt xe", "tài xế": LLM đã xem nhiều lời phàn nàn là xúc phạm. Muốn tiến xa hơn, việc cần làm trước tiên là gán nhãn lại.

## Cài đặt

```bash
git clone https://github.com/Khanhnlenguyen/vietnamese-toxic-comment-classification.git
cd vietnamese-toxic-comment-classification
pip install -e ".[api]"
```

**Python** (chỉ cần NumPy và `regex`):

```python
from vitoxic import ToxicClassifier

clf = ToxicClassifier.load()
r = clf.predict("App này ngu vl, bug hoài mà không chịu sửa")

r.label                       # 'offensive'
r.probabilities["offensive"]  # 0.80
r.masked                      # 'App này n** v*, bug hoài mà không chịu sửa'
```

**Dòng lệnh**

```bash
vitoxic "Đ.m làm ăn kiểu gì v.c.l"
vitoxic --file binh_luan.txt --json > ket_qua.jsonl
```

**REST API và trang web**

```bash
uvicorn api.main:app            # web ở http://localhost:8000, tài liệu API ở /docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{"text": "đồ ngu"}'
```

**Docker**

```bash
docker build -t vitoxic . && docker run -p 8000:8000 vitoxic
```

## Chạy lại thực nghiệm

```bash
pip install -e ".[api,dev,train]"
make train    # chia tập, đo rò rỉ, huấn luyện, đánh giá, dựng số liệu cho web
make test
```

Toàn bộ mất khoảng 2 giờ trên CPU 2 nhân có AMX, nhanh hơn nhiều nếu có GPU. ViHOS, ViCTSD và ViSoBERT được tải từ Hugging Face khi chạy, không đi kèm repo.

| Bước | Script | Kết quả |
|---|---|---|
| Chia tập | `scripts/make_splits.py` | `data/4_leakfree_v3/splits.csv` |
| Đo rò rỉ | `scripts/audit_leakage.py` | `reports/metrics/audit.json` |
| Huấn luyện thầy | `scripts/train_teacher.py` | `models/teacher/model.pt` |
| Chưng cất | `scripts/train_student.py` | `models/teacher/student.pt` |
| Đánh giá, xuất mô hình | `scripts/evaluate_all.py` | `reports/metrics/results.json`, `web/model/` |
| Số liệu và hình | `scripts/build_site_data.py`, `scripts/make_figures.py` | `web/data/site.json`, `reports/figures/` |

## Cấu trúc thư mục

```text
├── src/vitoxic/        Thư viện: tiền xử lý, chia dữ liệu, mô hình, đánh giá, suy luận
├── scripts/            Các bước thực nghiệm, chạy được độc lập
├── web/                Trang web tĩnh, mô hình int8 và bộ suy luận JavaScript
├── api/                REST API (FastAPI)
├── tests/              35 test, gồm kiểm tra Python và JavaScript khớp nhau
├── reports/            Số liệu và hình của phiên bản 3
├── data/               Dữ liệu thô, đã gán nhãn, các cách chia tập
├── notebooks/, results/  Notebook và kết quả của bản nộp môn học
└── docs/               Model card, data card, guideline gán nhãn, báo cáo
```

## Giới hạn

- Nhãn `hate_speech` kém tin cậy nhất. Không dùng để kết luận về một người hay tự động xử phạt.
- Hiệu năng giảm rõ ở văn phong khác: trên bình luận báo điện tử (ViCTSD), AUROC chỉ còn 0,68.
- Khó nhận ra mỉa mai và lời xúc phạm không dùng từ tục.
- 500 mẫu người gán chỉ có hai người, nên thước đo này có khoảng tin cậy rộng.
- Dữ liệu chứa ngôn từ tục tĩu và thù ghét do người dùng Internet viết, chỉ dùng cho học tập và nghiên cứu.

## Nhóm thực hiện

Nhóm 8, lớp DHKHMT19A, Khoa Công nghệ Thông tin, Trường Đại học Công nghiệp TP.HCM: **Huỳnh Quốc Anh**, **Trần Quang Hưng**, **Nguyễn Lê Nguyên Khánh**. Giảng viên hướng dẫn: TS. Đặng Thị Phúc.

## Tài liệu tham khảo

- Hoang và cộng sự (2023), [ViHOS: Hate Speech Spans Detection for Vietnamese](https://aclanthology.org/2023.eacl-main.47/)
- Nguyen và cộng sự (2023), [ViSoBERT: A Pre-Trained Language Model for Vietnamese Social Media Text Processing](https://aclanthology.org/2023.emnlp-main.315/)
- Nguyen và cộng sự (2021), [Constructive and Toxic Speech Detection for Open-domain Social Media Comments in Vietnamese](https://arxiv.org/abs/2103.10069)
- Wei và Zou (2019), [EDA: Easy Data Augmentation Techniques](https://aclanthology.org/D19-1670/)

Tài liệu của các mô hình dùng ở môn học nằm trong [bản nộp](docs/COURSEWORK.md#-tài-liệu-tham-khảo).
