# DS310 - Lab 3: Extractive Question Answering trên UIT-ViQuAD 2.0

Dự án xây dựng, huấn luyện và so sánh toàn diện **2 hướng tiếp cận** (**8 cấu hình mô hình**) cho bài toán **Hỏi–Đáp Trích xuất tiếng Việt (Extractive Question Answering)** có hỗ trợ câu hỏi không thể trả lời (**SQuAD 2.0**) trên bộ dữ liệu **UIT-ViQuAD 2.0**:

1. **Fine-tuning Pre-trained Transformers (4 mô hình):**
   - `mbert`: `bert-base-multilingual-cased`
   - `xlmr`: `xlm-roberta-base`
   - `phobert`: `vinai/phobert-base-v2` (tách từ `VnCoreNLP` + slow-tokenizer offset adapter 256/64 + hậu xử lý bỏ `_` khớp lại nguyên văn)
   - `viclsr`: `huynhtin/ViCLSR` (backbone XLM-RoBERTa-Large, tối ưu VRAM cho GPU T4 15 GB với `bs=4`, `grad_accum=4`, `gradient_checkpointing=True`, `use_safetensors=False`)
2. **Prompting Open-Source LLMs 4-bit NF4 (2 mô hình × Zero-shot & Few-shot):**
   - `qwen25`: `Qwen/Qwen2.5-7B-Instruct` (Zero-shot & 6-shot)
   - `llama31`: `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` (Zero-shot & 6-shot)

---

## 1. Cấu trúc thư mục

```text
ds310_nlp/
├── configs/
│   ├── models.yaml                      # Cấu hình tập trung cho 4 Transformer & 2 LLM (T4 fp16)
│   └── few_shot_examples.json           # 6 ví dụ cố định (3 HasAns + 3 NoAns) trích từ train.json
├── data/                                # Không đưa lên GitHub Public; lưu bền vững trên Google Drive
│   ├── raw/
│   │   ├── train/train.json             # 22,765 mẫu (32.41% không có đáp án)
│   │   ├── dev/dev.json                 # 5,692 mẫu (32.33% không có đáp án)
│   │   └── test/
│   │       ├── Private_Test_ref.json    # 7,301 mẫu đầu vào suy luận Private Test
│   │       └── ground_truth_private_test.json  # 3,712 QA (chỉ dùng duy nhất ở Notebook 04)
│   └── processed/                       # Bản đã tách từ VnCoreNLP cho PhoBERT (sinh từ Notebook 01)
├── notebooks/
│   ├── 01_eda_and_preprocessing.ipynb   # EDA, kiểm tra tokenizer, trích few-shot & tách từ VnCoreNLP
│   ├── 02_finetune_transformers.ipynb   # Smoke-test, full fine-tuning, threshold tuning & suy luận 4 Transformer
│   ├── 03_prompting_llms.ipynb          # Test 20 mẫu dev & batched inference 4-bit cho 2 LLM (7,301 mẫu)
│   └── 04_evaluation_and_analysis.ipynb # Chấm EM/F1 thống nhất 8 file dự đoán, 6 biểu đồ & phân tích lỗi
├── outputs/
│   ├── checkpoints/                     # Best checkpoints (trên Google Drive)
│   ├── llm_cache/                       # JSONL checkpoint theo từng batch hỗ trợ auto-resume
│   ├── metrics/                         # Bảng tổng hợp dev, private test, error taxonomy, bootstrap test
│   ├── predictions/
│   │   ├── dev/                         # Dự đoán & null_odds trên tập dev
│   │   └── private_test/                # 8 file dự đoán chính thức nộp bài (mỗi file đủ 7,301 ID)
│   └── report/                          # Biểu đồ PNG, ví dụ lỗi định tính CSV & báo cáo tóm tắt MD
├── scripts/
│   └── sync_to_drive.py                 # Đồng bộ mã nguồn sạch sang Google Drive & kiểm tra nộp bài
├── src/
│   ├── config.py                        # Quản lý đường dẫn Local/Colab Drive & đọc models.yaml
│   ├── data_utils.py                    # Nạp JSON/HF Datasets, sửa lệch answer_start & căn chỉnh VnCoreNLP
│   ├── evaluate_v2.py                   # Bộ chấm điểm SQuAD 2.0 tiếng Việt (phẳng/lồng, threshold sweep)
│   ├── phobert_utils.py                 # Slow-tokenizer offset adapter & sliding window 256/64 cho PhoBERT
│   ├── postprocess.py                   # Bỏ dấu `_` và khôi phục chuỗi nguyên văn từ raw_context
│   ├── utils_qa.py                      # Hậu xử lý logits SQuAD 2.0 (predictions, nbest, null_odds)
│   ├── trainer_qa.py                    # QuestionAnsweringTrainer kế thừa transformers.Trainer
│   ├── threshold_tuning.py              # Tối ưu null_score_diff_threshold trên dev & áp dụng cho private_test
│   ├── run_qa.py                        # Pipeline CLI/Python hợp nhất cho 4 mô hình Fine-tuning
│   ├── llm_prompts.py                   # Strict Extractive Output prompts & parser JSON chịu lỗi
│   └── llm_runner.py                    # Batched 4-bit LLM inference (bs=8, left-padding) & JSONL resume
├── .env.example
├── .gitignore
└── requirements.txt
```

---

## 2. Quy trình thực nghiệm trên Google Colab Pro (GPU T4 — 15 GB VRAM)

### Bước 0: Chuẩn bị môi trường
1. Đặt dữ liệu gốc vào `/content/drive/MyDrive/ds310_nlp_lab03/data/raw/` (gồm `train/train.json`, `dev/dev.json`, `test/Private_Test_ref.json`, `test/ground_truth_private_test.json`).
2. Clone repository này trên Colab (hoặc mở notebook trực tiếp từ Drive):
   ```bash
   git clone <repo_url> /content/ds310_nlp
   cd /content/ds310_nlp
   ```
3. (Khuyên dùng) Lưu `HF_TOKEN` trong **Colab Secrets** (không commit `.env` lên GitHub hay Drive).

### Bước 1: EDA & Tách từ VnCoreNLP cho PhoBERT
- Mở và chạy toàn bộ [notebooks/01_eda_and_preprocessing.ipynb](notebooks/01_eda_and_preprocessing.ipynb) trên Colab (có sẵn Java/JDK).
- Đầu ra quan trọng: `data/processed/{train,dev,private_test}_segmented.json` và `configs/few_shot_examples.json`.

### Bước 2: Fine-tuning & Suy luận 4 mô hình Transformer
- Mở và chạy [notebooks/02_finetune_transformers.ipynb](notebooks/02_finetune_transformers.ipynb):
  - Chạy **Smoke-test** xác nhận tokenizer & VRAM T4 (`fp16=True`, `bf16=False`).
  - Chạy tuần tự 4 cell độc lập cho `mbert`, `xlmr`, `phobert`, `viclsr` (có tự động resume từ `best_model` nếu Colab ngắt kết nối).
- Hoặc chạy qua CLI:
  ```bash
  python -m src.run_qa --model mbert --drive-root /content/drive/MyDrive/ds310_nlp_lab03
  python -m src.run_qa --model xlmr --drive-root /content/drive/MyDrive/ds310_nlp_lab03
  python -m src.run_qa --model phobert --drive-root /content/drive/MyDrive/ds310_nlp_lab03
  python -m src.run_qa --model viclsr --drive-root /content/drive/MyDrive/ds310_nlp_lab03
  ```

### Bước 3: Prompting 2 LLM mở 4-bit (Zero-shot & Few-shot)
- Mở và chạy [notebooks/03_prompting_llms.ipynb](notebooks/03_prompting_llms.ipynb):
  - Kiểm thử trước trên **20 mẫu `dev` cân bằng** (10 HasAns + 10 NoAns).
  - Chạy full 7,301 mẫu cho `qwen25` (Zero-shot & Few-shot) → giải phóng VRAM → chạy `llama31` (Zero-shot & Few-shot) với `batch_size=8`, `padding_side="left"` và lưu JSONL checkpoint theo từng batch để tự động resume.
- Hoặc chạy qua CLI:
  ```bash
  python -m src.llm_runner --model qwen25 --modes zeroshot fewshot --split private_test --batch-size 8 --drive-root /content/drive/MyDrive/ds310_nlp_lab03
  python -m src.llm_runner --model llama31 --modes zeroshot fewshot --split private_test --batch-size 8 --drive-root /content/drive/MyDrive/ds310_nlp_lab03
  ```

### Bước 4: Đánh giá thống nhất & Phân tích lỗi
- Mở và chạy [notebooks/04_evaluation_and_analysis.ipynb](notebooks/04_evaluation_and_analysis.ipynb) (file duy nhất đọc `ground_truth_private_test.json`).
- Xuất đầy đủ bảng EM/F1 (`CSV`, `JSON`, `XLSX`, `Markdown`), 6 biểu đồ phân tích, bảng phân loại lỗi, kiểm định Paired Bootstrap và các trường hợp lỗi định tính vào `outputs/metrics/` và `outputs/report/`.

### Bước 5: Đồng bộ mã nguồn sạch sang Google Drive nộp bài
```bash
python scripts/sync_to_drive.py \
  --source /content/ds310_nlp \
  --dest /content/drive/MyDrive/ds310_nlp_lab03
```

---

## 3. Danh mục 8 file dự đoán chính thức (`outputs/predictions/private_test/`)

Mỗi file có định dạng JSON `{ "question_id": "predicted_answer" }` phủ đủ **7,301 ID** của `Private_Test_ref.json`:
1. `mbert_pred.json`
2. `xlmr_pred.json`
3. `phobert_pred.json`
4. `viclsr_pred.json`
5. `qwen25_zeroshot_pred.json`
6. `qwen25_fewshot_pred.json`
7. `llama31_zeroshot_pred.json`
8. `llama31_fewshot_pred.json`
