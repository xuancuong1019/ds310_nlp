# 1. Diễn đạt chi tiết yêu cầu đề bài Lab 3 (DS310)

## 1.1. Bản chất bài toán: Extractive QA chuẩn SQuAD 2.0
Mục tiêu cốt lõi của bài lab là xây dựng hệ thống đọc hiểu đoạn văn tiếng Việt trên bộ dữ liệu **UIT-ViQuAD 2.0** và so sánh trực tiếp 2 trường phái: **Fine-tuning mô hình Transformer** (học có giám sát chuyên biệt) và **Prompting LLM** (khai thác mô hình ngôn ngữ lớn không cần huấn luyện lại).

Hai đặc điểm bắt buộc quyết định toàn bộ cách viết code:
- **Tính trích xuất (Extractive):** Đáp án không phải do mô hình tự bịa hay diễn giải lại theo văn phong riêng, mà phải là một **chuỗi con trích nguyên văn** nằm trong đoạn văn bản ngữ cảnh (`context`).
- **Chuẩn phiên bản 2.0 (Có câu hỏi không thể trả lời — Unanswerable):** UIT-ViQuAD 2.0 cố tình trộn thêm các câu hỏi không có thông tin hoặc thông tin mâu thuẫn với `context`. Khi gặp những câu này, mô hình phải nhận diện được và xuất ra **chuỗi rỗng `""`** thay vì đoán bừa một đoạn chữ nào đó.

## 1.2. Vai trò của 4 file dữ liệu & Luật chống rò rỉ (No Data Leakage)
Mỗi file JSON chỉ được phép dùng đúng một nhiệm vụ duy nhất:
- **`train.json`:** Dùng để huấn luyện 4 mô hình Transformer và trích ra vài ví dụ mẫu cố định (gồm cả câu có đáp án và không có đáp án) làm ví dụ minh họa cho kỹ thuật Few-shot prompting của LLM.
- **`dev.json`:** Dùng để đánh giá trong lúc huấn luyện, chọn checkpoint tốt nhất, thử nghiệm prompt và dò tìm ngưỡng quyết định câu không có đáp án (`null_score_diff_threshold`).
- **`Private_Test_ref.json`:** Tập đề thi cuối cùng (chứa `context`, `question` nhưng trường `answers` để trống). Toàn bộ 8 cấu hình mô hình sẽ chạy suy luận trên file này để sinh ra 8 file kết quả dự đoán.
- **`ground_truth_private_test.json`:** Bộ đáp án chấm thi. **Tuyệt đối không được đụng tới** trong lúc train, chỉnh siêu tham số, chỉnh threshold hay chọn mẫu Few-shot — chỉ mở ra đúng một lần duy nhất ở bước cuối cùng để chấm điểm EM và F1.

## 1.3. Hai hướng tiếp cận & 8 cấu hình thực nghiệm bắt buộc
Cần tạo đầy đủ kết quả trên tập `private_test` cho **8 cấu hình** sau (thiếu bất kỳ cấu hình nào sẽ vi phạm quy chế):

### Hướng 1 — Fine-tuning Transformer (4 mô hình bắt buộc theo đề)
- **`mBERT` (`bert-base-multilingual-cased`) & `XLM-R` (`xlm-roberta-base`):** Hai mô hình đa ngôn ngữ tiêu chuẩn.
- **`PhoBERT` (`vinai/phobert-base-v2`):** Mô hình chuyên biệt tiếng Việt. Do PhoBERT được tiền huấn luyện trên văn bản đã tách từ (ví dụ `sinh_viên`) và có giới hạn 256 token, cần xử lý tách từ bằng `VnCoreNLP`, giải quyết bộ tokenizer đặc thù, và **bắt buộc hậu xử lý bỏ dấu `_` khớp lại chữ gốc** trước khi chấm điểm (nếu giữ nguyên `sinh_viên` thì chấm với đáp án gốc `sinh viên` sẽ bị sai EM/F1).
- **`ViCLSR` (`huynhtin/ViCLSR`):** Mô hình tiếng Việt chuyên sâu theo yêu cầu giảng viên (cần kiểm tra kiến trúc & tokenizer trước khi cấu hình).
- **Cơ chế SQuAD 2.0 cho cả 4 mô hình:**
  - Khi fine-tune phải bật cờ hỗ trợ câu không có đáp án (`version_2_with_negative`).
  - Với mỗi câu hỏi, mô hình vừa tính điểm cho đoạn văn khả dĩ nhất, vừa tính điểm cho khả năng "không có đáp án" (`null_score`).
  - Tìm một ngưỡng chênh lệch (`null_score_diff_threshold`) tối ưu trên tập `dev`: câu nào có độ tự tin "không có đáp án" vượt ngưỡng này thì gán thành `""`, sau đó áp nguyên ngưỡng đó lên tập `private_test`.

### Hướng 2 — Prompting LLM (2 mô hình mở × 2 kỹ thuật = 4 cấu hình)
- **Hai mô hình mở (chạy gọn trên GPU T4 Colab):** `Qwen 2.5 7B Instruct` và `Llama 3.1 8B Instruct` (bản 4-bit).
- **Hai chế độ cho mỗi mô hình:**
  - **Zero-shot:** Chỉ đưa chỉ dẫn + ngữ cảnh + câu hỏi.
  - **Few-shot:** Đưa thêm các ví dụ mẫu lấy từ `train.json` để mô hình học cách trích xuất và học cách trả `""` khi không thấy thông tin.
- **Hai ràng buộc kỹ thuật bắt buộc:**
  - **Ép đầu ra trích xuất nghiêm ngặt:** Prompt phải khóa không cho LLM nói dài dòng kiểu *"Dựa theo đoạn văn, câu trả lời là..."* vì mọi chữ thừa đều kéo tụt điểm EM và F1.
  - **Cơ chế lưu tạm (Checkpoint/Resume):** Phải lưu từng câu trả lời ngay khi suy luận xong (ra file `.jsonl`) để nếu Colab bị ngắt kết nối giữa chừng thì chạy lại sẽ tiếp nối từ câu dang dở, không phải chạy lại từ đầu.

## 1.4. Cách chấm điểm & Sản phẩm nộp bài (Quy chế tránh 0 điểm)
- **Định dạng đầu ra thống nhất:** Toàn bộ 8 cấu hình phải xuất ra 8 file JSON cùng một dạng duy nhất:
  ```json
  {
    "question_id": "câu trả lời trích xuất hoặc chuỗi rỗng"
  }