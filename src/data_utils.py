"""Tiện ích nạp, kiểm tra, thống kê và tiền xử lý dữ liệu UIT-ViQuAD 2.0.

Quy tắc chống rò rỉ dữ liệu:
- Chỉ thao tác trên train.json, dev.json, Private_Test_ref.json và các file
  đã tách từ trong data/processed/.
- Tuyệt đối không đọc hay tham chiếu file nhãn private test.
"""

from __future__ import annotations

import difflib
import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REQUIRED_FLAT_KEYS = ("id", "context", "question", "answers", "title")


def load_flat_qa_json(path: str | Path) -> List[Dict[str, Any]]:
    """Đọc file JSON cấu trúc phẳng `{"version": ..., "data": [...]}`."""
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and "data" in payload:
        records = payload["data"]
    elif isinstance(payload, list):
        records = payload
    else:
        raise ValueError(f"Không nhận diện được định dạng JSON phẳng tại {file_path}")

    if not isinstance(records, list):
        raise ValueError(f"Trường 'data' phải là list tại {file_path}")

    return records


def save_flat_qa_json(
    records: Sequence[Dict[str, Any]],
    path: str | Path,
    version: str = "UIT-ViQuAD2.0",
) -> Path:
    """Lưu danh sách bản ghi QA dạng phẳng theo chuẩn của bộ dữ liệu."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"version": version, "data": list(records)}
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def save_predictions_json(predictions: Dict[str, str], path: str | Path) -> Path:
    """Lưu file dự đoán JSON dạng `{question_id: predicted_answer}`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clean_preds = {str(k): "" if v is None else str(v) for k, v in predictions.items()}
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(clean_preds, f, ensure_ascii=False, indent=2)
    return out_path


def load_hf_qa_dataset(
    train_path: Optional[str | Path] = None,
    dev_path: Optional[str | Path] = None,
    test_path: Optional[str | Path] = None,
):
    """Nạp dữ liệu UIT-ViQuAD 2.0 bằng HuggingFace `datasets` (field='data').

    Sử dụng `Features` tường minh cho cột `answers` để tránh lỗi suy luận kiểu
    khi `Private_Test_ref.json` có toàn bộ `answers.text` và `answers.answer_start` rỗng.
    """
    from datasets import Features, Sequence as HFSequence, Value, load_dataset

    data_files: Dict[str, str] = {}
    if train_path is not None:
        data_files["train"] = str(train_path)
    if dev_path is not None:
        data_files["validation"] = str(dev_path)
    if test_path is not None:
        data_files["test"] = str(test_path)

    if not data_files:
        raise ValueError("Cần truyền ít nhất một đường dẫn (train_path, dev_path hoặc test_path).")

    features = Features(
        {
            "id": Value("string"),
            "title": Value("string"),
            "context": Value("string"),
            "question": Value("string"),
            "answers": {
                "text": HFSequence(Value("string")),
                "answer_start": HFSequence(Value("int64")),
            },
        }
    )

    return load_dataset("json", data_files=data_files, field="data", features=features)


def is_answerable(record: Dict[str, Any]) -> bool:
    """Kiểm tra một mẫu dạng phẳng có đáp án không."""
    answers = record.get("answers", {})
    texts = answers.get("text", []) if isinstance(answers, dict) else []
    return len(texts) > 0 and any(str(t).strip() != "" for t in texts)


def validate_qa_records(
    records: Sequence[Dict[str, Any]],
    split_name: str = "split",
    check_span_alignment: bool = True,
) -> Dict[str, Any]:
    """Kiểm tra tính hợp lệ schema, trùng lặp ID và độ khớp `answer_start`."""
    seen_ids = set()
    duplicate_ids = 0
    missing_keys_count = 0
    empty_context = 0
    empty_question = 0
    span_total = 0
    span_exact_match = 0
    span_mismatch_examples: List[str] = []

    for rec in records:
        if any(k not in rec for k in REQUIRED_FLAT_KEYS):
            missing_keys_count += 1
            continue

        qid = str(rec["id"])
        if qid in seen_ids:
            duplicate_ids += 1
        seen_ids.add(qid)

        context = rec["context"] or ""
        question = rec["question"] or ""
        if not context.strip():
            empty_context += 1
        if not question.strip():
            empty_question += 1

        if check_span_alignment:
            answers = rec.get("answers", {})
            texts = answers.get("text", []) if isinstance(answers, dict) else []
            starts = answers.get("answer_start", []) if isinstance(answers, dict) else []
            for text, start in zip(texts, starts):
                span_total += 1
                if context[start : start + len(text)] == text:
                    span_exact_match += 1
                elif len(span_mismatch_examples) < 5:
                    span_mismatch_examples.append(qid)

    return {
        "split": split_name,
        "total_records": len(records),
        "unique_ids": len(seen_ids),
        "duplicate_ids": duplicate_ids,
        "missing_keys_count": missing_keys_count,
        "empty_context": empty_context,
        "empty_question": empty_question,
        "span_total": span_total,
        "span_exact_match": span_exact_match,
        "span_mismatch_count": span_total - span_exact_match,
        "span_mismatch_sample_ids": span_mismatch_examples,
    }


def _length_summary(values: Sequence[int]) -> Dict[str, float]:
    if not values:
        return {"min": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "p99": 0.0, "max": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": int(arr.min()),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.median(arr)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": int(arr.max()),
    }


def compute_split_stats(records: Sequence[Dict[str, Any]], split_name: str) -> Dict[str, Any]:
    """Tính thống kê EDA chi tiết cho một split (train / dev / private_test_ref)."""
    total = len(records)
    ans_count = sum(1 for r in records if is_answerable(r))
    unans_count = total - ans_count

    ctx_word_lens = [len((r.get("context") or "").split()) for r in records]
    ctx_char_lens = [len(r.get("context") or "") for r in records]
    q_word_lens = [len((r.get("question") or "").split()) for r in records]
    ans_word_lens = [
        len(str(t).split())
        for r in records
        for t in (r.get("answers", {}).get("text", []) if isinstance(r.get("answers"), dict) else [])
        if str(t).strip()
    ]

    unique_titles = len({r.get("title", "") for r in records})
    unique_contexts = len({r.get("context", "") for r in records})

    return {
        "split": split_name,
        "num_examples": total,
        "num_answerable": ans_count,
        "num_unanswerable": unans_count,
        "unanswerable_pct": round(100.0 * unans_count / total, 2) if total else 0.0,
        "unique_titles": unique_titles,
        "unique_contexts": unique_contexts,
        "context_words": _length_summary(ctx_word_lens),
        "context_chars": _length_summary(ctx_char_lens),
        "question_words": _length_summary(q_word_lens),
        "answer_words": _length_summary(ans_word_lens),
    }


def select_few_shot_examples(
    train_records: Sequence[Dict[str, Any]],
    num_answerable: int = 3,
    num_unanswerable: int = 3,
    max_context_words: int = 160,
    min_context_words: int = 45,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Trích cố định 4–6 ví dụ đại diện từ `train.json` cho Few-shot LLM prompting.

    Tiêu chí chọn:
    - Cân bằng câu trả lời được và câu không trả lời được (`answer = ""`).
    - Độ dài context vừa phải để tổng prompt không vượt giới hạn token khi suy luận.
    - Mỗi ví dụ đến từ một `title` và `context` khác nhau để tăng đa dạng miền.
    - Với câu trả lời được: đảm bảo đáp án xuất hiện nguyên văn trong `context`.
    """
    rng = random.Random(seed)

    answerable_pool: List[Dict[str, Any]] = []
    unanswerable_pool: List[Dict[str, Any]] = []

    for rec in train_records:
        ctx = (rec.get("context") or "").strip()
        q = (rec.get("question") or "").strip()
        ctx_words = len(ctx.split())
        if not (min_context_words <= ctx_words <= max_context_words) or not q:
            continue

        if is_answerable(rec):
            text = str(rec["answers"]["text"][0]).strip()
            start = int(rec["answers"]["answer_start"][0])
            ans_words = len(text.split())
            if 1 <= ans_words <= 15 and ctx[start : start + len(text)] == text:
                answerable_pool.append(rec)
        else:
            unanswerable_pool.append(rec)

    rng.shuffle(answerable_pool)
    rng.shuffle(unanswerable_pool)

    used_titles = set()
    selected_ans: List[Dict[str, Any]] = []
    for rec in answerable_pool:
        title = rec.get("title", "")
        if title in used_titles:
            continue
        used_titles.add(title)
        selected_ans.append(
            {
                "id": rec["id"],
                "title": title,
                "context": rec["context"].strip(),
                "question": rec["question"].strip(),
                "answer": str(rec["answers"]["text"][0]).strip(),
                "is_impossible": False,
            }
        )
        if len(selected_ans) >= num_answerable:
            break

    selected_unans: List[Dict[str, Any]] = []
    for rec in unanswerable_pool:
        title = rec.get("title", "")
        if title in used_titles:
            continue
        used_titles.add(title)
        selected_unans.append(
            {
                "id": rec["id"],
                "title": title,
                "context": rec["context"].strip(),
                "question": rec["question"].strip(),
                "answer": "",
                "is_impossible": True,
            }
        )
        if len(selected_unans) >= num_unanswerable:
            break

    # Xen kẽ câu trả lời được và không trả lời được để LLM học rõ cả 2 trường hợp
    interleaved: List[Dict[str, Any]] = []
    for i in range(max(len(selected_ans), len(selected_unans))):
        if i < len(selected_ans):
            interleaved.append(selected_ans[i])
        if i < len(selected_unans):
            interleaved.append(selected_unans[i])

    return interleaved


def save_few_shot_examples(
    examples: Sequence[Dict[str, Any]],
    path: str | Path,
) -> Path:
    """Lưu danh sách ví dụ few-shot vào `configs/few_shot_examples.json`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "source": "data/raw/train/train.json",
        "num_examples": len(examples),
        "examples": list(examples),
    }
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def load_few_shot_examples(path: str | Path) -> List[Dict[str, Any]]:
    """Đọc danh sách ví dụ few-shot cố định từ `configs/few_shot_examples.json`."""
    with Path(path).open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict) and "examples" in payload:
        return payload["examples"]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Định dạng few_shot_examples.json không hợp lệ tại {path}")


def _extract_non_space_stream(text: str, treat_underscore_as_space: bool) -> Tuple[str, List[int]]:
    """Tách chuỗi ký tự không phải khoảng trắng (và tùy chọn bỏ `_`) kèm chỉ số gốc."""
    chars: List[str] = []
    indices: List[int] = []
    for idx, ch in enumerate(text):
        if ch.isspace():
            continue
        if treat_underscore_as_space and ch == "_":
            continue
        chars.append(ch)
        indices.append(idx)
    return "".join(chars), indices


def repair_answer_start_offset(
    context: str,
    answer_text: str,
    reported_start: int,
) -> int:
    """Sửa lỗi lệch `answer_start` (off-by-1/2 trong UIT-ViQuAD 2.0) bằng vị trí khớp gần nhất."""
    if not answer_text:
        return reported_start
    if 0 <= reported_start and context[reported_start : reported_start + len(answer_text)] == answer_text:
        return reported_start

    positions: List[int] = []
    idx = context.find(answer_text)
    while idx != -1:
        positions.append(idx)
        idx = context.find(answer_text, idx + 1)

    if positions:
        return min(positions, key=lambda p: abs(p - reported_start))
    return reported_start


def repair_qa_records_offsets(records: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Trả về bản sao danh sách QA đã sửa toàn bộ `answer_start` bị lệch nhỏ trong `context`."""
    repaired_records: List[Dict[str, Any]] = []
    fixed_count = 0

    for rec in records:
        ctx = rec.get("context", "")
        answers = rec.get("answers", {})
        texts = list(answers.get("text", [])) if isinstance(answers, dict) else []
        starts = list(answers.get("answer_start", [])) if isinstance(answers, dict) else []

        new_starts: List[int] = []
        for txt, st in zip(texts, starts):
            fixed_st = repair_answer_start_offset(ctx, str(txt), int(st))
            if fixed_st != int(st):
                fixed_count += 1
            new_starts.append(fixed_st)

        new_rec = dict(rec)
        new_rec["answers"] = {"answer_start": new_starts, "text": texts}
        repaired_records.append(new_rec)

    return repaired_records, fixed_count


def align_segmented_answer_span(
    raw_context: str,
    segmented_context: str,
    raw_answer_text: str,
    raw_answer_start: int,
) -> Tuple[str, int]:
    """Ánh xạ span đáp án từ `raw_context` sang `segmented_context` (sau VnCoreNLP).

    VnCoreNLP nối từ ghép bằng `_` và có thể chèn khoảng trắng quanh dấu câu.
    Hàm này tự động sửa lỗi lệch `raw_answer_start` (nếu có) trước khi so khớp dòng
    ký tự không khoảng trắng giữa bản gốc và bản đã tách từ để tìm chính xác
    `(segmented_answer_text, segmented_answer_start)`.
    """
    if not raw_answer_text:
        return "", -1

    raw_answer_start = repair_answer_start_offset(raw_context, raw_answer_text, raw_answer_start)
    raw_end = raw_answer_start + len(raw_answer_text)
    raw_stream, raw_indices = _extract_non_space_stream(raw_context, treat_underscore_as_space=True)
    seg_stream, seg_indices = _extract_non_space_stream(
        segmented_context, treat_underscore_as_space=True
    )

    # Tìm vị trí bắt đầu & kết thúc trong raw_stream tương ứng [raw_answer_start, raw_end)
    stream_start: Optional[int] = None
    stream_end: Optional[int] = None
    for s_idx, orig_idx in enumerate(raw_indices):
        if orig_idx >= raw_answer_start and stream_start is None:
            stream_start = s_idx
        if orig_idx < raw_end:
            stream_end = s_idx

    if stream_start is None or stream_end is None or stream_end < stream_start:
        return raw_answer_text, -1

    if raw_stream == seg_stream:
        seg_char_start = seg_indices[stream_start]
        seg_char_end = seg_indices[stream_end] + 1
        return segmented_context[seg_char_start:seg_char_end], seg_char_start

    # Trường hợp VnCoreNLP thay đổi/chuẩn hóa một vài ký tự: dùng SequenceMatcher trên chuỗi hạ cấp
    matcher = difflib.SequenceMatcher(None, raw_stream.lower(), seg_stream.lower(), autojunk=False)
    raw_to_seg: Dict[int, int] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            raw_to_seg[block.a + offset] = block.b + offset

    mapped_positions = [
        raw_to_seg[pos] for pos in range(stream_start, stream_end + 1) if pos in raw_to_seg
    ]
    if mapped_positions:
        seg_char_start = seg_indices[min(mapped_positions)]
        seg_char_end = seg_indices[max(mapped_positions)] + 1
        return segmented_context[seg_char_start:seg_char_end], seg_char_start

    # Fallback cuối cùng: tìm kiếm chuỗi con nguyên văn trong segmented_context
    fallback_idx = segmented_context.find(raw_answer_text)
    if fallback_idx != -1:
        return raw_answer_text, fallback_idx
    return raw_answer_text, -1


def segment_records_with_fn(
    records: Iterable[Dict[str, Any]],
    segment_fn,
    has_answers: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Tách từ tập dữ liệu bằng `segment_fn(text) -> str` và căn chỉnh lại `answer_start`.

    Giữ thêm trường `raw_context` trong từng mẫu đã tách từ để bước hậu xử lý
    `src/postprocess.py` (PhoBERT) có thể bỏ dấu `_` và khớp lại nguyên văn.
    """
    segmented_records: List[Dict[str, Any]] = []
    context_cache: Dict[str, str] = {}
    stats = {"total": 0, "aligned_spans": 0, "failed_spans": 0}

    for rec in records:
        stats["total"] += 1
        raw_ctx = rec["context"]
        if raw_ctx not in context_cache:
            context_cache[raw_ctx] = segment_fn(raw_ctx)
        seg_ctx = context_cache[raw_ctx]
        seg_q = segment_fn(rec["question"])

        new_texts: List[str] = []
        new_starts: List[int] = []
        if has_answers:
            answers = rec.get("answers", {})
            for text, start in zip(answers.get("text", []), answers.get("answer_start", [])):
                seg_ans, seg_start = align_segmented_answer_span(raw_ctx, seg_ctx, text, int(start))
                if seg_start >= 0 and seg_ctx[seg_start : seg_start + len(seg_ans)] == seg_ans:
                    new_texts.append(seg_ans)
                    new_starts.append(seg_start)
                    stats["aligned_spans"] += 1
                else:
                    stats["failed_spans"] += 1

        segmented_records.append(
            {
                "id": rec["id"],
                "title": rec.get("title", ""),
                "context": seg_ctx,
                "raw_context": raw_ctx,
                "question": seg_q,
                "answers": {"answer_start": new_starts, "text": new_texts},
            }
        )

    return segmented_records, stats
