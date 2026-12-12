"""Hậu xử lý dự đoán QA: làm sạch khoảng trắng và khôi phục nguyên văn cho PhoBERT.

Với PhoBERT (`vinai/phobert-base-v2`), đầu vào đã được tách từ bằng `VnCoreNLP`
(dùng dấu `_` nối từ ghép và có thể chèn khoảng trắng quanh dấu câu).
Module này loại bỏ dấu `_` và căn chỉnh khớp lại chính xác chuỗi con nguyên văn
trong `raw_context` gốc trước khi chấm EM/F1 hoặc xuất file nộp bài.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict, List, Mapping, Optional, Tuple

_SPACE_BEFORE_PUNC_RE = re.compile(r"\s+([,.;:?!%\)\]\}])")
_SPACE_AFTER_OPEN_RE = re.compile(r"([\(\[\{])\s+")
_MULTI_SPACE_RE = re.compile(r"\s+")


def clean_prediction_text(text: Optional[str]) -> str:
    """Chuẩn hóa nhẹ chuỗi dự đoán (xóa khoảng trắng đầu/cuối và chuẩn hóa NFC)."""
    if text is None:
        return ""
    cleaned = unicodedata.normalize("NFC", str(text)).strip()
    if not cleaned:
        return ""
    return _MULTI_SPACE_RE.sub(" ", cleaned)


def _non_space_stream(text: str, skip_underscore: bool = True) -> Tuple[str, List[int]]:
    """Trích dòng ký tự không phải khoảng trắng (và tùy chọn bỏ `_`) kèm chỉ số gốc."""
    chars: List[str] = []
    indices: List[int] = []
    for idx, ch in enumerate(text):
        if ch.isspace():
            continue
        if skip_underscore and ch == "_":
            continue
        chars.append(ch)
        indices.append(idx)
    return "".join(chars), indices


def _fallback_unsegment(pred_text: str) -> str:
    """Phương án dự phòng bỏ dấu `_` và thu gọn khoảng trắng quanh dấu câu."""
    s = pred_text.replace("_", " ").strip()
    s = _SPACE_BEFORE_PUNC_RE.sub(r"\1", s)
    s = _SPACE_AFTER_OPEN_RE.sub(r"\1", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def restore_segmented_prediction(
    pred_text: Optional[str],
    raw_context: str,
    segmented_context: Optional[str] = None,
    seg_char_start: Optional[int] = None,
) -> str:
    """Khôi phục chuỗi dự đoán từ bản đã tách từ VnCoreNLP về đúng chuỗi con trong `raw_context`.

    Quy trình 3 tầng:
    1. Fast path: đổi `_` thành khoảng trắng; nếu chuỗi con xuất hiện nguyên văn trong `raw_context`
       thì trả về ngay.
    2. Stream alignment: so khớp dòng ký tự không khoảng trắng/không `_` của `pred_text` trong
       `raw_context` (xử lý hoàn hảo trường hợp VnCoreNLP tách dấu câu như `( Việt_Nam )` -> `(Việt Nam)`).
       Nếu có nhiều lần xuất hiện và biết `seg_char_start`, chọn lần xuất hiện gần vị trí tương đối nhất.
    3. Fallback: bỏ `_` và chuẩn hóa khoảng trắng quanh dấu câu.
    """
    cleaned = clean_prediction_text(pred_text)
    if not cleaned:
        return ""
    if not raw_context:
        return _fallback_unsegment(cleaned)

    raw_nfc = unicodedata.normalize("NFC", raw_context)

    # Tầng 1: Fast path
    plain = cleaned.replace("_", " ").strip()
    if plain and plain in raw_nfc:
        return plain

    # Tầng 2: So khớp dòng ký tự không khoảng trắng / không dấu gạch dưới
    pred_stream, _ = _non_space_stream(cleaned, skip_underscore=True)
    if pred_stream:
        raw_stream, raw_indices = _non_space_stream(raw_nfc, skip_underscore=True)

        # Tìm tất cả vị trí khớp chính xác (phân biệt hoa/thường trước, rồi hạ cấp)
        matches: List[int] = []
        pos = raw_stream.find(pred_stream)
        while pos != -1:
            matches.append(pos)
            pos = raw_stream.find(pred_stream, pos + 1)

        if not matches:
            lower_raw = raw_stream.lower()
            lower_pred = pred_stream.lower()
            pos = lower_raw.find(lower_pred)
            while pos != -1:
                matches.append(pos)
                pos = lower_raw.find(lower_pred, pos + 1)

        if matches:
            if len(matches) == 1 or seg_char_start is None or not segmented_context:
                best_pos = matches[0]
            else:
                rel_ratio = max(0.0, min(1.0, seg_char_start / max(1, len(segmented_context))))
                target_stream_idx = int(rel_ratio * len(raw_stream))
                best_pos = min(matches, key=lambda m: abs(m - target_stream_idx))

            char_start = raw_indices[best_pos]
            char_end = raw_indices[best_pos + len(pred_stream) - 1] + 1
            return raw_nfc[char_start:char_end].strip()

    # Tầng 3: Fallback
    return _fallback_unsegment(cleaned)


def postprocess_predictions_map(
    predictions: Mapping[str, str],
    examples_by_id: Mapping[str, Mapping[str, Any]],
    is_segmented: bool = False,
) -> Dict[str, str]:
    """Hậu xử lý toàn bộ dict dự đoán `{question_id: predicted_answer}`."""
    restored: Dict[str, str] = {}
    for qid, pred in predictions.items():
        if not is_segmented:
            restored[str(qid)] = clean_prediction_text(pred)
            continue

        ex = examples_by_id.get(str(qid), {})
        raw_ctx = str(ex.get("raw_context") or ex.get("context") or "")
        seg_ctx = str(ex.get("context") or "")
        restored[str(qid)] = restore_segmented_prediction(
            pred_text=pred,
            raw_context=raw_ctx,
            segmented_context=seg_ctx,
        )
    return restored


def postprocess_nbest_map(
    nbest_predictions: Mapping[str, List[Dict[str, Any]]],
    examples_by_id: Mapping[str, Mapping[str, Any]],
    is_segmented: bool = False,
) -> Dict[str, List[Dict[str, Any]]]:
    """Hậu xử lý `nbest_predictions.json` (khôi phục nguyên văn cho từng ứng viên PhoBERT)."""
    out: Dict[str, List[Dict[str, Any]]] = {}
    for qid, candidates in nbest_predictions.items():
        ex = examples_by_id.get(str(qid), {})
        raw_ctx = str(ex.get("raw_context") or ex.get("context") or "")
        seg_ctx = str(ex.get("context") or "")

        cleaned_candidates: List[Dict[str, Any]] = []
        seen_texts = set()
        for cand in candidates:
            new_cand = dict(cand)
            orig_text = str(cand.get("text", ""))
            if is_segmented and orig_text:
                seg_start = cand.get("start_char")
                new_text = restore_segmented_prediction(
                    pred_text=orig_text,
                    raw_context=raw_ctx,
                    segmented_context=seg_ctx,
                    seg_char_start=int(seg_start) if seg_start is not None else None,
                )
            else:
                new_text = clean_prediction_text(orig_text)

            if new_text in seen_texts:
                continue
            seen_texts.add(new_text)
            new_cand["text"] = new_text
            cleaned_candidates.append(new_cand)

        out[str(qid)] = cleaned_candidates
    return out
