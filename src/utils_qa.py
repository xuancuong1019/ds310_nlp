"""Hậu xử lý logits cho Extractive QA SQuAD 2.0 (tương thích cả Fast Tokenizer và PhoBERT).

Chuyển cặp `(start_logits, end_logits)` của mọi cửa sổ trượt thành:
- `predictions`: `{question_id: best_answer_text}` (áp dụng `null_score_diff_threshold`)
- `nbest_predictions`: `{question_id: [top_k_candidates]}` (kèm xác suất softmax & score)
- `null_odds`: `{question_id: score_diff}` (`min_null_score - best_non_null_score`)
"""

from __future__ import annotations

import collections
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from tqdm.auto import tqdm

from src.postprocess import clean_prediction_text, restore_segmented_prediction

logger = logging.getLogger(__name__)


def _find_cls_index(input_ids: Sequence[int], cls_token_id: Optional[int]) -> int:
    """Tìm vị trí token CLS/<s> trong một feature (mặc định vị trí 0)."""
    if cls_token_id is not None:
        try:
            return list(input_ids).index(cls_token_id)
        except ValueError:
            return 0
    return 0


def postprocess_qa_predictions(
    examples: Sequence[Dict[str, Any]],
    features: Sequence[Dict[str, Any]],
    predictions: Tuple[np.ndarray, np.ndarray],
    version_2_with_negative: bool = True,
    n_best_size: int = 20,
    max_answer_length: int = 30,
    null_score_diff_threshold: float = 0.0,
    output_dir: Optional[Union[str, Path]] = None,
    prefix: Optional[str] = None,
    cls_token_id: Optional[int] = None,
    is_segmented: bool = False,
    show_progress: bool = False,
    return_all: bool = False,
) -> Union[
    Dict[str, str],
    Tuple[Dict[str, str], Dict[str, List[Dict[str, Any]]], Dict[str, float]],
]:
    """Hậu xử lý logits đầu ra của mô hình QA theo chuẩn SQuAD 2.0.

    Args:
        examples: Danh sách/Dataset mẫu gốc (có `id`, `context`, và `raw_context` nếu là PhoBERT).
        features: Danh sách/Dataset feature suy luận (có `example_id`, `offset_mapping`, `input_ids`).
        predictions: Tuple `(all_start_logits, all_end_logits)` dạng mảng NumPy `[N_features, seq_len]`.
        version_2_with_negative: Bật cơ chế tính `null_odds` cho câu hỏi không có đáp án (UIT-ViQuAD 2.0).
        n_best_size: Số ứng viên tối đa giữ lại trong `nbest_predictions`.
        max_answer_length: Độ dài tối đa (tính theo token) của một span ứng viên.
        null_score_diff_threshold: Ngưỡng quyết định không có đáp án (`score_diff > threshold -> ""`).
        output_dir: Thư mục lưu `predictions.json`, `nbest_predictions.json`, `null_odds.json` (tùy chọn).
        prefix: Tiền tố tên file khi lưu vào `output_dir` (ví dụ `dev` hoặc `private_test`).
        cls_token_id: ID của token `<s>` / `[CLS]` (nếu None dùng vị trí 0).
        is_segmented: Nếu `True` (PhoBERT), tự động bỏ `_` và khớp lại nguyên văn trên `raw_context`.
        show_progress: Hiển thị thanh tiến độ `tqdm`.
        return_all: Nếu `True`, trả về tuple `(all_predictions, all_nbest_json, scores_diff_json)`.
    """
    if len(predictions) != 2:
        raise ValueError("`predictions` phải là tuple gồm đúng 2 mảng `(start_logits, end_logits)`.")

    all_start_logits, all_end_logits = predictions
    if len(all_start_logits) != len(features):
        raise ValueError(
            f"Số lượng logits ({len(all_start_logits)}) không khớp số feature ({len(features)})."
        )

    example_id_to_index = {str(example["id"]): idx for idx, example in enumerate(examples)}
    features_per_example: Dict[int, List[int]] = collections.defaultdict(list)
    for feat_idx, feature in enumerate(features):
        ex_id = str(feature["example_id"])
        if ex_id in example_id_to_index:
            features_per_example[example_id_to_index[ex_id]].append(feat_idx)

    all_predictions: "collections.OrderedDict[str, str]" = collections.OrderedDict()
    all_nbest_json: "collections.OrderedDict[str, List[Dict[str, Any]]]" = collections.OrderedDict()
    scores_diff_json: "collections.OrderedDict[str, float]" = collections.OrderedDict()

    iterator = enumerate(examples)
    if show_progress:
        iterator = tqdm(iterator, total=len(examples), desc="Post-processing QA")

    for example_index, example in iterator:
        example_id = str(example["id"])
        feature_indices = features_per_example.get(example_index, [])
        context = str(example.get("context") or "")
        raw_context = str(example.get("raw_context") or context)

        min_null_prediction: Optional[Dict[str, Any]] = None
        prelim_predictions: List[Dict[str, Any]] = []

        for feature_index in feature_indices:
            start_logits = all_start_logits[feature_index]
            end_logits = all_end_logits[feature_index]
            offset_mapping = features[feature_index]["offset_mapping"]
            input_ids = features[feature_index].get("input_ids", [])

            cls_index = _find_cls_index(input_ids, cls_token_id)
            if cls_index >= len(start_logits):
                cls_index = 0

            feature_null_score = float(start_logits[cls_index] + end_logits[cls_index])
            if min_null_prediction is None or min_null_prediction["score"] > feature_null_score:
                min_null_prediction = {
                    "offsets": (0, 0),
                    "score": feature_null_score,
                    "start_logit": float(start_logits[cls_index]),
                    "end_logit": float(end_logits[cls_index]),
                }

            start_indexes = np.argsort(start_logits)[-1 : -n_best_size - 1 : -1].tolist()
            end_indexes = np.argsort(end_logits)[-1 : -n_best_size - 1 : -1].tolist()
            max_offset_len = len(offset_mapping)

            for start_index in start_indexes:
                if start_index >= max_offset_len:
                    continue
                start_offset = offset_mapping[start_index]
                if start_offset is None or len(start_offset) < 2:
                    continue
                if start_offset[0] == 0 and start_offset[1] == 0:
                    continue

                for end_index in end_indexes:
                    if end_index < start_index or end_index >= max_offset_len:
                        continue
                    if end_index - start_index + 1 > max_answer_length:
                        continue

                    end_offset = offset_mapping[end_index]
                    if end_offset is None or len(end_offset) < 2:
                        continue
                    if end_offset[0] == 0 and end_offset[1] == 0:
                        continue

                    start_char = int(start_offset[0])
                    end_char = int(end_offset[1])
                    if end_char <= start_char:
                        continue

                    prelim_predictions.append(
                        {
                            "offsets": (start_char, end_char),
                            "score": float(start_logits[start_index] + end_logits[end_index]),
                            "start_logit": float(start_logits[start_index]),
                            "end_logit": float(end_logits[end_index]),
                        }
                    )

        if min_null_prediction is None:
            min_null_prediction = {
                "offsets": (0, 0),
                "score": 0.0,
                "start_logit": 0.0,
                "end_logit": 0.0,
            }

        # Sắp xếp ứng viên không rỗng theo điểm giảm dần và trích chuỗi văn bản
        prelim_predictions = sorted(prelim_predictions, key=lambda x: x["score"], reverse=True)

        non_null_candidates: List[Dict[str, Any]] = []
        seen_texts = set()
        for pred in prelim_predictions:
            start_char, end_char = pred["offsets"]
            raw_slice = context[start_char:end_char]
            if is_segmented:
                text = restore_segmented_prediction(
                    pred_text=raw_slice,
                    raw_context=raw_context,
                    segmented_context=context,
                    seg_char_start=start_char,
                )
            else:
                text = clean_prediction_text(raw_slice)

            if not text or text in seen_texts:
                continue
            seen_texts.add(text)
            non_null_candidates.append(
                {
                    "text": text,
                    "score": pred["score"],
                    "start_logit": pred["start_logit"],
                    "end_logit": pred["end_logit"],
                    "start_char": start_char,
                    "end_char": end_char,
                }
            )
            if len(non_null_candidates) >= n_best_size:
                break

        best_non_null_pred = non_null_candidates[0] if non_null_candidates else None

        # Xây dựng danh sách n-best (gồm cả ứng viên rỗng "" nếu version_2_with_negative=True)
        nbest_list = list(non_null_candidates)
        if version_2_with_negative:
            nbest_list.append(
                {
                    "text": "",
                    "score": min_null_prediction["score"],
                    "start_logit": min_null_prediction["start_logit"],
                    "end_logit": min_null_prediction["end_logit"],
                }
            )
            nbest_list = sorted(nbest_list, key=lambda x: x["score"], reverse=True)[:n_best_size]
        elif not nbest_list:
            nbest_list.append({"text": "", "score": 0.0, "start_logit": 0.0, "end_logit": 0.0})

        # Tính xác suất softmax ổn định số học
        scores = np.array([entry["score"] for entry in nbest_list], dtype=np.float64)
        exp_scores = np.exp(scores - np.max(scores))
        probs = exp_scores / np.sum(exp_scores)
        for entry, prob in zip(nbest_list, probs):
            entry["probability"] = float(prob)

        if not version_2_with_negative:
            all_predictions[example_id] = best_non_null_pred["text"] if best_non_null_pred else ""
        else:
            if best_non_null_pred is None:
                score_diff = float(min_null_prediction["score"] + 1e6)
                all_predictions[example_id] = ""
            else:
                score_diff = float(min_null_prediction["score"] - best_non_null_pred["score"])
                if score_diff > null_score_diff_threshold:
                    all_predictions[example_id] = ""
                else:
                    all_predictions[example_id] = best_non_null_pred["text"]
            scores_diff_json[example_id] = score_diff

        all_nbest_json[example_id] = nbest_list

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        file_prefix = f"{prefix}_" if prefix else ""

        pred_file = out_path / f"{file_prefix}predictions.json"
        nbest_file = out_path / f"{file_prefix}nbest_predictions.json"
        with pred_file.open("w", encoding="utf-8") as f:
            json.dump(all_predictions, f, ensure_ascii=False, indent=2)
        with nbest_file.open("w", encoding="utf-8") as f:
            json.dump(all_nbest_json, f, ensure_ascii=False, indent=2)

        if version_2_with_negative:
            null_odds_file = out_path / f"{file_prefix}null_odds.json"
            with null_odds_file.open("w", encoding="utf-8") as f:
                json.dump(scores_diff_json, f, ensure_ascii=False, indent=2)

    if return_all:
        return dict(all_predictions), dict(all_nbest_json), dict(scores_diff_json)
    return dict(all_predictions)
