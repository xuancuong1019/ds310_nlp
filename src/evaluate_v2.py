"""Bộ đánh giá SQuAD 2.0 (EM / F1 / HasAns / NoAns / Best Threshold) cho UIT-ViQuAD 2.0.

Tính năng chính:
- Tự động nhận diện và chuẩn hóa cả 2 định dạng ground truth:
  1) Dạng phẳng (`data: [{"id", "context", "question", "answers": {"text", "answer_start"}, ...}]`)
  2) Dạng lồng chuẩn SQuAD 2.0 (`data -> paragraphs -> qas`)
- Tự động chấm điểm chỉ trên tập `id` có trong ground truth (an toàn khi file dự đoán
  chứa toàn bộ 7,301 ID của Private_Test_ref.json nhưng tập chấm điểm chỉ gồm một tập con).
- Hỗ trợ tính `best_exact`, `best_f1` và ngưỡng tối ưu `null_score_diff_threshold`
  khi truyền thêm `na_probs` (từ `null_odds.json` của mô hình Fine-tuning).
"""

from __future__ import annotations

import argparse
import collections
import json
import re
import string
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

EXCLUDE_PUNC = set(string.punctuation) | {"“", "”", "‘", "’", "«", "»", "…"}


def normalize_answer(text: str, remove_articles: bool = False) -> str:
    """Chuẩn hóa câu trả lời cho tiếng Việt theo chuẩn SQuAD 2.0 / UIT-ViQuAD 2.0.

    - Chuẩn hóa Unicode NFC (tránh sai khác dấu thanh tổ hợp tiếng Việt).
    - Chuyển chữ thường, loại dấu câu và thu gọn khoảng trắng.
    - Mặc định `remove_articles=False` để không làm mất ký tự 'a' trong tiếng Việt
      (ví dụ: 'vitamin A', 'nhóm A').
    """
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text)).lower()
    s = "".join(ch for ch in s if ch not in EXCLUDE_PUNC)
    if remove_articles:
        s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def get_tokens(text: str, remove_articles: bool = False) -> List[str]:
    if not text:
        return []
    return normalize_answer(text, remove_articles=remove_articles).split()


def compute_exact(a_gold: str, a_pred: str, remove_articles: bool = False) -> int:
    return int(
        normalize_answer(a_gold, remove_articles=remove_articles)
        == normalize_answer(a_pred, remove_articles=remove_articles)
    )


def compute_f1(a_gold: str, a_pred: str, remove_articles: bool = False) -> float:
    gold_toks = get_tokens(a_gold, remove_articles=remove_articles)
    pred_toks = get_tokens(a_pred, remove_articles=remove_articles)
    common = collections.Counter(gold_toks) & collections.Counter(pred_toks)
    num_same = sum(common.values())
    if len(gold_toks) == 0 or len(pred_toks) == 0:
        # Nếu một trong hai là không có đáp án thì F1 = 1 khi cả hai cùng rỗng, ngược lại 0
        return float(gold_toks == pred_toks)
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_toks)
    recall = num_same / len(gold_toks)
    return (2.0 * precision * recall) / (precision + recall)


def _is_nested_squad_format(data_list: Sequence[Dict[str, Any]]) -> bool:
    if not data_list:
        return True
    first = data_list[0]
    return isinstance(first, dict) and "paragraphs" in first


def normalize_ground_truth_to_nested(
    raw_ground_truth: Union[str, Path, Dict[str, Any], Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Chuyển đổi ground truth (file hoặc object, phẳng hoặc lồng) về dạng lồng SQuAD 2.0.

    Trả về list các article: `[{"title": ..., "paragraphs": [{"context": ..., "qas": [...]}]}]`.
    """
    if isinstance(raw_ground_truth, (str, Path)):
        with Path(raw_ground_truth).open("r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = raw_ground_truth

    if isinstance(payload, dict) and "data" in payload:
        data_list = payload["data"]
    elif isinstance(payload, list):
        data_list = payload
    else:
        raise ValueError("Ground truth phải là dict có khóa 'data' hoặc list các bản ghi.")

    if _is_nested_squad_format(data_list):
        return list(data_list)

    # Quy đổi dạng phẳng -> dạng lồng SQuAD 2.0 (gom theo title + context)
    articles_map: "collections.OrderedDict[str, collections.OrderedDict[str, List[Dict[str, Any]]]]" = (
        collections.OrderedDict()
    )
    for rec in data_list:
        title = str(rec.get("title", ""))
        context = str(rec.get("context", ""))
        qid = str(rec["id"])
        question = str(rec.get("question", ""))

        raw_answers = rec.get("answers", {})
        qa_answers: List[Dict[str, Any]] = []
        if isinstance(raw_answers, dict):
            texts = raw_answers.get("text", []) or []
            starts = raw_answers.get("answer_start", []) or []
            for idx, text in enumerate(texts):
                if text is None or str(text) == "":
                    continue
                start = int(starts[idx]) if idx < len(starts) else 0
                qa_answers.append({"text": str(text), "answer_start": start})
        elif isinstance(raw_answers, list):
            for ans in raw_answers:
                if isinstance(ans, dict) and str(ans.get("text", "")) != "":
                    qa_answers.append(
                        {
                            "text": str(ans["text"]),
                            "answer_start": int(ans.get("answer_start", 0)),
                        }
                    )

        qa_entry = {
            "id": qid,
            "question": question,
            "answers": qa_answers,
            "is_impossible": len(qa_answers) == 0,
        }
        if title not in articles_map:
            articles_map[title] = collections.OrderedDict()
        if context not in articles_map[title]:
            articles_map[title][context] = []
        articles_map[title][context].append(qa_entry)

    nested: List[Dict[str, Any]] = []
    for title, para_map in articles_map.items():
        paragraphs = [{"context": ctx, "qas": qas} for ctx, qas in para_map.items()]
        nested.append({"title": title, "paragraphs": paragraphs})
    return nested


def make_qid_to_has_ans(dataset: Sequence[Dict[str, Any]]) -> Dict[str, bool]:
    """Lập bản đồ `qid -> True (có đáp án) / False (không có đáp án)`."""
    qid_to_has_ans: Dict[str, bool] = {}
    for article in dataset:
        for p in article.get("paragraphs", []):
            for qa in p.get("qas", []):
                qid = str(qa["id"])
                if "is_impossible" in qa:
                    has_ans = not bool(qa["is_impossible"]) and len(qa.get("answers", [])) > 0
                else:
                    has_ans = bool(qa.get("answers", []))
                qid_to_has_ans[qid] = has_ans
    return qid_to_has_ans


def get_raw_scores(
    dataset: Sequence[Dict[str, Any]],
    preds: Mapping[str, str],
    remove_articles: bool = False,
) -> Tuple[Dict[str, float], Dict[str, float], int]:
    """Tính EM và F1 thô cho từng `qid` trong ground truth.

    Trả về `(exact_scores, f1_scores, missing_pred_count)`.
    Các `qid` dư trong `preds` (không có trong ground truth) sẽ tự động được bỏ qua.
    """
    exact_scores: Dict[str, float] = {}
    f1_scores: Dict[str, float] = {}
    missing_pred_count = 0

    for article in dataset:
        for p in article.get("paragraphs", []):
            for qa in p.get("qas", []):
                qid = str(qa["id"])
                gold_answers = [
                    str(a["text"])
                    for a in qa.get("answers", [])
                    if normalize_answer(a.get("text", ""), remove_articles=remove_articles)
                ]
                if not gold_answers or bool(qa.get("is_impossible", False)):
                    # Với câu hỏi không thể trả lời, đáp án chuẩn duy nhất là chuỗi rỗng ""
                    gold_answers = [""]

                if qid not in preds:
                    missing_pred_count += 1
                    a_pred = ""
                else:
                    a_pred = "" if preds[qid] is None else str(preds[qid])

                exact_scores[qid] = float(
                    max(
                        compute_exact(a, a_pred, remove_articles=remove_articles)
                        for a in gold_answers
                    )
                )
                f1_scores[qid] = float(
                    max(
                        compute_f1(a, a_pred, remove_articles=remove_articles)
                        for a in gold_answers
                    )
                )

    return exact_scores, f1_scores, missing_pred_count


def apply_no_ans_threshold(
    scores: Mapping[str, float],
    na_probs: Mapping[str, float],
    qid_to_has_ans: Mapping[str, bool],
    na_prob_thresh: float,
) -> Dict[str, float]:
    """Áp dụng ngưỡng `na_prob_thresh`: nếu `na_prob > thresh` thì dự đoán rỗng `""`."""
    new_scores: Dict[str, float] = {}
    for qid, s in scores.items():
        pred_na = na_probs.get(qid, 0.0) > na_prob_thresh
        if pred_na:
            new_scores[qid] = float(not qid_to_has_ans[qid])
        else:
            new_scores[qid] = float(s)
    return new_scores


def make_eval_dict(
    exact_scores: Mapping[str, float],
    f1_scores: Mapping[str, float],
    qid_list: Optional[Sequence[str]] = None,
) -> "collections.OrderedDict[str, float]":
    if qid_list is None:
        total = len(exact_scores)
        if total == 0:
            return collections.OrderedDict([("exact", 0.0), ("f1", 0.0), ("total", 0)])
        return collections.OrderedDict(
            [
                ("exact", 100.0 * sum(exact_scores.values()) / total),
                ("f1", 100.0 * sum(f1_scores.values()) / total),
                ("total", total),
            ]
        )

    total = len(qid_list)
    if total == 0:
        return collections.OrderedDict([("exact", 0.0), ("f1", 0.0), ("total", 0)])
    return collections.OrderedDict(
        [
            ("exact", 100.0 * sum(exact_scores[k] for k in qid_list) / total),
            ("f1", 100.0 * sum(f1_scores[k] for k in qid_list) / total),
            ("total", total),
        ]
    )


def merge_eval(
    main_eval: Dict[str, float],
    new_eval: Mapping[str, float],
    prefix: str,
) -> None:
    for k, v in new_eval.items():
        main_eval[f"{prefix}_{k}"] = v


def find_best_thresh(
    preds: Mapping[str, str],
    scores: Mapping[str, float],
    na_probs: Mapping[str, float],
    qid_to_has_ans: Mapping[str, bool],
) -> Tuple[float, float]:
    """Quét tối ưu ngưỡng `null_score_diff_threshold` theo thuật toán chuẩn SQuAD 2.0 (O(N log N))."""
    num_no_ans = sum(1 for k in qid_to_has_ans if not qid_to_has_ans[k])
    cur_score = float(num_no_ans)
    best_score = cur_score
    best_thresh = -1e9
    qid_list = sorted(qid_to_has_ans.keys(), key=lambda k: na_probs.get(k, 0.0))

    for qid in qid_list:
        if qid not in scores:
            continue
        if qid_to_has_ans[qid]:
            diff = scores[qid]
        else:
            if preds.get(qid, ""):
                diff = -1.0
            else:
                diff = 0.0
        cur_score += diff
        if cur_score > best_score:
            best_score = cur_score
            best_thresh = float(na_probs.get(qid, 0.0))

    total = len(scores)
    return (100.0 * best_score / total if total else 0.0), best_thresh


def find_all_best_thresh(
    main_eval: Dict[str, float],
    preds: Mapping[str, str],
    exact_raw: Mapping[str, float],
    f1_raw: Mapping[str, float],
    na_probs: Mapping[str, float],
    qid_to_has_ans: Mapping[str, bool],
) -> None:
    best_exact, exact_thresh = find_best_thresh(preds, exact_raw, na_probs, qid_to_has_ans)
    best_f1, f1_thresh = find_best_thresh(preds, f1_raw, na_probs, qid_to_has_ans)
    main_eval["best_exact"] = best_exact
    main_eval["best_exact_thresh"] = exact_thresh
    main_eval["best_f1"] = best_f1
    main_eval["best_f1_thresh"] = f1_thresh


def _load_json_dict(obj: Union[str, Path, Mapping[str, Any]]) -> Dict[str, Any]:
    if isinstance(obj, (str, Path)):
        with Path(obj).open("r", encoding="utf-8") as f:
            return json.load(f)
    return dict(obj)


def evaluate_predictions(
    ground_truth: Union[str, Path, Dict[str, Any], Sequence[Dict[str, Any]]],
    predictions: Union[str, Path, Mapping[str, str]],
    na_probs: Optional[Union[str, Path, Mapping[str, float]]] = None,
    na_prob_thresh: float = 0.0,
    remove_articles: bool = False,
    return_per_example: bool = False,
) -> Union[Dict[str, Any], Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]]:
    """Đánh giá đầy đủ dự đoán SQuAD 2.0 trên ground truth (phẳng hoặc lồng).

    Args:
        ground_truth: Đường dẫn file JSON hoặc object ground truth.
        predictions: Đường dẫn file JSON `{id: pred_text}` hoặc dict dự đoán.
        na_probs: (Tùy chọn) Đường dẫn file `null_odds.json` hoặc dict `{id: null_score_diff}`.
        na_prob_thresh: Ngưỡng áp dụng cho `na_probs` (mặc định `0.0`).
        remove_articles: Có xóa mạo từ tiếng Anh (`a/an/the`) hay không (mặc định `False`).
        return_per_example: Nếu `True`, trả thêm dict điểm từng mẫu cho phân tích lỗi.
    """
    dataset = normalize_ground_truth_to_nested(ground_truth)
    preds = _load_json_dict(predictions)
    qid_to_has_ans = make_qid_to_has_ans(dataset)
    has_ans_qids = [k for k, v in qid_to_has_ans.items() if v]
    no_ans_qids = [k for k, v in qid_to_has_ans.items() if not v]

    exact_raw, f1_raw, missing_pred_count = get_raw_scores(
        dataset, preds, remove_articles=remove_articles
    )

    na_probs_dict: Optional[Dict[str, float]] = None
    if na_probs is not None:
        raw_na = _load_json_dict(na_probs)
        na_probs_dict = {str(k): float(v) for k, v in raw_na.items()}
        exact_thresh = apply_no_ans_threshold(
            exact_raw, na_probs_dict, qid_to_has_ans, na_prob_thresh
        )
        f1_thresh = apply_no_ans_threshold(
            f1_raw, na_probs_dict, qid_to_has_ans, na_prob_thresh
        )
    else:
        exact_thresh = exact_raw
        f1_thresh = f1_raw

    out_eval: Dict[str, Any] = dict(make_eval_dict(exact_thresh, f1_thresh))
    if has_ans_qids:
        merge_eval(out_eval, make_eval_dict(exact_thresh, f1_thresh, has_ans_qids), "HasAns")
    if no_ans_qids:
        merge_eval(out_eval, make_eval_dict(exact_thresh, f1_thresh, no_ans_qids), "NoAns")
    if na_probs_dict is not None:
        find_all_best_thresh(out_eval, preds, exact_raw, f1_raw, na_probs_dict, qid_to_has_ans)

    gt_id_set = set(qid_to_has_ans.keys())
    pred_id_set = set(str(k) for k in preds.keys())
    out_eval["num_pred_total"] = len(pred_id_set)
    out_eval["num_extra_pred_ignored"] = len(pred_id_set - gt_id_set)
    out_eval["num_missing_pred"] = missing_pred_count

    if not return_per_example:
        return out_eval

    per_example: Dict[str, Dict[str, Any]] = {}
    for qid, has_ans in qid_to_has_ans.items():
        per_example[qid] = {
            "has_ans": has_ans,
            "pred": "" if preds.get(qid) is None else str(preds.get(qid, "")),
            "exact": exact_thresh[qid],
            "f1": f1_thresh[qid],
            "na_prob": na_probs_dict.get(qid) if na_probs_dict is not None else None,
        }
    return out_eval, per_example


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá SQuAD 2.0 (EM/F1) cho UIT-ViQuAD 2.0")
    parser.add_argument("--gold", required=True, help="Đường dẫn file ground truth (phẳng hoặc lồng)")
    parser.add_argument("--pred", required=True, help="Đường dẫn file dự đoán JSON {id: text}")
    parser.add_argument("--na-probs", default=None, help="Đường dẫn file null_odds.json (tùy chọn)")
    parser.add_argument("--na-prob-thresh", type=float, default=0.0, help="Ngưỡng No-Answer")
    parser.add_argument("--out", default=None, help="Đường dẫn lưu kết quả JSON (tùy chọn)")
    args = parser.parse_args()

    results = evaluate_predictions(
        ground_truth=args.gold,
        predictions=args.pred,
        na_probs=args.na_probs,
        na_prob_thresh=args.na_prob_thresh,
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
