"""Tối ưu ngưỡng `null_score_diff_threshold` (SQuAD 2.0) trên tập `dev` và áp dụng suy luận.

Quy tắc chống rò rỉ dữ liệu:
- Ngưỡng tối ưu (`best_f1_thresh` / `best_exact_thresh`) CHỈ được tìm trên tập `dev`.
- Ngưỡng đã cố định sau đó được áp dụng nguyên trạng lên `nbest_predictions.json` và
  `null_odds.json` của `Private_Test_ref.json` (đủ 7,301 mẫu) để xuất file dự đoán cuối cùng.
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from src.data_utils import save_predictions_json
from src.evaluate_v2 import evaluate_predictions


def _load_json(obj: Union[str, Path, Mapping[str, Any]]) -> Dict[str, Any]:
    if isinstance(obj, (str, Path)):
        with Path(obj).open("r", encoding="utf-8") as f:
            return json.load(f)
    return dict(obj)


def extract_best_non_null_predictions(
    nbest_predictions: Mapping[str, List[Mapping[str, Any]]],
) -> Dict[str, str]:
    """Lấy ứng viên tốt nhất KHÔNG rỗng cho từng `qid` từ `nbest_predictions.json`.

    Việc tách riêng ứng viên không rỗng tốt nhất cho phép quét toàn bộ dải ngưỡng
    `null_score_diff_threshold` (cả âm lẫn dương) mà không phải chạy lại mô hình.
    """
    best_non_null: "collections.OrderedDict[str, str]" = collections.OrderedDict()
    for qid, candidates in nbest_predictions.items():
        chosen = ""
        for cand in candidates:
            text = str(cand.get("text", "")).strip()
            if text:
                chosen = text
                break
        best_non_null[str(qid)] = chosen
    return dict(best_non_null)


def apply_threshold_to_nbest(
    nbest_predictions: Mapping[str, List[Mapping[str, Any]]],
    null_odds: Mapping[str, float],
    threshold: float,
) -> Dict[str, str]:
    """Áp dụng `threshold` cố định lên `(nbest_predictions, null_odds)` để xuất `{qid: answer}`.

    Quy tắc SQuAD 2.0 chuẩn:
    - Nếu `null_odds[qid] > threshold` -> dự đoán không có đáp án (`""`).
    - Ngược lại -> lấy ứng viên không rỗng có điểm cao nhất trong `nbest_predictions[qid]`.
    """
    best_non_null = extract_best_non_null_predictions(nbest_predictions)
    final_preds: "collections.OrderedDict[str, str]" = collections.OrderedDict()

    all_qids = list(best_non_null.keys())
    for qid in null_odds.keys():
        s_qid = str(qid)
        if s_qid not in best_non_null:
            all_qids.append(s_qid)

    for qid in all_qids:
        score_diff = float(null_odds.get(qid, 0.0))
        if score_diff > threshold:
            final_preds[qid] = ""
        else:
            final_preds[qid] = best_non_null.get(qid, "")
    return dict(final_preds)


def tune_null_threshold_on_dev(
    dev_ground_truth: Union[str, Path, Dict[str, Any], List[Dict[str, Any]]],
    dev_nbest_predictions: Union[str, Path, Mapping[str, List[Mapping[str, Any]]]],
    dev_null_odds: Union[str, Path, Mapping[str, float]],
    optimize_metric: str = "f1",
    default_threshold: float = 0.0,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Tìm ngưỡng `null_score_diff_threshold` tối ưu trên `dev` và kiểm chứng điểm sau chỉnh ngưỡng.

    Args:
        dev_ground_truth: Đường dẫn `dev.json` hoặc object ground truth của tập dev.
        dev_nbest_predictions: Đường dẫn hoặc dict `nbest_predictions.json` trên dev.
        dev_null_odds: Đường dẫn hoặc dict `null_odds.json` trên dev.
        optimize_metric: Tiêu chí tối ưu ngưỡng (`"f1"` hoặc `"exact"`, mặc định `"f1"`).
        default_threshold: Ngưỡng mặc định để so sánh cải thiện (mặc định `0.0`).

    Returns:
        `(tuning_report, tuned_dev_predictions)`
    """
    if optimize_metric not in ("f1", "exact"):
        raise ValueError(f"optimize_metric phải là 'f1' hoặc 'exact', nhận được: {optimize_metric}")

    nbest = _load_json(dev_nbest_predictions)
    null_odds = {str(k): float(v) for k, v in _load_json(dev_null_odds).items()}
    best_non_null = extract_best_non_null_predictions(nbest)

    # Đánh giá tại ngưỡng mặc định (0.0) và đồng thời quét best_f1_thresh / best_exact_thresh
    default_metrics = evaluate_predictions(
        ground_truth=dev_ground_truth,
        predictions=best_non_null,
        na_probs=null_odds,
        na_prob_thresh=default_threshold,
    )

    best_f1_thresh = float(default_metrics["best_f1_thresh"])
    best_exact_thresh = float(default_metrics["best_exact_thresh"])
    selected_threshold = best_f1_thresh if optimize_metric == "f1" else best_exact_thresh

    # Áp dụng ngưỡng đã chọn lên nbest + null_odds và chấm lại tường minh để đối chiếu
    tuned_dev_preds = apply_threshold_to_nbest(nbest, null_odds, threshold=selected_threshold)
    tuned_metrics = evaluate_predictions(
        ground_truth=dev_ground_truth,
        predictions=tuned_dev_preds,
    )

    report: Dict[str, Any] = {
        "optimize_metric": optimize_metric,
        "default_threshold": float(default_threshold),
        "best_f1_thresh": best_f1_thresh,
        "best_exact_thresh": best_exact_thresh,
        "selected_threshold": selected_threshold,
        "default_metrics": {
            "exact": round(float(default_metrics["exact"]), 4),
            "f1": round(float(default_metrics["f1"]), 4),
            "HasAns_exact": round(float(default_metrics.get("HasAns_exact", 0.0)), 4),
            "HasAns_f1": round(float(default_metrics.get("HasAns_f1", 0.0)), 4),
            "NoAns_exact": round(float(default_metrics.get("NoAns_exact", 0.0)), 4),
            "NoAns_f1": round(float(default_metrics.get("NoAns_f1", 0.0)), 4),
            "total": int(default_metrics["total"]),
        },
        "tuned_metrics": {
            "exact": round(float(tuned_metrics["exact"]), 4),
            "f1": round(float(tuned_metrics["f1"]), 4),
            "HasAns_exact": round(float(tuned_metrics.get("HasAns_exact", 0.0)), 4),
            "HasAns_f1": round(float(tuned_metrics.get("HasAns_f1", 0.0)), 4),
            "NoAns_exact": round(float(tuned_metrics.get("NoAns_exact", 0.0)), 4),
            "NoAns_f1": round(float(tuned_metrics.get("NoAns_f1", 0.0)), 4),
            "total": int(tuned_metrics["total"]),
        },
        "delta_exact": round(float(tuned_metrics["exact"] - default_metrics["exact"]), 4),
        "delta_f1": round(float(tuned_metrics["f1"] - default_metrics["f1"]), 4),
    }
    return report, tuned_dev_preds


def apply_tuned_threshold_files(
    nbest_path: Union[str, Path],
    null_odds_path: Union[str, Path],
    threshold: float,
    output_pred_path: Union[str, Path],
) -> Dict[str, str]:
    """Đọc `nbest_predictions.json` + `null_odds.json`, áp dụng `threshold` và lưu file dự đoán JSON."""
    nbest = _load_json(nbest_path)
    null_odds = {str(k): float(v) for k, v in _load_json(null_odds_path).items()}
    preds = apply_threshold_to_nbest(nbest, null_odds, threshold=threshold)
    save_predictions_json(preds, output_pred_path)
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tối ưu null_score_diff_threshold trên dev và áp dụng lên tập suy luận."
    )
    parser.add_argument("--dev-gold", required=True, help="Đường dẫn data/raw/dev/dev.json")
    parser.add_argument("--dev-nbest", required=True, help="Đường dẫn dev_nbest_predictions.json")
    parser.add_argument("--dev-null-odds", required=True, help="Đường dẫn dev_null_odds.json")
    parser.add_argument("--optimize-metric", choices=["f1", "exact"], default="f1")
    parser.add_argument("--dev-out", default=None, help="Đường dẫn lưu dự đoán dev sau chỉnh ngưỡng")
    parser.add_argument("--metrics-out", default=None, help="Đường dẫn lưu báo cáo JSON metrics + threshold")
    parser.add_argument("--test-nbest", default=None, help="(Tùy chọn) private_test_nbest_predictions.json")
    parser.add_argument("--test-null-odds", default=None, help="(Tùy chọn) private_test_null_odds.json")
    parser.add_argument("--test-out", default=None, help="(Tùy chọn) File dự đoán cuối cùng private_test")
    args = parser.parse_args()

    report, tuned_dev_preds = tune_null_threshold_on_dev(
        dev_ground_truth=args.dev_gold,
        dev_nbest_predictions=args.dev_nbest,
        dev_null_odds=args.dev_null_odds,
        optimize_metric=args.optimize_metric,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))

    if args.dev_out:
        save_predictions_json(tuned_dev_preds, args.dev_out)

    if args.metrics_out:
        out_path = Path(args.metrics_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

    if args.test_nbest and args.test_null_odds and args.test_out:
        test_preds = apply_tuned_threshold_files(
            nbest_path=args.test_nbest,
            null_odds_path=args.test_null_odds,
            threshold=report["selected_threshold"],
            output_pred_path=args.test_out,
        )
        print(f"Đã xuất {len(test_preds)} dự đoán private test tại: {args.test_out}")


if __name__ == "__main__":
    main()
