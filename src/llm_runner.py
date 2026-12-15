"""Pipeline suy luận LLM mở 4-bit (Qwen2.5-7B-Instruct & Llama-3.1-8B-Instruct) cho UIT-ViQuAD 2.0.

Tính năng bắt buộc (Colab Pro GPU T4 15 GB VRAM):
- Nạp lượng tử hóa 4-bit NF4 với `bnb_4bit_compute_dtype=torch.float16` (T4 không hỗ trợ `bf16`).
- Giải mã tất định (`do_sample=False`, `max_new_tokens=64`) với **batched inference**
  (`batch_size=8`, `tokenizer.padding_side="left"`) và tự động hạ về `batch_size=1` nếu một batch
  gặp `OutOfMemoryError`.
- Lưu JSONL checkpoint ngay lập tức sau mỗi batch vào `outputs/llm_cache/<run_name>.jsonl`
  theo định dạng `{"id": "...", "raw_response": "...", "extracted_answer": "..."}` và tự động resume
  bỏ qua các `id` đã xử lý khi chạy lại.
- Suy luận tuần tự từng mô hình và giải phóng VRAM (`del model, tokenizer; gc.collect(); torch.cuda.empty_cache()`).

Quy tắc chống rò rỉ dữ liệu:
- Tuyệt đối không đọc hay tham chiếu file nhãn private test.
- Khi `split="private_test"` (chạy full), bắt buộc xuất đủ toàn bộ 7,301 mẫu của `Private_Test_ref.json`.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from tqdm.auto import tqdm

from src.config import (
    EXPECTED_PRIVATE_TEST_COUNT,
    get_llm_model_config,
    resolve_project_paths,
)
from src.data_utils import (
    is_answerable,
    load_flat_qa_json,
    save_predictions_json,
)
from src.evaluate_v2 import evaluate_predictions
from src.llm_prompts import (
    extract_answer_from_llm_response,
    load_fixed_few_shot_examples,
    render_prompt_text,
)

logger = logging.getLogger(__name__)


def select_balanced_dev_subset(
    dev_records: Sequence[Dict[str, Any]],
    num_samples: int = 20,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Chọn tập con `dev` cân bằng 50/50 giữa câu có đáp án và không có đáp án để kiểm thử nhanh."""
    rng = random.Random(seed)
    ans = [r for r in dev_records if is_answerable(r)]
    unans = [r for r in dev_records if not is_answerable(r)]
    rng.shuffle(ans)
    rng.shuffle(unans)

    half = num_samples // 2
    chosen = ans[:half] + unans[: num_samples - half]
    rng.shuffle(chosen)
    return chosen


def load_jsonl_cache(cache_path: str | Path) -> Dict[str, Dict[str, Any]]:
    """Đọc cache JSONL đã lưu để tự động resume (bỏ qua an toàn dòng cuối nếu bị cắt cụt)."""
    path = Path(cache_path)
    cache: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return cache

    corrupted_lines = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and "id" in obj:
                    cache[str(obj["id"])] = obj
            except json.JSONDecodeError:
                corrupted_lines += 1

    if corrupted_lines > 0:
        logger.warning("Đã bỏ qua %d dòng JSONL lỗi định dạng tại %s", corrupted_lines, path)
    return cache


def append_jsonl_batch(cache_path: str | Path, rows: Sequence[Dict[str, Any]]) -> None:
    """Ghi nối tiếp và flush+fsync ngay lập tức một batch kết quả vào file JSONL checkpoint."""
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def load_quantized_llm(
    pretrained_name: str,
    already_quantized_4bit: bool = False,
    padding_side: str = "left",
) -> Tuple[Any, Any]:
    """Nạp LLM 4-bit NF4 (float16 compute dtype) tối ưu cho GPU T4 15 GB VRAM."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(pretrained_name, use_fast=True)
    tokenizer.padding_side = padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if already_quantized_4bit:
        cfg = AutoConfig.from_pretrained(pretrained_name)
        q_cfg = getattr(cfg, "quantization_config", None)
        if isinstance(q_cfg, dict):
            q_cfg["bnb_4bit_compute_dtype"] = "float16"
        model = AutoModelForCausalLM.from_pretrained(
            pretrained_name,
            config=cfg,
            device_map="auto",
            low_cpu_mem_usage=True,
            torch_dtype=torch.float16,
        )
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            pretrained_name,
            device_map="auto",
            low_cpu_mem_usage=True,
            quantization_config=bnb_config,
        )

    model.eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    if hasattr(model, "generation_config") and model.generation_config is not None:
        model.generation_config.do_sample = False
        model.generation_config.temperature = None
        model.generation_config.top_p = None
        model.generation_config.top_k = None
        model.generation_config.max_length = None
        model.generation_config.pad_token_id = tokenizer.pad_token_id

    return model, tokenizer


def unload_llm(model: Any, tokenizer: Any) -> None:
    """Giải phóng triệt để VRAM GPU trước khi nạp mô hình LLM tiếp theo."""
    del model
    del tokenizer
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def generate_batch_responses(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    max_input_tokens: int = 2560,
    max_new_tokens: int = 64,
) -> List[str]:
    """Sinh phản hồi theo batch (left-padding, `do_sample=False`), tự động chia nhỏ nếu gặp OOM."""
    import torch

    def _run_once(sub_prompts: Sequence[str]) -> List[str]:
        inputs = tokenizer(
            list(sub_prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_input_tokens,
        )
        device = getattr(model, "device", None)
        if device is None:
            device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        with torch.inference_mode():
            outputs = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                use_cache=True,
            )

        gen_ids = outputs[:, prompt_len:]
        decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)
        return [d.strip() for d in decoded]

    oom_occurred = False
    try:
        return _run_once(prompts)
    except RuntimeError as exc:
        is_oom = "out of memory" in str(exc).lower()
        if not is_oom or len(prompts) <= 1:
            raise
        oom_occurred = True

    if oom_occurred:
        logger.warning(
            "Gặp OOM với batch_size=%d -> giải phóng bộ nhớ và tự động chạy lại từng mẫu đơn (batch_size=1).",
            len(prompts),
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        results: List[str] = []
        for single_prompt in prompts:
            results.extend(_run_once([single_prompt]))
        return results
    return []


def run_llm_inference_for_records(
    records: Sequence[Dict[str, Any]],
    model: Any,
    tokenizer: Any,
    mode: str,
    few_shot_examples: Optional[Sequence[Dict[str, Any]]],
    cache_path: str | Path,
    batch_size: int = 8,
    max_input_tokens: int = 2560,
    max_new_tokens: int = 64,
    generate_fn: Optional[Callable[[Sequence[str]], List[str]]] = None,
    show_progress: bool = True,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Chạy batched inference kèm JSONL checkpoint & auto-resume cho danh sách bản ghi QA.

    Hỗ trợ truyền `generate_fn` tùy chỉnh để unit-test cục bộ mà không cần GPU.
    """
    cache = load_jsonl_cache(cache_path)
    pending_records = [r for r in records if str(r["id"]) not in cache]

    t_start = time.perf_counter()
    newly_processed = 0
    num_batches = (len(pending_records) + batch_size - 1) // batch_size

    pbar = tqdm(
        range(0, len(pending_records), batch_size),
        total=num_batches,
        desc=f"LLM {mode} (bs={batch_size})",
        disable=not show_progress or len(pending_records) == 0,
    )

    for start_idx in pbar:
        batch_recs = pending_records[start_idx : start_idx + batch_size]
        prompts = [
            render_prompt_text(
                tokenizer=tokenizer,
                context=str(rec["context"]),
                question=str(rec["question"]),
                mode=mode,
                few_shot_examples=few_shot_examples,
            )
            for rec in batch_recs
        ]

        if generate_fn is not None:
            raw_responses = generate_fn(prompts)
        else:
            raw_responses = generate_batch_responses(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                max_input_tokens=max_input_tokens,
                max_new_tokens=max_new_tokens,
            )

        if len(raw_responses) != len(batch_recs):
            raise RuntimeError(
                f"Số lượng phản hồi LLM ({len(raw_responses)}) không khớp kích thước batch ({len(batch_recs)})."
            )

        batch_rows: List[Dict[str, Any]] = []
        for rec, raw_resp in zip(batch_recs, raw_responses):
            qid = str(rec["id"])
            extracted = extract_answer_from_llm_response(raw_resp, context=str(rec["context"]))
            row = {
                "id": qid,
                "raw_response": raw_resp,
                "extracted_answer": extracted,
            }
            batch_rows.append(row)
            cache[qid] = row

        # Lưu checkpoint ngay lập tức sau mỗi batch
        append_jsonl_batch(cache_path, batch_rows)
        newly_processed += len(batch_rows)

    elapsed_sec = time.perf_counter() - t_start

    # Gom dự đoán theo đúng thứ tự `records`
    ordered_preds: "collections.OrderedDict[str, str]" = collections.OrderedDict()
    json_valid_count = 0
    empty_count = 0
    for rec in records:
        qid = str(rec["id"])
        entry = cache.get(qid, {"raw_response": "", "extracted_answer": ""})
        ans = str(entry.get("extracted_answer", ""))
        ordered_preds[qid] = ans
        if ans == "":
            empty_count += 1
        raw_str = str(entry.get("raw_response", "")).strip()
        if '"answer"' in raw_str or "'answer'" in raw_str:
            json_valid_count += 1

    total = len(records)
    run_stats: Dict[str, Any] = {
        "total_records": total,
        "resumed_from_cache": total - newly_processed,
        "newly_processed": newly_processed,
        "empty_predictions": empty_count,
        "empty_pct": round(100.0 * empty_count / max(1, total), 2),
        "json_format_rate_pct": round(100.0 * json_valid_count / max(1, total), 2),
        "elapsed_sec": round(elapsed_sec, 2),
        "samples_per_sec": round(newly_processed / elapsed_sec, 3) if elapsed_sec > 0 and newly_processed > 0 else 0.0,
        "cache_path": str(cache_path),
    }
    return dict(ordered_preds), run_stats


def _resolve_prediction_output_path(paths, model_key: str, mode: str, split: str, max_samples: Optional[int]) -> Path:
    run_key = f"{model_key}_{mode}"
    if split == "private_test" and max_samples is None:
        return paths.get_private_test_prediction_path(run_key)
    suffix = f"{split}_{max_samples}" if max_samples is not None else split
    if split == "dev":
        return paths.dev_predictions_dir / f"{run_key}_{suffix}_pred.json"
    return paths.private_test_predictions_dir / f"{run_key}_{suffix}_pred.json"


def run_llm_experiment(
    model_key: str,
    modes: Sequence[str] = ("zeroshot", "fewshot"),
    split: str = "private_test",
    project_root: Optional[str | Path] = None,
    drive_root: Optional[str | Path] = None,
    batch_size: Optional[int] = None,
    max_input_tokens: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
    max_samples: Optional[int] = None,
    balanced_dev_subset: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Nạp 1 mô hình LLM 4-bit, chạy các chế độ (`zeroshot`/`fewshot`), lưu dự đoán và giải phóng VRAM."""
    if split not in ("dev", "private_test"):
        raise ValueError(f"split phải là 'dev' hoặc 'private_test', nhận được: {split!r}")
    for m in modes:
        if m not in ("zeroshot", "fewshot"):
            raise ValueError(f"mode không hợp lệ: {m!r}. Phải là 'zeroshot' hoặc 'fewshot'.")

    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=logging.INFO,
    )

    paths = resolve_project_paths(project_root=project_root, drive_root=drive_root)
    paths.ensure_output_dirs()
    llm_cfg = get_llm_model_config(model_key, paths.models_config_path)

    eff_batch_size = int(batch_size if batch_size is not None else llm_cfg.get("batch_size", 8))
    eff_max_input = int(max_input_tokens if max_input_tokens is not None else llm_cfg.get("max_input_tokens", 2560))
    eff_max_new = int(max_new_tokens if max_new_tokens is not None else llm_cfg.get("max_new_tokens", 64))
    padding_side = str(llm_cfg.get("padding_side", "left"))
    pretrained_name = str(llm_cfg["pretrained_name"])
    already_quantized = bool(llm_cfg.get("already_quantized_4bit", False))

    if split == "dev":
        all_dev = load_flat_qa_json(paths.dev_path)
        if max_samples is not None:
            records = (
                select_balanced_dev_subset(all_dev, num_samples=max_samples, seed=seed)
                if balanced_dev_subset
                else all_dev[:max_samples]
            )
        else:
            records = all_dev
    else:
        records = load_flat_qa_json(paths.private_test_ref_path)
        if max_samples is not None:
            records = records[:max_samples]
        else:
            assert len(records) == EXPECTED_PRIVATE_TEST_COUNT, (
                f"Phải suy luận đủ {EXPECTED_PRIVATE_TEST_COUNT} mẫu Private_Test_ref.json, "
                f"nhưng nhận được {len(records)}."
            )

    few_shot_examples = None
    if "fewshot" in modes:
        few_shot_examples = load_fixed_few_shot_examples(paths.few_shot_examples_path)

    # Kiểm tra trước xem tất cả mode đã hoàn tất cache chưa (nếu xong hết thì không cần nạp LLM vào VRAM!)
    pending_any = False
    mode_cache_paths: Dict[str, Path] = {}
    split_tag = f"{split}_{max_samples}" if max_samples is not None else split
    for mode in modes:
        cpath = paths.llm_cache_dir / f"{model_key}_{mode}_{split_tag}.jsonl"
        mode_cache_paths[mode] = cpath
        existing = load_jsonl_cache(cpath)
        if any(str(r["id"]) not in existing for r in records):
            pending_any = True

    model, tokenizer = (None, None)
    if pending_any:
        logger.info(
            "=== Đang nạp LLM 4-bit: %s (%s) | bs=%d | pad=%s | max_in=%d | max_new=%d ===",
            model_key,
            pretrained_name,
            eff_batch_size,
            padding_side,
            eff_max_input,
            eff_max_new,
        )
        model, tokenizer = load_quantized_llm(
            pretrained_name=pretrained_name,
            already_quantized_4bit=already_quantized,
            padding_side=padding_side,
        )
    else:
        logger.info("Toàn bộ bản ghi của %s (%s) đã có trong cache JSONL — xuất trực tiếp từ cache.", model_key, split_tag)

    results_by_mode: Dict[str, Any] = {}
    try:
        for mode in modes:
            run_name = f"{model_key}_{mode}"
            cache_path = mode_cache_paths[mode]
            preds, stats = run_llm_inference_for_records(
                records=records,
                model=model,
                tokenizer=tokenizer,
                mode=mode,
                few_shot_examples=few_shot_examples if mode == "fewshot" else None,
                cache_path=cache_path,
                batch_size=eff_batch_size,
                max_input_tokens=eff_max_input,
                max_new_tokens=eff_max_new,
            )

            out_pred_path = _resolve_prediction_output_path(paths, model_key, mode, split, max_samples)
            save_predictions_json(preds, out_pred_path)
            stats["prediction_path"] = str(out_pred_path)

            if split == "dev":
                eval_metrics = evaluate_predictions(ground_truth=records, predictions=preds)
                stats["dev_metrics"] = eval_metrics
                logger.info(
                    "[%s | %s] EM=%.2f | F1=%.2f | HasAns_F1=%.2f | NoAns_F1=%.2f | JSON_rate=%.1f%%",
                    run_name,
                    split_tag,
                    eval_metrics["exact"],
                    eval_metrics["f1"],
                    eval_metrics.get("HasAns_f1", 0.0),
                    eval_metrics.get("NoAns_f1", 0.0),
                    stats["json_format_rate_pct"],
                )
            else:
                logger.info(
                    "[%s | %s] Đã xuất %d dự đoán (rỗng=%d / %.1f%%, JSON_rate=%.1f%%) -> %s",
                    run_name,
                    split_tag,
                    len(preds),
                    stats["empty_predictions"],
                    stats["empty_pct"],
                    stats["json_format_rate_pct"],
                    out_pred_path,
                )

            results_by_mode[mode] = stats
    finally:
        if model is not None or tokenizer is not None:
            unload_llm(model, tokenizer)

    summary = {
        "model_key": model_key,
        "pretrained_name": pretrained_name,
        "split": split,
        "max_samples": max_samples,
        "batch_size": eff_batch_size,
        "padding_side": padding_side,
        "modes": results_by_mode,
    }
    metrics_path = paths.metrics_dir / f"{model_key}_{split_tag}_llm_summary.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy LLM Prompting (Zero-shot & Few-shot) 4-bit trên UIT-ViQuAD 2.0")
    parser.add_argument("--model", required=True, choices=["qwen25", "llama31"])
    parser.add_argument("--modes", nargs="+", default=["zeroshot", "fewshot"], choices=["zeroshot", "fewshot"])
    parser.add_argument("--split", default="private_test", choices=["dev", "private_test"])
    parser.add_argument("--drive-root", default=None, help="Đường dẫn Google Drive trên Colab (tùy chọn)")
    parser.add_argument("--batch-size", type=int, default=None, help="Kích thước batch suy luận (mặc định 8)")
    parser.add_argument("--max-input-tokens", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None, help="Giới hạn số mẫu (ví dụ 20 cho test dev)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = run_llm_experiment(
        model_key=args.model,
        modes=args.modes,
        split=args.split,
        drive_root=args.drive_root,
        batch_size=args.batch_size,
        max_input_tokens=args.max_input_tokens,
        max_new_tokens=args.max_new_tokens,
        max_samples=args.max_samples,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
