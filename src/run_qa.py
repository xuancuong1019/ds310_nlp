"""Pipeline huấn luyện, tinh chỉnh ngưỡng SQuAD 2.0 và suy luận hợp nhất cho 4 mô hình Fine-tuning.

Hỗ trợ đầy đủ:
- `mbert`   : `bert-base-multilingual-cased` (Fast Tokenizer, max_seq_length=384, doc_stride=128)
- `xlmr`    : `xlm-roberta-base` (Fast Tokenizer, max_seq_length=384, doc_stride=128)
- `phobert` : `vinai/phobert-base-v2` (Slow Tokenizer adapter `src/phobert_utils.py`,
              max_seq_length=256, doc_stride=64, dữ liệu tách từ VnCoreNLP + hậu xử lý bỏ `_`)
- `viclsr`  : `huynhtin/ViCLSR` (XLM-RoBERTa-Large, max_seq_length=384, doc_stride=128,
              `use_safetensors=False`, `per_device_train_batch_size=4`, `grad_accum=4`,
              `gradient_checkpointing=True` để chạy an toàn trên GPU T4 15 GB VRAM)

Quy tắc chống rò rỉ dữ liệu:
- Tuyệt đối không đọc hay tham chiếu file nhãn private test.
- Khi suy luận Private Test (`do_predict=True`), luôn chạy đủ toàn bộ 7,301 mẫu của `Private_Test_ref.json`.
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import logging
import os
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import (
    EXPECTED_PRIVATE_TEST_COUNT,
    ProjectPaths,
    get_finetune_model_config,
    resolve_project_paths,
)
from src.data_utils import (
    load_flat_qa_json,
    repair_qa_records_offsets,
    save_predictions_json,
)
from src.evaluate_v2 import evaluate_predictions
from src.phobert_utils import (
    prepare_phobert_train_features,
    prepare_phobert_validation_features,
)
from src.threshold_tuning import apply_threshold_to_nbest, tune_null_threshold_on_dev
from src.trainer_qa import QuestionAnsweringTrainer
from src.utils_qa import postprocess_qa_predictions

logger = logging.getLogger(__name__)


def prepare_fast_train_features(
    examples: Dict[str, List[Any]],
    tokenizer: Any,
    max_seq_length: int = 384,
    doc_stride: int = 128,
    pad_to_max_length: bool = False,
) -> Dict[str, List[Any]]:
    """Chuẩn bị feature huấn luyện SQuAD 2.0 cho Fast Tokenizer (`mbert`, `xlmr`, `viclsr`)."""
    pad_on_right = tokenizer.padding_side == "right"
    questions = [(q or "").lstrip() for q in examples["question"]]
    contexts = [c or "" for c in examples["context"]]

    tokenized_examples = tokenizer(
        questions if pad_on_right else contexts,
        contexts if pad_on_right else questions,
        truncation="only_second" if pad_on_right else "only_first",
        max_length=max_seq_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length" if pad_to_max_length else False,
    )

    sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
    offset_mapping = tokenized_examples.pop("offset_mapping")

    tokenized_examples["start_positions"] = []
    tokenized_examples["end_positions"] = []

    cls_token_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else 0

    for i, offsets in enumerate(offset_mapping):
        input_ids = tokenized_examples["input_ids"][i]
        cls_index = input_ids.index(cls_token_id) if cls_token_id in input_ids else 0
        sequence_ids = tokenized_examples.sequence_ids(i)
        sample_index = sample_mapping[i]
        answers = examples["answers"][sample_index]
        context = contexts[sample_index]

        ans_texts = answers.get("text", []) if isinstance(answers, dict) else []
        ans_starts = answers.get("answer_start", []) if isinstance(answers, dict) else []
        if len(ans_starts) == 0 or len(ans_texts) == 0 or str(ans_texts[0]) == "":
            tokenized_examples["start_positions"].append(cls_index)
            tokenized_examples["end_positions"].append(cls_index)
            continue

        ans_text = str(ans_texts[0])
        start_char = int(ans_starts[0])
        end_char = start_char + len(ans_text)

        # Kiểm tra lại trong trường hợp dữ liệu chưa qua repair
        if context[start_char:end_char] != ans_text:
            from src.data_utils import repair_answer_start_offset

            start_char = repair_answer_start_offset(context, ans_text, start_char)
            end_char = start_char + len(ans_text)

        context_seq_id = 1 if pad_on_right else 0
        token_start_index = 0
        while token_start_index < len(sequence_ids) and sequence_ids[token_start_index] != context_seq_id:
            token_start_index += 1

        token_end_index = len(input_ids) - 1
        while token_end_index >= 0 and sequence_ids[token_end_index] != context_seq_id:
            token_end_index -= 1

        if token_start_index > token_end_index or not (
            offsets[token_start_index][0] <= start_char and offsets[token_end_index][1] >= end_char
        ):
            tokenized_examples["start_positions"].append(cls_index)
            tokenized_examples["end_positions"].append(cls_index)
        else:
            while token_start_index < len(offsets) and offsets[token_start_index][0] <= start_char:
                token_start_index += 1
            start_pos = max(0, token_start_index - 1)

            while token_end_index >= 0 and offsets[token_end_index][1] >= end_char:
                token_end_index -= 1
            end_pos = min(len(offsets) - 1, token_end_index + 1)

            if end_pos < start_pos:
                end_pos = start_pos

            tokenized_examples["start_positions"].append(int(start_pos))
            tokenized_examples["end_positions"].append(int(end_pos))

    return tokenized_examples


def prepare_fast_validation_features(
    examples: Dict[str, List[Any]],
    tokenizer: Any,
    max_seq_length: int = 384,
    doc_stride: int = 128,
    pad_to_max_length: bool = False,
) -> Dict[str, List[Any]]:
    """Chuẩn bị feature đánh giá/suy luận cho Fast Tokenizer (`mbert`, `xlmr`, `viclsr`)."""
    pad_on_right = tokenizer.padding_side == "right"
    questions = [(q or "").lstrip() for q in examples["question"]]
    contexts = [c or "" for c in examples["context"]]

    tokenized_examples = tokenizer(
        questions if pad_on_right else contexts,
        contexts if pad_on_right else questions,
        truncation="only_second" if pad_on_right else "only_first",
        max_length=max_seq_length,
        stride=doc_stride,
        return_overflowing_tokens=True,
        return_offsets_mapping=True,
        padding="max_length" if pad_to_max_length else False,
    )

    sample_mapping = tokenized_examples.pop("overflow_to_sample_mapping")
    tokenized_examples["example_id"] = []
    context_seq_id = 1 if pad_on_right else 0

    for i in range(len(tokenized_examples["input_ids"])):
        sequence_ids = tokenized_examples.sequence_ids(i)
        sample_index = sample_mapping[i]
        tokenized_examples["example_id"].append(str(examples["id"][sample_index]))
        tokenized_examples["offset_mapping"][i] = [
            list(o) if sequence_ids[k] == context_seq_id else None
            for k, o in enumerate(tokenized_examples["offset_mapping"][i])
        ]

    return tokenized_examples


def _resolve_split_paths(paths: ProjectPaths, needs_word_segmentation: bool) -> Tuple[Path, Path, Path]:
    """Trả về `(train_path, dev_path, test_path)` tùy theo mô hình có cần dữ liệu tách từ hay không."""
    if not needs_word_segmentation:
        return paths.train_path, paths.dev_path, paths.private_test_ref_path

    missing = [
        p
        for p in (
            paths.train_segmented_path,
            paths.dev_segmented_path,
            paths.private_test_segmented_path,
        )
        if not p.exists()
    ]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(
            f"Thiếu dữ liệu đã tách từ VnCoreNLP cho PhoBERT: {missing_str}. "
            "Hãy chạy mục 5 của `notebooks/01_eda_and_preprocessing.ipynb` trên Colab trước."
        )
    return (
        paths.train_segmented_path,
        paths.dev_segmented_path,
        paths.private_test_segmented_path,
    )


def _load_records_as_hf_dataset(
    path: Path,
    repair_offsets: bool = True,
    max_samples: Optional[int] = None,
):
    """Nạp JSON phẳng, sửa offset (nếu cần) và chuyển sang HuggingFace `Dataset`."""
    from datasets import Dataset

    records = load_flat_qa_json(path)
    if max_samples is not None:
        records = records[:max_samples]
    if repair_offsets:
        records, fixed = repair_qa_records_offsets(records)
        if fixed > 0:
            logger.info("Đã sửa %d lỗi lệch answer_start trong %s", fixed, path.name)
    return Dataset.from_list(records), records


def _build_training_arguments(
    output_dir: Path,
    model_cfg: Dict[str, Any],
    use_cuda: bool,
    do_train: bool = True,
    do_eval: bool = True,
    num_train_epochs: Optional[float] = None,
    learning_rate: Optional[float] = None,
    per_device_train_batch_size: Optional[int] = None,
    gradient_accumulation_steps: Optional[int] = None,
):
    """Tạo `TrainingArguments` tương thích cả `transformers` 4.40–4.45 và 4.46+/5.x."""
    from transformers import TrainingArguments

    sig_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
    can_eval_during_train = bool(do_train and do_eval)
    eval_strategy_val = model_cfg.get("eval_strategy", "epoch") if can_eval_during_train else "no"
    save_strategy_val = model_cfg.get("save_strategy", "epoch") if do_train else "no"
    load_best = bool(model_cfg.get("load_best_model_at_end", True) and can_eval_during_train)

    kwargs: Dict[str, Any] = {
        "output_dir": str(output_dir),
        "overwrite_output_dir": True,
        "do_train": bool(do_train),
        "do_eval": bool(do_eval),
        "learning_rate": float(learning_rate if learning_rate is not None else model_cfg["learning_rate"]),
        "num_train_epochs": float(
            num_train_epochs if num_train_epochs is not None else model_cfg["num_train_epochs"]
        ),
        "per_device_train_batch_size": int(
            per_device_train_batch_size
            if per_device_train_batch_size is not None
            else model_cfg["per_device_train_batch_size"]
        ),
        "per_device_eval_batch_size": int(model_cfg["per_device_eval_batch_size"]),
        "gradient_accumulation_steps": int(
            gradient_accumulation_steps
            if gradient_accumulation_steps is not None
            else model_cfg["gradient_accumulation_steps"]
        ),
        "weight_decay": float(model_cfg.get("weight_decay", 0.01)),
        "warmup_ratio": float(model_cfg.get("warmup_ratio", 0.1)),
        "fp16": bool(model_cfg.get("fp16", True) and use_cuda),
        "bf16": False,  # Ràng buộc cứng GPU T4 không hỗ trợ bf16
        "gradient_checkpointing": bool(model_cfg.get("gradient_checkpointing", False)),
        "save_strategy": save_strategy_val,
        "load_best_model_at_end": load_best,
        "metric_for_best_model": "eval_f1" if load_best else None,
        "greater_is_better": True if load_best else None,
        "save_total_limit": int(model_cfg.get("save_total_limit", 1)),
        "logging_steps": int(model_cfg.get("logging_steps", 100)),
        "seed": int(model_cfg.get("seed", 42)),
        "dataloader_num_workers": int(model_cfg.get("dataloader_num_workers", 2)),
        "report_to": "none",
    }

    if "eval_strategy" in sig_params:
        kwargs["eval_strategy"] = eval_strategy_val
    elif "evaluation_strategy" in sig_params:
        kwargs["evaluation_strategy"] = eval_strategy_val

    # Lọc các tham số không tồn tại ở phiên bản transformers cụ thể
    filtered_kwargs = {k: v for k, v in kwargs.items() if k in sig_params}
    return TrainingArguments(**filtered_kwargs)


def run_qa_pipeline(
    model_key: str,
    project_root: Optional[str | Path] = None,
    drive_root: Optional[str | Path] = None,
    do_train: bool = True,
    do_eval: bool = True,
    do_predict: bool = True,
    checkpoint_dir: Optional[str | Path] = None,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
    max_predict_samples: Optional[int] = None,
    num_train_epochs: Optional[float] = None,
    learning_rate: Optional[float] = None,
    per_device_train_batch_size: Optional[int] = None,
    gradient_accumulation_steps: Optional[int] = None,
    optimize_metric: str = "f1",
    null_score_diff_threshold: Optional[float] = None,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    """Chạy trọn gói Fine-tuning -> Dev Threshold Tuning -> Suy luận Private Test cho 1 mô hình."""
    import torch
    from transformers import (
        AutoConfig,
        AutoModelForQuestionAnswering,
        AutoTokenizer,
        DataCollatorWithPadding,
        set_seed,
    )

    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        level=logging.INFO,
    )

    paths = resolve_project_paths(project_root=project_root, drive_root=drive_root)
    paths.ensure_output_dirs()
    model_cfg = get_finetune_model_config(model_key, paths.models_config_path)

    if smoke_test:
        max_train_samples = max_train_samples or 64
        max_eval_samples = max_eval_samples or 64
        max_predict_samples = max_predict_samples or 32
        num_train_epochs = num_train_epochs or 1.0

    seed = int(model_cfg.get("seed", 42))
    set_seed(seed)

    pretrained_name = str(model_cfg["pretrained_name"])
    use_safetensors = bool(model_cfg.get("use_safetensors", True))
    needs_seg = bool(model_cfg.get("needs_word_segmentation", False))
    use_slow_adapter = bool(model_cfg.get("use_slow_phobert_adapter", False))
    max_seq_length = int(model_cfg["max_seq_length"])
    doc_stride = int(model_cfg["doc_stride"])
    n_best_size = int(model_cfg.get("n_best_size", 20))
    max_answer_length = int(model_cfg.get("max_answer_length", 30))

    if not use_safetensors:
        os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"

    model_source = str(checkpoint_dir) if checkpoint_dir else pretrained_name
    logger.info(
        "=== Khởi chạy QA pipeline: model_key=%s | source=%s | max_len=%d | stride=%d | seg=%s ===",
        model_key,
        model_source,
        max_seq_length,
        doc_stride,
        needs_seg,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_source, use_fast=not use_slow_adapter)
    use_slow_branch = use_slow_adapter or (not getattr(tokenizer, "is_fast", False))
    logger.info("Tokenizer: %s | is_fast=%s | slow_branch=%s", type(tokenizer).__name__, tokenizer.is_fast, use_slow_branch)

    config = AutoConfig.from_pretrained(model_source)
    model_load_kwargs: Dict[str, Any] = {"config": config}
    if not checkpoint_dir and not use_safetensors:
        model_load_kwargs["use_safetensors"] = False
    model = AutoModelForQuestionAnswering.from_pretrained(model_source, **model_load_kwargs)

    train_path, dev_path, test_path = _resolve_split_paths(paths, needs_seg)
    # Ground truth đánh giá dev LUÔN dùng dev.json gốc để so sánh công bằng giữa cả 4 mô hình
    raw_dev_records = load_flat_qa_json(paths.dev_path)
    if max_eval_samples is not None:
        raw_dev_records = raw_dev_records[:max_eval_samples]

    run_ckpt_dir = paths.checkpoints_dir / (f"{model_key}_smoke" if smoke_test else model_key)
    dev_artifacts_dir = paths.dev_predictions_dir / (f"{model_key}_smoke" if smoke_test else model_key)
    test_artifacts_dir = paths.private_test_predictions_dir / (
        f"{model_key}_smoke_artifacts" if smoke_test else f"{model_key}_artifacts"
    )
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    dev_artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = None
    eval_examples = None
    eval_dataset = None
    predict_examples = None
    predict_dataset = None

    if use_slow_branch:
        train_prep_fn = partial(
            prepare_phobert_train_features,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            doc_stride=doc_stride,
        )
        eval_prep_fn = partial(
            prepare_phobert_validation_features,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            doc_stride=doc_stride,
        )
    else:
        train_prep_fn = partial(
            prepare_fast_train_features,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            doc_stride=doc_stride,
        )
        eval_prep_fn = partial(
            prepare_fast_validation_features,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            doc_stride=doc_stride,
        )

    if do_train:
        raw_train_ds, _ = _load_records_as_hf_dataset(
            train_path, repair_offsets=True, max_samples=max_train_samples
        )
        train_dataset = raw_train_ds.map(
            train_prep_fn,
            batched=True,
            remove_columns=raw_train_ds.column_names,
            desc=f"Tokenizing train ({model_key})",
        )

    if do_eval or do_train:
        eval_examples, _ = _load_records_as_hf_dataset(
            dev_path, repair_offsets=True, max_samples=max_eval_samples
        )
        eval_dataset = eval_examples.map(
            eval_prep_fn,
            batched=True,
            remove_columns=eval_examples.column_names,
            desc=f"Tokenizing dev ({model_key})",
        )

    if do_predict:
        predict_examples, _ = _load_records_as_hf_dataset(
            test_path, repair_offsets=False, max_samples=max_predict_samples
        )
        if not smoke_test and max_predict_samples is None:
            assert len(predict_examples) == EXPECTED_PRIVATE_TEST_COUNT, (
                f"Phải dự đoán đủ {EXPECTED_PRIVATE_TEST_COUNT} mẫu Private_Test_ref.json, "
                f"nhưng nhận được {len(predict_examples)}."
            )
        predict_dataset = predict_examples.map(
            eval_prep_fn,
            batched=True,
            remove_columns=predict_examples.column_names,
            desc=f"Tokenizing private_test ({model_key})",
        )

    cls_token_id = getattr(tokenizer, "cls_token_id", getattr(tokenizer, "bos_token_id", 0))

    def post_processing_function(
        examples: Any,
        features: Any,
        predictions: Tuple[Any, Any],
        stage: str = "eval",
    ):
        out_dir = dev_artifacts_dir if stage == "eval" else test_artifacts_dir
        preds, nbest, null_odds = postprocess_qa_predictions(
            examples=examples,
            features=features,
            predictions=predictions,
            version_2_with_negative=True,
            n_best_size=n_best_size,
            max_answer_length=max_answer_length,
            null_score_diff_threshold=0.0,
            output_dir=out_dir,
            prefix=stage,
            cls_token_id=cls_token_id,
            is_segmented=needs_seg,
            return_all=True,
        )
        return {"predictions": preds, "nbest": nbest, "null_odds": null_odds}

    def compute_metrics(post_output: Dict[str, Any]) -> Dict[str, float]:
        res = evaluate_predictions(
            ground_truth=raw_dev_records,
            predictions=post_output["predictions"],
            na_probs=post_output["null_odds"],
            na_prob_thresh=0.0,
        )
        return {
            "exact": float(res["exact"]),
            "f1": float(res["f1"]),
            "best_exact": float(res["best_exact"]),
            "best_f1": float(res["best_f1"]),
            "best_f1_thresh": float(res["best_f1_thresh"]),
            "HasAns_f1": float(res.get("HasAns_f1", 0.0)),
            "NoAns_f1": float(res.get("NoAns_f1", 0.0)),
        }

    use_cuda = torch.cuda.is_available()
    training_args = _build_training_arguments(
        output_dir=run_ckpt_dir,
        model_cfg=model_cfg,
        use_cuda=use_cuda,
        do_train=do_train,
        do_eval=do_eval,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        pad_to_multiple_of=8 if training_args.fp16 else None,
    )

    trainer_sig = set(inspect.signature(QuestionAnsweringTrainer.__init__).parameters.keys())
    from transformers import Trainer as _HFTrainer

    hf_trainer_sig = set(inspect.signature(_HFTrainer.__init__).parameters.keys())
    tok_kwarg = "processing_class" if "processing_class" in hf_trainer_sig else "tokenizer"

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset if do_train else None,
        "eval_dataset": eval_dataset if (do_eval or do_train) else None,
        "eval_examples": eval_examples if (do_eval or do_train) else None,
        "data_collator": data_collator,
        "post_process_function": post_processing_function,
        "compute_metrics": compute_metrics,
        tok_kwarg: tokenizer,
    }
    _ = trainer_sig  # giữ tương thích kiểu tĩnh

    summary: Dict[str, Any] = {
        "model_key": model_key,
        "pretrained_name": pretrained_name,
        "smoke_test": smoke_test,
        "needs_word_segmentation": needs_seg,
        "max_seq_length": max_seq_length,
        "doc_stride": doc_stride,
    }

    trainer = QuestionAnsweringTrainer(**trainer_kwargs)
    try:
        if do_train:
            train_result = trainer.train()
            best_dir = run_ckpt_dir / "best_model"
            trainer.save_model(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))
            summary["train_metrics"] = dict(train_result.metrics)
            summary["best_model_dir"] = str(best_dir)

        selected_threshold = 0.0 if null_score_diff_threshold is None else float(null_score_diff_threshold)
        if do_eval:
            eval_metrics = trainer.evaluate()
            summary["raw_eval_metrics"] = eval_metrics

            dev_nbest_path = dev_artifacts_dir / "eval_nbest_predictions.json"
            dev_null_odds_path = dev_artifacts_dir / "eval_null_odds.json"
            tuning_report, tuned_dev_preds = tune_null_threshold_on_dev(
                dev_ground_truth=raw_dev_records,
                dev_nbest_predictions=dev_nbest_path,
                dev_null_odds=dev_null_odds_path,
                optimize_metric=optimize_metric,
            )
            if null_score_diff_threshold is None:
                selected_threshold = float(tuning_report["selected_threshold"])
            summary["threshold_tuning"] = tuning_report

            dev_tuned_path = paths.dev_predictions_dir / (
                f"{model_key}_smoke_tuned_pred.json" if smoke_test else f"{model_key}_tuned_pred.json"
            )
            save_predictions_json(tuned_dev_preds, dev_tuned_path)
            summary["dev_tuned_prediction_path"] = str(dev_tuned_path)

            metrics_out_path = paths.metrics_dir / (
                f"{model_key}_smoke_dev_metrics.json" if smoke_test else f"{model_key}_dev_metrics.json"
            )
            with metrics_out_path.open("w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)

        if do_predict and predict_dataset is not None and predict_examples is not None:
            pred_output = trainer.predict(
                predict_dataset=predict_dataset,
                predict_examples=predict_examples,
                metric_key_prefix="private_test",
            )
            final_test_preds = apply_threshold_to_nbest(
                nbest_predictions=pred_output["nbest"],
                null_odds=pred_output["null_odds"],
                threshold=selected_threshold,
            )
            if smoke_test:
                final_pred_path = paths.private_test_predictions_dir / f"{model_key}_smoke_pred.json"
            else:
                final_pred_path = paths.get_private_test_prediction_path(model_key)

            save_predictions_json(final_test_preds, final_pred_path)
            summary["private_test_prediction_path"] = str(final_pred_path)
            summary["private_test_num_predictions"] = len(final_test_preds)
            summary["private_test_num_empty"] = sum(1 for v in final_test_preds.values() if v == "")
            if torch.cuda.is_available():
                summary["peak_gpu_memory_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
            if do_eval:
                metrics_out_path = paths.metrics_dir / (
                    f"{model_key}_smoke_dev_metrics.json" if smoke_test else f"{model_key}_dev_metrics.json"
                )
                with metrics_out_path.open("w", encoding="utf-8") as f:
                    json.dump(summary, f, ensure_ascii=False, indent=2)
            logger.info(
                "Đã lưu %d dự đoán Private Test (rỗng=%d, thresh=%.4f) tại %s",
                summary["private_test_num_predictions"],
                summary["private_test_num_empty"],
                selected_threshold,
                final_pred_path,
            )
    finally:
        # Giải phóng VRAM T4 ngay khi kết thúc mỗi mô hình
        del trainer
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Huấn luyện & suy luận Extractive QA (UIT-ViQuAD 2.0)")
    parser.add_argument("--model", required=True, choices=["mbert", "xlmr", "phobert", "viclsr"])
    parser.add_argument("--drive-root", default=None, help="Đường dẫn Google Drive trên Colab (tùy chọn)")
    parser.add_argument("--checkpoint-dir", default=None, help="Nạp checkpoint đã train để eval/predict")
    parser.add_argument("--no-train", action="store_true", help="Bỏ qua huấn luyện (dùng kèm --checkpoint-dir)")
    parser.add_argument("--no-eval", action="store_true", help="Bỏ qua đánh giá dev")
    parser.add_argument("--no-predict", action="store_true", help="Bỏ qua suy luận Private_Test_ref.json")
    parser.add_argument("--smoke-test", action="store_true", help="Chạy kiểm thử nhanh trên tập con nhỏ")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-eval-samples", type=int, default=None)
    parser.add_argument("--max-predict-samples", type=int, default=None)
    parser.add_argument("--epochs", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--optimize-metric", choices=["f1", "exact"], default="f1")
    parser.add_argument("--threshold", type=float, default=None, help="Ép ngưỡng No-Answer cố định (tùy chọn)")
    args = parser.parse_args()

    result = run_qa_pipeline(
        model_key=args.model,
        drive_root=args.drive_root,
        do_train=not args.no_train,
        do_eval=not args.no_eval,
        do_predict=not args.no_predict,
        checkpoint_dir=args.checkpoint_dir,
        max_train_samples=args.max_train_samples,
        max_eval_samples=args.max_eval_samples,
        max_predict_samples=args.max_predict_samples,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        optimize_metric=args.optimize_metric,
        null_score_diff_threshold=args.threshold,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
