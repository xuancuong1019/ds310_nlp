"""QuestionAnsweringTrainer kế thừa `transformers.Trainer` cho luồng SQuAD 2.0.

Cho phép gọi `evaluate()` trực tiếp sau mỗi epoch trên tập `dev` (tự động chạy
`post_process_function` trên `(eval_examples, eval_dataset)` để tính EM/F1 thật
và chọn checkpoint tốt nhất theo `metric_for_best_model="f1"`), đồng thời hỗ trợ
`predict()` trên `Private_Test_ref.json` mà không cần nhãn.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

try:
    from transformers import Trainer
    from transformers.trainer_utils import PredictionOutput

    HAS_TRANSFORMERS = True
except ImportError:  # Cho phép import/kiểm tra tĩnh ở môi trường local chưa cài torch/transformers
    Trainer = object  # type: ignore[misc, assignment]
    PredictionOutput = Any  # type: ignore[misc, assignment]
    HAS_TRANSFORMERS = False


class QuestionAnsweringTrainer(Trainer):  # type: ignore[misc]
    """Trainer chuyên biệt cho Extractive Question Answering (UIT-ViQuAD 2.0)."""

    def __init__(
        self,
        *args: Any,
        eval_examples: Optional[Any] = None,
        post_process_function: Optional[Callable[..., Any]] = None,
        **kwargs: Any,
    ) -> None:
        if not HAS_TRANSFORMERS:
            raise ImportError(
                "Cần cài đặt `transformers` và `torch` (trên Google Colab) để khởi tạo QuestionAnsweringTrainer."
            )
        super().__init__(*args, **kwargs)
        self.eval_examples = eval_examples
        self.post_process_function = post_process_function

    def _run_eval_loop(
        self,
        dataset: Any,
        description: str,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> Any:
        eval_dataloader = self.get_eval_dataloader(dataset)
        compute_metrics = self.compute_metrics
        self.compute_metrics = None
        eval_loop = (
            self.prediction_loop
            if getattr(self.args, "use_legacy_prediction_loop", False)
            else self.evaluation_loop
        )
        try:
            output = eval_loop(
                eval_dataloader,
                description=description,
                prediction_loss_only=False,
                ignore_keys=ignore_keys,
                metric_key_prefix=metric_key_prefix,
            )
        finally:
            self.compute_metrics = compute_metrics
        return output

    def evaluate(
        self,
        eval_dataset: Optional[Any] = None,
        eval_examples: Optional[Any] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "eval",
    ) -> Dict[str, float]:
        eval_dataset = self.eval_dataset if eval_dataset is None else eval_dataset
        eval_examples = self.eval_examples if eval_examples is None else eval_examples

        # Lưu giữ các cột metadata (`example_id`, `offset_mapping`) trước khi dataloader bỏ cột thừa
        output = self._run_eval_loop(
            dataset=eval_dataset,
            description="Evaluation",
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        if self.post_process_function is not None and self.compute_metrics is not None:
            eval_preds = self.post_process_function(eval_examples, eval_dataset, output.predictions)
            metrics = self.compute_metrics(eval_preds)

            # Gắn tiền tố metric_key_prefix (mặc định "eval_") để Trainer theo dõi load_best_model_at_end
            prefixed_metrics: Dict[str, float] = {}
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    full_key = key if key.startswith(f"{metric_key_prefix}_") else f"{metric_key_prefix}_{key}"
                    prefixed_metrics[full_key] = float(value)

            self.log(prefixed_metrics)
            self.control = self.callback_handler.on_evaluate(
                self.args, self.state, self.control, prefixed_metrics
            )
            return prefixed_metrics

        self.log(output.metrics)
        self.control = self.callback_handler.on_evaluate(
            self.args, self.state, self.control, output.metrics
        )
        return output.metrics

    def predict(
        self,
        predict_dataset: Any,
        predict_examples: Optional[Any] = None,
        ignore_keys: Optional[List[str]] = None,
        metric_key_prefix: str = "test",
    ) -> Any:
        output = self._run_eval_loop(
            dataset=predict_dataset,
            description="Prediction",
            ignore_keys=ignore_keys,
            metric_key_prefix=metric_key_prefix,
        )

        if self.post_process_function is None or predict_examples is None:
            return output

        return self.post_process_function(
            predict_examples,
            predict_dataset,
            output.predictions,
            stage=metric_key_prefix,
        )
