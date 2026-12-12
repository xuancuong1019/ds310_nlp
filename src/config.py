"""Cấu hình đường dẫn, môi trường và tham số mô hình cho DS310 Lab 3 (UIT-ViQuAD 2.0).

Quy tắc chống rò rỉ dữ liệu:
- Module này CHỈ khai báo đường dẫn cho train.json, dev.json và Private_Test_ref.json.
- Không tham chiếu nhãn private test trong bất kỳ module nào thuộc Pha 1–4.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv

# Tự động nạp .env nếu tồn tại (không lỗi nếu thiếu)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_DRIVE_PROJECT_DIR = "/content/drive/MyDrive/ds310_nlp_lab03"

# 8 file dự đoán chính thức trên Private_Test_ref.json (7,301 mẫu)
PRIVATE_TEST_PREDICTION_FILES: Dict[str, str] = {
    "mbert": "mbert_pred.json",
    "xlmr": "xlmr_pred.json",
    "phobert": "phobert_pred.json",
    "viclsr": "viclsr_pred.json",
    "qwen25_zeroshot": "qwen25_zeroshot_pred.json",
    "qwen25_fewshot": "qwen25_fewshot_pred.json",
    "llama31_zeroshot": "llama31_zeroshot_pred.json",
    "llama31_fewshot": "llama31_fewshot_pred.json",
}

EXPECTED_PRIVATE_TEST_COUNT = 7301


def is_colab_env() -> bool:
    """Kiểm tra mã nguồn có đang chạy trong môi trường Google Colab không."""
    return "COLAB_GPU" in os.environ or Path("/content").exists()


@dataclass(frozen=True)
class ProjectPaths:
    """Tập hợp đường dẫn chuẩn hóa cho cả Local (Windows) và Google Colab."""

    project_root: Path
    data_root: Path
    output_root: Path
    configs_dir: Path

    @property
    def raw_data_dir(self) -> Path:
        return self.data_root / "raw"

    @property
    def processed_data_dir(self) -> Path:
        return self.data_root / "processed"

    @property
    def train_path(self) -> Path:
        return self.raw_data_dir / "train" / "train.json"

    @property
    def dev_path(self) -> Path:
        return self.raw_data_dir / "dev" / "dev.json"

    @property
    def private_test_ref_path(self) -> Path:
        return self.raw_data_dir / "test" / "Private_Test_ref.json"

    @property
    def train_segmented_path(self) -> Path:
        return self.processed_data_dir / "train_segmented.json"

    @property
    def dev_segmented_path(self) -> Path:
        return self.processed_data_dir / "dev_segmented.json"

    @property
    def private_test_segmented_path(self) -> Path:
        return self.processed_data_dir / "private_test_segmented.json"

    @property
    def models_config_path(self) -> Path:
        return self.configs_dir / "models.yaml"

    @property
    def few_shot_examples_path(self) -> Path:
        return self.configs_dir / "few_shot_examples.json"

    @property
    def checkpoints_dir(self) -> Path:
        return self.output_root / "checkpoints"

    @property
    def llm_cache_dir(self) -> Path:
        return self.output_root / "llm_cache"

    @property
    def metrics_dir(self) -> Path:
        return self.output_root / "metrics"

    @property
    def dev_predictions_dir(self) -> Path:
        return self.output_root / "predictions" / "dev"

    @property
    def private_test_predictions_dir(self) -> Path:
        return self.output_root / "predictions" / "private_test"

    @property
    def report_dir(self) -> Path:
        return self.output_root / "report"

    def ensure_output_dirs(self) -> None:
        """Tạo sẵn các thư mục đầu ra và dữ liệu đã tiền xử lý nếu chưa tồn tại."""
        for directory in (
            self.processed_data_dir,
            self.checkpoints_dir,
            self.llm_cache_dir,
            self.metrics_dir,
            self.dev_predictions_dir,
            self.private_test_predictions_dir,
            self.report_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def get_private_test_prediction_path(self, run_key: str) -> Path:
        """Trả về đường dẫn file dự đoán private test theo đúng tên chuẩn nộp bài."""
        if run_key not in PRIVATE_TEST_PREDICTION_FILES:
            valid = ", ".join(sorted(PRIVATE_TEST_PREDICTION_FILES.keys()))
            raise KeyError(f"run_key không hợp lệ: '{run_key}'. Giá trị hợp lệ: {valid}")
        return self.private_test_predictions_dir / PRIVATE_TEST_PREDICTION_FILES[run_key]


def resolve_project_paths(
    project_root: Optional[str | Path] = None,
    drive_root: Optional[str | Path] = None,
) -> ProjectPaths:
    """Xác định bộ đường dẫn dự án cho Local hoặc Colab + Google Drive.

    Trên Colab, nếu truyền `drive_root` (hoặc biến môi trường `DRIVE_PROJECT_DIR`
    trỏ tới thư mục Google Drive đã mount), `data/` và `outputs/` sẽ trỏ thẳng vào
    Google Drive để lưu bền vững qua các phiên GPU, trong khi `configs/` lấy từ repo.
    """
    root = Path(project_root).resolve() if project_root else PROJECT_ROOT
    configs_dir = root / "configs"

    effective_drive: Optional[Path] = None
    if drive_root is not None:
        effective_drive = Path(drive_root)
    elif is_colab_env():
        env_drive = Path(os.environ.get("DRIVE_PROJECT_DIR", DEFAULT_DRIVE_PROJECT_DIR))
        if env_drive.exists():
            effective_drive = env_drive

    if effective_drive is not None:
        data_root = effective_drive / "data"
        output_root = effective_drive / "outputs"
    else:
        data_root = Path(os.environ.get("DS310_DATA_DIR", str(root / "data")))
        output_root = Path(os.environ.get("DS310_OUTPUT_DIR", str(root / "outputs")))

    return ProjectPaths(
        project_root=root,
        data_root=data_root,
        output_root=output_root,
        configs_dir=configs_dir,
    )


def load_models_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Đọc toàn bộ cấu hình từ configs/models.yaml."""
    path = Path(config_path) if config_path else resolve_project_paths().models_config_path
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Cấu hình YAML không hợp lệ tại {path}")
    return data


def get_finetune_model_config(
    model_key: str,
    config_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Trả về cấu hình đã trộn (hardware + finetune_defaults + model-specific)."""
    cfg = load_models_config(config_path)
    models = cfg.get("finetune_models", {})
    if model_key not in models:
        valid = ", ".join(sorted(models.keys()))
        raise KeyError(f"Không tìm thấy mô hình fine-tuning '{model_key}'. Hợp lệ: {valid}")

    merged: Dict[str, Any] = {}
    merged.update(cfg.get("hardware", {}))
    merged.update(cfg.get("finetune_defaults", {}))
    merged.update(models[model_key])
    merged["model_key"] = model_key
    return merged


def get_llm_model_config(
    model_key: str,
    config_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Trả về cấu hình đã trộn (hardware + llm_defaults + llm-specific)."""
    cfg = load_models_config(config_path)
    models = cfg.get("llm_models", {})
    if model_key not in models:
        valid = ", ".join(sorted(models.keys()))
        raise KeyError(f"Không tìm thấy LLM '{model_key}'. Hợp lệ: {valid}")

    merged: Dict[str, Any] = {}
    merged.update(cfg.get("hardware", {}))
    merged.update(cfg.get("llm_defaults", {}))
    merged.update(models[model_key])
    merged["model_key"] = model_key
    return merged
