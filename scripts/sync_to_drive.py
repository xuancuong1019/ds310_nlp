"""Đồng bộ mã nguồn sạch từ GitHub repository sang thư mục nộp bài Google Drive.

Quy chế Google Drive (`/content/drive/MyDrive/ds310_nlp_lab03/`):
- Chứa đầy đủ: `src/`, `notebooks/`, `configs/`, `scripts/`, `requirements.txt`,
  `README.md`, `.env.example`, cùng `data/` và `outputs/` (được giữ nguyên trên Drive).
- TUYỆT ĐỐI KHÔNG sao chép `.env`, `.git/`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`,
  hoặc tài liệu nội bộ (`GEMINI.md`, `LAB3_SPEC.md`, `INSTRUCT.md`).
- Kèm chế độ kiểm tra danh mục nộp bài (đủ 8 file dự đoán 7,301 mẫu, không rò rỉ `.env`).

Ví dụ chạy trên Google Colab sau khi `git pull` repo:
    python scripts/sync_to_drive.py \\
        --source /content/ds310_nlp \\
        --dest /content/drive/MyDrive/ds310_nlp_lab03
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DEFAULT_DRIVE_PROJECT_DIR,
    EXPECTED_PRIVATE_TEST_COUNT,
    PRIVATE_TEST_PREDICTION_FILES,
)

SYNC_DIRS: Tuple[str, ...] = ("src", "notebooks", "configs", "scripts")
SYNC_FILES: Tuple[str, ...] = ("requirements.txt", "README.md", ".env.example", ".gitignore")

EXCLUDED_DIR_NAMES: Set[str] = {
    ".git",
    ".venv",
    "__pycache__",
    ".ipynb_checkpoints",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".agents",
}

EXCLUDED_FILE_NAMES: Set[str] = {
    ".env",
    "GEMINI.md",
    "LAB3_SPEC.md",
    "INSTRUCT.md",
    ".DS_Store",
    "Thumbs.db",
}

EXCLUDED_SUFFIXES: Set[str] = {".pyc", ".pyo", ".pyd", ".tmp", ".log"}


def _is_excluded(path: Path) -> bool:
    for part in path.parts:
        if part in EXCLUDED_DIR_NAMES:
            return True
    if path.name in EXCLUDED_FILE_NAMES:
        return True
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    return False


def sync_code_to_drive(
    source_dir: Path,
    dest_dir: Path,
    dry_run: bool = False,
    clean_dest_code: bool = False,
) -> Dict[str, List[str]]:
    """Đồng bộ chỉ các thư mục/file mã nguồn sạch từ `source_dir` sang `dest_dir`.

    Không bao giờ ghi đè hay xóa `data/` và `outputs/` tại `dest_dir`.
    """
    source = source_dir.resolve()
    dest = dest_dir.resolve()
    if source == dest:
        raise ValueError(f"Thư mục nguồn và đích trùng nhau: {source}")
    if not source.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục nguồn: {source}")

    copied: List[str] = []
    removed: List[str] = []
    skipped_missing: List[str] = []

    if not dry_run:
        dest.mkdir(parents=True, exist_ok=True)

    # 1. Đồng bộ các file cấp gốc trong whitelist
    for fname in SYNC_FILES:
        src_file = source / fname
        if not src_file.exists():
            skipped_missing.append(fname)
            continue
        dst_file = dest / fname
        copied.append(fname)
        if not dry_run:
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)

    # 2. Đồng bộ các thư mục mã nguồn trong whitelist
    for dname in SYNC_DIRS:
        src_sub = source / dname
        if not src_sub.exists():
            skipped_missing.append(f"{dname}/")
            continue

        dst_sub = dest / dname
        src_rel_files: Set[Path] = set()

        for item in sorted(src_sub.rglob("*")):
            if item.is_dir():
                continue
            rel_inside = item.relative_to(src_sub)
            if _is_excluded(rel_inside):
                continue
            src_rel_files.add(rel_inside)
            rel_from_root = str(Path(dname) / rel_inside)
            copied.append(rel_from_root)
            if not dry_run:
                target_file = dst_sub / rel_inside
                target_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(item, target_file)

        # Tùy chọn dọn file cũ không còn tồn tại trong repo nguồn (chỉ bên trong SYNC_DIRS)
        if clean_dest_code and dst_sub.exists():
            for existing in sorted(dst_sub.rglob("*")):
                if existing.is_dir():
                    continue
                rel_inside = existing.relative_to(dst_sub)
                if rel_inside not in src_rel_files:
                    removed.append(str(Path(dname) / rel_inside))
                    if not dry_run:
                        existing.unlink()

    # 3. Đảm bảo khung thư mục data/ và outputs/ tồn tại trên Drive (không chạm dữ liệu có sẵn)
    if not dry_run:
        for required_dir in (
            dest / "data" / "raw",
            dest / "data" / "processed",
            dest / "outputs" / "checkpoints",
            dest / "outputs" / "llm_cache",
            dest / "outputs" / "metrics",
            dest / "outputs" / "predictions" / "dev",
            dest / "outputs" / "predictions" / "private_test",
            dest / "outputs" / "report",
        ):
            required_dir.mkdir(parents=True, exist_ok=True)

    return {
        "copied": copied,
        "removed": removed,
        "skipped_missing": skipped_missing,
    }


def audit_submission_directory(dest_dir: Path) -> Dict[str, object]:
    """Kiểm tra mức độ sẵn sàng nộp bài của thư mục Google Drive."""
    dest = dest_dir.resolve()
    issues: List[str] = []
    warnings: List[str] = []

    # 1. Kiểm tra không có file bí mật .env
    if (dest / ".env").exists():
        issues.append("CRITICAL: Phát hiện file `.env` chứa bí mật trong thư mục nộp bài! Hãy xóa ngay.")
    for internal_doc in ("GEMINI.md", "LAB3_SPEC.md", "INSTRUCT.md"):
        if (dest / internal_doc).exists():
            warnings.append(f"Phát hiện tài liệu nội bộ `{internal_doc}` trong thư mục đích.")

    # 2. Kiểm tra đủ thành phần mã nguồn
    for req in ("src", "notebooks", "configs", "requirements.txt", "README.md", ".env.example"):
        if not (dest / req).exists():
            issues.append(f"Thiếu thành phần bắt buộc: `{req}`")

    # 3. Kiểm tra 8 file dự đoán chính thức trong outputs/predictions/private_test/
    pred_dir = dest / "outputs" / "predictions" / "private_test"
    pred_status: Dict[str, str] = {}
    ready_count = 0
    for key, fname in PRIVATE_TEST_PREDICTION_FILES.items():
        fp = pred_dir / fname
        if not fp.exists():
            pred_status[fname] = "MISSING"
            continue
        try:
            with fp.open("r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and len(data) == EXPECTED_PRIVATE_TEST_COUNT:
                pred_status[fname] = f"OK ({len(data)} preds)"
                ready_count += 1
            else:
                pred_status[fname] = f"INVALID_COUNT ({len(data) if isinstance(data, dict) else type(data).__name__})"
                issues.append(f"File `{fname}` không đủ {EXPECTED_PRIVATE_TEST_COUNT} dự đoán.")
        except Exception as exc:
            pred_status[fname] = f"CORRUPT ({exc})"
            issues.append(f"File `{fname}` lỗi JSON: {exc}")

    # 4. Kiểm tra bảng đánh giá & báo cáo Pha 5
    final_results_csv = dest / "outputs" / "metrics" / "final_8models_private_test_results.csv"
    report_pngs = list((dest / "outputs" / "report").glob("*.png")) if (dest / "outputs" / "report").exists() else []

    return {
        "dest_dir": str(dest),
        "code_structure_ok": len(issues) == 0,
        "predictions_ready": f"{ready_count}/{len(PRIVATE_TEST_PREDICTION_FILES)}",
        "prediction_files": pred_status,
        "final_metrics_csv_exists": final_results_csv.exists(),
        "report_charts_count": len(report_pngs),
        "issues": issues,
        "warnings": warnings,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Đồng bộ mã nguồn sạch từ GitHub sang Google Drive nộp bài DS310 Lab 3."
    )
    parser.add_argument(
        "--source",
        default=str(PROJECT_ROOT),
        help="Thư mục gốc repo nguồn (mặc định: thư mục gốc dự án hiện tại).",
    )
    parser.add_argument(
        "--dest",
        default=DEFAULT_DRIVE_PROJECT_DIR,
        help=f"Thư mục Google Drive đích (mặc định: {DEFAULT_DRIVE_PROJECT_DIR}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ liệt kê các file sẽ đồng bộ mà không ghi ra ổ đĩa.",
    )
    parser.add_argument(
        "--clean-dest-code",
        action="store_true",
        help="Xóa file mã nguồn cũ bên trong src/notebooks/configs/scripts đích không còn trong repo (giữ nguyên data/ và outputs/).",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Chỉ kiểm tra mức độ sẵn sàng nộp bài tại --dest mà không sao chép.",
    )
    args = parser.parse_args()

    source_path = Path(args.source)
    dest_path = Path(args.dest)

    if not args.audit_only:
        sync_res = sync_code_to_drive(
            source_dir=source_path,
            dest_dir=dest_path,
            dry_run=args.dry_run,
            clean_dest_code=args.clean_dest_code,
        )
        prefix = "[DRY-RUN] " if args.dry_run else ""
        print(f"{prefix}Đã đồng bộ {len(sync_res['copied'])} file từ `{source_path}` -> `{dest_path}`.")
        if sync_res["removed"]:
            print(f"{prefix}Đã dọn {len(sync_res['removed'])} file cũ: {sync_res['removed']}")
        if sync_res["skipped_missing"]:
            print(f"{prefix}Bỏ qua mục chưa có ở nguồn: {sync_res['skipped_missing']}")

    if not args.dry_run:
        audit = audit_submission_directory(dest_path)
        print("\n=== KIỂM TRA DANH MỤC NỘP BÀI ===")
        print(json.dumps(audit, ensure_ascii=False, indent=2))
        if audit["issues"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
