"""Thiết kế Prompt Strict Extractive Output (Zero-shot & Few-shot) và bộ trích xuất đáp án cho LLM.

Quy tắc:
- Ví dụ Few-shot bắt buộc đọc cố định từ `configs/few_shot_examples.json` (trích từ `train.json`).
- Ép LLM trả về đúng JSON một dòng `{"answer": "..."}` (hoặc `{"answer": ""}` khi không đủ thông tin),
  không giải thích, trích nguyên văn đoạn ngắn nhất từ `context`.
- Bộ parser đa tầng chịu lỗi: xử lý được JSON chuẩn, JSON trong markdown fence, JSON bị cắt cụt do
  `max_new_tokens`, câu từ chối tiếng Việt ("Không có thông tin", ...) và căn chỉnh hoa/thường theo `context`.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from src.data_utils import load_few_shot_examples

SYSTEM_PROMPT_VI = (
    "Bạn là hệ thống Đọc hiểu Trích xuất (Extractive Question Answering) tiếng Việt chính xác cao.\n"
    "Nhiệm vụ: Dựa DUY NHẤT vào Đoạn văn được cung cấp để trả lời Câu hỏi.\n"
    "Quy tắc bắt buộc:\n"
    "1. Nếu Đoạn văn có thông tin trả lời câu hỏi, hãy TRÍCH NGUYÊN VĂN cụm từ ngắn gọn nhất từ Đoạn văn "
    "(không diễn giải lại, không thêm bớt từ).\n"
    "2. Nếu Đoạn văn KHÔNG chứa đủ thông tin để trả lời hoặc câu hỏi chứa giả định sai so với Đoạn văn, "
    "hãy trả về chuỗi rỗng \"\".\n"
    "3. CHỈ xuất duy nhất một đối tượng JSON hợp lệ trên một dòng theo đúng định dạng: "
    "{\"answer\": \"<câu trả lời hoặc chuỗi rỗng>\"}. Không thêm markdown, không giải thích."
)

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_JSON_OBJECT_RE = re.compile(r"\{[^{}]*\}", re.DOTALL)
_ANSWER_KEY_COMPLETE_RE = re.compile(r'["\']answer["\']\s*:\s*"((?:[^"\\]|\\.)*)"', re.DOTALL)
_ANSWER_KEY_SINGLE_RE = re.compile(r"['\"]answer['\"]\s*:\s*'((?:[^'\\]|\\.)*)'", re.DOTALL)
_ANSWER_KEY_TRUNCATED_RE = re.compile(r'["\']answer["\']\s*:\s*"([^"\r\n]*)')
_LEADING_LABEL_RE = re.compile(
    r"^(?:đáp\s*án|câu\s*trả\s*lời|trả\s*lời|answer|kết\s*quả)\s*[:\-]\s*",
    re.IGNORECASE,
)

# Các mẫu cụm từ từ chối phổ biến khi LLM không tuân thủ tuyệt đối ""
_UNANSWERABLE_EXACT = {
    "",
    '""',
    "''",
    "null",
    "none",
    "n/a",
    "na",
    "không có",
    "không có thông tin",
    "không đủ thông tin",
    "không thể trả lời",
    "không được đề cập",
    "không có đáp án",
    "không rõ",
    "không xác định",
    "unanswerable",
    "no answer",
}

_UNANSWERABLE_PREFIXES = (
    "không có thông tin",
    "không đủ thông tin",
    "không thể trả lời",
    "đoạn văn không đề cập",
    "đoạn văn không chứa",
    "đoạn văn không cung cấp",
    "thông tin không được đề cập",
    "không được đề cập trong đoạn văn",
    "không có trong đoạn văn",
    "không tìm thấy thông tin",
)


def format_user_turn(context: str, question: str) -> str:
    """Định dạng nội dung 1 lượt `user` chuẩn gồm Đoạn văn và Câu hỏi."""
    ctx = (context or "").strip()
    q = (question or "").strip()
    return f"Đoạn văn:\n{ctx}\n\nCâu hỏi: {q}"


def format_assistant_json(answer: str) -> str:
    """Định dạng câu trả lời chuẩn JSON một dòng `{"answer": "..."}`."""
    return json.dumps({"answer": answer or ""}, ensure_ascii=False)


def build_qa_messages(
    context: str,
    question: str,
    mode: str = "zeroshot",
    few_shot_examples: Optional[Sequence[Dict[str, Any]]] = None,
    max_context_chars: Optional[int] = 4500,
) -> List[Dict[str, str]]:
    """Xây dựng danh sách chat messages cho `tokenizer.apply_chat_template`.

    Args:
        context: Đoạn văn nguồn.
        question: Câu hỏi cần trả lời.
        mode: `"zeroshot"` hoặc `"fewshot"`.
        few_shot_examples: Danh sách ví dụ cố định nạp từ `configs/few_shot_examples.json`
            (bắt buộc khi `mode="fewshot"`).
        max_context_chars: Giới hạn ký tự an toàn cho `context` đích nhằm tránh làm cắt mất
            phần câu hỏi cuối prompt nếu gặp đoạn văn ngoại lệ quá dài.
    """
    if mode not in ("zeroshot", "fewshot"):
        raise ValueError(f"mode phải là 'zeroshot' hoặc 'fewshot', nhận được: {mode!r}")

    target_ctx = (context or "").strip()
    if max_context_chars is not None and len(target_ctx) > max_context_chars:
        target_ctx = target_ctx[:max_context_chars]

    messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT_VI}]

    if mode == "fewshot":
        if not few_shot_examples:
            raise ValueError("Chế độ 'fewshot' yêu cầu truyền `few_shot_examples` từ configs/few_shot_examples.json.")
        for ex in few_shot_examples:
            messages.append(
                {
                    "role": "user",
                    "content": format_user_turn(str(ex["context"]), str(ex["question"])),
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": format_assistant_json(str(ex.get("answer", ""))),
                }
            )

    messages.append({"role": "user", "content": format_user_turn(target_ctx, question)})
    return messages


def render_prompt_text(
    tokenizer: Any,
    context: str,
    question: str,
    mode: str = "zeroshot",
    few_shot_examples: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Render danh sách messages thành chuỗi prompt đầu vào bằng `tokenizer.apply_chat_template`."""
    messages = build_qa_messages(
        context=context,
        question=question,
        mode=mode,
        few_shot_examples=few_shot_examples,
    )
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    # Fallback nếu tokenizer không có chat template
    parts = [f"System: {messages[0]['content']}"]
    for msg in messages[1:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        parts.append(f"{role}:\n{msg['content']}")
    parts.append("Assistant:\n")
    return "\n\n".join(parts)


def _is_unanswerable_phrase(text: str) -> bool:
    norm = unicodedata.normalize("NFC", text).strip().lower()
    norm_no_dot = norm.rstrip(".!?:; ")
    if norm_no_dot in _UNANSWERABLE_EXACT:
        return True
    return any(norm_no_dot.startswith(prefix) for prefix in _UNANSWERABLE_PREFIXES)


def _align_verbatim_with_context(answer: str, context: Optional[str]) -> str:
    """Nếu câu trả lời khớp nguyên văn (không phân biệt hoa/thường) trong `context`, giữ nguyên chữ gốc."""
    if not answer or not context:
        return answer
    ans_nfc = unicodedata.normalize("NFC", answer).strip()
    ctx_nfc = unicodedata.normalize("NFC", context)
    if ans_nfc in ctx_nfc:
        return ans_nfc
    idx = ctx_nfc.lower().find(ans_nfc.lower())
    if idx != -1:
        return ctx_nfc[idx : idx + len(ans_nfc)]
    return ans_nfc


def extract_answer_from_llm_response(
    raw_response: Optional[str],
    context: Optional[str] = None,
) -> str:
    """Trích xuất chuỗi đáp án sạch từ đầu ra thô của LLM.

    Thứ tự xử lý:
    1. Bỏ markdown code fence (` ```json ... ``` `).
    2. Parse JSON hoàn chỉnh (`{"answer": ...}`) hoặc khối `{...}` đầu tiên.
    3. Regex trích `"answer": "..."` (kể cả JSON bị cắt cụt ở cuối do `max_new_tokens`).
    4. Fallback văn bản thuần (lấy dòng đầu tiên, bỏ tiền tố `Đáp án:` và dấu ngoặc kép thừa).
    5. Quy đổi các cụm từ từ chối tiếng Việt/null sang `""`, và căn chỉnh hoa/thường theo `context`.
    """
    if raw_response is None:
        return ""

    text = unicodedata.normalize("NFC", str(raw_response)).strip()
    if not text:
        return ""

    cleaned = _CODE_FENCE_RE.sub("", text).strip()
    extracted: Optional[str] = None

    # Tầng 1: Parse JSON trực tiếp
    candidates_json = [cleaned]
    for m in _JSON_OBJECT_RE.finditer(cleaned):
        candidates_json.append(m.group(0))

    for cand in candidates_json:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "answer" in obj:
                val = obj["answer"]
                extracted = "" if val is None else str(val)
                break
        except Exception:
            continue

    # Tầng 2: Regex cho JSON không hoàn hảo / bị cắt cụt
    if extracted is None:
        m = _ANSWER_KEY_COMPLETE_RE.search(cleaned)
        if m:
            try:
                extracted = json.loads(f'"{m.group(1)}"')
            except Exception:
                extracted = m.group(1)
        else:
            m_single = _ANSWER_KEY_SINGLE_RE.search(cleaned)
            if m_single:
                extracted = m_single.group(1)
            else:
                m_trunc = _ANSWER_KEY_TRUNCATED_RE.search(cleaned)
                if m_trunc:
                    extracted = m_trunc.group(1).rstrip("}\\ \t")

    # Tầng 3: Fallback văn bản thuần
    if extracted is None:
        first_line = cleaned.splitlines()[0].strip()
        first_line = _LEADING_LABEL_RE.sub("", first_line).strip()
        if len(first_line) >= 2 and first_line[0] == first_line[-1] and first_line[0] in ('"', "'"):
            first_line = first_line[1:-1].strip()
        extracted = first_line

    extracted = " ".join(str(extracted).split()).strip()
    if _is_unanswerable_phrase(extracted):
        return ""

    return _align_verbatim_with_context(extracted, context)


def load_fixed_few_shot_examples(few_shot_path: str | Path) -> List[Dict[str, Any]]:
    """Nạp danh sách ví dụ Few-shot cố định từ `configs/few_shot_examples.json`."""
    return load_few_shot_examples(few_shot_path)
