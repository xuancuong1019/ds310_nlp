"""Slow-tokenizer offset adapter và sliding window cho PhoBERT (`vinai/phobert-base-v2`).

`PhobertTokenizer` là slow tokenizer (không hỗ trợ `return_offsets_mapping=True`
hay `return_overflowing_tokens=True`) và có `max_position_embeddings = 258`
(giới hạn chuỗi thực dụng `max_seq_length = 256`, `doc_stride = 64`).

Module này sinh ra các feature huấn luyện và suy luận theo đúng schema của
HuggingFace Fast Tokenizer (`input_ids`, `attention_mask`, `start_positions`,
`end_positions`, `example_id`, `offset_mapping`) để dùng chung hoàn toàn với
`src/utils_qa.py`, `src/trainer_qa.py` và `src/threshold_tuning.py`.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.data_utils import repair_answer_start_offset

_WORD_PATTERN = re.compile(r"\S+")


def _strip_subword_markers(token: str) -> str:
    """Loại bỏ ký hiệu nối subword của PhoBERT (`@@`) hoặc các slow tokenizer khác."""
    piece = token
    if piece.endswith("@@"):
        piece = piece[:-2]
    if piece.startswith("##"):
        piece = piece[2:]
    if piece.startswith("▁") or piece.startswith("Ġ"):
        piece = piece[1:]
    return piece


def _infer_pair_layout(tokenizer: Any) -> Tuple[int, int, int, int]:
    """Suy ra bố cục special tokens cho cặp (question, context) trực tiếp từ tokenizer.

    Trả về `(num_prefix_before_q, num_between_q_and_c, num_suffix_after_c, num_total_special)`.
    Ví dụ:
    - PhoBERT / RoBERTa (`<s> Q </s> </s> C </s>`): `(1, 2, 1, 4)`
    - BERT (`[CLS] Q [SEP] C [SEP]`): `(1, 1, 1, 3)`
    """
    q_sentinel = -10101
    c_sentinel = -20202
    probe = tokenizer.build_inputs_with_special_tokens([q_sentinel], [c_sentinel])
    q_pos = probe.index(q_sentinel)
    c_pos = probe.index(c_sentinel)
    num_prefix = q_pos
    num_between = c_pos - q_pos - 1
    num_suffix = len(probe) - c_pos - 1
    return num_prefix, num_between, num_suffix, len(probe) - 2


def tokenize_context_with_offsets(
    context: str,
    tokenizer: Any,
) -> Tuple[List[int], List[Tuple[int, int]]]:
    """Tách `context` thành `(token_ids, char_offsets)` chính xác tới từng ký tự.

    Mỗi từ phân tách bởi khoảng trắng (đã tách từ VnCoreNLP như `Hà_Nội`) được
    tokenize riêng bằng `tokenizer.tokenize(word)` rồi ánh xạ ngược vị trí ký tự
    của từng BPE subword (`@@`) vào đoạn `[word_start, word_end)` trong `context`.
    """
    token_ids: List[int] = []
    offsets: List[Tuple[int, int]] = []
    unk_token = getattr(tokenizer, "unk_token", "<unk>")

    for match in _WORD_PATTERN.finditer(context):
        word = match.group(0)
        w_start, w_end = match.start(), match.end()
        subwords = tokenizer.tokenize(word)
        if not subwords:
            subwords = [unk_token]

        sub_ids = tokenizer.convert_tokens_to_ids(subwords)
        if isinstance(sub_ids, int):
            sub_ids = [sub_ids]

        cursor = w_start
        n_sub = len(subwords)
        for idx, (sub_tok, sub_id) in enumerate(zip(subwords, sub_ids)):
            is_last = idx == n_sub - 1
            if sub_tok == unk_token:
                sub_start = min(cursor, w_end)
                sub_end = w_end if is_last else min(w_end, max(sub_start + 1, w_start + ((idx + 1) * len(word)) // n_sub))
                cursor = sub_end
            else:
                piece = _strip_subword_markers(sub_tok)
                if not piece:
                    sub_start = min(cursor, w_end)
                    sub_end = w_end if is_last else sub_start
                else:
                    rel_cursor = cursor - w_start
                    found_rel = word.find(piece, rel_cursor)
                    if found_rel == -1:
                        found_rel = word.lower().find(piece.lower(), rel_cursor)
                    if found_rel != -1:
                        sub_start = w_start + found_rel
                        sub_end = min(w_end, sub_start + len(piece))
                        cursor = sub_end
                    else:
                        sub_start = min(cursor, w_end)
                        sub_end = w_end if is_last else min(w_end, sub_start + len(piece))
                        cursor = sub_end

                if is_last and sub_end < w_end:
                    sub_end = w_end

            token_ids.append(int(sub_id))
            offsets.append((sub_start, sub_end))

    return token_ids, offsets


def _iter_context_windows(
    c_ids: Sequence[int],
    c_offsets: Sequence[Tuple[int, int]],
    max_context_tokens: int,
    doc_stride: int,
) -> List[Tuple[List[int], List[Tuple[int, int]]]]:
    """Chia chuỗi token context thành các cửa sổ trượt có chồng lấp `doc_stride`."""
    if max_context_tokens <= 0:
        raise ValueError(f"max_context_tokens phải > 0, nhận được {max_context_tokens}")

    total_len = len(c_ids)
    if total_len == 0:
        return [([], [])]

    step = max(1, max_context_tokens - min(doc_stride, max_context_tokens - 1))
    windows: List[Tuple[List[int], List[Tuple[int, int]]]] = []
    start = 0
    while start < total_len:
        end = min(start + max_context_tokens, total_len)
        windows.append((list(c_ids[start:end]), list(c_offsets[start:end])))
        if end >= total_len:
            break
        start += step
    return windows


def _encode_single_window(
    tokenizer: Any,
    q_ids: Sequence[int],
    c_ids_slice: Sequence[int],
    c_offsets_slice: Sequence[Tuple[int, int]],
    layout: Tuple[int, int, int, int],
    max_seq_length: int,
    pad_to_max_length: bool,
    non_context_offset: Optional[Tuple[int, int]],
) -> Tuple[List[int], List[int], List[Optional[List[int]]], int, int]:
    """Đóng gói một cửa sổ trượt thành `(input_ids, attention_mask, offset_mapping, ctx_start, ctx_end)`."""
    num_prefix, num_between, _num_suffix, _num_special = layout
    input_ids = list(tokenizer.build_inputs_with_special_tokens(list(q_ids), list(c_ids_slice)))
    seq_len = len(input_ids)
    attention_mask = [1] * seq_len

    ctx_token_start = num_prefix + len(q_ids) + num_between
    ctx_token_end = ctx_token_start + len(c_ids_slice) - 1

    offset_mapping: List[Optional[List[int]]] = [
        None if non_context_offset is None else [non_context_offset[0], non_context_offset[1]]
        for _ in range(seq_len)
    ]
    for i, (s_char, e_char) in enumerate(c_offsets_slice):
        offset_mapping[ctx_token_start + i] = [int(s_char), int(e_char)]

    if pad_to_max_length and seq_len < max_seq_length:
        pad_id = getattr(tokenizer, "pad_token_id", 1)
        if pad_id is None:
            pad_id = 0
        pad_len = max_seq_length - seq_len
        input_ids.extend([int(pad_id)] * pad_len)
        attention_mask.extend([0] * pad_len)
        offset_mapping.extend(
            [None if non_context_offset is None else [non_context_offset[0], non_context_offset[1]]]
            * pad_len
        )

    return input_ids, attention_mask, offset_mapping, ctx_token_start, ctx_token_end


def prepare_phobert_train_features(
    examples: Dict[str, List[Any]],
    tokenizer: Any,
    max_seq_length: int = 256,
    doc_stride: int = 64,
    max_query_length: int = 64,
    pad_to_max_length: bool = False,
) -> Dict[str, List[Any]]:
    """Chuẩn bị feature huấn luyện QA SQuAD 2.0 cho PhoBERT (tương thích `Dataset.map(batched=True)`)."""
    layout = _infer_pair_layout(tokenizer)
    _num_prefix, _num_between, _num_suffix, num_special = layout
    cls_token_id = getattr(tokenizer, "cls_token_id", getattr(tokenizer, "bos_token_id", 0))

    out_input_ids: List[List[int]] = []
    out_attention_mask: List[List[int]] = []
    out_start_positions: List[int] = []
    out_end_positions: List[int] = []

    questions = examples["question"]
    contexts = examples["context"]
    answers_list = examples["answers"]

    for question, context, answers in zip(questions, contexts, answers_list):
        q_text = (question or "").strip()
        c_text = context or ""

        q_ids = tokenizer.encode(q_text, add_special_tokens=False)[:max_query_length]
        max_context_tokens = max_seq_length - len(q_ids) - num_special
        if max_context_tokens <= 16:
            q_ids = q_ids[: max(1, max_seq_length - num_special - 32)]
            max_context_tokens = max_seq_length - len(q_ids) - num_special

        c_ids, c_offsets = tokenize_context_with_offsets(c_text, tokenizer)
        windows = _iter_context_windows(c_ids, c_offsets, max_context_tokens, doc_stride)

        ans_texts = answers.get("text", []) if isinstance(answers, dict) else []
        ans_starts = answers.get("answer_start", []) if isinstance(answers, dict) else []
        has_answer = len(ans_texts) > 0 and len(ans_starts) > 0 and str(ans_texts[0]) != ""

        if has_answer:
            ans_text = str(ans_texts[0])
            start_char = repair_answer_start_offset(c_text, ans_text, int(ans_starts[0]))
            end_char = start_char + len(ans_text)
        else:
            start_char, end_char = -1, -1

        for c_ids_slice, c_offsets_slice in windows:
            input_ids, attention_mask, offsets, token_start_index, token_end_index = _encode_single_window(
                tokenizer=tokenizer,
                q_ids=q_ids,
                c_ids_slice=c_ids_slice,
                c_offsets_slice=c_offsets_slice,
                layout=layout,
                max_seq_length=max_seq_length,
                pad_to_max_length=pad_to_max_length,
                non_context_offset=(0, 0),
            )
            cls_index = input_ids.index(cls_token_id) if cls_token_id in input_ids else 0

            if (not has_answer) or (len(c_ids_slice) == 0):
                start_pos = cls_index
                end_pos = cls_index
            else:
                win_start_char = offsets[token_start_index][0]
                win_end_char = offsets[token_end_index][1]
                # Nếu đáp án không nằm trọn trong cửa sổ này -> gán về CLS (nhãn không có đáp án cho cửa sổ)
                if not (win_start_char <= start_char and win_end_char >= end_char):
                    start_pos = cls_index
                    end_pos = cls_index
                else:
                    t_start = token_start_index
                    while t_start <= token_end_index and offsets[t_start][0] <= start_char:
                        t_start += 1
                    start_pos = max(token_start_index, t_start - 1)

                    t_end = token_end_index
                    while t_end >= token_start_index and offsets[t_end][1] >= end_char:
                        t_end -= 1
                    end_pos = min(token_end_index, t_end + 1)

                    if end_pos < start_pos:
                        end_pos = start_pos

            out_input_ids.append(input_ids)
            out_attention_mask.append(attention_mask)
            out_start_positions.append(int(start_pos))
            out_end_positions.append(int(end_pos))

    return {
        "input_ids": out_input_ids,
        "attention_mask": out_attention_mask,
        "start_positions": out_start_positions,
        "end_positions": out_end_positions,
    }


def prepare_phobert_validation_features(
    examples: Dict[str, List[Any]],
    tokenizer: Any,
    max_seq_length: int = 256,
    doc_stride: int = 64,
    max_query_length: int = 64,
    pad_to_max_length: bool = False,
) -> Dict[str, List[Any]]:
    """Chuẩn bị feature suy luận/đánh giá cho PhoBERT (tương thích `Dataset.map(batched=True)`).

    Các vị trí không thuộc context trong `offset_mapping` được gán `None` để
    `src/utils_qa.py` bỏ qua khi trích xuất span ứng viên.
    """
    layout = _infer_pair_layout(tokenizer)
    _num_prefix, _num_between, _num_suffix, num_special = layout

    out_input_ids: List[List[int]] = []
    out_attention_mask: List[List[int]] = []
    out_example_ids: List[str] = []
    out_offset_mappings: List[List[Optional[List[int]]]] = []

    ids = examples["id"]
    questions = examples["question"]
    contexts = examples["context"]

    for ex_id, question, context in zip(ids, questions, contexts):
        q_text = (question or "").strip()
        c_text = context or ""

        q_ids = tokenizer.encode(q_text, add_special_tokens=False)[:max_query_length]
        max_context_tokens = max_seq_length - len(q_ids) - num_special
        if max_context_tokens <= 16:
            q_ids = q_ids[: max(1, max_seq_length - num_special - 32)]
            max_context_tokens = max_seq_length - len(q_ids) - num_special

        c_ids, c_offsets = tokenize_context_with_offsets(c_text, tokenizer)
        windows = _iter_context_windows(c_ids, c_offsets, max_context_tokens, doc_stride)

        for c_ids_slice, c_offsets_slice in windows:
            input_ids, attention_mask, offsets, _ctx_start, _ctx_end = _encode_single_window(
                tokenizer=tokenizer,
                q_ids=q_ids,
                c_ids_slice=c_ids_slice,
                c_offsets_slice=c_offsets_slice,
                layout=layout,
                max_seq_length=max_seq_length,
                pad_to_max_length=pad_to_max_length,
                non_context_offset=None,
            )
            out_input_ids.append(input_ids)
            out_attention_mask.append(attention_mask)
            out_example_ids.append(str(ex_id))
            out_offset_mappings.append(offsets)

    return {
        "input_ids": out_input_ids,
        "attention_mask": out_attention_mask,
        "example_id": out_example_ids,
        "offset_mapping": out_offset_mappings,
    }
