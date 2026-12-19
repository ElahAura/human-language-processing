#!/usr/bin/env python3
"""Audit exact contiguous lexical overlap between PROVO passages and WikiText-2 train.

This is a corpus-overlap diagnostic, not proof of semantic independence. It uses
exactly the tokenizer from the user's statistical-language-model repository.
The script does not modify any source file or database.
"""

from __future__ import annotations

import csv
import json
import sys
from bisect import bisect_right
from difflib import SequenceMatcher
from pathlib import Path

from project_paths import PROJECT_ROOT, LANGUAGE_MODEL_ROOT

ROOT = PROJECT_ROOT
LM_ROOT = LANGUAGE_MODEL_ROOT
TRAIN_PARQUET = LM_ROOT / "data/raw/wikitext-2/train.parquet"
PASSAGE_CSV = ROOT / "data/processed/canonical_passage_texts.csv"
OUTPUT_CSV = ROOT / "reports/results/provo_wikitext2_overlap_audit.csv"
OUTPUT_JSON = ROOT / "reports/results/provo_wikitext2_overlap_summary.json"
MIN_ANCHOR_TOKENS = 8

if not TRAIN_PARQUET.exists():
    raise SystemExit(f"WikiText-2 training file not found: {TRAIN_PARQUET}")
if not PASSAGE_CSV.exists():
    raise SystemExit(f"Canonical passage file not found: {PASSAGE_CSV}")

sys.path.insert(0, str(LM_ROOT / "src"))
try:
    from language_model.preprocessing import tokenize
except Exception as exc:
    raise SystemExit(f"Could not import the original model tokenizer: {exc}")

try:
    import pyarrow.parquet as pq
except Exception as exc:
    raise SystemExit(
        "PyArrow is required. Run this script with the statistical-language-model "
        f"environment's Python interpreter. Import error: {exc}"
    )

OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

# Read canonical normalized PROVO passage texts.
passages: list[dict] = []
with PASSAGE_CSV.open("r", newline="", encoding="utf-8") as handle:
    for row in csv.DictReader(handle):
        text_id = int(row["Text_ID"])
        passage_tokens = tokenize(row["passage_text_normalized"] or "")
        passages.append(
            {
                "text_id": text_id,
                "variant_id": row["passage_text_variant_id"],
                "tokens": passage_tokens,
            }
        )

if len(passages) != 55:
    raise SystemExit(f"Expected 55 canonical passages; found {len(passages)}")

# Load WikiText-2 training rows and apply the exact model tokenizer.
table = pq.read_table(TRAIN_PARQUET, columns=["text"])
raw_documents = table.column("text").to_pylist()
document_tokens: list[list[str]] = []
for value in raw_documents:
    document_tokens.append(tokenize(value or ""))

nonempty_documents = [i for i, tokens in enumerate(document_tokens) if tokens]
training_token_count = sum(len(tokens) for tokens in document_tokens)

# Construct a searchable corpus string, separated by a sentinel that cannot
# occur in the tokenizer's word tokens. Keep character boundaries per document.
parts: list[str] = []
doc_starts: list[int] = []
doc_ends: list[int] = []
char_cursor = 0
separator = "\n\x00\n"

for doc_index, tokens in enumerate(document_tokens):
    doc_text = " ".join(tokens)
    doc_starts.append(char_cursor)
    parts.append(doc_text)
    char_cursor += len(doc_text)
    doc_ends.append(char_cursor)
    if doc_index != len(document_tokens) - 1:
        parts.append(separator)
        char_cursor += len(separator)

search_corpus = "".join(parts)


def find_candidate_documents(anchor: str) -> set[int]:
    """Find documents containing this exact token-boundary-aware anchor."""
    found: set[int] = set()
    start_at = 0
    anchor_len = len(anchor)

    while True:
        pos = search_corpus.find(anchor, start_at)
        if pos < 0:
            break
        start_at = pos + 1

        doc_index = bisect_right(doc_starts, pos) - 1
        if doc_index < 0:
            continue

        end_pos = pos + anchor_len
        if pos < doc_starts[doc_index] or end_pos > doc_ends[doc_index]:
            continue

        left_boundary_ok = pos == doc_starts[doc_index] or search_corpus[pos - 1] == " "
        right_boundary_ok = end_pos == doc_ends[doc_index] or search_corpus[end_pos] == " "
        if left_boundary_ok and right_boundary_ok:
            found.add(doc_index)

    return found


results: list[dict] = []

for passage in passages:
    tokens = passage["tokens"]
    candidate_docs: set[int] = set()
    matched_anchor_positions: set[int] = set()
    full_passage_docs: set[int] = set()

    if len(tokens) >= MIN_ANCHOR_TOKENS:
        # Every unique k-token window is a candidate anchor. Matching anchors
        # are used to identify documents for a subsequent exact sequence check.
        seen_anchors: set[str] = set()
        for position in range(len(tokens) - MIN_ANCHOR_TOKENS + 1):
            anchor = " ".join(tokens[position : position + MIN_ANCHOR_TOKENS])
            if anchor in seen_anchors:
                continue
            seen_anchors.add(anchor)
            docs = find_candidate_documents(anchor)
            if docs:
                matched_anchor_positions.add(position)
                candidate_docs.update(docs)

    full_query = " ".join(tokens)
    if full_query:
        full_docs = find_candidate_documents(full_query)
        full_passage_docs.update(full_docs)
        candidate_docs.update(full_docs)

    best_size = 0
    best_doc = None
    best_passage_start = None
    best_train_start = None
    best_sequence = ""

    for doc_index in sorted(candidate_docs):
        doc_tokens = document_tokens[doc_index]
        matcher = SequenceMatcher(None, tokens, doc_tokens, autojunk=False)
        block = matcher.find_longest_match(
            0, len(tokens), 0, len(doc_tokens)
        )
        if block.size > best_size:
            best_size = block.size
            best_doc = doc_index
            best_passage_start = block.a
            best_train_start = block.b
            best_sequence = " ".join(tokens[block.a : block.a + block.size])

    if best_size == 0:
        status = "no_exact_8_token_overlap_found"
    elif best_size == len(tokens):
        status = "full_passage_exact_match"
    elif best_size >= 20:
        status = "substantial_exact_overlap_20plus_tokens"
    elif best_size >= MIN_ANCHOR_TOKENS:
        status = "exact_overlap_8_to_19_tokens"
    else:
        status = "candidate_only_no_verified_8_token_run"

    results.append(
        {
            "Text_ID": passage["text_id"],
            "Passage_Variant_ID": passage["variant_id"],
            "PROVO_Token_Count": len(tokens),
            "Candidate_WikiText_Document_Count": len(candidate_docs),
            "Matched_8gram_Anchor_Count": len(matched_anchor_positions),
            "Longest_Exact_Contiguous_Match_Tokens": best_size,
            "Longest_Match_Passage_Start_Token_1Based": (
                best_passage_start + 1 if best_passage_start is not None else ""
            ),
            "Longest_Match_WikiText_Row_0Based": (
                best_doc if best_doc is not None else ""
            ),
            "Longest_Match_WikiText_Start_Token_1Based": (
                best_train_start + 1 if best_train_start is not None else ""
            ),
            "Full_Passage_Exact_Match": bool(full_passage_docs),
            "Longest_Matching_Sequence": best_sequence,
            "Audit_Status": status,
        }
    )

fields = list(results[0].keys()) if results else []
with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(results)

summary = {
    "training_source_entries": len(raw_documents),
    "nonempty_training_documents": len(nonempty_documents),
    "training_tokens_before_vocabulary_mapping": training_token_count,
    "provo_passages": len(passages),
    "minimum_exact_anchor_length_tokens": MIN_ANCHOR_TOKENS,
    "passages_with_full_exact_match": sum(
        bool(r["Full_Passage_Exact_Match"]) for r in results
    ),
    "passages_with_20plus_contiguous_matching_tokens": sum(
        r["Longest_Exact_Contiguous_Match_Tokens"] >= 20 for r in results
    ),
    "passages_with_8_to_19_contiguous_matching_tokens": sum(
        MIN_ANCHOR_TOKENS <= r["Longest_Exact_Contiguous_Match_Tokens"] < 20
        for r in results
    ),
    "passages_with_no_exact_8_token_overlap_found": sum(
        r["Longest_Exact_Contiguous_Match_Tokens"] < MIN_ANCHOR_TOKENS
        for r in results
    ),
    "limitations": [
        "This checks exact contiguous token overlap after the original model tokenizer.",
        "No detected 8-token overlap does not rule out shorter, paraphrased, or source-level overlap.",
        "An overlap is a flag for inspection, not by itself proof of train-test leakage.",
        "WikiText row indices refer to original Parquet row order (zero-based).",
    ],
}

with OUTPUT_JSON.open("w", encoding="utf-8") as handle:
    json.dump(summary, handle, indent=2, ensure_ascii=False)

print("\n=== WIKITEXT-2 / PROVO OVERLAP AUDIT ===")
print("Training source entries:", summary["training_source_entries"])
print("Nonempty training documents:", summary["nonempty_training_documents"])
print("Training tokens:", summary["training_tokens_before_vocabulary_mapping"])
print("PROVO passages:", summary["provo_passages"])
print("Full exact passage matches:", summary["passages_with_full_exact_match"])
print("Passages with 20+ contiguous matching tokens:", summary["passages_with_20plus_contiguous_matching_tokens"])
print("Passages with 8–19 contiguous matching tokens:", summary["passages_with_8_to_19_contiguous_matching_tokens"])
print("Passages with no exact 8-token overlap found:", summary["passages_with_no_exact_8_token_overlap_found"])

print("\n=== PASSAGE-LEVEL RESULTS ===")
for row in results:
    if row["Longest_Exact_Contiguous_Match_Tokens"] >= MIN_ANCHOR_TOKENS:
        print(
            f"Text {row['Text_ID']:>2} | longest match "
            f"{row['Longest_Exact_Contiguous_Match_Tokens']:>2} tokens | "
            f"WikiText row {row['Longest_Match_WikiText_Row_0Based']} | "
            f"{row['Audit_Status']}"
        )
        print("  ", row["Longest_Matching_Sequence"])

print("\nOutput files:")
print(OUTPUT_CSV)
print(OUTPUT_JSON)
print("\nOverlap audit complete.")
