#!/usr/bin/env python3
"""Tune a linearly interpolated trigram LM on WikiText-2 validation data
and score PROVO without tuning on PROVO outcomes.

Run from the human-language-processing repository root:

    python \\
        scripts/build_interpolated_provo_model.py

The script:
- Rebuilds the existing unigram/bigram/trigram MLE counts from WikiText-2
  training data using the original project's tokenizer and vocabulary code.
- Tunes lambda weights using WikiText-2 validation data only.
- Evaluates the selected weights once on WikiText-2 test data.
- Scores aligned PROVO tokens with the frozen interpolated model.
- Flags OOV targets and context contamination; it does not use PROVO reading
  times or predictability responses to tune the model.
- Does not modify source datasets, the PROVO SQLite database, or the original
  statistical-language-model repository.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np


from project_paths import PROJECT_ROOT, LANGUAGE_MODEL_ROOT

ROOT = PROJECT_ROOT
LM_ROOT = LANGUAGE_MODEL_ROOT
LM_SOURCE = LM_ROOT / "src"
CORPUS_DIR = LM_ROOT / "data" / "raw" / "wikitext-2"
TRAIN_PATH = CORPUS_DIR / "train.parquet"

ALIGNMENT_PATH = ROOT / "data" / "processed" / "provo_lm_aoi_alignment.csv"
CANONICAL_PATH = ROOT / "data" / "processed" / "canonical_passage_texts.csv"

OUT_DATA = ROOT / "data" / "processed"
OUT_REPORTS = ROOT / "reports" / "results"

EXPECTED_PROVO_PASSAGES = 55
EXPECTED_PROVO_TOKENS = 2741
MIN_FREQUENCY = 2
COARSE_STEP_PERCENT = 5
FINE_RADIUS_PERCENT = 5
FINE_STEP_PERCENT = 1

START_TOKEN = "<s>"
END_TOKEN = "</s>"
UNKNOWN_TOKEN = "<UNK>"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"ERROR: {message}")


def read_csv(path: Path) -> list[dict[str, str]]:
    require(path.exists(), f"Required input file not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Iterable[dict], fields: list[str]) -> None:
    rows = list(rows)
    all_fields = list(fields)
    extra_fields = sorted(
        {key for row in rows for key in row.keys()} - set(all_fields)
    )
    all_fields.extend(extra_fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_split(candidates: list[str], description: str) -> Path:
    found = [CORPUS_DIR / name for name in candidates if (CORPUS_DIR / name).exists()]
    if len(found) == 1:
        return found[0]
    if not found:
        names = ", ".join(candidates)
        raise SystemExit(
            f"Could not find {description} split in {CORPUS_DIR}. "
            f"Looked for: {names}"
        )
    preferred = [p for p in found if p.name == candidates[0]]
    if len(preferred) == 1:
        return preferred[0]
    raise SystemExit(
        f"Multiple possible {description} files found: {found}. "
        "Keep one or edit the candidate list at the top of the script."
    )


def load_tokenized_documents(load_corpus, tokenize, path: Path) -> tuple[list[str], list[list[str]]]:
    raw_documents = load_corpus(path)
    documents = [
        tokens
        for text in raw_documents
        if isinstance(text, str) and text.strip()
        if (tokens := tokenize(text))
    ]
    return raw_documents, documents


def interpolation_components(p1, p2, p3, count2, count3):
    """Use the next shorter distribution only when a history is absent.

    A known history with an unseen continuation must keep its MLE zero.
    Keep raw values separately for the unsmoothed baselines.
    """
    bigram = p2 if count2 else p1
    trigram = p3 if count3 else bigram
    return bigram, trigram


def build_probability_components(
    documents: list[list[str]],
    vocabulary: dict[str, int],
    ngram_counts: dict[int, Counter],
    context_counts: dict[int, dict[tuple[str, ...], int]],
    unigram_total: int,
) -> dict[str, np.ndarray | int]:
    """Return MLE unigram, bigram and trigram probabilities for every
    next-token event (including one EOS event per document).

    Documents are independent. Each begins with two <s> history markers.
    OOV tokens are mapped using the frozen training vocabulary.
    """
    known_words = set(vocabulary) - {UNKNOWN_TOKEN}
    p1_values: list[float] = []
    p2_values: list[float] = []
    p3_values: list[float] = []
    mix2_values: list[float] = []
    mix3_values: list[float] = []
    oov_target_flags: list[bool] = []
    lexical_target_flags: list[bool] = []

    for document in documents:
        mapped = [token if token in known_words else UNKNOWN_TOKEN for token in document]
        padded = [START_TOKEN, START_TOKEN] + mapped + [END_TOKEN]

        # j ranges over lexical tokens followed by the EOS target.
        for j in range(len(mapped) + 1):
            target = padded[j + 2]
            history1 = (padded[j + 1],)
            history2 = (padded[j], padded[j + 1])

            p1 = ngram_counts[1][(target,)] / unigram_total

            denominator2 = context_counts[2].get(history1, 0)
            numerator2 = ngram_counts[2][history1 + (target,)]
            p2 = numerator2 / denominator2 if denominator2 else 0.0

            denominator3 = context_counts[3].get(history2, 0)
            numerator3 = ngram_counts[3][history2 + (target,)]
            p3 = numerator3 / denominator3 if denominator3 else 0.0

            if p1 <= 0.0:
                raise SystemExit(
                    f"Unigram probability is zero for mapped target {target!r}. "
                    "Check the training vocabulary and n-gram counts."
                )

            p1_values.append(p1)
            p2_values.append(p2)
            p3_values.append(p3)
            mix2, mix3 = interpolation_components(
                p1, p2, p3, denominator2, denominator3
            )
            mix2_values.append(mix2)
            mix3_values.append(mix3)
            is_lexical = j < len(mapped)
            lexical_target_flags.append(is_lexical)
            oov_target_flags.append(
                bool(is_lexical and document[j] not in known_words)
            )

    return {
        "p1": np.asarray(p1_values, dtype=np.float64),
        "p2": np.asarray(p2_values, dtype=np.float64),
        "p3": np.asarray(p3_values, dtype=np.float64),
        "mix2": np.asarray(mix2_values, dtype=np.float64),
        "mix3": np.asarray(mix3_values, dtype=np.float64),
        "oov_target": np.asarray(oov_target_flags, dtype=bool),
        "lexical_target": np.asarray(lexical_target_flags, dtype=bool),
        "event_count": len(p1_values),
        "lexical_event_count": int(sum(lexical_target_flags)),
        "oov_count": int(sum(oov_target_flags)),
    }


def score_weights(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    weights: tuple[float, float, float],
) -> tuple[float, float, float]:
    """Return total negative log2 likelihood, cross-entropy and perplexity."""
    w1, w2, w3 = weights
    probabilities = w1 * p1 + w2 * p2 + w3 * p3
    if np.any(probabilities <= 0.0) or not np.all(np.isfinite(probabilities)):
        return math.inf, math.inf, math.inf
    total_bits = float(np.sum(-np.log2(probabilities), dtype=np.float64))
    cross_entropy = total_bits / len(probabilities)
    perplexity = 2.0 ** cross_entropy
    return total_bits, cross_entropy, perplexity


def generate_coarse_weights() -> list[tuple[int, int, int]]:
    weights = []
    for w1 in range(COARSE_STEP_PERCENT, 101, COARSE_STEP_PERCENT):
        for w2 in range(0, 101 - w1, COARSE_STEP_PERCENT):
            w3 = 100 - w1 - w2
            weights.append((w1, w2, w3))
    return weights


def generate_fine_weights(best: tuple[int, int, int]) -> list[tuple[int, int, int]]:
    best_w1, best_w2, _ = best
    candidates = set()
    for w1 in range(
        max(1, best_w1 - FINE_RADIUS_PERCENT),
        min(100, best_w1 + FINE_RADIUS_PERCENT) + 1,
        FINE_STEP_PERCENT,
    ):
        for w2 in range(
            max(0, best_w2 - FINE_RADIUS_PERCENT),
            min(100 - w1, best_w2 + FINE_RADIUS_PERCENT) + 1,
            FINE_STEP_PERCENT,
        ):
            w3 = 100 - w1 - w2
            if w3 >= 0:
                candidates.add((w1, w2, w3))
    candidates.add(best)
    return sorted(candidates)


def tune_weights(validation_components: dict) -> tuple[tuple[float, float, float], list[dict]]:
    p1 = validation_components["p1"]
    p2 = validation_components["mix2"]
    p3 = validation_components["mix3"]

    candidates: dict[tuple[int, int, int], str] = {}
    for weights in generate_coarse_weights():
        candidates[weights] = "coarse"

    coarse_results = []
    for weights in generate_coarse_weights():
        normalized = tuple(value / 100.0 for value in weights)
        _, cross_entropy, perplexity = score_weights(p1, p2, p3, normalized)
        coarse_results.append((cross_entropy, weights, perplexity))

    best_coarse = min(coarse_results, key=lambda row: (row[0], -row[1][2], -row[1][1]))
    for weights in generate_fine_weights(best_coarse[1]):
        candidates.setdefault(weights, "fine")

    results = []
    for weights, search_stage in candidates.items():
        normalized = tuple(value / 100.0 for value in weights)
        total_bits, cross_entropy, perplexity = score_weights(
            p1, p2, p3, normalized
        )
        results.append({
            "Search_Stage": search_stage,
            "Lambda_Unigram": normalized[0],
            "Lambda_Bigram": normalized[1],
            "Lambda_Trigram": normalized[2],
            "Validation_Event_Count_Including_EOS": len(p1),
            "Validation_Total_Surprisal_Bits": total_bits,
            "Validation_Cross_Entropy_Bits": cross_entropy,
            "Validation_Perplexity": perplexity,
        })

    results.sort(
        key=lambda row: (
            row["Validation_Cross_Entropy_Bits"],
            -row["Lambda_Trigram"],
            -row["Lambda_Bigram"],
        )
    )
    best_row = results[0]
    best_weights = (
        best_row["Lambda_Unigram"],
        best_row["Lambda_Bigram"],
        best_row["Lambda_Trigram"],
    )
    return best_weights, results


def evaluation_rows(split_name: str, components: dict, weights: tuple[float, float, float]) -> list[dict]:
    p1 = components["p1"]
    p2 = components["p2"]
    p3 = components["p3"]
    model_probabilities = {
        "Unigram_MLE": p1,
        "Bigram_MLE": p2,
        "Trigram_MLE": p3,
        "Interpolated_Trigram": (
            weights[0] * p1
            + weights[1] * components["mix2"]
            + weights[2] * components["mix3"]
        ),
    }

    rows = []
    for model_name, probabilities in model_probabilities.items():
        zero_count = int(np.sum(probabilities <= 0.0))
        finite = probabilities[probabilities > 0.0]
        finite_bits = -np.log2(finite) if len(finite) else np.asarray([])
        finite_mean = float(np.mean(finite_bits)) if len(finite_bits) else None
        all_cross_entropy = (
            math.inf if zero_count else float(np.mean(-np.log2(probabilities)))
        )
        all_perplexity = (
            math.inf if zero_count else 2.0 ** all_cross_entropy
        )
        rows.append({
            "Split": split_name,
            "Model": model_name,
            "Event_Count_Including_EOS": len(probabilities),
            "Lexical_Token_Count": components["lexical_event_count"],
            "OOV_Lexical_Token_Count": components["oov_count"],
            "Zero_Probability_Event_Count": zero_count,
            "Finite_Event_Mean_Surprisal_Bits": finite_mean,
            "Full_Corpus_Cross_Entropy_Bits": all_cross_entropy,
            "Perplexity": all_perplexity,
            "Lambda_Unigram": weights[0] if model_name == "Interpolated_Trigram" else "",
            "Lambda_Bigram": weights[1] if model_name == "Interpolated_Trigram" else "",
            "Lambda_Trigram": weights[2] if model_name == "Interpolated_Trigram" else "",
        })
    return rows


def main() -> None:
    require(ROOT.name == "human-language-processing",
            "Run this from the human-language-processing repository root.")
    require(LM_SOURCE.exists(), f"Original model source not found: {LM_SOURCE}")
    require(TRAIN_PATH.exists(), f"WikiText-2 training file not found: {TRAIN_PATH}")
    require(ALIGNMENT_PATH.exists(), f"PROVO alignment file not found: {ALIGNMENT_PATH}")
    require(CANONICAL_PATH.exists(), f"Canonical passage file not found: {CANONICAL_PATH}")

    validation_path = resolve_split(
        ["validation.parquet", "valid.parquet", "val.parquet", "dev.parquet"],
        "validation",
    )
    test_path = resolve_split(["test.parquet"], "test")

    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(LM_SOURCE))
    try:
        from language_model.corpus import load_corpus
        from language_model.preprocessing import tokenize
        from language_model.vocabulary import build_vocabulary, replace_unknown_tokens
        from language_model.ngrams import count_all_ngrams
        from language_model.probability import build_context_counts
    except Exception as exc:
        raise SystemExit(
            "Could not import the original model modules. Run with "
            "a Python environment containing the statistical-language-model dependencies. "
            f"Import error: {exc}"
        )

    # 1. Build vocabulary and n-gram counts from TRAIN only.
    raw_train, train_documents = load_tokenized_documents(load_corpus, tokenize, TRAIN_PATH)
    vocabulary = build_vocabulary(train_documents, min_frequency=MIN_FREQUENCY)
    train_mapped = replace_unknown_tokens(train_documents, vocabulary)
    ngram_counts = count_all_ngrams(train_mapped)
    context_counts = {
        n: build_context_counts(ngram_counts[n]) for n in (2, 3)
    }
    unigram_total = sum(ngram_counts[1].values())
    known_words = set(vocabulary) - {UNKNOWN_TOKEN}

    require(UNKNOWN_TOKEN in vocabulary, "Training vocabulary has no <UNK> token.")
    require(END_TOKEN in {gram[0] for gram in ngram_counts[1]},
            "End-of-document token </s> is absent from unigram counts.")

    # 2. Prepare validation and test using the frozen training vocabulary.
    raw_validation, validation_raw = load_tokenized_documents(
        load_corpus, tokenize, validation_path
    )
    raw_test, test_raw = load_tokenized_documents(load_corpus, tokenize, test_path)
    validation_documents = replace_unknown_tokens(validation_raw, vocabulary)
    test_documents = replace_unknown_tokens(test_raw, vocabulary)

    validation_components = build_probability_components(
        validation_raw, vocabulary, ngram_counts, context_counts, unigram_total
    )
    test_components = build_probability_components(
        test_raw, vocabulary, ngram_counts, context_counts, unigram_total
    )

    # 3. Tune weights using validation data only.
    best_weights, search_rows = tune_weights(validation_components)
    w1, w2, w3 = best_weights

    write_csv(
        OUT_REPORTS / "wikitext2_interpolation_weight_search.csv",
        search_rows,
        [
            "Search_Stage", "Lambda_Unigram", "Lambda_Bigram", "Lambda_Trigram",
            "Validation_Event_Count_Including_EOS", "Validation_Total_Surprisal_Bits",
            "Validation_Cross_Entropy_Bits", "Validation_Perplexity",
        ],
    )

    # 4. Evaluate the selected weights once on held-out TEST data.
    model_evaluation = []
    model_evaluation.extend(evaluation_rows("validation", validation_components, best_weights))
    model_evaluation.extend(evaluation_rows("test", test_components, best_weights))
    write_csv(
        OUT_REPORTS / "wikitext2_interpolation_evaluation.csv",
        model_evaluation,
        [
            "Split", "Model", "Event_Count_Including_EOS", "Lexical_Token_Count",
            "OOV_Lexical_Token_Count", "Zero_Probability_Event_Count",
            "Finite_Event_Mean_Surprisal_Bits", "Full_Corpus_Cross_Entropy_Bits",
            "Perplexity", "Lambda_Unigram", "Lambda_Bigram", "Lambda_Trigram",
        ],
    )

    # 5. Validate and read the PROVO alignment.
    alignment = read_csv(ALIGNMENT_PATH)
    canonical_rows = read_csv(CANONICAL_PATH)
    canonical = {int(row["Text_ID"]): row for row in canonical_rows}
    require(len(canonical) == EXPECTED_PROVO_PASSAGES,
            f"Expected {EXPECTED_PROVO_PASSAGES} canonical passages; found {len(canonical)}.")

    by_text: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in alignment:
        require(row.get("Alignment_Status") == "matched",
                "Alignment file contains an unmatched row. Rebuild and inspect first.")
        by_text[int(row["Text_ID"])].append(row)

    token_rows: list[dict] = []
    oov_counts: Counter = Counter()
    for text_id in sorted(canonical):
        require(text_id in by_text, f"No alignment rows for Text {text_id}.")
        passage_rows = sorted(
            by_text[text_id], key=lambda row: int(row["LM_Token_Position"])
        )
        positions = [int(row["LM_Token_Position"]) for row in passage_rows]
        require(positions == list(range(1, len(passage_rows) + 1)),
                f"Text {text_id} has duplicated or missing LM positions.")
        canonical_tokens = tokenize(canonical[text_id]["passage_text_normalized"])
        require([row["LM_Token"] for row in passage_rows] == canonical_tokens,
                f"Text {text_id}: alignment differs from canonical passage tokenization.")

        original_tokens = [row["LM_Token"] for row in passage_rows]
        mapped_tokens = [
            token if token in known_words else UNKNOWN_TOKEN
            for token in original_tokens
        ]
        padded = [START_TOKEN, START_TOKEN] + mapped_tokens
        oov_flags = [token not in known_words for token in original_tokens]

        for index, (source_row, original_token, model_token) in enumerate(
            zip(passage_rows, original_tokens, mapped_tokens)
        ):
            previous_1_oov = bool(index >= 1 and oov_flags[index - 1])
            previous_2_oov = bool(index >= 2 and oov_flags[index - 2])

            target = model_token
            history1 = (padded[index + 1],)
            history2 = (padded[index], padded[index + 1])

            p1 = ngram_counts[1][(target,)] / unigram_total
            denom2 = context_counts[2].get(history1, 0)
            p2 = ngram_counts[2][history1 + (target,)] / denom2 if denom2 else 0.0
            denom3 = context_counts[3].get(history2, 0)
            p3 = ngram_counts[3][history2 + (target,)] / denom3 if denom3 else 0.0
            mix2, mix3 = interpolation_components(p1, p2, p3, denom2, denom3)
            p_interp = w1 * p1 + w2 * mix2 + w3 * mix3

            require(p_interp > 0.0 and math.isfinite(p_interp),
                    f"Non-positive interpolated probability at Text {text_id}, token {index + 1}.")

            is_oov = oov_flags[index]
            if is_oov:
                oov_counts[original_token] += 1

            result = dict(source_row)
            result.update({
                "Model_Token": model_token,
                "Is_OOV": int(is_oov),
                "Previous_Token_Is_OOV": int(previous_1_oov),
                "Previous_Two_Tokens_Contain_OOV": int(previous_1_oov or previous_2_oov),
                "Bigram_Context_Contains_OOV": int(previous_1_oov),
                "Trigram_Context_Contains_OOV": int(previous_1_oov or previous_2_oov),
                "Training_Vocabulary_Count": vocabulary.get(model_token, 0),
                "Unigram_MLE_Probability": p1,
                "Bigram_MLE_Probability": p2,
                "Trigram_MLE_Probability": p3,
                "Unigram_MLE_Surprisal_Bits": -math.log2(p1) if p1 > 0 else math.inf,
                "Bigram_MLE_Surprisal_Bits": -math.log2(p2) if p2 > 0 else math.inf,
                "Trigram_MLE_Surprisal_Bits": -math.log2(p3) if p3 > 0 else math.inf,
                "Interpolated_Probability": p_interp,
                "Interpolated_Surprisal_Bits": -math.log2(p_interp),
                "Lambda_Unigram": w1,
                "Lambda_Bigram": w2,
                "Lambda_Trigram": w3,
            })
            token_rows.append(result)

    total_provo_tokens = len(token_rows)
    require(total_provo_tokens == EXPECTED_PROVO_TOKENS,
            f"Expected {EXPECTED_PROVO_TOKENS} aligned tokens; found {total_provo_tokens}.")

    token_fields = list(token_rows[0].keys()) if token_rows else []
    token_output = OUT_DATA / "provo_lm_token_surprisal_interpolated.csv"
    write_csv(token_output, token_rows, token_fields)

    # 6. Aggregate sequential surprisal within the actual AOI.
    by_region: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in token_rows:
        by_region[(int(row["Text_ID"]), str(row["IA_ID"]))].append(row)

    region_rows = []
    for (text_id, ia_id), rows in sorted(
        by_region.items(), key=lambda item: (item[0][0], int(item[0][1]))
    ):
        rows.sort(key=lambda row: int(row["LM_Token_Position"]))
        first = rows[0]
        region_rows.append({
            "Text_ID": text_id,
            "IA_ID": ia_id,
            "IA_LABEL_Raw": first.get("IA_LABEL_Raw", ""),
            "IA_LABEL_Normalized": first.get("IA_LABEL_Normalized", ""),
            "LM_Tokens": " ".join(row["LM_Token"] for row in rows),
            "LM_Token_Positions": ";".join(row["LM_Token_Position"] for row in rows),
            "Number_of_LM_Tokens": len(rows),
            "Is_Multiword_AOI": int(len(rows) > 1),
            "Word_Unique_ID": first.get("Word_Unique_ID", ""),
            "Word_Number_Source": first.get("Word_Number_Source", ""),
            "Observation_Count": first.get("Observation_Count", ""),
            "Participant_Count": first.get("Participant_Count", ""),
            "Reconstruction_Method": first.get("Reconstruction_Method", ""),
            "OOV_Token_Count": sum(int(row["Is_OOV"]) for row in rows),
            "Context_OOV_Token_Count": sum(
                int(row["Trigram_Context_Contains_OOV"]) for row in rows
            ),
            "Interpolated_AOI_Surprisal_Bits": sum(
                float(row["Interpolated_Surprisal_Bits"]) for row in rows
            ),
            "Lambda_Unigram": w1,
            "Lambda_Bigram": w2,
            "Lambda_Trigram": w3,
            "Is_Single_Token_AOI": int(len(rows) == 1),
        })

    region_output = OUT_DATA / "provo_aoi_surprisal_interpolated.csv"
    write_csv(region_output, region_rows, list(region_rows[0].keys()))

    # 7. OOV type list, PROVO summary, and full metadata.
    oov_rows = [
        {
            "Original_Token": token,
            "Occurrences_in_PROVO": count,
            "Mapped_Token": UNKNOWN_TOKEN,
        }
        for token, count in sorted(oov_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    oov_output = OUT_REPORTS / "provo_interpolated_oov_types.csv"
    write_csv(oov_output, oov_rows,
              ["Original_Token", "Occurrences_in_PROVO", "Mapped_Token"])

    surprisal_values = np.asarray(
        [float(row["Interpolated_Surprisal_Bits"]) for row in token_rows],
        dtype=np.float64,
    )
    clean_target_mask = np.asarray(
        [not bool(row["Is_OOV"]) for row in token_rows], dtype=bool
    )
    clean_context_mask = np.asarray(
        [
            not bool(row["Is_OOV"])
            and not bool(row["Trigram_Context_Contains_OOV"])
            for row in token_rows
        ], dtype=bool
    )

    def describe(values: np.ndarray) -> dict[str, float | int | None]:
        if len(values) == 0:
            return {"n": 0, "mean_bits": None, "median_bits": None, "sd_bits": None}
        return {
            "n": int(len(values)),
            "mean_bits": float(np.mean(values)),
            "median_bits": float(np.median(values)),
            "sd_bits": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }

    summary = {
        "all_tokens": describe(surprisal_values),
        "non_oov_targets": describe(surprisal_values[clean_target_mask]),
        "non_oov_targets_and_contexts": describe(surprisal_values[clean_context_mask]),
    }
    summary_rows = [
        {"Subset": name, **stats}
        for name, stats in summary.items()
    ]
    write_csv(
        OUT_REPORTS / "provo_interpolated_surprisal_summary.csv",
        summary_rows,
        ["Subset", "n", "mean_bits", "median_bits", "sd_bits"],
    )

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "method": "Linear interpolation with fallback for absent histories",
        "missing_history_policy": (
            "Use the bigram distribution if a trigram history is missing, "
            "then the unigram distribution if the bigram history is also missing. "
            "Raw MLE baseline columns are unchanged."
        ),
        "weights": {
            "lambda_unigram": w1,
            "lambda_bigram": w2,
            "lambda_trigram": w3,
            "sum": w1 + w2 + w3,
        },
        "weight_selection": (
            "Coarse 0.05 grid followed by local 0.01 grid refinement; "
            "minimized mean validation negative log2 likelihood including EOS events."
        ),
        "provo_not_used_for_tuning": True,
        "training_corpus": str(TRAIN_PATH),
        "training_sha256": sha256_file(TRAIN_PATH),
        "validation_corpus": str(validation_path),
        "validation_sha256": sha256_file(validation_path),
        "test_corpus": str(test_path),
        "test_sha256": sha256_file(test_path),
        "model_source": str(LM_SOURCE),
        "minimum_training_frequency": MIN_FREQUENCY,
        "training_entries_in_source": len(raw_train),
        "nonempty_training_documents": len(train_documents),
        "training_token_count_after_unk_mapping": sum(map(len, train_mapped)),
        "vocabulary_size_including_unk": len(vocabulary),
        "prediction_vocabulary_size_including_eos_excluding_bos": len(vocabulary) + 1,
        "ngram_unique_counts": {str(n): len(ngram_counts[n]) for n in (1, 2, 3)},
        "validation_entries_in_source": len(raw_validation),
        "validation_nonempty_documents": len(validation_documents),
        "validation_lexical_tokens": validation_components["lexical_event_count"],
        "validation_oov_lexical_tokens": validation_components["oov_count"],
        "test_entries_in_source": len(raw_test),
        "test_nonempty_documents": len(test_documents),
        "test_lexical_tokens": test_components["lexical_event_count"],
        "test_oov_lexical_tokens": test_components["oov_count"],
        "provo_passages": EXPECTED_PROVO_PASSAGES,
        "provo_lexical_tokens": total_provo_tokens,
        "provo_oov_tokens": int(sum(oov_counts.values())),
        "provo_oov_rate": float(sum(oov_counts.values()) / total_provo_tokens),
        "provo_oov_types": len(oov_counts),
        "oov_policy": (
            "OOV tokens mapped to <UNK>; target and preceding-context OOV flags "
            "are exported for sensitivity analyses. PROVO outcomes are not used in tuning."
        ),
        "sequence_policy": (
            "Each WikiText document and each PROVO passage is scored as an independent "
            "sequence with two <s> history markers; WikiText validation/test likelihood "
            "includes one </s> event per nonempty document."
        ),
        "surprisal_units": "bits (negative log base 2 probability)",
        "inputs": [str(ALIGNMENT_PATH), str(CANONICAL_PATH)],
        "outputs": [
            str(token_output), str(region_output), str(oov_output),
            str(OUT_REPORTS / "provo_interpolated_surprisal_summary.csv"),
            str(OUT_REPORTS / "wikitext2_interpolation_weight_search.csv"),
            str(OUT_REPORTS / "wikitext2_interpolation_evaluation.csv"),
        ],
    }
    metadata_path = OUT_REPORTS / "interpolated_model_metadata.json"
    with metadata_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

    # 8. Report compact, interpretable results.
    best_search = search_rows[0]
    print("\n=== TRAINING RECONSTRUCTION ===")
    print("Training source entries:", f"{len(raw_train):,}")
    print("Nonempty training documents:", f"{len(train_documents):,}")
    print("Training tokens after vocabulary mapping:", f"{sum(map(len, train_mapped)):,}")
    print("Vocabulary size:", f"{len(vocabulary):,}")
    print("Prediction vocabulary size:", f"{len(vocabulary) + 1:,}")
    print("N-gram unique counts:", {n: len(ngram_counts[n]) for n in (1, 2, 3)})

    print("\n=== VALIDATION-TUNED INTERPOLATION WEIGHTS ===")
    print(f"Lambda unigram: {w1:.2f}")
    print(f"Lambda bigram:  {w2:.2f}")
    print(f"Lambda trigram: {w3:.2f}")
    print(f"Weight sum:     {w1 + w2 + w3:.2f}")
    print("Best validation cross-entropy:", f"{best_search['Validation_Cross_Entropy_Bits']:.4f} bits/event")
    print("Best validation perplexity:", f"{best_search['Validation_Perplexity']:.4f}")

    print("\n=== WIKITEXT-2 EVALUATION ===")
    for row in model_evaluation:
        if row["Model"] == "Interpolated_Trigram":
            print(
                f"{row['Split']}: cross-entropy="
                f"{row['Full_Corpus_Cross_Entropy_Bits']:.4f} bits/event; "
                f"perplexity={row['Perplexity']:.4f}; "
                f"zero events={row['Zero_Probability_Event_Count']}"
            )

    print("\n=== PROVO SCORING ===")
    print("Aligned lexical tokens:", f"{total_provo_tokens:,}")
    print("OOV tokens:", f"{sum(oov_counts.values()):,}")
    print("OOV rate:", f"{100 * sum(oov_counts.values()) / total_provo_tokens:.2f}%")
    print("OOV types:", len(oov_counts))
    print("Mean interpolated surprisal, all tokens:", f"{summary['all_tokens']['mean_bits']:.4f} bits")
    print("Mean, non-OOV targets:", f"{summary['non_oov_targets']['mean_bits']:.4f} bits")
    print("Mean, non-OOV targets and contexts:", f"{summary['non_oov_targets_and_contexts']['mean_bits']:.4f} bits")

    print("\n=== OUTPUT FILES ===")
    for path in [
        token_output,
        region_output,
        oov_output,
        OUT_REPORTS / "provo_interpolated_surprisal_summary.csv",
        OUT_REPORTS / "wikitext2_interpolation_weight_search.csv",
        OUT_REPORTS / "wikitext2_interpolation_evaluation.csv",
        metadata_path,
    ]:
        print(path)
    print("\nInterpolated model tuning, evaluation, and PROVO scoring complete.")


if __name__ == "__main__":
    main()
