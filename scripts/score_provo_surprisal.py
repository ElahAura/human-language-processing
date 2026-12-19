#!/usr/bin/env python3
"""Score aligned PROVO tokens with the original WikiText-2 n-gram models.

Run from the human-language-processing repository root with the Python
interpreter from the statistical-language-model environment:

    python \\
        scripts/score_provo_surprisal.py

The script reads source data and alignment files, trains n-gram counts from
WikiText-2 training data only, and writes derived token- and AOI-level scores.
It does not modify the SQLite database or the original corpus files.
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


from project_paths import PROJECT_ROOT, LANGUAGE_MODEL_ROOT

ROOT = PROJECT_ROOT
LM_ROOT = LANGUAGE_MODEL_ROOT
LM_SOURCE = LM_ROOT / "src"
TRAIN_PATH = LM_ROOT / "data" / "raw" / "wikitext-2" / "train.parquet"
ALIGNMENT_PATH = ROOT / "data" / "processed" / "provo_lm_aoi_alignment.csv"
CANONICAL_PATH = ROOT / "data" / "processed" / "canonical_passage_texts.csv"

OUT_DATA = ROOT / "data" / "processed"
OUT_REPORTS = ROOT / "reports" / "results"

EXPECTED_PASSAGES = 55
EXPECTED_ALIGNED_TOKENS = 2741
MIN_FREQUENCY = 2


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"ERROR: {message}")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise SystemExit(f"Required input file not found: {path}")
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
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


def surprisal_bits(probability: float) -> float:
    if probability <= 0.0:
        return math.inf
    return -math.log2(probability)


def mle_probability(
    ngram: tuple[str, ...],
    ngram_counts: Counter,
    context_counts: dict[tuple[str, ...], int] | None,
    unigram_total: int,
) -> float:
    numerator = ngram_counts[ngram]
    if len(ngram) == 1:
        denominator = unigram_total
    else:
        assert context_counts is not None
        denominator = context_counts.get(ngram[:-1], 0)
    return numerator / denominator if denominator else 0.0


def format_context(tokens: tuple[str, ...]) -> str:
    return " ".join(tokens)


def summarize(values: list[float]) -> dict[str, float | int | None]:
    finite = sorted(v for v in values if math.isfinite(v))
    if not finite:
        return {
            "finite_n": 0,
            "mean_bits": None,
            "median_bits": None,
            "min_bits": None,
            "max_bits": None,
        }
    n = len(finite)
    if n % 2:
        median = finite[n // 2]
    else:
        median = (finite[n // 2 - 1] + finite[n // 2]) / 2
    return {
        "finite_n": n,
        "mean_bits": sum(finite) / n,
        "median_bits": median,
        "min_bits": finite[0],
        "max_bits": finite[-1],
    }


def main() -> None:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)

    require(ROOT.name == "human-language-processing",
            "Run this from the human-language-processing repository root.")
    require(LM_SOURCE.exists(), f"Language-model source not found: {LM_SOURCE}")
    require(TRAIN_PATH.exists(), f"WikiText-2 training file not found: {TRAIN_PATH}")
    require(ALIGNMENT_PATH.exists(), f"Alignment file not found: {ALIGNMENT_PATH}")
    require(CANONICAL_PATH.exists(), f"Canonical passage file not found: {CANONICAL_PATH}")

    # Import the exact functions used by the original language-model project.
    sys.path.insert(0, str(LM_SOURCE))
    try:
        from language_model.corpus import load_corpus
        from language_model.preprocessing import tokenize
        from language_model.vocabulary import (
            build_vocabulary,
            replace_unknown_tokens,
        )
        from language_model.ngrams import (
            START_TOKEN,
            count_all_ngrams,
        )
        from language_model.probability import build_context_counts
        from language_model.smoothing import laplace_probability
    except Exception as exc:
        raise SystemExit(
            "Could not import the original model modules. Run this script "
            "with a Python environment containing the statistical-language-model dependencies. "
            f"Import error: {exc}"
        )

    # ------------------------------------------------------------
    # 1. Validate alignment and canonical passage token sequences.
    # ------------------------------------------------------------
    alignment = read_csv(ALIGNMENT_PATH)
    canonical_rows = read_csv(CANONICAL_PATH)

    canonical = {}
    for row in canonical_rows:
        text_id = int(row["Text_ID"])
        canonical[text_id] = row

    require(len(canonical) == EXPECTED_PASSAGES,
            f"Expected {EXPECTED_PASSAGES} canonical passages; found {len(canonical)}.")

    by_text: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in alignment:
        require(row.get("Alignment_Status") == "matched",
                "Alignment file contains a non-matched row. Rebuild and inspect alignment first.")
        require(row.get("LM_Token_Position", "").strip() != "",
                "A matched alignment row has no LM token position.")
        text_id = int(row["Text_ID"])
        by_text[text_id].append(row)

    require(len(by_text) == EXPECTED_PASSAGES,
            f"Expected alignment rows for {EXPECTED_PASSAGES} passages; found {len(by_text)}.")

    ordered_by_text: dict[int, list[dict[str, str]]] = {}
    all_aligned_tokens = 0

    for text_id in sorted(canonical):
        rows = sorted(by_text[text_id], key=lambda r: int(r["LM_Token_Position"]))
        positions = [int(row["LM_Token_Position"]) for row in rows]
        require(positions == list(range(1, len(rows) + 1)),
                f"Text {text_id} has duplicated or missing LM token positions.")

        passage_text = canonical[text_id]["passage_text_normalized"]
        passage_tokens = tokenize(passage_text)
        alignment_tokens = [row["LM_Token"] for row in rows]

        require(alignment_tokens == passage_tokens,
                f"Text {text_id}: alignment tokens differ from re-tokenized canonical passage.")
        require(all(row["LM_Token"] == row["AOI_Token"] for row in rows),
                f"Text {text_id}: matched LM and AOI tokens are not identical.")

        ordered_by_text[text_id] = rows
        all_aligned_tokens += len(rows)

    require(all_aligned_tokens == EXPECTED_ALIGNED_TOKENS,
            f"Expected {EXPECTED_ALIGNED_TOKENS} aligned tokens; found {all_aligned_tokens}.")

    # ------------------------------------------------------------
    # 2. Rebuild the original WikiText-2 model from training data.
    # ------------------------------------------------------------
    raw_train_documents = load_corpus(TRAIN_PATH)
    train_documents = [
        tokens
        for document in raw_train_documents
        if isinstance(document, str) and document.strip()
        if (tokens := tokenize(document))
    ]

    vocabulary = build_vocabulary(
        train_documents,
        min_frequency=MIN_FREQUENCY,
    )
    train_documents = replace_unknown_tokens(train_documents, vocabulary)

    require("<UNK>" in vocabulary,
            "Training vocabulary does not contain <UNK>; check original preprocessing.")

    # The original project's prediction vocabulary includes </s> but not <s>.
    prediction_vocabulary_size = len(vocabulary) + 1

    all_counts = count_all_ngrams(train_documents)
    context_counts = {
        n: build_context_counts(all_counts[n])
        for n in (2, 3)
    }
    unigram_total = sum(all_counts[1].values())

    known_words = set(vocabulary) - {"<UNK>"}

    # ------------------------------------------------------------
    # 3. Score each aligned LM token using MLE and add-one Laplace.
    # ------------------------------------------------------------
    token_score_rows = []
    oov_type_counts = Counter()
    zero_mle_counts = Counter()
    surprisal_values = {
        f"{name}_{method}": []
        for name in ("unigram", "bigram", "trigram")
        for method in ("mle", "laplace")
    }

    for text_id in sorted(ordered_by_text):
        rows = ordered_by_text[text_id]
        original_tokens = [row["LM_Token"] for row in rows]
        model_tokens = replace_unknown_tokens([original_tokens], vocabulary)[0]

        # Left padding mirrors count_ngrams(): one or two <s> markers.
        padded = [START_TOKEN, START_TOKEN] + model_tokens

        for index, (source_row, original_token, model_token) in enumerate(
            zip(rows, original_tokens, model_tokens)
        ):
            oov = original_token not in known_words
            if oov:
                oov_type_counts[original_token] += 1

            grams = {
                1: (model_token,),
                2: (padded[index + 1], model_token),
                3: (padded[index], padded[index + 1], model_token),
            }

            score = dict(source_row)
            score["Model_Token"] = model_token
            score["Is_OOV"] = int(oov)
            score["Training_Vocabulary_Count"] = vocabulary.get(model_token, 0)
            score["Bigram_Context"] = grams[2][:-1][0]
            score["Trigram_Context"] = format_context(grams[3][:-1])

            for n, label in ((1, "unigram"), (2, "bigram"), (3, "trigram")):
                counts = all_counts[n]
                contexts = None if n == 1 else context_counts[n]
                gram = grams[n]

                p_mle = mle_probability(
                    gram, counts, contexts, unigram_total
                )
                p_laplace = laplace_probability(
                    gram,
                    counts,
                    {} if contexts is None else contexts,
                    prediction_vocabulary_size,
                )

                s_mle = surprisal_bits(p_mle)
                s_laplace = surprisal_bits(p_laplace)

                if p_mle == 0.0:
                    zero_mle_counts[label] += 1

                score[f"{label}_mle_probability"] = p_mle
                score[f"{label}_mle_surprisal_bits"] = s_mle
                score[f"{label}_laplace_probability"] = p_laplace
                score[f"{label}_laplace_surprisal_bits"] = s_laplace

                surprisal_values[f"{label}_mle"].append(s_mle)
                surprisal_values[f"{label}_laplace"].append(s_laplace)

            token_score_rows.append(score)

    require(len(token_score_rows) == all_aligned_tokens,
            "Token scoring row count does not equal aligned token count.")

    token_fields = list(alignment[0].keys()) + [
        "Model_Token", "Is_OOV", "Training_Vocabulary_Count",
        "Bigram_Context", "Trigram_Context",
    ]
    for label in ("unigram", "bigram", "trigram"):
        token_fields.extend([
            f"{label}_mle_probability",
            f"{label}_mle_surprisal_bits",
            f"{label}_laplace_probability",
            f"{label}_laplace_surprisal_bits",
        ])

    token_output = OUT_DATA / "provo_lm_token_surprisal.csv"
    write_csv(token_output, token_score_rows, token_fields)

    # ------------------------------------------------------------
    # 4. Aggregate token surprisal to eye-tracking AOI regions.
    # ------------------------------------------------------------
    by_region: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for row in token_score_rows:
        by_region[(int(row["Text_ID"]), row["IA_ID"])].append(row)

    region_rows = []
    for (text_id, ia_id), tokens in sorted(
        by_region.items(), key=lambda item: (item[0][0], int(item[0][1]))
    ):
        tokens.sort(key=lambda r: int(r["LM_Token_Position"]))
        first = tokens[0]

        result = {
            "Text_ID": text_id,
            "IA_ID": ia_id,
            "IA_LABEL_Raw": first["IA_LABEL_Raw"],
            "IA_LABEL_Normalized": first["IA_LABEL_Normalized"],
            "LM_Tokens": " ".join(row["LM_Token"] for row in tokens),
            "LM_Token_Positions": ";".join(
                row["LM_Token_Position"] for row in tokens
            ),
            "Number_of_LM_Tokens": len(tokens),
            "Is_Multiword_AOI": int(len(tokens) > 1),
            "Word_Unique_ID": first["Word_Unique_ID"],
            "Word_Number_Source": first["Word_Number_Source"],
            "Observation_Count": first["Observation_Count"],
            "Participant_Count": first["Participant_Count"],
            "Reconstruction_Method": first["Reconstruction_Method"],
            "OOV_Token_Count": sum(int(row["Is_OOV"]) for row in tokens),
        }

        for label in ("unigram", "bigram", "trigram"):
            for method in ("mle", "laplace"):
                values = [
                    float(row[f"{label}_{method}_surprisal_bits"])
                    for row in tokens
                ]
                total = (
                    math.inf if any(math.isinf(value) for value in values)
                    else sum(values)
                )
                result[f"{label}_{method}_region_surprisal_bits"] = total

        region_rows.append(result)

    region_fields = list(region_rows[0].keys()) if region_rows else []
    region_output = OUT_DATA / "provo_aoi_surprisal.csv"
    write_csv(region_output, region_rows, region_fields)

    # ------------------------------------------------------------
    # 5. Produce OOV, model, and scoring summaries.
    # ------------------------------------------------------------
    oov_rows = [
        {
            "Original_Token": token,
            "Occurrences_in_PROVO": count,
            "Mapped_Token": "<UNK>",
        }
        for token, count in sorted(
            oov_type_counts.items(), key=lambda item: (-item[1], item[0])
        )
    ]
    write_csv(
        OUT_REPORTS / "provo_lm_oov_types.csv",
        oov_rows,
        ["Original_Token", "Occurrences_in_PROVO", "Mapped_Token"],
    )

    summary_rows = []
    for label in ("unigram", "bigram", "trigram"):
        for method in ("mle", "laplace"):
            key = f"{label}_{method}"
            stats = summarize(surprisal_values[key])
            summary_rows.append({
                "Model": label,
                "Estimation": method,
                "Token_Count": len(surprisal_values[key]),
                "Zero_Probability_MLE_Count": (
                    zero_mle_counts[label] if method == "mle" else 0
                ),
                "Infinite_Surprisal_Count": sum(
                    math.isinf(value) for value in surprisal_values[key]
                ),
                **stats,
            })

    write_csv(
        OUT_REPORTS / "provo_lm_surprisal_summary.csv",
        summary_rows,
        [
            "Model", "Estimation", "Token_Count",
            "Zero_Probability_MLE_Count", "Infinite_Surprisal_Count",
            "finite_n", "mean_bits", "median_bits", "min_bits", "max_bits",
        ],
    )

    original_token_count = sum(len(row) for row in train_documents)
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_corpus": str(TRAIN_PATH),
        "training_file_sha256": sha256_file(TRAIN_PATH),
        "model_source": str(LM_SOURCE),
        "tokenizer": "Original statistical-language-model tokenizer",
        "minimum_training_frequency": MIN_FREQUENCY,
        "training_entries_in_source": len(raw_train_documents),
        "nonempty_training_documents": len(train_documents),
        "training_tokens_after_unk_mapping": original_token_count,
        "vocabulary_size_including_unk": len(vocabulary),
        "prediction_vocabulary_size_including_eos_excluding_bos": prediction_vocabulary_size,
        "ngram_unique_counts": {
            str(n): len(all_counts[n]) for n in (1, 2, 3)
        },
        "provo_passages": len(canonical),
        "provo_lexical_tokens": all_aligned_tokens,
        "provo_oov_token_count": sum(oov_type_counts.values()),
        "provo_oov_token_rate": (
            sum(oov_type_counts.values()) / all_aligned_tokens
            if all_aligned_tokens else 0.0
        ),
        "mle_zero_probability_events": dict(zero_mle_counts),
        "sequence_policy": (
            "Each PROVO passage is scored as one sequence with <s> padding; "
            "no internal sentence boundaries are added, matching the original tokenizer/model setup."
        ),
        "surprisal_units": "bits (negative log base 2 probability)",
        "laplace_vocabulary_size": prediction_vocabulary_size,
        "inputs": [str(ALIGNMENT_PATH), str(CANONICAL_PATH)],
        "outputs": [str(token_output), str(region_output)],
    }

    with (OUT_REPORTS / "provo_lm_scoring_metadata.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(metadata, handle, indent=2, ensure_ascii=False)

    # ------------------------------------------------------------
    # 6. Print checks and compact results.
    # ------------------------------------------------------------
    print("\n=== MODEL RECONSTRUCTION ===")
    print("Training source entries:", f"{len(raw_train_documents):,}")
    print("Nonempty training documents:", f"{len(train_documents):,}")
    print("Training tokens after vocabulary mapping:", f"{original_token_count:,}")
    print("Vocabulary size:", f"{len(vocabulary):,}")
    print("Prediction vocabulary size:", f"{prediction_vocabulary_size:,}")
    print("N-gram unique counts:", {n: len(all_counts[n]) for n in (1, 2, 3)})

    oov_count = sum(oov_type_counts.values())
    print("\n=== PROVO COVERAGE ===")
    print("Passages:", len(canonical))
    print("Aligned lexical tokens:", all_aligned_tokens)
    print("OOV tokens:", oov_count)
    print("OOV rate:", f"{100 * oov_count / all_aligned_tokens:.2f}%")
    print("Unique OOV types:", len(oov_type_counts))

    print("\n=== ZERO-PROBABILITY MLE EVENTS ===")
    for label in ("unigram", "bigram", "trigram"):
        print(f"{label}: {zero_mle_counts[label]:,} / {all_aligned_tokens:,}")

    print("\n=== MEAN TOKEN SURPRISAL (BITS; FINITE VALUES ONLY) ===")
    for row in summary_rows:
        mean = row["mean_bits"]
        value = "n/a" if mean is None else f"{mean:.4f}"
        print(f"{row['Model']:>7} {row['Estimation']:<8} {value}")

    print("\n=== OUTPUT FILES ===")
    print(token_output)
    print(region_output)
    print(OUT_REPORTS / "provo_lm_oov_types.csv")
    print(OUT_REPORTS / "provo_lm_surprisal_summary.csv")
    print(OUT_REPORTS / "provo_lm_scoring_metadata.json")
    print("\nPROVO surprisal scoring complete.")


if __name__ == "__main__":
    main()
