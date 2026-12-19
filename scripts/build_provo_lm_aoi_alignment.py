#!/usr/bin/env python3
"""Build a provenance-preserving alignment between PROVO AOIs and LM tokens.

Reads database/provo.db in read-only mode. Writes derived CSVs under
 data/processed/ and reports/results/. It does not modify the source database.

Run from the human-language-processing repository root:
    python scripts/build_provo_lm_aoi_alignment.py
"""

import sys
import csv
import sqlite3
from pathlib import Path
from collections import defaultdict, Counter
from difflib import SequenceMatcher


from project_paths import PROJECT_ROOT, LANGUAGE_MODEL_ROOT

ROOT = PROJECT_ROOT
DB = ROOT / "database" / "provo.db"
LM_SOURCE = LANGUAGE_MODEL_ROOT / "src"

OUT_DATA = ROOT / "data" / "processed"
OUT_REPORTS = ROOT / "reports" / "results"

OUT_DATA.mkdir(parents=True, exist_ok=True)
OUT_REPORTS.mkdir(parents=True, exist_ok=True)

if not DB.exists():
    raise SystemExit(f"Database not found: {DB}. Run this from the repository root.")

if not LM_SOURCE.exists():
    raise SystemExit(f"Statistical language model source not found: {LM_SOURCE}")

sys.path.insert(0, str(LM_SOURCE))
try:
    from language_model.preprocessing import tokenize
except Exception as exc:
    raise SystemExit(
        "Could not import the original model tokenizer from "
        f"{LM_SOURCE}: {exc}"
    )


def write_csv(path: Path, rows, fields):
    """Write rows while preserving any additional fields in the records."""
    rows = list(rows)
    all_fields = list(fields)
    extra_fields = sorted(
        {key for row in rows for key in row.keys()} - set(all_fields)
    )
    all_fields.extend(extra_fields)

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=all_fields)
        writer.writeheader()
        writer.writerows(rows)


def require(condition: bool, message: str):
    if not condition:
        raise SystemExit(message)


# Open the original SQLite database read-only.
con = sqlite3.connect(f"{DB.resolve().as_uri()}?mode=ro", uri=True)
con.row_factory = sqlite3.Row

try:
    # --------------------------------------------------------
    # 1. Select the canonical passage version for each text.
    # --------------------------------------------------------
    variants = con.execute("""
        SELECT passage_text_variant_id, text_id, passage_text
        FROM passage_text_variants
        ORDER BY text_id, passage_text_variant_id
    """).fetchall()

    variants_by_text = defaultdict(list)
    for variant in variants:
        variants_by_text[variant["text_id"]].append(variant)

    canonical = {}
    for text_id, versions in variants_by_text.items():
        if text_id == 27:
            chosen = [
                v for v in versions
                if v["passage_text_variant_id"] == 27
            ]
            require(
                len(chosen) == 1,
                "Could not uniquely select Text 27 Variant 27. "
                "Inspect passage_text_variants before continuing."
            )
            canonical[text_id] = chosen[0]
        elif len(versions) == 1:
            canonical[text_id] = versions[0]
        else:
            raise SystemExit(
                f"Unexpected multiple passage versions for Text {text_id}; "
                "select the canonical version explicitly before continuing."
            )

    require(
        len(canonical) == 55,
        f"Expected 55 canonical passages; found {len(canonical)}."
    )

    # --------------------------------------------------------
    # 2. Make explicit, traceable text normalizations.
    # --------------------------------------------------------
    normalization_manifest = []
    canonical_passages = {}

    for text_id, row in sorted(canonical.items()):
        raw_text = row["passage_text"] or ""
        normalized_text = raw_text
        note = ""

        if text_id == 36:
            require(
                raw_text.count("Ñ") == 1,
                "Unexpected Text 36 encoding. Inspect the raw text first."
            )
            normalized_text = raw_text.replace("Ñ", "—")
            note = "Inferred em-dash correction; raw text retained."
        elif text_id in (45, 54):
            require(
                raw_text.count("Õ") == 1,
                f"Unexpected apostrophe encoding in Text {text_id}."
            )
            normalized_text = raw_text.replace("Õ", "'")
            note = "Inferred apostrophe correction; raw text retained."

        canonical_passages[text_id] = {
            "variant_id": row["passage_text_variant_id"],
            "raw": raw_text,
            "normalized": normalized_text,
        }

        if normalized_text != raw_text:
            normalization_manifest.append({
                "text_id": text_id,
                "passage_variant_id": row["passage_text_variant_id"],
                "source": "passage_text",
                "location": "",
                "raw_value": raw_text,
                "normalized_value": normalized_text,
                "decision": note,
            })

    # Record the unused alternative version of Text 27.
    for variant in variants_by_text[27]:
        if variant["passage_text_variant_id"] != 27:
            normalization_manifest.append({
                "text_id": 27,
                "passage_variant_id": variant["passage_text_variant_id"],
                "source": "passage_text",
                "location": "",
                "raw_value": variant["passage_text"],
                "normalized_value": "",
                "decision": (
                    "Not selected: alternative Text 27 version contains "
                    "corrupted apostrophe encoding."
                ),
            })

    # --------------------------------------------------------
    # 3. Retrieve one stable record per Text_ID / IA_ID.
    # --------------------------------------------------------
    regions = con.execute("""
        SELECT
            Text_ID,
            IA_ID,
            MIN(IA_LABEL) AS IA_LABEL,
            COUNT(DISTINCT IA_LABEL) AS label_variants,
            MIN(Word_Unique_ID) AS Word_Unique_ID,
            COUNT(DISTINCT Word_Unique_ID) AS uid_variants,
            MIN(Word_Number) AS Word_Number,
            COUNT(DISTINCT Word_Number) AS position_variants,
            MIN(Word) AS Word,
            COUNT(DISTINCT Word) AS word_variants,
            MIN(Word_Cleaned) AS Word_Cleaned,
            COUNT(DISTINCT Word_Cleaned) AS cleaned_variants,
            COUNT(*) AS observation_count,
            COUNT(DISTINCT Participant_ID) AS participant_count
        FROM eye_tracking_observations
        GROUP BY Text_ID, IA_ID
        ORDER BY Text_ID, IA_ID
    """).fetchall()

    for region in regions:
        require(
            region["label_variants"] == 1,
            f"Text {region['Text_ID']} IA {region['IA_ID']} has multiple "
            "IA_LABEL values. Resolve this source inconsistency first."
        )

    # --------------------------------------------------------
    # 4. Correct the four documented AOI label anomalies.
    # --------------------------------------------------------
    aoi_overrides = {
        (27, 44): (
            "doesn?t", "doesn't",
            "Question mark interpreted as apostrophe."
        ),
        (36, 24): (
            "?", "—",
            "Punctuation-only region interpreted as em dash."
        ),
        (45, 28): (
            "women?s", "women's",
            "Question mark interpreted as apostrophe."
        ),
        (54, 27): (
            "bonds?", "bonds'",
            "Question mark interpreted as apostrophe."
        ),
    }

    eye_units = []
    nonlexical_regions = []

    for region in regions:
        text_id = region["Text_ID"]
        ia_id = region["IA_ID"]
        raw_label = region["IA_LABEL"] or ""
        normalized_label = raw_label
        normalization_note = ""

        override = aoi_overrides.get((text_id, ia_id))
        if override:
            expected, replacement, normalization_note = override
            require(
                raw_label.strip() == expected,
                f"Unexpected raw IA label for Text {text_id}, IA {ia_id}: "
                f"{raw_label!r}"
            )
            leading = raw_label[:len(raw_label) - len(raw_label.lstrip())]
            trailing = raw_label[len(raw_label.rstrip()):]
            normalized_label = leading + replacement + trailing

            normalization_manifest.append({
                "text_id": text_id,
                "passage_variant_id": canonical[text_id][
                    "passage_text_variant_id"
                ],
                "source": "IA_LABEL",
                "location": f"IA_ID={ia_id}",
                "raw_value": raw_label,
                "normalized_value": normalized_label,
                "decision": normalization_note,
            })

        raw_word = region["Word"]
        normalized_word = raw_word

        if (text_id, ia_id) == (45, 28) and raw_word == "women?s":
            normalized_word = "women's"
        elif (text_id, ia_id) == (54, 27) and raw_word == "bonds?":
            normalized_word = "bonds'"

        if normalized_word != raw_word:
            normalization_manifest.append({
                "text_id": text_id,
                "passage_variant_id": canonical[text_id][
                    "passage_text_variant_id"
                ],
                "source": "Word",
                "location": f"IA_ID={ia_id}",
                "raw_value": raw_word,
                "normalized_value": normalized_word,
                "decision": "Derived spelling correction; source unchanged.",
            })

        aoi_tokens = tokenize(normalized_label)
        region_info = {
            "text_id": text_id,
            "variant_id": canonical[text_id]["passage_text_variant_id"],
            "ia_id": ia_id,
            "ia_label_raw": raw_label,
            "ia_label_normalized": normalized_label,
            "word_unique_id": (
                region["Word_Unique_ID"]
                if region["uid_variants"] == 1 else None
            ),
            "word_number": (
                region["Word_Number"]
                if region["position_variants"] == 1 else None
            ),
            "word_raw": raw_word,
            "word_normalized": normalized_word,
            "word_cleaned": region["Word_Cleaned"],
            "observations": region["observation_count"],
            "participants": region["participant_count"],
            "normalization_note": normalization_note,
            "source_variation": (
                "yes" if (
                    region["uid_variants"] > 1
                    or region["position_variants"] > 1
                    or region["word_variants"] > 1
                    or region["cleaned_variants"] > 1
                ) else "no"
            ),
        }

        if not aoi_tokens:
            nonlexical_regions.append({
                **region_info,
                "status": "nonlexical_AOI",
            })
            continue

        for local_index, token in enumerate(aoi_tokens, start=1):
            eye_units.append({
                **region_info,
                "aoi_token": token,
                "aoi_token_index": local_index,
                "aoi_token_count": len(aoi_tokens),
                "is_multiword_aoi": len(aoi_tokens) > 1,
            })

    # --------------------------------------------------------
    # 5. Align each AOI token sequence with the canonical LM text.
    # --------------------------------------------------------
    alignment_rows = []
    alignment_summary = []

    for text_id in sorted(canonical):
        passage = canonical_passages[text_id]
        lm_tokens = tokenize(passage["normalized"])
        passage_eye_units = [
            unit for unit in eye_units if unit["text_id"] == text_id
        ]
        eye_tokens = [unit["aoi_token"] for unit in passage_eye_units]

        matcher = SequenceMatcher(
            None, eye_tokens, lm_tokens, autojunk=False
        )
        matched_count = 0
        aoi_only_count = 0
        lm_only_count = 0

        def add_eye_row(unit, status, eye_sequence_position,
                        lm_position=None, lm_token=""):
            alignment_rows.append({
                "Text_ID": text_id,
                "passage_text_variant_id": passage["variant_id"],
                "LM_Token_Position": lm_position,
                "LM_Token": lm_token,
                "AOI_Token": unit["aoi_token"],
                "AOI_Token_Sequence_Position": eye_sequence_position,
                "IA_ID": unit["ia_id"],
                "IA_LABEL_Raw": unit["ia_label_raw"],
                "IA_LABEL_Normalized": unit["ia_label_normalized"],
                "Token_Position_Within_AOI": unit["aoi_token_index"],
                "Tokens_In_AOI": unit["aoi_token_count"],
                "Is_Multiword_AOI": unit["is_multiword_aoi"],
                "Word_Unique_ID": unit["word_unique_id"],
                "Word_Number_Source": unit["word_number"],
                "Word_Raw": unit["word_raw"],
                "Word_Normalized": unit["word_normalized"],
                "Word_Cleaned": unit["word_cleaned"],
                "Observation_Count": unit["observations"],
                "Participant_Count": unit["participants"],
                "Source_Value_Variation": unit["source_variation"],
                "Normalization_Note": unit["normalization_note"],
                "Alignment_Status": status,
                "Reconstruction_Method": (
                    "Recovered from IA_LABEL and verified sequence alignment"
                    if unit["word_unique_id"] is None
                    else "Original AOI identifier; see multiword flag"
                ),
            })

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                for offset in range(i2 - i1):
                    add_eye_row(
                        passage_eye_units[i1 + offset],
                        "matched",
                        eye_sequence_position=i1 + offset + 1,
                        lm_position=j1 + offset + 1,
                        lm_token=lm_tokens[j1 + offset],
                    )
                matched_count += i2 - i1

            elif tag in ("delete", "replace"):
                for i in range(i1, i2):
                    add_eye_row(
                        passage_eye_units[i],
                        "AOI_only_unmatched",
                        eye_sequence_position=i + 1,
                    )
                    aoi_only_count += 1

            if tag in ("insert", "replace"):
                for j in range(j1, j2):
                    alignment_rows.append({
                        "Text_ID": text_id,
                        "passage_text_variant_id": passage["variant_id"],
                        "LM_Token_Position": j + 1,
                        "LM_Token": lm_tokens[j],
                        "AOI_Token": "",
                        "AOI_Token_Sequence_Position": "",
                        "IA_ID": "",
                        "IA_LABEL_Raw": "",
                        "IA_LABEL_Normalized": "",
                        "Token_Position_Within_AOI": "",
                        "Tokens_In_AOI": "",
                        "Is_Multiword_AOI": "",
                        "Word_Unique_ID": "",
                        "Word_Number_Source": "",
                        "Word_Raw": "",
                        "Word_Normalized": "",
                        "Word_Cleaned": "",
                        "Observation_Count": "",
                        "Participant_Count": "",
                        "Source_Value_Variation": "",
                        "Normalization_Note": "",
                        "Alignment_Status": "passage_token_unmatched",
                        "Reconstruction_Method": "",
                    })
                    lm_only_count += 1

        alignment_summary.append({
            "Text_ID": text_id,
            "Variant_ID": passage["variant_id"],
            "AOI_Lexical_Tokens": len(eye_tokens),
            "LM_Tokens": len(lm_tokens),
            "Exact_Matches": matched_count,
            "AOI_Only_Unmatched": aoi_only_count,
            "Passage_Only_Unmatched": lm_only_count,
            "Match_Percent": (
                round(100 * matched_count / len(lm_tokens), 2)
                if lm_tokens else 0
            ),
        })

    # --------------------------------------------------------
    # 6. Write derived outputs. Source database remains read-only.
    # --------------------------------------------------------
    write_csv(
        OUT_DATA / "provo_lm_aoi_alignment.csv",
        alignment_rows,
        [
            "Text_ID", "passage_text_variant_id",
            "LM_Token_Position", "LM_Token", "AOI_Token",
            "AOI_Token_Sequence_Position", "IA_ID",
            "IA_LABEL_Raw", "IA_LABEL_Normalized",
            "Token_Position_Within_AOI", "Tokens_In_AOI",
            "Is_Multiword_AOI", "Word_Unique_ID",
            "Word_Number_Source", "Word_Raw", "Word_Normalized",
            "Word_Cleaned", "Observation_Count", "Participant_Count",
            "Source_Value_Variation", "Normalization_Note",
            "Alignment_Status", "Reconstruction_Method",
        ],
    )

    write_csv(
        OUT_REPORTS / "provo_text_normalization_manifest.csv",
        normalization_manifest,
        [
            "text_id", "passage_variant_id", "source", "location",
            "raw_value", "normalized_value", "decision",
        ],
    )

    canonical_text_rows = [
        {
            "Text_ID": text_id,
            "passage_text_variant_id": canonical_passages[text_id]["variant_id"],
            "passage_text_raw": canonical_passages[text_id]["raw"],
            "passage_text_normalized": canonical_passages[text_id]["normalized"],
        }
        for text_id in sorted(canonical_passages)
    ]
    write_csv(
        OUT_DATA / "canonical_passage_texts.csv",
        canonical_text_rows,
        [
            "Text_ID", "passage_text_variant_id",
            "passage_text_raw", "passage_text_normalized",
        ],
    )

    write_csv(
        OUT_REPORTS / "provo_nonlexical_aoi_regions.csv",
        nonlexical_regions,
        [
            "text_id", "variant_id", "ia_id",
            "ia_label_raw", "ia_label_normalized",
            "word_unique_id", "word_number",
            "word_raw", "word_normalized", "word_cleaned",
            "observations", "participants", "normalization_note",
            "source_variation", "status",
        ],
    )

    write_csv(
        OUT_REPORTS / "provo_lm_aoi_alignment_summary.csv",
        alignment_summary,
        [
            "Text_ID", "Variant_ID", "AOI_Lexical_Tokens",
            "LM_Tokens", "Exact_Matches", "AOI_Only_Unmatched",
            "Passage_Only_Unmatched", "Match_Percent",
        ],
    )

finally:
    con.close()


# ------------------------------------------------------------
# 7. Print the QA summary.
# ------------------------------------------------------------
status_counts = Counter(
    row["Alignment_Status"] for row in alignment_rows
)

print("\n=== ALIGNMENT SUMMARY ===")
print("Canonical passages:", len(canonical_passages))
print("Lexical AOI tokens:", sum(
    row["AOI_Lexical_Tokens"] for row in alignment_summary
))
print("LM tokens:", sum(row["LM_Tokens"] for row in alignment_summary))
print("Exact matches:", sum(
    row["Exact_Matches"] for row in alignment_summary
))
print("AOI-only unmatched:", sum(
    row["AOI_Only_Unmatched"] for row in alignment_summary
))
print("Passage-only unmatched:", sum(
    row["Passage_Only_Unmatched"] for row in alignment_summary
))
print("Nonlexical AOI regions:", len(nonlexical_regions))
print("Alignment statuses:", dict(status_counts))

print("\n=== PASSAGES BELOW 100% ALIGNMENT ===")
low_alignment = [
    row for row in alignment_summary if row["Match_Percent"] < 100
]
if low_alignment:
    for row in low_alignment:
        print(row)
else:
    print("None")

print("\n=== MULTIWORD AOI REGIONS ===")
seen = set()
for unit in eye_units:
    key = (unit["text_id"], unit["ia_id"])
    if unit["is_multiword_aoi"] and key not in seen:
        seen.add(key)
        tokens = [
            other["aoi_token"] for other in eye_units
            if (other["text_id"], other["ia_id"]) == key
        ]
        print(
            f"Text {unit['text_id']} | IA {unit['ia_id']} | "
            f"{unit['ia_label_raw'].strip()!r} | LM tokens: {tokens}"
        )

print("\n=== OUTPUT FILES ===")
for output in [
    OUT_DATA / "provo_lm_aoi_alignment.csv",
    OUT_DATA / "canonical_passage_texts.csv",
    OUT_REPORTS / "provo_text_normalization_manifest.csv",
    OUT_REPORTS / "provo_nonlexical_aoi_regions.csv",
    OUT_REPORTS / "provo_lm_aoi_alignment_summary.csv",
]:
    print(output)

print("\nAlignment construction complete.")
