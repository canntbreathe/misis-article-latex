"""Paired recognition accuracy on identical complete cohorts, not AUROC."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import re

import numpy as np
from scipy.stats import binomtest

from nir_uq.io_utils import fingerprint, read_jsonl, sha256_file, write_json
from nir_uq.latex import NORMALIZER_VERSION, correctness, normalize, unwrap
from reproduce import edit_distance as edit_count


def token_units(text):
    value = normalize(text)
    # Invalid syntax is still tokenized as LaTeX commands/symbols, not as
    # individual backslash/command-name characters against gold command tokens.
    return value.tokens if value.ok else tuple(re.findall(r"\\(?:[A-Za-z]+|[^A-Za-z])|[^\s]", unwrap(text)))


def per_image(row):
    prediction = row["prediction"]
    failed = row.get("failure") is not None or prediction.get("failed", False)
    truncated = prediction.get("length_limit_reached", False)
    label = correctness(prediction["text"], row["reference"], truncated=bool(failed or truncated))
    first, second = token_units(prediction["text"]), token_units(row["reference"])
    distance = edit_count(first, second)
    return {**label, "id": row["id"], "dataset": row["dataset"],
            "distance": distance, "reference_tokens": len(second),
            "ned": distance / max(1, len(first), len(second)),
            "within_1_token": bool(not failed and not truncated and distance <= 1),
            "within_2_tokens": bool(not failed and not truncated and distance <= 2),
            "failed": bool(failed), "length_limit_reached": bool(truncated),
            "seconds": prediction.get("seconds")}


def load_complete(path):
    meta = json.loads(path.with_suffix(".meta.json").read_text())
    marker = json.loads(path.with_suffix(".completed.json").read_text())
    rows = read_jsonl(path)
    requested = meta["requested"]
    expected = {item["id"]: item["image_sha256"] for item in requested["cohort"]}
    config_hash = fingerprint(requested)
    if (len(rows) != len(expected) or {row["id"] for row in rows} != set(expected)
            or marker["count"] != len(rows) or marker["config_fingerprint"] != config_hash
            or marker["run_sha256"] != sha256_file(path)):
        raise ValueError("Incomplete or altered prediction file")
    if any(row["config_fingerprint"] != config_hash or row["image_sha256"] != expected[row["id"]] for row in rows):
        raise ValueError("Predictions do not match source protocol")
    return sorted(rows, key=lambda x: x["id"]), meta


def compare(runs, *, repetitions=2000, seed=7):
    if not runs or repetitions < 0:
        raise ValueError("Need runs and bootstrap>=0")
    names = list(runs)
    first = runs[names[0]]
    expected = [(row["id"], row["image_sha256"], row["reference"], row["dataset"]) for row in first]
    for name, rows in runs.items():
        actual = [(row["id"], row["image_sha256"], row["reference"], row["dataset"]) for row in rows]
        if actual != expected or len(set(row["id"] for row in rows)) != len(rows):
            raise ValueError(f"Different images, references or order for {name}; no comparison allowed")
    audited = {name: [per_image(row) for row in rows] for name, rows in runs.items()}
    datasets = sorted({row["dataset"] for row in first})
    arrays = {name: np.array([row["normalized_match"] for row in audited[name]], dtype=float) for name in names}
    dataset_index = {dataset: np.array([i for i, row in enumerate(first) if row["dataset"] == dataset]) for dataset in datasets}
    summaries = {}
    for dataset, index in {**dataset_index, "ALL": np.arange(len(first))}.items():
        summaries[dataset] = {}
        for name in names:
            items = [audited[name][i] for i in index]
            timings = [row["seconds"] for row in items if row["seconds"] is not None]
            summaries[dataset][name] = {
                "n": len(items), "correct": int(arrays[name][index].sum()),
                "normalized_exact_match": float(arrays[name][index].mean()),
                "strict_exact_match": float(np.mean([row["strict_match"] for row in items])),
                "token_error_rate": sum(row["distance"] for row in items) / max(1, sum(row["reference_tokens"] for row in items)),
                "mean_normalized_edit_distance": float(np.mean([row["ned"] for row in items])),
                "within_1_canonical_token": float(np.mean([row["within_1_token"] for row in items])),
                "within_2_canonical_tokens": float(np.mean([row["within_2_tokens"] for row in items])),
                "failures": sum(row["failed"] for row in items),
                "length_limits_reached": sum(row["length_limit_reached"] for row in items),
                "unsupported_predictions": sum(not row["prediction_normalizable"] for row in items),
                "unsupported_references": sum(not row["reference_normalizable"] for row in items),
                "mean_seconds_excluding_load": float(np.mean(timings)) if timings else None,
                "p95_seconds_excluding_load": float(np.quantile(timings, .95)) if timings else None,
            }
    # Resample the same image indices for ALL methods, separately within years.
    rng = np.random.default_rng(seed)
    accuracy_draws = {name: [] for name in names}
    for _ in range(repetitions):
        sampled = [rng.choice(index, size=len(index), replace=True) for index in dataset_index.values()]
        for name in names:
            accuracy_draws[name].append(float(np.mean([arrays[name][index].mean() for index in sampled])))
    interval = lambda values: np.quantile(values, [.025, .975]).tolist() if len(values) else [None, None]
    macro = {name: {"normalized_exact_match": float(np.mean([arrays[name][index].mean() for index in dataset_index.values()])),
                    "ci95_stratified_paired_bootstrap": interval(accuracy_draws[name])} for name in names}
    paired = []
    for first_name, second_name in itertools.combinations(names, 2):
        a, b = arrays[first_name].astype(bool), arrays[second_name].astype(bool)
        wins, losses = int((~a & b).sum()), int((a & ~b).sum())
        delta_draws = np.asarray(accuracy_draws[second_name]) - np.asarray(accuracy_draws[first_name])
        paired.append({"first": first_name, "second": second_name,
                       "delta_macro_accuracy_second_minus_first": macro[second_name]["normalized_exact_match"] - macro[first_name]["normalized_exact_match"],
                       "ci95_stratified_paired_bootstrap": interval(delta_draws),
                       "second_correct_first_wrong": wins, "first_correct_second_wrong": losses,
                       "mcnemar_exact_two_sided_p_unadjusted": float(binomtest(wins, wins + losses, .5).pvalue) if wins + losses else 1.})
    # Holm family-wise correction for the predeclared pairwise comparisons.
    ordered = sorted(range(len(paired)), key=lambda i: paired[i]["mcnemar_exact_two_sided_p_unadjusted"])
    previous = 0.
    for rank, i in enumerate(ordered):
        previous = min(1., max(previous, (len(paired) - rank) * paired[i]["mcnemar_exact_two_sided_p_unadjusted"]))
        paired[i]["mcnemar_p_holm"] = previous
    ranking = sorted(names, key=lambda name: -macro[name]["normalized_exact_match"])
    return {"by_dataset": summaries, "macro_accuracy": macro, "paired_comparisons": paired,
            "sample_ranking_not_a_universal_winner": ranking, "bootstrap_repetitions": repetitions}, audited


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", nargs="+", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=2000)
    args = p.parse_args(argv)
    runs, provenance = {}, {}
    for path in args.runs:
        rows, meta = load_complete(path)
        name = meta["requested"]["method"]
        if name in runs:
            p.error("Duplicate method name")
        runs[name] = rows
        provenance[name] = {"run": str(path.resolve()), "run_sha256": sha256_file(path),
                            "meta": meta["requested"]}
    result, _ = compare(runs, repetitions=args.bootstrap)
    result.update({"label_criterion": NORMALIZER_VERSION, "coverage": 1.0,
                   "provenance": provenance, "edit_distance_version": "canonical_tokens_lexical_fallback_v2", "notes": [
                       "Primary outcome: whole-expression normalized Exact Match, NOT AUROC/confidence.",
                       "Same source images, references and automatic criterion for every method. No selective rejection.",
                       "This compares published trained SYSTEMS, not architectures trained on identical data/compute.",
                       "Uni-MuMER has broader training data and uses local 4-bit MLX rather than author BF16/vLLM.",
                       "Normalized EM is NOT official CROHME symLG ExpRate or visual CDM; paper numbers are not directly interchangeable.",
                       "Token distance uses canonical units when supported, lexical LaTeX command/symbol units for malformed output; never character fallback against gold command tokens.",
                       "Length limits and failures are counted as wrong, not excluded; beam API does not expose exact EOS status.",
                       "Timing excludes loading and may reflect resource contention; it is not an official speed benchmark.",
                       "Ranking on a sample is not proof of universal superiority; inspect paired intervals and corrected tests.",
                   ]})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "summary.json", result)
    fields = ["dataset", "method", "n", "correct", "normalized_exact_match", "strict_exact_match",
              "token_error_rate", "mean_normalized_edit_distance", "within_1_canonical_token",
              "within_2_canonical_tokens", "failures", "length_limits_reached", "mean_seconds_excluding_load"]
    with (args.output_dir / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for dataset, methods in result["by_dataset"].items():
            for name, item in methods.items():
                writer.writerow({"dataset": dataset, "method": name, **item})
                print(dataset, name, f"{item['correct']}/{item['n']}", f"EM={item['normalized_exact_match']:.4f}")
    print("Sample ranking:", result["sample_ranking_not_a_universal_winner"])


if __name__ == "__main__":
    main()
