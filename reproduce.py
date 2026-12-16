#!/usr/bin/env python3
"""Recalculate the article tables from 400 matched CROHME predictions."""

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
from math import comb
from pathlib import Path
import re
from string import ascii_letters, digits

NORMALIZER_VERSION = "conservative_normalized_exact_match_v2"

# Only spelling / spacing / delimiter-size aliases. Never algebra, case folding,
# deleting visible symbols, reordering terms, or exchanging numerator/denominator.
ALIASES = {
    r"\ne": r"\neq", r"\le": r"\leq", r"\ge": r"\geq",
    r"\to": r"\rightarrow", r"\gets": r"\leftarrow",
    r"\dfrac": r"\frac", r"\tfrac": r"\frac",
    r"\lbrace": r"\{", r"\rbrace": r"\}",
    r"\lvert": "|", r"\rvert": "|", r"\vert": "|",
    r"\lVert": r"\Vert", r"\rVert": r"\Vert", r"\|": r"\Vert",
}
SPACING = {r"\,", r"\:", r"\;", r"\!", "\\ ", r"\quad", r"\qquad", r"\enspace", r"\thinspace"}
DELIMITERS = {"(", ")", "[", "]", "|", "/", ".", r"\{", r"\}", r"\Vert",
              r"\langle", r"\rangle", r"\lfloor", r"\rfloor", r"\lceil", r"\rceil", r"\backslash"}


def canonical_spellings(tokens):
    result, pos, sized_depth = [], 0, 0
    while pos < len(tokens):
        token = ALIASES.get(tokens[pos], tokens[pos])
        pos += 1
        if token in SPACING:
            continue
        if token in {r"\left", r"\right", r"\middle"}:
            if pos == len(tokens) or ALIASES.get(tokens[pos], tokens[pos]) not in DELIMITERS:
                raise ValueError("unsupported sized delimiter")
            if token == r"\left":
                sized_depth += 1
            elif token == r"\right":
                sized_depth -= 1
                if sized_depth < 0:
                    raise ValueError("unpaired right delimiter")
            elif not sized_depth:
                raise ValueError("middle delimiter without left")
            if tokens[pos] == ".":
                pos += 1  # Invisible delimiter, NOT an ordinary visible dot.
            continue
        result.append(token)
    if sized_depth:
        raise ValueError("unpaired left delimiter")
    return result

TEXT_COMMANDS = {r"\text", r"\mbox", r"\operatorname"}
ATOM_COMMANDS = {
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi",
    "varpi", "rho", "varrho", "sigma", "varsigma", "tau", "upsilon", "phi",
    "varphi", "chi", "psi", "omega", "Gamma", "Delta", "Theta", "Lambda",
    "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega", "infty", "prime",
    "ast", "star", "circ", "bullet", "cdot", "times", "pm", "mp", "ell",
    "partial", "nabla", "emptyset", "forall", "exists", "sum", "prod", "int",
}


@dataclass(frozen=True)
class Normalized:
    tokens: tuple[str, ...]
    ok: bool
    reason: str = ""


def unwrap(text: str) -> str:
    text = text.strip()
    match = re.fullmatch(r"```(?:latex|tex)?\s*\n(.*?)\n?```", text, flags=re.S)
    if match:
        text = match.group(1).strip()
    for left, right in [("$$", "$$"), (r"\[", r"\]"), (r"\(", r"\)"), ("$", "$")]:
        if text.startswith(left) and text.endswith(right) and len(text) >= len(left) + len(right):
            return text[len(left):-len(right)].strip()
    return text


def _group_end(text: str, start: int) -> int:
    depth, pos = 0, start
    while pos < len(text):
        char = text[pos]
        if char == "\\":
            pos += 2
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return pos + 1
        pos += 1
    raise ValueError("unbalanced text group")


def normalize(text: str) -> Normalized:
    text = unwrap(text)
    if not text:
        return Normalized((), False, "empty")
    tokens, pos, depth = [], 0, 0
    try:
        while pos < len(text):
            char = text[pos]
            if char.isspace():
                pos += 1
                continue
            if char == "\\":
                match = re.match(r"\\(?:[A-Za-z]+|[^A-Za-z])", text[pos:])
                if match is None:
                    raise ValueError("dangling backslash")
                token = match.group(0)
                pos += len(token)
                if token in TEXT_COMMANDS:
                    while pos < len(text) and text[pos].isspace():
                        pos += 1
                    if pos >= len(text) or text[pos] != "{":
                        raise ValueError("text command without a braced argument")
                    end = _group_end(text, pos)
                    tokens.append(token + text[pos:end])
                    pos = end
                else:
                    tokens.append(token)
                continue
            if char in "%$":
                raise ValueError("comments or nested math wrappers are not supported")
            if char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
                if depth < 0:
                    raise ValueError("unbalanced braces")
            tokens.append(char)
            pos += 1
        if depth:
            raise ValueError("unbalanced braces")
        tokens = canonical_spellings(tokens)
        normalized, pos = [], 0
        while pos < len(tokens):
            token = tokens[pos]
            normalized.append(token)
            pos += 1
            if token not in {"^", "_"}:
                continue
            if pos == len(tokens) or tokens[pos] in {"}", "^", "_"}:
                raise ValueError("missing script argument")
            argument = tokens[pos]
            if argument == "{":
                continue
            if argument.startswith("\\") and argument[1:] not in ATOM_COMMANDS:
                raise ValueError("unsupported unbraced command in a script")
            normalized.extend(["{", argument, "}"])
            pos += 1
        return Normalized(tuple(normalized), True)
    except ValueError as exc:
        return Normalized(tuple(tokens), False, str(exc))


MODELS = ("CoMER", "PosFormer", "Uni-MuMER")
BASELINE = "Uni-MuMER"
AUXILIARY = ("CoMER", "PosFormer")
RULES = ("single", "single_or_all", "any")
GREEK = """
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa
lambda mu nu xi pi varpi rho varrho sigma varsigma tau upsilon phi varphi
chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
""".split()
ALPHABET = frozenset(ascii_letters + digits) | frozenset("\\" + name for name in GREEK)
DATA = Path(__file__).resolve().parent / "data"


def load_predictions():
    provenance = json.loads((DATA / "provenance.json").read_text(encoding="utf-8"))
    payload = (DATA / "predictions.jsonl").read_bytes()
    if provenance["schema_version"] != 1 or hashlib.sha256(payload).hexdigest() != provenance["input_sha256"]:
        raise ValueError("Bad dataset schema or SHA-256 checksum.")
    rows = [json.loads(line) for line in payload.decode("utf-8").splitlines()]
    counts = Counter(row["dataset"] for row in rows)
    if len(rows) != provenance["record_count"] or counts != provenance["dataset_counts"]:
        raise ValueError("Unexpected cohort composition.")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate identifiers in the cohort.")
    for row in rows:
        if not row["id"].startswith(row["dataset"] + ":test:"):
            raise ValueError(f"Invalid test identifier: {row['id']}")
        if not re.fullmatch(r"[0-9a-f]{64}", row["image_sha256"]):
            raise ValueError(f"Invalid image SHA-256 for {row['id']}")
        if set(row["predictions"]) != set(MODELS):
            raise ValueError(f"Incomplete paired predictions for {row['id']}")
    return sorted(rows, key=lambda row: row["id"]), provenance["input_sha256"]


def token_units(text, normalized):
    if normalized.ok:
        return normalized.tokens
    return tuple(re.findall(r"\\(?:[A-Za-z]+|[^A-Za-z])|[^\s]", unwrap(text)))


def edit_distance(first, second):
    previous = list(range(len(second) + 1))
    for i, a in enumerate(first, 1):
        current = [i]
        for j, b in enumerate(second, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def score(prediction, reference, normalized_reference, reference_tokens):
    text = prediction["text"]
    form = normalize(text)
    available = not (prediction["failed"] or prediction["truncated"])
    strict = available and text.strip() == reference.strip()
    if form.ok and normalized_reference.ok:
        correct = available and form.tokens == normalized_reference.tokens
    else:
        correct = strict and bool(text.strip())
    tokens = token_units(text, form)
    distance = edit_distance(tokens, reference_tokens)
    return {
        "correct": correct,
        "strict": strict,
        "distance": distance,
        "ned": distance / max(1, len(tokens), len(reference_tokens)),
        "within_one": available and distance <= 1,
        "within_two": available and distance <= 2,
        "failed": prediction["failed"],
        "truncated": prediction["truncated"],
        "unsupported_prediction": not form.ok,
        "unsupported_reference": not normalized_reference.ok,
        "reference_length": len(reference_tokens),
        "candidate": form.tokens if form.ok and available else None,
    }


def same_length_changes(first, second):
    if len(first) != len(second):
        return []
    return [(old, new) for old, new in zip(first, second) if old != new]


def letter_digit_changes(changes):
    if not changes:
        return False
    old, new = changes[0]
    return old in ALPHABET and new in ALPHABET and all(pair == (old, new) for pair in changes)


def allows(rule, baseline, candidate):
    # Status and normalization are checked before comparing canonical sequences.
    if baseline is None or candidate is None or baseline == candidate:
        return False
    if rule == "any":
        return True
    changes = same_length_changes(baseline, candidate)
    if not letter_digit_changes(changes):
        return False
    if len(changes) == 1:
        return True
    if rule == "single":
        return False
    old, new = changes[0]
    return tuple(new if symbol == old else symbol for symbol in baseline) == candidate


def agreed_candidate(rule, baseline, first, second):
    """Apply the rule without looking at the gold transcription."""
    if first == second and allows(rule, baseline, first):
        return first
    return None


def without(tokens, excluded):
    return tuple(token for token in tokens if token not in excluded)


def one_extra(longer, shorter):
    return len(longer) == len(shorter) + 1 and any(
        longer[:i] + longer[i + 1:] == shorter for i in range(len(longer))
    )


def error_group(baseline, reference):
    if baseline is None or reference is None:
        return "unavailable_or_unsupported"
    changes = same_length_changes(baseline, reference)
    if letter_digit_changes(changes):
        return "one_letter_or_digit" if len(changes) == 1 else "same_letter_or_digit_multiple_positions"
    if without(baseline, {r"\limits"}) == without(reference, {r"\limits"}):
        return "limits_only"
    if len(changes) == 1:
        return "one_other_token"
    if changes and len(set(changes)) == 1:
        return "same_other_token_multiple_positions"
    if one_extra(reference, baseline):
        return "insert_one_token"
    if one_extra(baseline, reference):
        return "delete_one_token"
    if without(baseline, {"{", "}"}) == without(reference, {"{", "}"}):
        return "group_boundaries_only"
    return "other"


def mcnemar(first, second):
    total = first + second
    if total == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(total, k) for k in range(min(first, second) + 1)) / (2 ** total))


def summarize_model(values):
    size = len(values)
    counts = {
        key: sum(value[key] for value in values)
        for key in ("correct", "strict", "within_one", "within_two", "failed", "truncated",
                    "unsupported_prediction", "unsupported_reference")
    }
    return {
        "n": size,
        **counts,
        "normalized_exact_match": counts["correct"] / size,
        "strict_exact_match": counts["strict"] / size,
        "token_error_rate": sum(value["distance"] for value in values) / max(
            1, sum(value["reference_length"] for value in values)
        ),
        "mean_normalized_edit_distance": sum(value["ned"] for value in values) / size,
    }


def summarize_rule(rule, baselines, alternatives, references):
    counts = Counter({key: 0 for key in ("changed", "fixed", "harmed", "still_wrong", "reachable")})
    correct_before = sum(item["correct"] for item in baselines)
    for baseline, candidate_pair, reference in zip(baselines, alternatives, references):
        original = baseline["candidate"]
        if (not baseline["correct"] and reference is not None
                and reference in candidate_pair and allows(rule, original, reference)):
            counts["reachable"] += 1
        replacement = agreed_candidate(rule, original, *candidate_pair)
        if replacement is None:
            continue
        counts["changed"] += 1
        if replacement == reference:
            counts["fixed"] += not baseline["correct"]
        elif baseline["correct"]:
            counts["harmed"] += 1
        else:
            counts["still_wrong"] += 1
    correct_after = correct_before + counts["fixed"] - counts["harmed"]
    return {
        "n": len(baselines),
        **counts,
        "correct_before": correct_before,
        "correct_after": correct_after,
        "normalized_exact_match_after": correct_after / len(baselines),
        "oracle_correct": correct_before + counts["reachable"],
        "mcnemar_exact_two_sided_p": mcnemar(counts["fixed"], counts["harmed"]),
    }


def bootstrap_correctness(correctness, strata):
    import numpy as np

    arrays = {model: np.asarray(correctness[model], dtype=float) for model in MODELS}
    rng = np.random.default_rng(7)
    draws = {model: [] for model in MODELS}
    for _ in range(2000):
        sampled = [rng.choice(index, size=len(index), replace=True) for index in strata]
        for model in MODELS:
            draws[model].append(float(np.mean([arrays[model][index].mean() for index in sampled])))
    return {model: np.asarray(values) for model, values in draws.items()}


def interval(draws):
    import numpy as np

    return np.quantile(draws, [.025, .975]).tolist()


def report(rows, data_hash, *, bootstrap=False):
    results = {model: [] for model in MODELS}
    references = []
    for row in rows:
        reference = row["reference"]
        form = normalize(reference)
        tokens = token_units(reference, form)
        references.append(form.tokens if form.ok else None)
        for model in MODELS:
            results[model].append(score(row["predictions"][model], reference, form, tokens))
    baselines = results[BASELINE]
    alternatives = list(zip(*([value["candidate"] for value in results[model]] for model in AUXILIARY)))
    strata = {
        dataset: [i for i, row in enumerate(rows) if row["dataset"] == dataset]
        for dataset in sorted({row["dataset"] for row in rows})
    }
    by_dataset = {}
    rules = {}
    for dataset, index in {**strata, "ALL": list(range(len(rows)))}.items():
        by_dataset[dataset] = {
            model: summarize_model([results[model][i] for i in index]) for model in MODELS
        }
        case_inputs = ([baselines[i] for i in index], [alternatives[i] for i in index],
                       [references[i] for i in index])
        rules[dataset] = {
            rule: summarize_rule(rule, *case_inputs) for rule in RULES
        }
    correctness = {model: [value["correct"] for value in results[model]] for model in MODELS}
    macro = {
        model: sum(by_dataset[dataset][model]["normalized_exact_match"] for dataset in strata) / len(strata)
        for model in MODELS
    }
    draws = bootstrap_correctness(correctness, strata.values()) if bootstrap else None
    paired = []
    for first, second in combinations(MODELS, 2):
        wins = sum(not a and b for a, b in zip(correctness[first], correctness[second]))
        losses = sum(a and not b for a, b in zip(correctness[first], correctness[second]))
        comparison = {
            "first": first,
            "second": second,
            "delta_macro_accuracy_second_minus_first": macro[second] - macro[first],
            "second_correct_first_wrong": wins,
            "first_correct_second_wrong": losses,
            "mcnemar_exact_two_sided_p_unadjusted": mcnemar(wins, losses),
        }
        if draws is not None:
            comparison["ci95_stratified_paired_bootstrap"] = interval(draws[second] - draws[first])
        paired.append(comparison)
    previous = 0.0
    for rank, comparison in enumerate(sorted(paired, key=lambda item: item["mcnemar_exact_two_sided_p_unadjusted"])):
        previous = min(1.0, max(previous, (len(paired) - rank) * comparison["mcnemar_exact_two_sided_p_unadjusted"]))
        comparison["mcnemar_p_holm"] = previous
    errors = Counter()
    auxiliary = Counter({key: 0 for key in ("both", "CoMER_only", "PosFormer_only", "neither", "both_wrong_on_correct_baseline")})
    auxiliary_correctness = zip(*(correctness[model] for model in AUXILIARY))
    partner_outcomes = {(True, True): "both", (True, False): "CoMER_only",
                        (False, True): "PosFormer_only", (False, False): "neither"}
    for baseline, reference, (first, second) in zip(baselines, references, auxiliary_correctness):
        if baseline["correct"]:
            auxiliary["both_wrong_on_correct_baseline"] += not first and not second
        else:
            errors[error_group(baseline["candidate"], reference)] += 1
            auxiliary[partner_outcomes[first, second]] += 1
    output = {
        "rows": len(rows),
        "input_sha256": data_hash,
        "normalizer": NORMALIZER_VERSION,
        "baseline": BASELINE,
        "by_dataset": by_dataset,
        "macro_accuracy": macro,
        "paired_comparisons": paired,
        "baseline_error_groups": dict(errors),
        "auxiliary_agreement": dict(auxiliary),
        "rules": rules,
    }
    if draws is not None:
        output["bootstrap_repetitions"] = 2000
        output["bootstrap_seed"] = 7
        output["macro_ci95"] = {model: interval(draws[model]) for model in MODELS}
    return output


def print_report(result):
    print(f"CROHME · {result['rows']} изображений · SHA-256 проверен\n{result['input_sha256']}")
    print("\nНабор       Распознаватель     EM          TER      NED      ≤ 1 правки")
    for dataset, models in result["by_dataset"].items():
        for model, values in models.items():
            print(f"{dataset:11} {model:12} {values['correct']:3}/{values['n']:<3} "
                  f"{values['token_error_rate']:8.2%} {values['mean_normalized_edit_distance']:8.5f} "
                  f"{values['within_one'] / values['n']:11.2%}")
    print("\nПарное сравнение (точность первой указанной модели минус точность второй, в п. п.)")
    for pair in result["paired_comparisons"]:
        bounds = pair.get("ci95_stratified_paired_bootstrap")
        uncertainty = f" · 95% ДИ [{100 * bounds[0]:.2f}; {100 * bounds[1]:.2f}]" if bounds else ""
        print(f"{pair['second']} и {pair['first']} · разность {100 * pair['delta_macro_accuracy_second_minus_first']:+.2f} "
              f"· верна только первая / только вторая: {pair['second_correct_first_wrong']}/{pair['first_correct_second_wrong']} "
              f"· p после Холма {pair['mcnemar_p_holm']:.6g}{uncertainty}")
    print("\nПравило             Замены  Исправлено  Испорчено  Всё ещё неверно  EM после")
    for dataset, rules in result["rules"].items():
        for rule, values in rules.items():
            print(f"{dataset:11} {rule:13} {values['changed']:3} {values['fixed']:11} "
                  f"{values['harmed']:10} {values['still_wrong']:15} {values['normalized_exact_match_after']:10.2%}")
    print("\nПолная разбивка, типы ошибок и диагностические границы доступны с --json.")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Пересчёт результатов статьи по сохранённым выходам CROHME 2016/2019.")
    parser.add_argument("--json", action="store_true", help="вывести полную сводку в JSON")
    parser.add_argument("--bootstrap", action="store_true", help="добавить 95%% интервалы по 2000 парным выборкам (требуется NumPy)")
    args = parser.parse_args(argv)
    try:
        rows, data_hash = load_predictions()
        result = report(rows, data_hash, bootstrap=args.bootstrap)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    except ModuleNotFoundError as error:
        if error.name != "numpy":
            raise
        parser.error("Для --bootstrap необходим NumPy. Основной пересчёт доступен без установки пакетов.")
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print_report(result)


if __name__ == "__main__":
    main()
