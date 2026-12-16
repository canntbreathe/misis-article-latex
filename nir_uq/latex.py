"""Conservative lexical normalization, not algebra or a complete TeX parser.

We preserve control-word boundaries, all mathematical tokens and text spaces.
The normalized representation is a token tuple, not a re-tokenized model answer.
"""

from dataclasses import dataclass
import re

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


def correctness(prediction: str, reference: str, *, truncated: bool = False) -> dict:
    pred, gold = normalize(prediction), normalize(reference)
    # Unsupported gold is not silently discarded. We fall back to strict equality.
    match = pred.tokens == gold.tokens if pred.ok and gold.ok else prediction.strip() == reference.strip()
    match = bool(match and not truncated and prediction.strip())
    return {
        "error": int(not match),
        "strict_match": bool(prediction.strip() == reference.strip() and not truncated),
        "normalized_match": match,
        "prediction_normalizable": pred.ok,
        "reference_normalizable": gold.ok,
        "prediction_normalization_reason": pred.reason,
        "reference_normalization_reason": gold.reason,
    }
