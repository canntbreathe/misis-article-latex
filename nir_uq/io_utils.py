from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


@dataclass(frozen=True)
class Example:
    id: str
    image: Path
    latex: str
    split: str
    dataset: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {path}:{number}; do not resume a partial line") from exc
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def write_json(path: Path, value, *, exclusive: bool = True) -> None:
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_manifest(path: Path, *, split: str) -> list[Example]:
    examples, ids = [], set()
    for row in read_jsonl(path):
        for key in ["id", "image", "latex", "split", "dataset"]:
            if key not in row or not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"Each row needs a nonempty string '{key}'")
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError("Use train/validation/test in the manifest")
        if row["id"] in ids:
            raise ValueError(f"Duplicate id: {row['id']}")
        ids.add(row["id"])
        if row["split"] != split:
            continue
        image = (path.parent / row["image"]).resolve()
        if not image.is_file():
            raise FileNotFoundError(image)
        examples.append(Example(row["id"], image, row["latex"], split, row["dataset"]))
    if not examples:
        raise ValueError(f"No examples for split={split} in {path}")
    return examples
