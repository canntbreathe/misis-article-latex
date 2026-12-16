"""Prepare a fixed common CROHME cohort from the author's CoMER archive."""

import argparse
from collections import Counter
import io
from pathlib import Path
import random
from zipfile import ZipFile

from PIL import Image, ImageOps

from nir_uq.io_utils import append_jsonl, fingerprint, sha256_file, write_json


def read_captions(archive, year):
    captions = []
    for line in archive.read(f"data/{year}/caption.txt").decode("utf-8").splitlines():
        fields = line.split()
        if len(fields) < 2:
            raise ValueError("Empty/invalid caption; no silent exclusion")
        captions.append((fields[0], " ".join(fields[1:])))
    if len({name for name, _ in captions}) != len(captions):
        raise ValueError("Duplicate identifiers in source captions")
    return sorted(captions)


def prepare(archive_path, output_dir, years, limit, seed):
    if limit < 0 or len(set(years)) != len(years):
        raise ValueError("Invalid limit or duplicate dataset years")
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "images").mkdir()
    cohort, counts = [], {}
    source_hash = sha256_file(archive_path)
    with ZipFile(archive_path) as archive:
        for year in years:
            captions = read_captions(archive, year)
            total = len(captions)
            # Selection uses ID/order/RNG, never caption content or model quality.
            selected = sorted(random.Random(f"{seed}:{year}").sample(captions, min(limit, total))) if limit else captions
            counts[str(year)] = {"available": total, "selected": len(selected)}
            for name, latex in selected:
                member = f"data/{year}/img/{name}.bmp"
                with Image.open(io.BytesIO(archive.read(member))) as image:
                    # Author's specialized recognizers use white ink on black.
                    # The common file is black ink on white for the VLM. Their
                    # adapter inverts it back exactly before the author transform.
                    gray = image.convert("L")
                    common = ImageOps.invert(gray).convert("RGB")
                filename = fingerprint({"year": year, "name": name})[:20] + ".png"
                destination = output_dir / "images" / filename
                common.save(destination)
                row = {"id": f"crohme{year}:test:{name}", "dataset": f"crohme{year}",
                       "split": "test", "image": f"images/{filename}", "latex": latex,
                       "image_sha256": sha256_file(destination), "source_member": member,
                       "source_archive_sha256": source_hash, "source": "CoMER_author_prepared_CROHME",
                       "rendering": "provided_bitmap_lossless_polarity_conversion"}
                append_jsonl(output_dir / "manifest.jsonl", row)
                cohort.append({"id": row["id"], "image_sha256": row["image_sha256"]})
    duplicates = {key: count for key, count in Counter(row["image_sha256"] for row in cohort).items() if count > 1}
    write_json(output_dir / "preparation.json", {
        "source_archive": str(archive_path.resolve()), "source_archive_sha256": source_hash,
        "years": years, "limit_per_year": limit, "seed": seed, "counts": counts,
        "cohort_sha256": fingerprint(cohort), "identical_image_hashes_across_rows": duplicates,
        "notes": ["Official held-out year labels from the author's prepared archive, not a new random train/test split.",
                  "Published checkpoints can inherit authors' data/validation choices; no claim of independently retrained models.",
                  "No model output or label difficulty is used for selecting images."]})
    print(counts, "->", output_dir / "manifest.jsonl")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--years", default="2016,2019")
    p.add_argument("--limit-per-year", type=int, default=200)
    p.add_argument("--seed", type=int, default=20261017)
    args = p.parse_args(argv)
    years = [int(value) for value in args.years.split(",")]
    if not years or any(y not in {2014, 2016, 2019} for y in years):
        p.error("Supported years: 2014,2016,2019")
    prepare(args.archive, args.output_dir, years, args.limit_per_year, args.seed)


if __name__ == "__main__":
    main()
