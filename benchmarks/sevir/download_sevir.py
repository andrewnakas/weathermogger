#!/usr/bin/env python
"""Download the SEVIR VIL subset from AWS Open Data (s3://sevir).

The standard nowcasting task only needs the ``vil`` image type plus the
event catalog. Full VIL subset is a few hundred GB; use --years to pull a
slice for smoke tests.

Usage:
    python download_sevir.py --dest data/sevir            # full VIL subset
    python download_sevir.py --dest data/sevir --years 2019
    python download_sevir.py --dest data/sevir --dry-run

Requires: pip install "weathermogger[data]"  (boto3). The bucket is public;
no AWS credentials needed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

BUCKET = "sevir"
CATALOG_KEY = "CATALOG.csv"
IMG_TYPE = "vil"


def list_keys(s3, years: list[str] | None):
    keys = [CATALOG_KEY]
    paginator = s3.get_paginator("list_objects_v2")
    prefixes = (
        [f"data/{IMG_TYPE}/{y}/" for y in years]
        if years
        else [f"data/{IMG_TYPE}/"]
    )
    for prefix in prefixes:
        for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
    return keys


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=Path("data/sevir"))
    ap.add_argument("--years", nargs="*", help="e.g. 2018 2019; default all")
    ap.add_argument("--include", default=None,
                    help="only download keys containing this substring "
                         "(catalog is always included)")
    ap.add_argument("--dry-run", action="store_true",
                    help="list files and total size without downloading")
    args = ap.parse_args()

    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config

    s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))
    keys = list_keys(s3, args.years)
    if args.include:
        keys = [k for k in keys if args.include in k or k == CATALOG_KEY]

    total = 0
    for key in keys:
        head = s3.head_object(Bucket=BUCKET, Key=key)
        total += head["ContentLength"]
    print(f"{len(keys)} objects, {total / 1e9:.1f} GB")
    if args.dry_run:
        return

    for i, key in enumerate(keys, 1):
        out = args.dest / key
        if out.exists():
            print(f"[{i}/{len(keys)}] skip (exists) {key}")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{len(keys)}] {key}")
        s3.download_file(BUCKET, key, str(out))


if __name__ == "__main__":
    main()
