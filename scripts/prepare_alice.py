"""Rebuild the chapter-grouped teaching excerpt from verified, bundled source XHTML."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from xml.etree import ElementTree

from language_model_lab.data import duplicate_key

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src/language_model_lab/assets"
NS = {"h": "http://www.w3.org/1999/xhtml"}


def prepare(source):
    provenance = json.loads((ASSETS / "alice_provenance.json").read_text(encoding="utf-8"))
    records, seen, shingles = [], set(), []
    rejected = 0
    for chapter in range(1, 13):
        filename = f"chapter-{chapter}.xhtml"
        raw = (source / filename).read_bytes()
        if sha256(raw).hexdigest() != provenance["sha256"][filename]:
            raise ValueError(f"Source digest mismatch: {filename}")
        paragraphs = ElementTree.fromstring(raw).findall(".//h:section/h:p", NS)
        kept = 0
        for number, paragraph in enumerate(paragraphs, 1):
            text = " ".join("".join(paragraph.itertext()).split())
            if not 40 <= len(text) <= 600:
                continue
            key = duplicate_key(text)
            grams = {key[i : i + 5] for i in range(len(key) - 4)}
            if key in seen or any(len(grams & g) / len(grams | g) >= 0.85 for g in shingles):
                rejected += 1
                continue
            seen.add(key)
            shingles.append(grams)
            records.append({"id": f"ch{chapter}-p{number}", "chapter": f"chapter-{chapter:02}", "text": text})
            kept += 1
            if kept == 14:
                break
    return records, rejected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/alice")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records, rejected = prepare(args.source)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(payload)
    print(
        json.dumps(
            {
                "documents": len(records),
                "duplicate_candidates_removed": rejected,
                "file_sha256": sha256(payload).hexdigest(),
            }
        )
    )


if __name__ == "__main__":
    main()
