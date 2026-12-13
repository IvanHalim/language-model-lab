"""Recreate the original, synthetic teaching corpus; no downloaded or scraped text."""

import argparse
import hashlib
import json
from pathlib import Path
import random


def make_documents(count=360, seed=2026, include_templates=False):
    rng = random.Random(seed)
    names = ["Mira", "Rafi", "Lina", "Arun", "Nora", "Sari", "Tao", "Bima"]
    places = ["garden", "library", "harbor", "workshop", "station", "observatory", "market", "forest"]
    objects = ["map", "notebook", "lantern", "compass", "basket", "camera", "letter", "clock"]
    weather = ["rainy", "quiet", "windy", "sunny", "cloudy", "cold"]
    colors = ["blue", "green", "red", "silver", "yellow", "white"]
    actions = ["opened", "carried", "examined", "repaired", "borrowed", "found"]
    endings = [
        "They wrote down what they had learned.",
        "There was still time to try again.",
        "A small change made the work easier.",
        "They agreed to return the next morning.",
        "The question was more useful than the first answer.",
        "They checked the result a second time.",
    ]
    documents = []
    seen = set()
    while len(documents) < count:
        name, other = rng.sample(names, 2)
        place, obj, w, color, action, end = [
            rng.choice(x) for x in [places, objects, weather, colors, actions, endings]
        ]
        variants = [
            f"On a {w} morning, {name} visited the {place}. {name} {action} a {color} {obj}. {other} watched and asked a question. {end}",
            f"The {place} was {w} and nearly empty. {other} left a {color} {obj} beside the door. When {name} arrived, they worked together. {end}",
            f"{name} had a plan for the {place}. First, {name} {action} the {obj}. Then {other} recorded the details in a {color} book. {end}",
            f"Why was the {obj} in the {place}? {name} asked {other} to help find out. It was a {w} afternoon, but they stayed until evening. {end}",
            f"At the {place}, {other} noticed that the {obj} was missing. {name} found it under a {color} coat. The {w} day ended with a quiet conversation. {end}",
            f"The report from the {place} described a {w} day. {name} {action} a {obj}, and {other} tested a different idea. Neither result was perfect. {end}",
        ]
        text = rng.choice(variants)
        if text not in seen:
            documents.append({"id": f"note-{len(documents):04d}", "text": text})
            if include_templates:
                documents[-1]["template"] = f"template-{variants.index(text) + 1}"
            seen.add(text)
    return documents


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "src/language_model_lab/assets/field_notes.jsonl",
    )
    parser.add_argument("--with-templates", action="store_true", help="Include the generating template ID")
    args = parser.parse_args()
    content = "".join(
        json.dumps(d, ensure_ascii=False) + "\n"
        for d in make_documents(include_templates=args.with_templates)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(json.dumps({"documents": 360, "file_sha256": hashlib.sha256(content.encode()).hexdigest()}))


if __name__ == "__main__":
    main()
