"""COMET scores for the exported translations. Free; downloads a 2.3 GB model once.

    uv run --no-project --python 3.11 --with unbabel-comet --with "setuptools<81" \
        python transfer/comet_scores.py
"""

import json
from pathlib import Path

from comet import download_model, load_from_checkpoint


def main():
    texts = json.loads(Path("runs/translation_texts.json").read_text())
    model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
    everything = [item for items in texts.values() for item in items]
    scores = iter(model.predict(everything, batch_size=32, gpus=0, num_workers=2).scores)
    found = {name: [round(next(scores), 4) for _ in items] for name, items in texts.items()}
    Path("results/transfer/comet.json").write_text(json.dumps(found))
    print({name: round(sum(own) / len(own), 4) for name, own in found.items()})


if __name__ == "__main__":
    main()
