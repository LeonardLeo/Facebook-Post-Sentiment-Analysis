"""Evaluate the fixed sentiment rules on the separately labelled UCI review corpus."""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import urllib.request
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from analyse import clean_text, sentiment_label

URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
SHA256 = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
FILES = {"Amazon": "amazon_cells_labelled.txt", "IMDb": "imdb_labelled.txt", "Yelp": "yelp_labelled.txt"}


def read_archive(payload):
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("Unexpected source checksum; verify dataset version.")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        for domain, name in FILES.items():
            paths = [p for p in archive.namelist() if p == "sentiment labelled sentences/" + name]
            if len(paths) != 1:
                raise ValueError(f"Unexpected archive path for {domain}")
            rows = []
            for line in archive.read(paths[0]).decode("utf-8-sig").split("\n"):
                if not line.strip():
                    continue
                text, label = line.rstrip("\r").rsplit("\t", 1)
                if label.strip() not in {"0", "1"}:
                    raise ValueError("Invalid annotation")
                rows.append((text.strip(), "positive" if label.strip() == "1" else "negative"))
            if len(rows) != 1000 or Counter(y for _, y in rows) != {"positive": 500, "negative": 500}:
                raise ValueError(f"Unexpected class counts in {domain}")
            yield domain, rows


def evaluate(rows, analyser):
    matrix = {y: {p: 0 for p in ("negative", "neutral", "positive")} for y in ("negative", "positive")}
    for text, truth in rows:
        predicted = sentiment_label(analyser.polarity_scores(clean_text(text))["compound"])
        matrix[truth][predicted] += 1
    n = len(rows)
    correct = matrix["negative"]["negative"] + matrix["positive"]["positive"]
    abstained = sum(m["neutral"] for m in matrix.values())
    return {"n": n, "correct": correct, "abstained": abstained, "wrong_polarity": n-correct-abstained,
            "accuracy_all": correct/n, "coverage": (n-abstained)/n,
            "accuracy_when_decided": correct/(n-abstained) if n > abstained else None,
            "confusion": matrix}


def run(payload, output):
    analyser = SentimentIntensityAnalyzer()
    reports = {domain: evaluate(rows, analyser) for domain, rows in read_archive(payload)}
    output.mkdir(parents=True, exist_ok=True)
    result = {"source": URL, "sha256": SHA256, "domains": reports}
    (output/"benchmark.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8.5, 4), constrained_layout=True)
    left = [0]*len(reports)
    for field, label, colour in (("correct","Correct","#21766f"),("wrong_polarity","Wrong polarity","#b54b4b"),("abstained","Neutral / abstention","#8795a5")):
        widths = [r[field] for r in reports.values()]
        ax.barh(list(reports), widths, left=left, label=label, color=colour)
        left = [a+b for a,b in zip(left,widths)]
    ax.set(title="Sentiment benchmark by review domain", xlabel="Labelled sentences", xlim=(0,1000))
    ax.legend(loc="lower center", bbox_to_anchor=(.5,-.28), ncol=3, frameon=False)
    fig.savefig(output/"benchmark.png",dpi=170)
    plt.close(fig)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,help="Optional local copy of the original UCI archive")
    p.add_argument("--output",type=Path,default=Path("benchmark-results"))
    a=p.parse_args()
    if a.archive:
        payload=a.archive.read_bytes()
    else:
        with urllib.request.urlopen(URL,timeout=60) as response:
            payload=response.read(1_000_001)
        if len(payload)>1_000_000:
            raise ValueError("Unexpected archive size")
    print(json.dumps(run(payload,a.output),indent=2))


if __name__=="__main__":
    main()
