"""Analyse Facebook JSON exports locally using VADER, without exporting post text."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import html
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

ROOT = Path(__file__).resolve().parent
CATEGORIES = ["negative", "neutral", "positive"]


def clean_text(text):
    text = html.unescape(text)
    # Facebook exports sometimes contain UTF-8 decoded as Latin-1.
    if any(mark in text for mark in ("â", "ð", "Ã", "Â")):
        try:
            text = text.encode("latin-1").decode("utf-8")
        except (UnicodeError, ValueError):
            pass
    text = re.sub(r"@\[\d+:\d+:[^\]]+\]", " @user ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return " ".join(text.split())


def extract_posts(payload):
    if isinstance(payload, dict):
        payload = payload.get("posts", payload.get("your_posts"))
    if not isinstance(payload, list):
        raise ValueError("Expected a list of posts or a posts/your_posts wrapper.")
    counts = Counter(source_entries=len(payload))
    posts = []
    for entry in payload:
        if not isinstance(entry, dict):
            counts["invalid_entries"] += 1
            continue
        parts = entry.get("data")
        if not isinstance(parts, list):
            counts["no_text_entries"] += 1
            continue
        text = " ".join(p["post"] for p in parts if isinstance(p, dict)
                        and isinstance(p.get("post"), str))
        text = clean_text(text)
        if not text:
            counts["no_text_entries"] += 1
            continue
        try:
            stamp = entry["timestamp"]
            if isinstance(stamp, bool) or not isinstance(stamp, (int, float)):
                raise ValueError("Invalid timestamp")
            month = datetime.fromtimestamp(stamp, tz=timezone.utc).strftime("%Y-%m")
        except (KeyError, OverflowError, OSError, TypeError, ValueError):
            month = None
            counts["undated_posts"] += 1
        posts.append((text, month))
    counts["text_posts"] = len(posts)
    return posts, dict(counts)


def sentiment_label(compound):
    if compound >= 0.05:
        return "positive"
    if compound <= -0.05:
        return "negative"
    return "neutral"


def analyse(posts, min_monthly_count=5):
    if min_monthly_count < 1:
        raise ValueError("Minimum monthly count must be at least one.")
    analyser = SentimentIntensityAnalyzer()
    labels = Counter()
    monthly = {}
    for text, month in posts:
        score = analyser.polarity_scores(text)["compound"]
        label = sentiment_label(score)
        labels[label] += 1
        if month is not None:
            monthly.setdefault(month, Counter())[label] += 1
    rows = []
    for month, counts in sorted(monthly.items()):
        total = sum(counts.values())
        if total >= min_monthly_count:
            rows.append({"month": month, "posts": total,
                         **{label: counts[label] for label in CATEGORIES}})
    return {label: labels[label] for label in CATEGORIES}, rows


def run(source, output, min_monthly_count=5):
    payload = json.loads(Path(source).read_text(encoding="utf-8-sig"))
    posts, counts = extract_posts(payload)
    labels, monthly = analyse(posts, min_monthly_count)
    output.mkdir(parents=True, exist_ok=True)
    report = {"input_counts": counts, "sentiment_counts": labels,
              "minimum_monthly_count": min_monthly_count,
              "published_months": len(monthly), "method": "VADER compound thresholds +/-0.05"}
    (output / "summary.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    frame = pd.DataFrame(monthly, columns=["month", "posts", *CATEGORIES])
    frame.to_csv(output / "monthly_sentiment.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.3), constrained_layout=True)
    ax.bar(CATEGORIES, [labels[c] for c in CATEGORIES], color=["#b4524f", "#8494a4", "#267b77"])
    ax.set(title="Post-level sentiment distribution", ylabel="Posts")
    if not posts:
        ax.text(.5, .5, "No text posts", transform=ax.transAxes, ha="center")
    fig.savefig(output / "sentiment_distribution.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 4.5), constrained_layout=True)
    if len(frame):
        for label, colour in zip(CATEGORIES, ["#b4524f", "#8494a4", "#267b77"]):
            ax.plot(frame["month"], 100*frame[label]/frame["posts"], marker="o", label=label, color=colour)
        ax.legend()
        ax.tick_params(axis="x", rotation=45)
    else:
        ax.text(.5, .5, "No months meet the reporting threshold", transform=ax.transAxes, ha="center")
    ax.set(title="Sentiment by month (UTC)", ylabel="Share of posts (%)", ylim=(0, 100))
    fig.savefig(output / "monthly_sentiment.png", dpi=160)
    plt.close(fig)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--min-monthly-count", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run(args.input, args.output, args.min_monthly_count), indent=2))


if __name__ == "__main__":
    main()
