import json

import pytest

from analyse import clean_text, extract_posts, sentiment_label, analyse, run


def test_extraction_and_privacy():
    posts, counts = extract_posts({"posts":[{"data":[{"post":"Good news @[123:456:Name]!"}],
                                         "timestamp":1704067200},
                                        {"data":[]}, 7, {"data":[{"post":"Other"}]}]})
    assert posts[0] == ("Good news @user !", "2024-01")
    assert counts["invalid_entries"] == 1
    assert counts["no_text_entries"] == 1
    assert counts["undated_posts"] == 1


def test_encoding_and_boundaries():
    assert clean_text("Iâ\x80\x99m happy") == "I’m happy"
    assert sentiment_label(.05) == "positive"
    assert sentiment_label(-.05) == "negative"
    assert sentiment_label(0) == "neutral"


def test_monthly_suppression():
    counts, months = analyse([("Great news!", "2024-01"), ("Bad news!", None)], 2)
    assert sum(counts.values()) == 2
    assert not months


def test_invalid_input():
    with pytest.raises(ValueError):
        extract_posts({"unexpected": []})


def test_full_pipeline(tmp_path):
    path = tmp_path / "input.json"
    path.write_text(json.dumps([{"timestamp":1704067200,"data":[{"post":"Excellent secretexample!"}]}]))
    out = tmp_path / "results"
    result = run(path, out, 1)
    assert result["input_counts"]["text_posts"] == 1
    assert result["sentiment_counts"]["positive"] == 1
    assert "secretexample" not in (out / "summary.json").read_text()
    assert "secretexample" not in (out / "monthly_sentiment.csv").read_text()
    assert (out / "monthly_sentiment.png").stat().st_size > 0
