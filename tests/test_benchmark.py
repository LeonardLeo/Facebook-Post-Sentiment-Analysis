from benchmark import evaluate, read_archive
import pytest


class FixedAnalyser:
    def polarity_scores(self, text):
        return {"compound": {"good":.8,"bad":-.7,"unclear":0}[text]}


def test_neutral_is_abstention_not_correct_binary_label():
    result=evaluate([("good","positive"),("unclear","negative"),("bad","positive")],FixedAnalyser())
    assert result["correct"]==1
    assert result["abstained"]==1
    assert result["wrong_polarity"]==1
    assert result["accuracy_when_decided"]==.5


def test_reject_unverified_archive():
    with pytest.raises(ValueError,match="checksum"):
        list(read_archive(b"invalid"))


def test_preserve_non_newline_unicode_separators():
    # str.splitlines splits other Unicode separators even within source text.
    row = "a\u2028b\t1\n"
    assert row.split("\n")[0].rsplit("\t", 1) == ["a\u2028b", "1"]
