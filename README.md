# Facebook Post Sentiment Analysis

The tone of a social-media post often depends on more than its individual words. Negation, emphasis and punctuation can alter how a sentence reads. This project uses VADER to examine the distribution of positive, neutral and negative sentiment in a Facebook post export, while keeping individual posts on the local machine.

## Input and analysis

Supply a Facebook JSON export containing a list of entries. Each entry can contain a timestamp and a `data` list with one or more `post` strings. A wrapper named `posts` or `your_posts` is also accepted.

The script extracts text, repairs common export-encoding problems where possible, masks Facebook-style tagged names, removes URLs and retains punctuation and negation for sentiment scoring. It classifies each text-bearing entry once using VADER's compound thresholds: at least +0.05 is positive, at most −0.05 is negative, and values between those thresholds are neutral. Entries without text are counted separately; undated posts contribute to the overall distribution but not to monthly trends.

VADER is a lexicon- and rule-based sentiment method, not a supervised model trained on the supplied posts. See [VADER's project and research references](https://github.com/cjhutto/vaderSentiment).

## Run locally

Use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python analyse.py --input /path/to/your_posts_1.json --output results
```

The script never sends posts to an external service. It writes aggregate counts, monthly sentiment shares and charts, rather than raw text. By default, months containing fewer than five text posts are excluded from the monthly report. This is a basic disclosure-reduction measure, not a guarantee of anonymity.

A deliberately small **synthetic demonstration fixture** is provided for testing the file format and workflow:

```bash
python analyse.py --input examples/demo_posts.json --output demo-results
```

This fixture is not a Facebook dataset and its outputs are not findings about real social-media behaviour.

## Outputs

| File | Contents |
| --- | --- |
| summary.json | Input counts and overall sentiment distribution |
| monthly_sentiment.csv | Monthly aggregate counts above the reporting threshold |
| sentiment_distribution.png | Counts of negative, neutral and positive posts |
| monthly_sentiment.png | Monthly sentiment shares |

## Limitations and data privacy

VADER can misinterpret sarcasm, mixed sentiments, slang, specialist vocabulary and non-English text. Without human-annotated examples, the score distribution does not measure classification accuracy. The original private export is not supplied with this repository, so the current implementation cannot report verified findings from it. Keep private exports and generated reports out of source control. The historical notebook contains cached personal text and should remain private until it has been reviewed and sanitised.
