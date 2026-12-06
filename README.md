# Facebook Post Sentiment Analysis

The tone of a social-media post often depends on more than its individual words. Negation, emphasis and punctuation can alter how a sentence reads. This project uses VADER to examine the distribution of positive, neutral and negative sentiment in a Facebook post export, while keeping individual posts on the local machine.

## Input and analysis

Supply a Facebook JSON export containing a list of entries. Each entry can contain a timestamp and a `data` list with one or more `post` strings. A wrapper named `posts` or `your_posts` is also accepted.

The script extracts text, repairs common export-encoding problems where possible, masks Facebook-style tagged names, removes URLs and retains punctuation and negation for sentiment scoring. It classifies each text-bearing entry once using VADER's compound thresholds: at least +0.05 is positive, at most −0.05 is negative, and values between those thresholds are neutral. Entries without text are counted separately; undated posts contribute to the overall distribution but not to monthly trends.

VADER is a lexicon- and rule-based sentiment method, not a supervised model trained on the supplied posts. See [VADER's project and research references](https://github.com/cjhutto/vaderSentiment).

## Run locally

Use Python 3.11 in a virtual environment.

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
python -m pytest -q
python analyse.py --input /path/to/your_posts_1.json --output results
```

The script never sends posts to an external service. It writes aggregate counts, monthly sentiment shares and charts, rather than raw text. By default, months containing fewer than five text posts are excluded from the monthly report. This is a basic disclosure-reduction measure, not a guarantee of anonymity.

A deliberately small **synthetic demonstration fixture** is provided for testing the file format and workflow:

```bash
python analyse.py --input examples/demo_posts.json --output demo-results
```

This fixture is not a Facebook dataset and its outputs are not findings about real social-media behaviour.

## Functional demonstration

The synthetic fixture contains nine entries: seven text-bearing posts and two entries without usable text. The workflow classified the seven text posts as three positive, two neutral and two negative. These counts demonstrate the output format and accounting only; they are not a measure of model accuracy or real Facebook sentiment.

The [automated validation](https://github.com/LeonardLeo/sentiment_analysis_on_facebook_posts/actions/runs/47682034271) passed all five tests and generated the aggregate CSV and both charts.

## Labelled review benchmark

The separate [UCI Sentiment Labelled Sentences dataset](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) (Kotzias et al., 2015, DOI 10.24432/C57604, CC BY 4.0) contains 3,000 manually labelled review sentences, balanced within Amazon, IMDb and Yelp. The benchmark downloads the original archive, checks its SHA-256 and validates the published class counts. Run `python benchmark.py` or supply the original archive with `--archive`.

The same fixed VADER scoring rules are evaluated without fitting or tuning on these labels. Since the reference annotations are binary, neutral predictions are counted as abstentions, not as correct labels. Accuracy over all sentences, coverage and accuracy among non-neutral predictions are reported separately for each domain. These reviews are not Facebook posts and do not establish three-class Facebook accuracy. No raw review text is written to the benchmark outputs.

### Measured results

| Review domain | Correct | Wrong polarity | Neutral / abstention | Accuracy (all) | Accuracy when decided |
| --- | ---: | ---: | ---: | ---: | ---: |
| Amazon | 693 | 84 | 223 | 69.30% | 89.19% |
| IMDb | 692 | 128 | 180 | 69.20% | 84.39% |
| Yelp | 646 | 109 | 245 | 64.60% | 85.56% |
| Overall | 2,031 | 321 | 648 | 67.70% | 86.35% |

![Correct classifications, wrong polarity and neutral abstentions by review domain](docs/review-benchmark.svg)

Across the 3,000 labelled sentences, the method returned a positive or negative decision on 2,352 (78.40% coverage). Of those, 2,031 matched the reference label. Yelp had the highest abstention rate (24.50%). Reporting only accuracy when decided would obscure the 648 neutral predictions on a dataset with no neutral reference class.

The [recorded benchmark run](https://github.com/LeonardLeo/sentiment_analysis_on_facebook_posts/actions/runs/47697920166) passed eight tests, checked the archive checksum and generated the full benchmark confusion tables. The original Facebook export is not inferred from these results.

## Outputs

| File | Contents |
| --- | --- |
| summary.json | Input counts and overall sentiment distribution |
| monthly_sentiment.csv | Monthly aggregate counts above the reporting threshold |
| sentiment_distribution.png | Counts of negative, neutral and positive posts |
| monthly_sentiment.png | Monthly sentiment shares |

## Limitations and data privacy

VADER can misinterpret sarcasm, mixed sentiments, slang, specialist vocabulary and non-English text. Without human-annotated examples, the score distribution does not measure classification accuracy. The original private export is not supplied with this repository, so the current implementation cannot report verified findings from it. Keep private exports and generated reports out of source control. The historical notebook's cached outputs have been cleared from the current development version. Earlier Git history may still contain personal text; keep the repository private until the history has been reviewed and, if necessary, sanitised.
