# Model watch: notices when a model goes out of date

[![tests](https://github.com/youssefmohammedex-code/model-watch/actions/workflows/tests.yml/badge.svg)](https://github.com/youssefmohammedex-code/model-watch/actions/workflows/tests.yml)
[![Live demo](https://img.shields.io/badge/demo-play_it-17203a)](https://youssefmohammedex-code.github.io/model-watch/)

A model keeps answering long after the world it learned from has changed, and it never says so. This service runs a news classifier, raises an alert when the news stops looking like what the model was checked on, and replaces the model only after another one has shown it is better.

The model sorts news into World, Sports, Business and Sci/Tech. It learned from articles written in 2004, in my [CPU text classifier](https://github.com/youssefmohammedex-code/cpu-text-classifier) project. That project builds a model; this one looks after it once it is in use.

![The demo page after newer articles were sent: the page has turned orange, the headline says The news has changed, and the lines on the chart have crossed the alert level](docs/alert.png)

*The [demo page](https://youssefmohammedex-code.github.io/model-watch/). Its color is the state of the service: green is quiet, orange is an alert, yellow is a trial of another model, and blue means that a new model took over.*

- **Notices the change:** after the news switches from 2004 to 2006–2023, the alert goes off after about 100 newer articles. Slow changes add up until they show.
- **Says how bad it is:** it estimates how many answers are still right before anyone has reviewed one, typically within about 2 points.
- **Tries a replacement without risk:** the other model answers the same articles in the background. Users never see its answers.
- **Asks for proof:** a model is called better only when the evidence is 20 to 1, however often someone looks at the score.
- **Switches and goes back in one request,** while traffic keeps coming.
- **Runs anywhere:** Python and SQLite on a laptop, or PostgreSQL with Docker Compose.

## Results

Everything here was measured on articles kept away from tuning.

### Does the alert go off when it should?

The live model gets 92.1% right on articles from 2004 and 87.8% on newer ones. Each row is 1,000 simulated streams of 2,000 articles, checked every 25 articles. "Before" is the first version of the alert on the same streams.

| What arrives | Streams with an alert | Before | Articles until the alert (median) | Before |
|---|---|---|---|---|
| Only newer articles, after 600 old ones | all | all | **100** newer ones (at most 175) | 100 |
| Half of the articles are newer | 100% | 100% | 200, the first possible check | 200 |
| A quarter are newer | 100% | 94% | **325** | 575 |
| A tenth are newer | **59%** | 32% | 1,650 | |
| **Only old articles: false alarms** | **1.7%** | 7.6% | | |
| Only old articles, twice as much sports | **1.6%** | 29% | | |

The first version looked only at the last 200 articles, so it missed slow changes. Two things made the difference:

- **A second, longer look.** Small differences add up over the last 2,000 articles. When a tenth of the articles are newer, 97% of streams have an alert within 6,000 articles.
- **Comparing within a topic.** Sports news always reads as more familiar to this model than business news, so a busy sports week looked like a change of news. Now each article is compared only with ordinary ones on its own topic. A change in the mix of topics has its own alert, which noticed every stream with twice as much sports.

**It took three tries.** Before each held-out run I [committed](https://github.com/youssefmohammedex-code/model-watch/commits/main) what the new version had to achieve. The first two found far more changes but failed on false alarms: 8.4%, where I allowed 6.3%, and then 14.1%, where I allowed 4.9%. The limits were not the problem. The 2,000 ordinary articles that everything is compared with were an unlucky sample, and so were the next 10,000. Over a long look even a small tilt adds up. The third version compares with 50,000 articles, keeps the same limits, and was tested on 47,842 articles from 2004 that neither the live model nor any alert setting had seen. The newer articles in the test are the same in all three runs.

- **A very slow change can still be missed.** With a tenth newer articles, 41% of streams of 2,000 end without an alert.
- **An alert means "different", not "wrong".** That is why it comes with an estimate of how many answers are still right.

The newer articles come from Wikinews, and the old ones from AG News. The two differ in style as well as age, so this shows that the service notices different news, not age alone.

### How many answers are still right?

Nobody has checked the latest articles yet, but two things hint at the answer: how sure the model is, and how familiar the article is. From 50,000 articles from 2004 the service has learned how often such an answer is right.

| Articles | Really right | Estimate | The model's own confidence |
|---|---|---|---|
| Live model, articles from 2004 | 92.1% | **92.2%** | 92.9% |
| Live model, newer | 88.0% | **87.8%** | 90.6% |
| Live model, 660 other newer ones | 86.2% | **87.4%** | 90.1% |
| Newer model, the same 660 | 90.5% | **91.4%** | 92.6% |

- **It is closer than a small review.** For the last 200 articles the estimate is typically off by 1.7 to 2.2 points. Reviewing 20 of them by hand is off by 5.7 to 7.0.
- **It tends to be too kind.** On three of the four sets of newer articles I tried, tuning included, it was 0.9 to 1.6 points too high. A mistake the model makes with full confidence, on an article that looks ordinary, stays invisible. So a trial is still decided by people's reviews only.

### Does the trial pick the right model?

Three other models were tried against the live one on 500 articles that none of them was trained on. Each row is 2,000 simulated trials of up to 2,000 reviewed articles, drawn from those 500.

| Candidate | Right on the 500 (live model: 87.4%) | Called better | Called worse | No decision |
|---|---|---|---|---|
| Trained on newer news too | 91.4% | **100%** | 0% | 0% |
| Trained on six times more old news | 85.2% | 0.1% | **79%** | 21% |
| Trained on shortened copies too | 86.8% | 0.4% | 14% | 86% |

The good candidate needed 223 reviewed articles (median), and 484 or fewer in 90% of trials. These runs show how the decision rule behaves, not which model is best: that was already known, because the classifier project had scored these models on the same articles.

**How to be fooled.** I also tried pairs of *equally good* models. Calling one of them better is always a mistake:

| How the winner is decided | Wrongly called better |
|---|---|
| **This service** | **3.3%** |
| Checking a p-value after every review, and stopping when it is below 0.05 | 11.7% |
| Counting the mistakes that users report | **100%** |

- **Looking often is what breaks an ordinary test.** Each look is another chance to be fooled. The rule used here ([stats.py](modelwatch/stats.py)) is an *e-value*: the chance of ever being fooled stays under 5%, however many looks there are.
- **Reported mistakes can't compare models.** People report an answer when the live model is wrong, so any other model looks better on those articles. The service counts such reports, but only a random sample decides a trial. Whoever reviews it doesn't see what the models said.

### What does it cost?

One article per request, on a laptop CPU (AMD Ryzen 7 4750U) with nothing else running, 900 requests each.

| | Median | Slowest 5% take over |
|---|---|---|
| The model alone, without a web service | 5.9 ms | 8.5 ms |
| Through the service: saved and watched | 14.0 ms | 17.6 ms |
| The same, while another model is on trial | 17.2 ms | 21.0 ms |

Shorter runs on the same laptop gave medians up to a third higher, so read these as rough sizes.

**A busy laptop misleads.** I first measured while another program was using half of the processor. Every time was more than twice as long, and two changes I had made for speed looked like big wins. Measured again on the quiet laptop, one saves half a millisecond per request and the other doesn't lower the median at all.

The table is from before the longer look was added. Measured again with it, on a slightly busier laptop, the service adds 8.3 ms to the model's own time, against 8.1 ms in the table: the checks run in the worker, not in the request.

## Run it

You need Python 3.11 or newer. The two models are in the repository (23 MB each).

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python -m modelwatch setup                    # makes the database and puts the first model live
uvicorn modelwatch.api:app --port 8000        # the demo: http://localhost:8000
```

That is enough for the demo. To use the service itself, start the worker in a second terminal and make a key:

```powershell
python -m modelwatch worker
python -m modelwatch key add me --admin
```

The dashboard is at <http://localhost:8000/?own>, and every request can be tried at <http://localhost:8000/docs>.

<details>
<summary><b>With Docker</b></summary>

```powershell
docker compose up --build
docker compose exec api python -m modelwatch key add me --admin
```

This runs PostgreSQL, the API and the worker. Docker isn't installed on my laptop, so GitHub Actions builds and tries this setup on every push.

</details>

## Using it

```powershell
$key = @{ Authorization = "Bearer mw_..." }
$body = '{"texts": ["The striker scored twice as United beat City 3-1."]}'
Invoke-RestMethod http://localhost:8000/v1/classify -Method Post -Headers $key -ContentType application/json -Body $body
```

| Request | What it does | Key |
|---|---|---|
| `POST /v1/classify` | Sorts up to 64 articles and saves the answers | any |
| `POST /v1/predictions/{id}/correction` | Reports a wrong answer | any, for its own articles |
| `GET /v1/status` | The live model, alerts, checks, trial and history | admin |
| `GET /v1/review`, `POST /v1/review/{id}` | The next articles to review, and the right topic of one | admin |
| `POST /v1/trial`, `DELETE /v1/trial` | Starts or stops a trial; `auto_switch` makes a winner live by itself | admin |
| `POST /v1/live` | Makes a model live. Refused without a won trial, unless `force` is sent | admin |
| `POST /v1/live/rollback` | Goes back to the model before | admin |
| `POST /v1/alerts/{id}/close` | Closes an alert, or accepts the news as the new normal | admin |
| `GET /health`, `GET /metrics` | For monitoring (Prometheus) | none, admin |

To add a model of your own, put its folder in `models/`, with the same files as the two that are there. In `reference.json`, `right` and `usually_right` may be left out: the service then shows no estimate of right answers.

## How it works

```mermaid
flowchart LR
    U[Your app] -- articles --> A[API]
    A -- answers of the live model --> U
    A -- saves every answer --> D[(Database)]
    W[Worker] -- "checks the latest articles" --> D
    W -- "answers of the model on trial" --> D
    R[Reviewer] -- "right topics for a random sample" --> A
```

1. **The number being watched** is how close an article comes to the kinds of articles the model saw in training, measured inside the model. Each article gets a place among ordinary ones of its topic, from least to most familiar. Every 25 articles there are two looks ([watch.py](modelwatch/watch.py)): are the places of the last 200 spread as usual (a two-sample Kolmogorov–Smirnov test), and is the average place of the last 2,000 too low? On tuning articles, familiarity noticed a change sooner than the model's confidence did.
2. **The database is the only thing the parts share.** Each request looks up which model is live, so several API processes switch together. The worker looks for what is missing instead of keeping a list of jobs, so it can be stopped at any time and catches up later.
3. **After a switch, the comparison starts afresh.** The new model is watched against the articles it won on. Otherwise the alert it was meant to answer would go straight off again.

   ![The demo page in blue: The newer model is live. On the chart, the old model's two lines climb over the alert level, and the new model's lines start below it and stay there](docs/live.png)

4. **If the database is down, the service refuses to answer.** An article that isn't saved can't be watched.
5. **Texts are removed after 30 days** (`KEEP_TEXT_DAYS`), and keys are stored only as fingerprints.

### Limits

- After a switch, or when the latest articles are accepted as the new normal, there are only 200 to 2,000 articles to compare with. Small changes then take longer to notice.
- The alert knows only what its reference articles look like. The estimate of right answers is learned from old articles too, so a new kind of mistake can fool it.
- The usage limit per key is counted in the database, so requests that arrive at the same instant can go slightly over it.
- Someone has to review articles. At the usual one in ten picked for review, the good candidate above would need about 2,200 articles of traffic.
- In the demo, the models' answers were worked out beforehand and a pretend reviewer checks every article. The checks, alerts, trials and switches are the real code, on a private in-memory database for each visitor.
- The online demo has no server. The same Python code runs in the visitor's browser with [Pyodide](https://pyodide.org), a download of about 11 MB. On the laptop above, busy with another program, it was ready 23 to 31 seconds after the page opened; the page shows its opening scene at once, and clicks wait their turn. The API, the keys and the worker are not part of it.

## Tests

```powershell
pip install -r requirements-test.txt
python -m pytest -q
ruff check .
```

87 tests, run on Windows and Linux in GitHub Actions, with the 59 that use the database repeated on PostgreSQL. They cover keys and limits, a database that fails, models that can't be loaded, two workers at once, switching back and forth while four clients keep sending, the database migrations, the statistics against known values, a whole demo visit, and both real models. The online demo has [its own tests](web/test_page.py), a visit in the engines of Chrome, Firefox and Safari, and is published only when everything passes.

To repeat the measurements: `python -m eval.alerts`, `python -m eval.right`, `python -m eval.trials` and `python -m eval.speed`. They need no other data, because the models' answers are saved in [eval/scores](eval/scores). `--tune` runs the first three on the tuning articles.

| Folder | What's in it |
|---|---|
| [modelwatch/](modelwatch) | the service: API, worker, database, statistics and demo |
| [web/](web) | the demo page, the dashboard, and the build of the online demo |
| [eval/](eval), [results/](results) | the measurements and their results |
| [models/](models) | the two models |
| [migrations/](migrations) | the steps that create the database |

## License

MIT for the code. The newer articles in `web/demo.json` are headlines and first sentences from [Wikinews](https://en.wikinews.org) and its contributors, under [CC BY 2.5](https://creativecommons.org/licenses/by/2.5/) (published before 16 December 2024) or [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (after); each links to its article. The older ones are from [AG's corpus of news articles](https://web.archive.org/web/20261112071833/http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html); see its page for the terms of use. The typeface is [Archivo](https://fontsource.org/fonts/archivo) ([SIL Open Font License](web/archivo-LICENSE.txt)).
