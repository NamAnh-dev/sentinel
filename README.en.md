# Sentinel: which 100 transactions should a fraud team review today?

*[Tiếng Việt](README.md) has the full write-up. This page is the one-minute version.*

A team can review 100 of about 2,800 daily transactions. Sentinel ranks them, serves the ranking as an API, watches for
data drift, and designs the experiment that would prove the new ranking works in production.

## At a glance

| Question | Result |
| --- | --- |
| Does the ranking matter? | Probability × amount blocks **63.4%** of fraud dollars, vs 45.0% by probability and 38.3% by amount |
| Is that luck? | It wins in all 4 test weeks; day-level bootstrap gives +18.4 points, 95% interval +14.1 to +23.4 |
| Is the model any good? | Test PR-AUC **0.53** at a 3.5% fraud rate (logistic regression: 0.23) |
| How fast is the API? | p50 **58 → 29 ms** per call after profiling; 8 concurrent callers: 663 → 238 ms |
| Does monitoring work? | 0 false alarms over 4 test weeks; both injected incidents caught (amounts in cents, empty column) |
| How long is the A/B test? | About **32 days** for 80% power |

## Two mistakes worth reading about

**My first guess about latency was wrong.** I blamed LightGBM threads fighting for CPU and pinned them to one. Nothing
changed. Timing each step showed the model took 8 ms and building features took 48 ms, because columns were added to a
DataFrame one at a time. The rewrite gives identical features on 156,364 real transactions.

**A sensible-looking experiment design was broken.** Splitting cards into two fixed groups lets both arms run on the same
day, so it should need less data. An A/A test (both groups use the same ranking) reported a "difference" 34% of the time
at 28 days instead of 5%. Whichever group happens to hold the expensive fraud wins every day. Re-drawing the groups daily
brings it back to 5%.

## Design decisions

- **Split by time.** 126 days to train, 28 to validate, 28 to test. A random split would let the model see the future.
- **Money, not accuracy.** At 3.5% fraud, a model that flags nothing is 96.5% accurate.
- **One file per model version.** Model, feature builder, calibrator and training distribution are saved together, so a new
  model can never run with old features. Every API response names the version.
- **Unknown fields are rejected.** A typo such as `C_13` returns an error instead of being scored as a missing value.
- **Train/serve parity is a test.** The same transactions must get the same score offline and through the API.

## Run it

```bash
docker compose up --build     # then open http://localhost:8000/docs
```

The image ships with a demo model trained on synthetic data, because the competition rules do not allow sharing the real
data. To reproduce the numbers above, download IEEE-CIS from Kaggle and run `python -m src.train`.

## Known limits

- US e-commerce data, not Vietnamese banking. Labels come from chargebacks and can be late or missing.
- The simulation assumes a reviewed fraud is fully recovered, and that every review costs the same.
- The API has no authentication, and drift history lives in the memory of a single process.
- A/B test length is estimated from 28 past days; real day-to-day variation may differ.
