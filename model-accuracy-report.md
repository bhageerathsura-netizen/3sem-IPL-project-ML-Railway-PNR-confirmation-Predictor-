# PNR confirmation model: accuracy check and retrain (Dec 2026)

## Is there real data to train on?
No. I searched for a public, labelled dataset of waitlisted PNRs and whether they got confirmed (Kaggle, government data, RTI releases, news). None exists. IRCTC/CRIS built their own prediction tool on internal booking history that is not published ([Indian Infrastructure, 2018](https://indianinfrastructure.com/2018/09/04/confirmation-prediction-tool-developed-for-wait-listed-rail-tickets/)). Public figures are only totals, e.g. 3.39 crore passengers could not travel on unconfirmed tickets in FY26 ([Angel One](https://www.angelone.in/news/economy/over-3-39-crore-indians-lost-train-journeys-in-fy26-as-waitlists-tatkal-rush-and-bots-overwhelm-railways)). So the app still trains on **simulated** data, and its percentages are only as realistic as the simulation.

What I did with the research: aligned the simulator with current Railway rules.
- Waitlist capped at 25% of a class's berths ([ETV Bharat](https://www.etvbharat.com/en/!bharat/indian-railways-boosts-confirmed-seats-by-75-percent-for-passengers-after-waiting-list-cap-enn25080103137)).
- Charts prepared 8 hours before departure ([Business Standard](https://www.business-standard.com/india-news/indian-railways-passenger-reservation-chart-departure-booking-rules-125063000537_1.html)).
- Booking opens 60 days ahead, so lead time is now 1 to 60 days (was up to 74).
- Added the Duronto, Dehradun Express and Chennai Mail trains the app shows, so "Duronto" is no longer unseen by the model.
- 60,000 rows instead of 20,000.

## How accurate was the old model?
Because the data is simulated, every row stores the true probability it was drawn from. That lets us measure what matters for the user: how far the shown percentage is from the truth.

| On the new 60k data (12k test rows) | Old model (Random Forest) | New model (monotonic Gradient Boosting) | Best possible |
|---|---|---|---|
| Average error of the shown % vs true % | 5.45 points | **2.98 points** | 0 |
| Accuracy (confirmed vs not) | ~83% | 83.3% | 83.6% |
| ROC-AUC | 0.905 | 0.912 | 0.916 |
| Log loss (lower is better) | 0.392 | 0.377 | 0.368 |

On the old 20k data, the old model's average error was 6.7 points.

**Why accuracy stays near 83%:** a ticket with a true 70% chance still fails 30% of the time. Even a perfect model can't score above about 84% here. The real gain is that the percentage itself is now about twice as close to the truth.

## What changed in the model
- `models/features.py`: one feature module now shared by training and `app.py`. It adds domain features (berths in the class, quota priority, estimated berths freed before charting, and the ratio of those to the WL number).
- `models/train_model.py`: compares Logistic Regression, a calibrated Random Forest and a monotonic Gradient Boosting model. It keeps the one with the lowest log loss. "Monotonic" means a higher WL number can never raise the chance, and more days left can never lower it.
- The model file shrank from 30.8 MB to 0.12 MB.
- `model_metrics.json` keeps the old `random_forest` key, so the dashboard still works. It also adds `primary_model`, `candidates` and `theoretical_ceiling`.

## Spot checks (Delhi-Mumbai, 3A, GNWL, 14 days)
WL 1 → 98.7%, WL 25 → 89.8%, WL 50 → 65.8%, WL 90 → 42.4%. At WL 25: RLWL 24.5%, PQWL 8.9%. Festive season 25.2%, festive weekend 9.1%.

## To make it truly accurate
Collect real outcomes: log each user's PNR, WL number and days left, then check the final status after charting. A few thousand real outcomes would let you retrain on real data with the same `train_model.py`.

## Rebuild
`python data/generate_dataset.py && python models/train_model.py`. `requirements.txt` now pins scikit-learn 1.10.0, because a saved model only loads on the version that saved it. The old file did not load on 1.10. If you use another version, retrain.
