# Data mining and search algorithms

**Which customers will buy again within 30 days?** I used 541,909 invoice lines from [UCI Online Retail](https://doi.org/10.24432/C5BW33) to compare purchase frequency and recency with logistic regression and gradient boosting. The last 30 complete days were reserved for testing.

[Change the review budget](https://nikolatopalov.com/work/data-mining/#case-evidence) · [Reproduce the forecast](repurchase/) · [Inspect the code](repurchase/forecast.py) · [See all ten budgets](repurchase/results.json)

## When the better ranking misses more buyers

Of **2,559** active customers, **1,101** bought again. With room to review 511 customers, sorting by invoice count found 21 more returning buyers than the model selected on validation.

| Method | Test ROC AUC | Buyers found | Precision at 511 |
| --- | ---: | ---: | ---: |
| Recency | 0.590 | 282 | 55.2% |
| Invoice count | 0.691 | **396** | **77.5%** |
| Gradient boosting | **0.705** | 375 | 73.4% |

ROC AUC compares positive and negative cases across the entire list. A fixed budget rewards getting the first 511 places right. Even the least favorable way of breaking ties at the invoice-count cutoff would find 395 buyers.

I would use invoice count for this queue and retest it outside the holiday period. This experiment measures repeat purchases at one retailer. It cannot tell us whether contacting someone would change their decision.

[Time splits, confidence intervals and data attribution](repurchase/README.md) · [Offline tests](repurchase/test_forecast.py)

## Synthetic classification lab

The [classification benchmark](Practicum/Final-Project/mega-data-mining-suite.py) explores the difference between ranking and a fixed threshold on generated data. Other exercises cover clustering, association rules, recommender systems and combinatorial search.

[Step through K-means](https://nikolatopalov.com/work/data-mining/#demo) · [Open the review budget notebook](https://github.com/NikolaT24/NikolaT24/blob/main/lab/review-budget.ipynb)

## Reproduce the benchmark

Use Python 3.12 from the repository root. The following commands create an isolated environment on Linux or macOS and install the [pinned packages](Practicum/Final-Project/requirements.txt).

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r Practicum/Final-Project/requirements.txt
python Practicum/Final-Project/mega-data-mining-suite.py --quick
```

The quick run generates its own data and prints the mean validation scores for logistic regression.

```text
Training rows: 24,000 | Held out: 6,000
Five-fold ROC AUC: 0.892
Five-fold F1: 0.559
```

**Why the scores differ.** Suppose a positive case scores 0.49 and a negative one scores 0.10. The model ranks the pair correctly, but a 0.50 cutoff misses the positive. ROC AUC measures ranking across thresholds. F1 combines precision and recall at the chosen cutoff.

### Evaluation protocol

1. A fixed seed of 42 generates 30,000 synthetic observations with 45 features and imbalanced classes. The generator introduces missing values, outliers and 500 duplicates.
2. The pipeline removes duplicate rows before a stratified 80/20 split. The quick run leaves the 6,000 test rows untouched.
3. Each of five stratified folds fits median imputation, standardization, selection of 30 features and class-balanced logistic regression on its own training portion. Each validation fold contains 4,800 rows.

These measurements describe this synthetic experiment. The [review budget notebook](https://github.com/NikolaT24/NikolaT24/blob/main/lab/review-budget.ipynb) uses out-of-fold predictions to explore how many positive cases a reviewer can find with a limited number of inspections.

### Full experiment

Omit `--quick` to compare 11 classifiers, tune random forests and gradient boosting, evaluate ensembles, and run PCA, clustering and outlier detection. The full run can require substantial CPU time and memory. It writes reports, charts and models to `mega_data_mining_outputs/`.

| Output | How to read it |
| --- | --- |
| `cross_validation_model_comparison.csv` | Mean training-fold metrics for the candidate classifiers, ranked by ROC AUC |
| `best_final_model.pkl` | Classifier selected by training cross-validation and refit on all training rows |
| `final_model_results.csv` | Held-out comparison of the selected classifier, tuned models and ensembles |
| `clustering_comparison.csv` and `cluster_assignments.csv` | Candidate clustering scores and labels for the highest silhouette score. DBSCAN noise points contribute zero to the mean silhouette and are counted separately. If DBSCAN wins, the final fit reuses its selected radius. |

## Standalone exercises

The following examples use the Python standard library and the included [Iris data](kNN_iris/iris.data).

```sh
printf '5\n' | python3 kNN_iris/kNN_iris.py
printf 'bread,milk\nbread\nmilk\n' | python3 Practicum/apriori-algorithm.py -d , -f tsv
printf '8\n-1\n1 2 3 4 5 6 7 0 8\n' | python3 npuzzle.py
```

The [nearest-neighbor classifier](kNN_iris/kNN_iris.py) gives 95.83% mean accuracy over ten training folds at *k* = 5. [Apriori](Practicum/apriori-algorithm.py) finds two rules, each with confidence 0.5 and lift 0.75. The [sliding puzzle](npuzzle.py) takes one move, `left`.

| Exercise | Input |
| --- | --- |
| [Knapsack](kp.py) | Capacity, item count, then weight and value for each item |
| [N-Queens](n-queens.py) | Board size. The output gives the zero-based row of each column’s queen. |
| [Frog Leap](frog-leap.py) | Number of frogs on each side of the gap |
| [Sliding tiles](npuzzle.py) | Tile count, target blank index (−1 for last) and board entries. Zero marks the blank. |
| [Tic-tac-toe](tictactoe.py) | `JUDGE` or `GAME` followed by turn information and an ASCII board |
| [Voting records](naive-bayes-voting.py) | `0` for abstentions or `1` for training-fold mode imputation. This script fetches data from UCI. |

## Tests and optional dependencies

Run `python3 -m unittest discover -s tests -v` for the [exercise tests](tests/test_examples.py) and [numerical fixtures](tests/test_practicum.py). Tests that need NumPy or PyTorch skip when those packages are absent. To include the self-organizing map suites, use the benchmark environment and follow the [CI workflow](.github/workflows/verify.yml).

```sh
python -m pip install pytest
python -m pytest -q Practicum/Kohonen-map.py Practicum/SOM-clustering.py tests
```

<details>
<summary>External datasets and additional packages</summary>

- [Movie recommendations](Practicum/movie_rbm.py) require NumPy and PyTorch. Extract [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) into `ml-100k/` with `u1.base` and `u1.test` directly inside. Run `python Practicum/movie_rbm.py ml-100k --epochs 1`. Ratings of 3 or higher count as positive. Unrated entries are excluded from the error calculation.
- [Review classification](Practicum/NLP.py) uses NLTK and `Restaurant_Reviews.tsv`. Run `python -m nltk.downloader stopwords` once before training. The vocabulary is fitted on training reviews only.
- [Churn prediction](Practicum/customer-churn-ANN.py) uses TensorFlow and `Churn_Modelling.csv`. Training, test and individual predictions use the same fitted encoder.
- [Ad selection](Practicum/random-selection-baseline.py) reads `Ads_CTR_Optimisation.csv`.

Place the last three files in the working directory. These datasets are separate from the synthetic experiment.

</details>
