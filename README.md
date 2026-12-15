# Data mining and search algorithms

How well can a model rank the positive examples while still missing positives at its default cutoff? My [final project](Practicum/Final-Project/mega-data-mining-suite.py) compares both measurements for the same classifier. Smaller exercises cover nearest neighbors, association rules, optimization and game search.

## Reproduce the benchmark

Use Python 3.12 from the repository root. The following commands create an isolated environment on Linux or macOS.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r Practicum/Final-Project/requirements.txt
python Practicum/Final-Project/mega-data-mining-suite.py --quick
```

The seeded generator adds missing values, outliers and 500 duplicate rows. After removing duplicates, 24,000 rows go into five stratified folds. The remaining 6,000 stay out of the quick run. Each fold fits median imputation, scaling, feature selection and logistic regression only on its training rows.

| Mean across the five folds | Reference run |
| --- | ---: |
| ROC AUC | 0.892 |
| F1 at the default cutoff | 0.559 |

ROC AUC measures ranking across thresholds. F1 combines precision and recall at a single cutoff. These measurements describe the synthetic dataset. [Explore the results on my portfolio](https://nikolatopalov.com/work/data-mining/#case-evidence).

Omit `--quick` for the full experiment. It compares 11 classifiers, runs hyperparameter searches, fits ensembles and performs clustering. It can take substantial CPU time and memory. Reports, charts and model files go to `mega_data_mining_outputs/`. The saved primary model is selected by training cross-validation before comparing held-out scores.

## Try an exercise without installing packages

```sh
printf '5\n' | python3 kNN_iris/kNN_iris.py
printf 'bread,milk\nbread\nmilk\n' | python3 Practicum/apriori-algorithm.py -d , -f tsv
printf '8\n-1\n1 2 3 4 5 6 7 0 8\n' | python3 npuzzle.py
python3 -m unittest discover -s tests -v
```

The included Iris data gives 95.83% mean accuracy on ten training folds at k = 5. The last puzzle tile moves left once to solve the board. The test runner skips optional numerical checks when their packages are absent.

| Exercise | Input |
| --- | --- |
| [Knapsack](kp.py) | Capacity, item count, then weight and value for each item. The last line is the optimum. |
| [N-Queens](n-queens.py) | Board size. The solution gives the zero-based row of each column's queen. |
| [Frog Leap](frog-leap.py) | Number of frogs on each side of the gap. |
| [Sliding tiles](npuzzle.py) | Tile count, target blank index (−1 for last), then board entries. Zero marks the blank. |
| [Tic-tac-toe](tictactoe.py) | JUDGE or GAME followed by turn information and an ASCII board. |
| [Voting records](naive-bayes-voting.py) | Enter 0 for abstentions or 1 for training-fold mode imputation. This fetches data from UCI. |

## Other practicum dependencies

For the MovieLens exercise, install NumPy and PyTorch. Extract [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/) so the given directory contains `u1.base` and `u1.test`.

```sh
python Practicum/movie_rbm.py ml-100k --epochs 1
```

The three original RBM entry points share this implementation. Ratings of 3 or higher count as positive. Unrated entries are excluded from the error calculation.

The self-organizing maps require NumPy. Run their original tests with `python -m pytest Practicum/Kohonen-map.py Practicum/SOM-clustering.py` after installing pytest.

The remaining dataset-based examples expect local inputs in the working directory. The NLP exercise uses NLTK and `Restaurant_Reviews.tsv`, churn prediction uses TensorFlow and `Churn_Modelling.csv`, and the ad baseline uses `Ads_CTR_Optimisation.csv`. These datasets are separate from the benchmark.
