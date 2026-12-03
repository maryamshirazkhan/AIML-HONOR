# Returns (RMA) Analytics Pipeline

**Course:** Advanced Python for Machine Learning (25CS03HT0301) - B.Tech. CSE (Honors in AI \& ML), Ramdeobaba University, Nagpur
**Student:** Maryam Khan  |  **Roll No.:** *10*  |  **Assignment No.:** 23 (random seed = 23)

A runnable, end-to-end machine-learning and data-engineering project for a fashion e-commerce
**returns / RMA** scenario. It predicts whether a returned item is *worn* (inspection grade "C")
and integrates all five syllabus units in a single pipeline:

```
python main.py      # one command runs Parts A -> E and writes everything to ./outputs/
```

> This is a plain Python project (no Jupyter notebooks). Every part is a module in
> `returns\_pipeline/` and is executed in order by `main.py`.

\---

## 1\. Problem and data

Synthetic data is generated with a fixed seed (`numpy.random.default\_rng(23)`), so every run is
reproducible:

|Table|Rows|Columns|
|-|-|-|
|`orders`|1000|order\_id, customer\_id, category (dress/shoes/shirt/jacket), amount|
|`returns`|300|order\_id, days\_since\_purchase, reason (size/defect/changed\_mind)|
|`inspection`|300|order\_id, grade (A/B/C)|

Target: `worn\_flag = 1` when the inspection grade is `C`.

## 2\. Rubric mapping (30 marks)

|Part|Unit / CO|File|What is implemented|
|-|-|-|-|
|**A** (6)|Unit I / CO1|`part\_a\_wrangling.py`|Abstract base class `BaseRMA` + `SizeRMA`, `ChangedMindRMA`, `DefectRMA`; self-registering **factory** `BaseRMA.create()`; custom exceptions (`ReturnWindowExpiredError`, `InvalidReturnError`); file I/O with `FileNotFoundError`/`EmptyDataError` handling; validated joins (`validate="one\_to\_one"`), method-chained `merge -> assign -> pipe`, `groupby`, `pivot\_table`/`melt` reshaping|
|**B** (6)|Unit II / CO2|`part\_b\_modeling.py`|**Patsy** formula with standardisation, interaction and contrasts (`Treatment` / `Sum`); `statsmodels` logit with odds ratios; OLS with diagnostics (Breusch-Pagan, Durbin-Watson, VIF); **leak-free sklearn `Pipeline`** (scaler + one-hot inside `ColumnTransformer`, stratified split, 5-fold CV on train only)|
|**C** (6)|Unit III / CO3|`part\_c\_numpy.py`|`ndarray` shape/strides, C vs Fortran order, **zero-copy** `sliding\_window\_view` / `as\_strided` (checked with `np.shares\_memory`), broadcasting vs `np.multiply.outer`, ufunc methods `accumulate` and `reduceat`, Numba `@vectorize` and `@guvectorize` kernels cross-checked against NumPy|
|**D** (6)|Unit IV / CO3|`part\_d\_storage\_viz.py`|Structured dtype records, `@njit(parallel=True)` + `prange` cost-curve kernel (verified and benchmarked against a NumPy version), `np.memmap` round-trip, HDF5 (gzip, attributes, partial read) via h5py, 2x2 Seaborn/Matplotlib diagnostic figure|
|**E** (6)|Unit V / CO4|`part\_e\_packaging.py`, `part\_e\_spark.py`, `part\_e\_deep\_learning.py`, `return\_audit\_pkg/`|`return\_audit` package built into a **`.whl`**; PySpark DataFrame ETL, RDD cross-check, `explain(True)` Catalyst plans, `mapInPandas`; the same classifier in **PyTorch** and **Keras** with a shared, leak-free data prep|
|Integration|CO1-CO4|`main.py`, `tests/`|One-command execution, fixed seeds, unit tests, this README|

## 3\. Project structure

```
Project\_Honor/
├── main.py                      # entry point (Parts A-E)
├── requirements.txt
├── README.md
├── returns\_pipeline/
│   ├── config.py                # seed, sizes, output directory
│   ├── part\_a\_wrangling.py
│   ├── part\_b\_modeling.py
│   ├── part\_c\_numpy.py
│   ├── part\_d\_storage\_viz.py
│   ├── part\_e\_packaging.py
│   ├── part\_e\_spark.py
│   └── part\_e\_deep\_learning.py
├── return\_audit\_pkg/            # source of the distributable package (.whl)
│   ├── pyproject.toml
│   └── return\_audit/\_\_init\_\_.py
├── tests/test\_pipeline.py
└── outputs/                     # created on first run (git-ignored)
```

## 4\. Setup

Requirements: **Python 3.10+**, and **Java 11/17** only for the PySpark step
(check with `java -version`).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

## 5\. Run

```bash
python main.py                  # full pipeline
python main.py --skip-spark     # if Java is not installed
python main.py --skip-dl        # if PyTorch/Keras are not installed
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

(Tests for optional libraries are skipped automatically if those libraries are missing.)

## 6\. Generated outputs (`outputs/`)

|File|Produced by|
|-|-|
|`returns.csv`, `merged.csv`|Part A|
|`logit\_odds\_ratios.csv`|Part B|
|`risk\_scores.npy`|Part C|
|`returns.dat` (memmap), `returns.h5` (HDF5), `part\_d\_plots.png`|Part D|
|`dist/return\_audit-0.1.0-py3-none-any.whl`|Part E|
|`returns.parquet`|Part E (Spark input)|
|`return\_model.pt` (PyTorch), `return\_model.keras` (Keras)|Part E|

Install the packaged wheel in your environment with:

```bash
pip install outputs/dist/return\_audit-0.1.0-py3-none-any.whl
python -c "import return\_audit; print(return\_audit.\_\_version\_\_)"
```

## 7\. Design decisions

* **Per-reason return windows.** Ordinary returns must arrive within 30 days; defective items get 45 days
(`DefectRMA`). The `is\_late` column is produced by the same classes, so the business rule lives in one place.
* **No leakage.** Scaling/encoding statistics are learnt on training rows only (inside the sklearn `Pipeline`;
in the deep-learning prep step the mean/std come from the training split). `customer\_returns` counts rows per
customer and never uses the label.
* **Reproducibility.** Seed 23 is used for data generation, splits, PyTorch and Keras.
* **Headless-safe plotting.** Figures are saved to disk (`Agg` backend), so the pipeline runs on servers too.
* **Keras backend.** Keras 3 runs on the PyTorch backend by default (`KERAS\_BACKEND=torch`) so no TensorFlow
install is needed; set `KERAS\_BACKEND=tensorflow` to override.

## 8\. Notes and limitations

* The data is **synthetic and the labels are random**, so there is no real signal to learn: expect
ROC-AUC close to 0.5 and neural-network accuracy close to the majority-class baseline (printed alongside the
accuracy). The goal of this project is the engineering and methodology (correct pipelines, no leakage,
reproducibility), not predictive power.
* FastAI is not used; the deep-learning requirement is covered with PyTorch and Keras.

