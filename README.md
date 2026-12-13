# Customer Survival Intelligence

A synthetic marketing data science project for prioritizing subscriber retention outreach and testing its economics. Every customer record, model result, and campaign scenario in this repository is simulated.

## Executive summary

A retention team needs to choose whom to contact while working within an outreach budget. Survival analysis estimates when customers might churn and incorporates customers whose follow-up ends before churn. In Dataset B, the top 20% of the seed-42 holdout captured 147 of 508 observed 90-day churns, or 28.9% capture and 1.45× lift. Another 116 customers had unknown 90-day outcomes. These results describe predictive targeting in a simulation. Incremental campaign retention requires a separate causal estimate.

![Training-cohort Kaplan–Meier retention by plan on synthetic Dataset A](results/survival.png)

![Dataset B calibration by risk segment and plan](reports/dataset-b-calibration.png)

## Synthetic datasets

| Dataset | Population | Prediction origin | Time unit |
| --- | --- | --- | --- |
| A · Statistical benchmark | 10,000 synthetic subscribers | Signup | Months |
| B · Behavioural subscriptions | 10,000 synthetic eligible customers per seed | First instant of subscription day 90 | Days |

Dataset A draws Weibull lifetimes with a shared shape and independent censoring. Its supplied data and figures are preserved in `results/`. Dataset B uses pre-landmark billing, activity, engagement, adoption, support, discount, acquisition, contract, price, and satisfaction variables. Eligible customers survive and remain active at the landmark. Dataset B is generated locally and its follow-up is randomized independently. See the [data dictionary](data/README.md).

## Methodology and model comparison

Kaplan–Meier estimates the probability of remaining subscribed. The training-cohort curve serves as a common baseline. Cox PH estimates hazard ratios with a shared baseline hazard, and Weibull AFT estimates multiplicative changes in event time. An optional contract-stratified Cox fits separate baseline hazards for 1-, 6-, and 12-month contracts with other coefficients shared. This reflects a simulated change in hazard at expiry while permitting a direct sensitivity comparison.

For signup-origin survival $S(t)$, conditional churn between landmark $L$ and $L+u$ is $1-S(L+u)/S(L)$. Dataset B models time from the landmark, so the churn probability is $1-S_{L}(u)$.

At horizon $t$, the inverse probability of censoring weighted (IPCW) Brier score averages
$\mathbf{1}(Y_i\le t,\delta_i=1)\hat S_i(t)^2/\hat G(Y_i^-)
+ \mathbf{1}(Y_i>t)(1-\hat S_i(t))^2/\hat G(t)$
over held-out customers. Here $Y$ is observed follow-up, $\delta$ marks churn, and $\hat G$ is the reverse Kaplan–Meier censoring survival estimated from training. The integrated score averages prediction error across the supported time grid. Lower scores are better.

| Seed 42 integrated Brier | Training KM | Cox PH | Weibull AFT | Stratified Cox |
| --- | ---: | ---: | ---: | ---: |
| A · months 3–24 | 0.21620 | 0.19625 | 0.19624 | — |
| B · days 90–720 | 0.19294 | 0.17511 | 0.17512 | 0.17483 |

Across three seeds, the stratified model produced mixed calibration changes and small differences in integrated prediction error. See the [methods and support rules](docs/methodology.md) and [release validation](reports/phase3-validation.md).

## Risk segments and retention economics

The 90-day Cox scores use training quartiles to define Low, Medium, High, and Critical. Equal scores stay together. The held-out export provides 30-, 60-, and 90-day conditional probabilities and separate observed labels. Customers censored before a horizon receive an unknown label. Outreach tables show capture among observed churns, actual audience size, lift, and unknown counts.

The [educational notebook](notebooks/Customer_Survival_Intelligence.ipynb) includes a simulator. For $N$ contacts, contact cost $c$, incentive cost $i$, redemption probability $r$, contribution margin $m$, and assumed absolute retention uplift $u$, cost is $N(c+ir)$ and incremental contribution is $Num$. Net profit subtracts cost, ROI divides net profit by cost, and break-even uplift is $(c+ir)/m$ when defined. The model’s churn prediction informs whom to contact. The scenario’s assumed change in retention can be validated using randomized outreach.

## Install with uv

Run from the repository root using Python 3.12. Use a new environment for each project. For Windows PowerShell:

```powershell
uv venv --python 3.12.12
uv pip install --python .\.venv\Scripts\python.exe -c requirements/validated-constraints.txt -r requirements.txt
.\.venv\Scripts\python.exe advanced.py --output phase3-output --sensitivity
```

For Linux:

```bash
uv venv --python 3.12.12
uv pip install --python .venv/bin/python -c requirements/validated-constraints.txt -r requirements.txt
.venv/bin/python advanced.py --output phase3-output --sensitivity
```

Use an empty output directory. Omit `--sensitivity` to reproduce the original three-model comparison. For a fully pinned, hash-checked Windows installation, use the files in [requirements/](requirements/README.md). The online Linux instructions also constrain the validated shared dependency versions. Linux-specific resolution remains unverified.

## Reproduce and explore

```sh
uv run --no-project python verify_baseline.py
uv run --no-project python -m unittest discover -v
uv pip install -r requirements-notebook.txt -r requirements/lab.txt
uv run --no-project python -m jupyterlab
```

Open `notebooks/Customer_Survival_Intelligence.ipynb` and run all cells. The complete pipeline uses seeds 42, 73, and 101 and 200 holdout bootstrap replicates. The baseline verifier uses a temporary directory, compares numeric CSV content, checks PNG dimensions, and reports pixel differences. Read [CONTRIBUTING.md](CONTRIBUTING.md) for the fast notebook smoke check and lint commands.

## Limitations, learning, and roadmap

The data, eligibility rules, censoring, and effects are synthetic. Both main models benefit from the benchmark’s generator. Long-horizon estimates rely on fewer observed customers and larger censoring weights. Bootstrap intervals condition on fixed model fits and censoring weights. Dataset B’s synthetic holdout does not measure future-cohort drift, real customer performance, or realized business impact.

Use the project to teach censoring, compare discrimination with calibration, explore training-defined risk segments, and turn a retention question into an experiment. Potential extensions include time-varying effects tied explicitly to expiry, paired uncertainty for model differences, dependent-censoring scenarios, and capacity allocation under uncertain treatment effects.

**Author:** Aswini Kumar Palo. Released under the [MIT licence](LICENSE).
