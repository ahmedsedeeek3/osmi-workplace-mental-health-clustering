# Workplace Mental-Health Climate Clustering

Reproducible unsupervised analysis of the 2016 Open Sourcing Mental Illness
(OSMI) Mental Health in Tech Survey.

The project groups employed survey participants by workplace support,
disclosure climate, attitudes, and work context. Health history, diagnosis,
treatment, age, gender, and geography are deliberately excluded from cluster
construction and used only for aggregate descriptive checks.

## Main result

The analysis identifies two overlapping workplace-climate patterns:

- **Support-confident:** 518 respondents (45.2%). Relative to the other group,
  respondents report substantially greater confidence in disclosure, supervisor
  conversations, employer parity, resources, and anonymity.
- **Support-concerned:** 628 respondents (54.8%). Respondents report markedly
  greater concern about disclosure consequences, supervisor conversations,
  career effects, and coworker stigma.

The two-cluster k-means solution is highly reproducible across initialization
seeds (mean adjusted Rand index 0.999) but has a modest silhouette score
(0.085). The groups must therefore be treated as useful aggregate patterns, not
natural diagnoses, rigid employee types, or inputs to individual employment
decisions.

![Cluster profile heatmap](figures/06_cluster_profiles.png)

## Reproduce the analysis

Python 3.12 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py
python run_analysis.py
python -m pytest tests -q
```

The download script retrieves the archived 2016 CSV from Figshare and refuses
to continue unless its SHA-256 checksum and file size match the pinned source.
The raw responses remain under `data/raw/`, which is excluded from Git.

## Analytical design

1. Validate the raw file, dimensions, and duplicate-row contract.
2. Normalize whitespace and non-standardized gender responses.
3. Restrict the primary analysis to 1,146 currently employed respondents,
   because self-employed respondents followed a different survey branch and do
   not have employer-policy responses.
4. Select 21 closed-ended workplace-climate and attitude questions.
5. One-hot encode the categorical answers into 78 numeric features.
6. Apply PCA, retaining 38 components and 90.2% of encoded variance.
7. Compare k-means, diagonal Gaussian mixture, and Ward hierarchical solutions
   for `k = 2..8` using silhouette, Davies-Bouldin, Calinski-Harabasz, inertia,
   cluster balance, and GMM BIC.
8. Use metric MDS on a deterministic balanced sample as a nonlinear
   visualization sensitivity check.
9. Describe clusters with aggregate response indicators and demographic
   summaries.

## Repository contents

```text
.
├── data/                  # provenance notes; downloaded raw data stays ignored
├── figures/               # reproducibly generated aggregate figures
├── results/               # aggregate metrics and profile tables
├── scripts/
│   └── download_data.py
├── src/
│   └── mental_health_analysis/
├── tests/
├── run_analysis.py
└── requirements.txt
```

## Interpretation and limitations

- The survey is observational and self-reported; results are descriptive, not
  causal.
- The sample is geographically imbalanced and is not a probability sample of
  all technology workers.
- Survey routing creates structural missingness. Questions with heavy routing,
  open-ended explanations, condition names, and high-cardinality geographic or
  role fields are excluded from cluster construction.
- Internal cluster separation is modest, even though the first two-dimensional
  projections look visually separated. Two-dimensional plots retain only part
  of the information and cannot establish validity.
- Cluster membership must never be used for hiring, promotion, discipline,
  performance management, insurance, or clinical decisions.

## Data source and license

Open Sourcing Mental Illness Ltd. (2017), *OSMI Mental Health in Tech Survey*,
Figshare, version 1. DOI:
[10.6084/m9.figshare.5579458.v1](https://doi.org/10.6084/m9.figshare.5579458.v1).

The Figshare record reports a CC BY 4.0 license. The dataset is not redistributed
in this repository. The analysis code is available under the MIT License.
