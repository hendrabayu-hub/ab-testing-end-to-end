# ab-testing-end-to-end

Proyek terintegrasi Pertemuan 15 — **DSC5111 Statistika Komputasional pada Sains Data**
(Hendra Bayu, NIM 267056032). **Case A: A/B Testing End-to-End** (frequentist + Bayesian + resampling).

## Overview

**Pertanyaan:** apakah conversion rate versi B lebih tinggi daripada versi A?

Data agregat yang dipakai adalah contoh dari materi: A = 72 konversi dari 1.200 user (6,00%), B = 86 dari 1.180 user (7,29%). Data dimodelkan sebagai $y_A \sim \mathrm{Bin}(n_A, p_A)$ dan $y_B \sim \mathrm{Bin}(n_B, p_B)$. Estimand-nya adalah $\Delta = p_B - p_A$.

| Komponen | Metode | Modul |
|---|---|---|
| Estimasi titik | $\hat\Delta = \hat p_B - \hat p_A$ | `src/data.py` |
| Interval | bootstrap nonparametrik user-level (percentile, basic, normal) + pembanding parametrik dan Wald | `src/resampling.py`, `src/models.py` |
| Uji hipotesis | permutation test two-sided $H_0: p_A = p_B$ (Monte Carlo) + p-value permutasi eksak (hipergeometrik) | `src/resampling.py` |
| Bayesian | Beta-Binomial, $P(p_B > p_A \mid \text{data})$ via Monte Carlo + integrasi numerik, sensitivitas prior | `src/models.py` |
| Desain studi | power dan ukuran sampel per grup | `src/metrics.py` |
| Stabilitas | konvergensi CI dan p-value terhadap jumlah resample B | `src/run.py` |
| Bonus | profiling loop vs batch, bootstrap paralel (SeedSequence) | `src/benchmark.py` |

## Struktur

```
ab-testing-end-to-end/
├── README.md
├── requirements.txt
├── .gitignore
├── experiments/
│   ├── config_base.json      # utama: seed 32, B_boot 20000, B_perm 40000, prior Beta(1,1), konvergensi, grid prior
│   ├── config_variant.json   # variasi: seed 33, B lebih kecil, prior Beta(2,2)
│   └── config_scaled.json    # skenario desain: rate serupa, n = 5000 per grup
├── src/
│   ├── run.py                # ENTRY POINT: config -> artifacts
│   ├── data.py  models.py  resampling.py  metrics.py  plots.py  utils.py
│   └── benchmark.py          # bonus: profiling, optimasi, paralel
├── tests/test_pipeline.py    # validasi Monte Carlo vs jawaban eksak, reproducibility seed
├── notebooks/                # notebook laporan (Run All), memanggil src/ dan membaca results/
└── results/
    ├── tables/               # ab_result_<name>.json, summary.csv, convergence_base.csv, benchmark.json
    ├── figures/              # ab_summary_<name>.png, convergence_base.png, prior_sensitivity_base.png
    └── logs/                 # run_<name>.log (seed, versi, runtime, ringkasan), profile_bootstrap_loop.txt
```

## Setup

Dibutuhkan Python 3.11 atau lebih baru.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate      Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce results

Semua perintah dijalankan dari root repo.

```bash
python -m pytest -q                                          # validasi (7 test)
python -m src.run --config experiments/config_base.json      # hasil utama
python -m src.run --config experiments/config_variant.json   # sensitivitas B dan prior
python -m src.run --config experiments/config_scaled.json    # skenario n = 5000 per grup
python -m src.benchmark                                      # bonus: profiling dan paralel
```

## Outputs

- `results/tables/ab_result_<name>.json`: config, data, semua hasil (Δ̂, CI, p-value, P(pB > pA), power), runtime, metadata (versi Python/NumPy/SciPy, platform, git commit).
- `results/tables/summary.csv`: satu baris per config untuk perbandingan cepat.
- `results/figures/*.png`: distribusi bootstrap, distribusi permutasi, posterior, konvergensi, sensitivitas prior.
- `results/logs/run_<name>.log`: seed, versi, runtime, dan ringkasan setiap run.

## Reproducibility

- **Seed:** master seed ada di config dan dipecah dengan `SeedSequence(seed).spawn(4)` menjadi aliran untuk bootstrap, permutasi, Bayesian, dan konvergensi. Semua randomness memakai `numpy.random.default_rng`, tanpa re-seeding di dalam loop.
- **Config:** tidak ada parameter hard-coded di pipeline; satu config menghasilkan satu set artifact.
- **Environment:** versi pinned di `requirements.txt`; versi aktual juga tercatat di setiap JSON.
- **Validasi:** p-value permutasi Monte Carlo dicek terhadap p-value eksak, dan $P(p_B > p_A)$ Monte Carlo dicek terhadap integrasi numerik.
- `results/` sengaja di-commit (berbeda dari `.gitignore` contoh di materi) agar hasil dapat diaudit tanpa menjalankan ulang. Angka runtime bergantung pada mesin; angka statistik identik untuk seed dan versi NumPy yang sama.
