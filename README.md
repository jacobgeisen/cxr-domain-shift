# cxr-domain-shift-efficiency

Benchmarking **cross-domain generalization and sample efficiency** for chest X-ray (CXR) classification across **CheXpert**, **NIH ChestX-ray14**, and **PadChest**.

This repository evaluates how **Zero-Shot**, **Linear Probing**, and **LoRA** fine-tuning behave across adaptation budgets ranging from **N = 500 to N = 50,000 samples**—measuring both in-domain gains and out-of-domain forgetting under hospital distribution shift.

---

## Motivation

Chest X-ray classifiers often exploit hospital-specific shortcuts (scanner artifacts, portable imaging cues, AP vs. PA geometry, and institutional disease prevalence) rather than pure lung pathology. As a result, a model trained on one hospital system frequently suffers significant performance drops when deployed to another.

This benchmark answers a practical deployment question: **Given a target hospital's annotation budget, which adaptation strategy provides the best accuracy-to-generalization tradeoff?**

---

## Datasets & Setup

All experiments evaluate on **5 harmonized thoracic pathology labels** shared across all three datasets:
* **Atelectasis** | **Cardiomegaly** | **Consolidation** | **Edema** | **Pleural Effusion**

| Dataset | Role | Origin | Details |
| :--- | :--- | :--- | :--- |
| **CheXpert** | Source / OOD Eval | Stanford Health Care (USA) | 224,316 images; U-Zeros mapping (`-1 → 0`) |
| **NIH ChestX-ray14** | Target / Eval | NIH Clinical Center (USA) | 112,120 frontal images |
| **PadChest** | Target / Eval | Hospital Universitario de San Juan (Spain) | 160,868 images; UMLS concept mapping |

* **Splits:** Strict patient-level partitioning to prevent data leakage (20,000-image test sets).
* **Adaptation Budgets (N):** `500`, `1,000`, `2,500`, `5,000`, `10,000`, `25,000`, `50,000`.
* **Primary Metrics:** Macro AUROC and Macro Balanced Accuracy (BAcc).

---

## Results Summary

### Adaptation Regime Comparison (Mean Across Evaluation Domains)

| Adapt Domain | Method | Mean AUROC (N=500) | Mean AUROC (N=50,000) | Mean BAcc (N=500) | Mean BAcc (N=50,000) | Key Behavior |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **None** | Zero-Shot | **0.8000** | 0.8000 | **0.7500** | 0.7500 | Foundation baseline (no target labels) |
| **NIH** | Linear Probe | 0.6888 | 0.7948 | 0.6709 | 0.7422 | Sharp low-N drop; scales steadily |
| **NIH** | LoRA | **0.8002** | **0.7966** | **0.7498** | 0.7410 | Zero-shot parity at N=500; resists forgetting |
| **PadChest** | Linear Probe | 0.7704 | **0.8168** | 0.7221 | **0.7577** | Highest overall ceiling at high N |
| **PadChest** | LoRA | **0.8000** | 0.7826 | **0.7497** | 0.7342 | Rapid saturation; optimal at low N |

### Peak & Notable Per-Domain AUROC

| Metric / Scenario | Adaptation Config | CheXpert | NIH | PadChest |
| :--- | :--- | :---: | :---: | :---: |
| **Zero-Shot Baseline** | None (N=0) | 0.8284 | 0.7369 | 0.8346 |
| **Peak In-Domain (PadChest)** | PadChest, Linear Probe (N=50K) | 0.8194 | 0.7645 | **0.8664** |
| **Peak In-Domain (NIH)** | NIH, Linear Probe (N=50K) | 0.7658 | **0.7922** | 0.8264 |
| **Low-Data Stability** | NIH, LoRA (N=500) | **0.8288** | 0.7371 | 0.8348 |
| **Low-Data Degradation** | NIH, Linear Probe (N=500) | 0.6629 | 0.6720 | 0.7315 |

*(Peak Balanced Accuracy: **0.8049** on PadChest with Linear Probe at N=50,000.)*

---

## Key Findings

1. **Low-Resource Regime (N ≤ 2,500):** LoRA substantially outperforms Linear Probing in low-data settings. At N=500, LoRA maintains zero-shot parity (~0.800 mean AUROC), whereas Linear Probing degrades sharply—dropping CheXpert AUROC from `0.8284` to `0.6629`.
2. **High-Data Crossover (N ≥ 2,500):** Linear Probing scales monotonically with more target labels, surpassing LoRA and reaching peak in-domain discrimination on PadChest (`0.8664` AUROC) and NIH (`0.7922` AUROC).
3. **Out-of-Domain Generalization:** LoRA mitigates catastrophic forgetting, keeping CheXpert test AUROC above `0.810` across all NIH adaptation budgets, while Linear Probing exhibits mild-to-moderate OOD degradation as target data scales.
4. **Deployment Takeaway:** Use **LoRA** for clinics with limited labeled data (N ≤ 2,500) or multi-site deployment needs; use **Linear Probing** when large-scale, site-specific annotations (N ≥ 25,000) are available.

---

## Project Structure

```text
cxr-domain-shift-efficiency/
├── data/               # Dataset split definitions & label harmonization scripts
├── src/
│   ├── train.py        # Training loops for Linear Probe & LoRA
│   ├── evaluate.py     # Cross-domain AUROC & Balanced Accuracy evaluation
│   └── plot_curves.py  # Scaling curve & summary visualizations
├── results/            # Raw CSV sweeps and generated figures
└── README.md
