# Domain Adaptive Fine Tuning of SmolLM2-360M for Medical Q&A

Fine-tuning a 360M-parameter language model on a mixed medical Q&A corpus using full Supervised Fine-Tuning (SFT), then benchmarking it against larger models to study the cost-performance tradeoff of small domain-adapted models.

## Research Question

> How much of a 7B instruction-tuned model's medical Q&A performance can a fine-tuned 360M model recover at roughly 20x lower inference cost?

## Approach

- **Base model:** `HuggingFaceTB/SmolLM2-360M` (base pretrained checkpoint, not instruction-tuned)
- **Method:** Full Supervised Fine-Tuning, with all weights updated (no LoRA/QLoRA; the model fits comfortably in T4 VRAM at ~0.72GB in fp16)
- **Training format:** Alpaca-style schema (`instruction` / `input` / `output`)
- **Evaluation:** ROUGE (1, 2, L) against the base model and Mistral-7B (base and instruct)

## Training Corpus

Five medical Q&A datasets are unified into a single Alpaca-style format:

| Dataset | Source | Usable rows | Description |
|---|---|---|---|
| MedQUAD | Parsed from GitHub XML (`abachaa/MedQuAD`) | 16,407 | Intent-typed NIH disease/condition Q&A |
| MedMCQA | `openlifescienceai/medmcqa` | 182,822 | Medical entrance-exam multiple-choice questions |
| ChatDoctor | `lavita/ChatDoctor-HealthCareMagic-100k` | ~112,156 | Real patient-doctor conversations |
| PubMedQA | `qiaojin/PubMedQA` (`pqa_labeled`) | 1,000 | Biomedical research abstract Q&A (human-labeled subset) |
| MedQA USMLE | `GBaker/MedQA-USMLE-4-options` | 10,178 | US licensing-exam clinical vignettes |

Notable data-quality decisions made during exploration:
- **MedQUAD:** 65% of raw answers were empty due to copyright redaction (MedlinePlus Drug info and A.D.A.M. medical encyclopedia). These rows were dropped, leaving 16,407 usable disease-focused pairs.
- **PubMedQA:** only the human-annotated `pqa_labeled` subset is used. The larger `pqa_artificial` subset (211K) was rejected for having auto-generated labels heavily skewed toward "yes" (~93%), and `pqa_unlabeled` has no decision labels.

## Preprocessing

All preprocessing is in `notebooks/02_data_preprocessing.ipynb`, one section per dataset. Every row keeps two extra columns besides the Alpaca fields, `dataset` and `category` (the source's own label, such as question type or subject), so results can be broken down by dataset and category.

**MedQUAD**
- Dropped 14 rows with no disease name and 48 exact duplicate question-answer pairs, leaving 16,345 rows.
- Split by disease so that no disease appears in more than one split. 392 diseases were spelled more than one way, so names were normalised first (5,125 raw names became 4,711 groups). Split with scikit-learn's `GroupShuffleSplit`: train 13,125 (80.3%), validation 1,636 (10.0%), test 1,584 (9.7%).
- Tidied whitespace left over from the XML source (4,680 answers had runs of 3 or more spaces). Only spacing changed, never wording.

**MedMCQA**
- The official test split has no answers, so the official validation split becomes the test set, which keeps results comparable with published MedMCQA results. The official train split is divided 90/10 into train and validation, grouped so that repeated questions never fall in both.
- Dropped 438 questions that refer to a missing image, the 380 groups of repeated questions whose copies disagree on the answer, and extra copies of other repeated questions.
- "All of the above" answers are rewritten as the text of the other options; "None of the above" and "Both" answers are dropped.
- Stripped the "Ans. is 'd' i.e." style prefix from explanations, since it puts a bare letter back into the target.
- Targets are free text: "The correct answer is [option text]." followed by the explanation when there is one.
- Result: train 146,226, validation 16,248, test 4,126.

## Repository Structure

```
smollm2-medical-sft/
├── notebooks/
│   ├── 01a_data_exploration_medquad.ipynb
│   ├── 01b_data_exploration_medmcqa.ipynb
│   ├── 01c_data_exploration_chatdoctor.ipynb
│   ├── 01d_data_exploration_pubmedqa.ipynb
│   ├── 01e_data_exploration_medqa_usmle.ipynb
│   └── 02_data_preprocessing.ipynb
├── configs/
├── src/
├── results/
├── requirements.txt
├── DOCUMENTATION.md
└── README.md
```

Detailed exploration findings, decisions, and rationale are documented in [`DOCUMENTATION.md`](DOCUMENTATION.md).

## Setup

```bash
# Clone the repository
git clone https://github.com/PrajwalSathyanarayana/smollm2-medical-sft.git
cd smollm2-medical-sft

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

HuggingFace authentication (for loading datasets) is handled via `hf auth login` or a local `.env` file containing `HF_TOKEN`.

## Environment

Data exploration and preprocessing are done locally (VS Code + venv). GPU-dependent training and evaluation run on Google Colab (T4). Datasets are stored in Google Drive during development.

## Status

Data exploration is complete for all five datasets, each with a further analysis section (duplicates, damaged text, token lengths). Preprocessing is complete for MedQUAD and MedMCQA; ChatDoctor, PubMedQA and MedQA USMLE are in progress.
