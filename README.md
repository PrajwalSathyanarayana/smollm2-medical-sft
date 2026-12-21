# Domain Adaptive Fine Tuning of SmolLM2-360M for Medical Q&A

Fine-tuning a 360M-parameter language model on a mixed medical Q&A corpus using full Supervised Fine-Tuning (SFT), then benchmarking it against larger models to study the cost-performance tradeoff of small domain-adapted models.

## Research Question

> How much of a 7B instruction-tuned model's medical Q&A performance can a fine-tuned 360M model recover at roughly 20x lower inference cost?

## Approach

- **Base model:** `HuggingFaceTB/SmolLM2-360M` (base pretrained checkpoint, not instruction-tuned)
- **Method:** Full Supervised Fine-Tuning, with all weights updated (no LoRA/QLoRA; the model fits comfortably in T4 VRAM at ~0.72GB in fp16)
- **Training format:** Alpaca-style schema (`instruction` / `input` / `output`)
- **Evaluation:** two fine-tuned variants (natural and temperature-balanced data mix) compared with the base model and Mistral-7B (base and instruct) on the held-out test set, using ROUGE, accuracy and other standard metrics

## Training Corpus

Five medical Q&A datasets are unified into a single Alpaca-style format:

| Dataset | Source | Usable rows | Description |
|---|---|---|---|
| MedQUAD | Parsed from GitHub XML (`abachaa/MedQuAD`) | 16,407 | Intent-typed NIH disease/condition Q&A |
| MedMCQA | `openlifescienceai/medmcqa` | 182,822 | Medical entrance-exam multiple-choice questions |
| ChatDoctor | `lavita/ChatDoctor-HealthCareMagic-100k` | ~112,156 | Real patient-doctor conversations |
| PubMedQA | `qiaojin/PubMedQA` (`pqa_labeled`, plus `pqa_artificial` for train) | 1,000 expert + 30,214 artificial | Biomedical research abstract Q&A |
| MedQA USMLE | `GBaker/MedQA-USMLE-4-options` | 10,178 | US licensing-exam clinical vignettes |

Notable data-quality decisions made during exploration:
- **MedQUAD:** 65% of raw answers were empty due to copyright redaction (MedlinePlus Drug info and A.D.A.M. medical encyclopedia). These rows were dropped, leaving 16,407 usable disease-focused pairs.
- **PubMedQA:** the 1,000 expert-labelled `pqa_labeled` rows give train, validation and the official test set. Exploration first rejected the larger `pqa_artificial` subset (211K) because its auto-generated labels are about 93% "yes". It was added back to train only, in a yes/no-balanced sample, after the PubMedQA paper showed it raises accuracy on the official test (BioBERT: 56.98% to 66.90%) and because 450 expert training rows are very few. `pqa_unlabeled` has no decision labels and is not used.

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

**ChatDoctor**
- The replies were scraped from a website and anonymised, and both steps left damage. Of 112,165 rows, 72,686 are kept.
- Dropped repeated replies (3,507), replies under 300 characters (4,763), replies that end mid-sentence (2,285), and rows with an email, link or phone number in the reply (1,635) or the patient message (86), plus 631 empty or cut-off patient messages.
- The anonymiser replaced every word containing "dr" with "Chat Doctor." ("irritable bowel syn Chat Doctor." for syndrome). The lost words cannot be recovered, so the 26,572 replies with this damage were dropped.
- Removed sentences that name the service, three garbled openings left by the anonymiser (4,507 replies), and "my name is [name]" from 1,466 patient messages.
- Split 80/10/10 at random, grouped on the patient message: train 58,147, validation 7,270, test 7,269.

**PubMedQA**
- The authors' official 500-row test set is our test set, so results are comparable with the PubMedQA leaderboard. The other 500 expert rows are split 450/50 into train and validation, keeping the yes/no/maybe balance.
- `input` is the abstract without its conclusion, one paragraph per line with its section label; `output` is the decision ("Yes.", "No." or "Maybe.") followed by the authors' conclusion.
- **Artificial rows (train only).** `pqa_artificial` was made by rule from article titles, with no language model: a statement title becomes a question, and the label is "no" when the title's verb is negated. Checked that none of its 211,269 papers are in the expert set, tidied the spacing left by the conversion in 31,725 questions ("( PCOS )" to "(PCOS)"), dropped repeated questions, then kept all 15,107 "no" rows and a random 15,107 "yes" rows: a balanced pool of 30,214. Each training run samples its own subset from the pool. Validation and test stay expert-labelled.

**MedQA USMLE**
- The official test set (1,273) is kept as it is; 10% of the official train becomes validation, stratified on Step 1 vs Step 2&3: train 9,160, validation 1,018.
- No rows dropped. Questions that mention an image are kept, as in published text-only results.
- Same format as MedMCQA: "The correct answer is [option text]."

**Merge and checks**
- Every text field is normalised (Unicode NFKC, invisible soft hyphens removed, Cyrillic look-alike letters mapped to Latin, escape codes such as "\u00a0" written out as text turned back into the character).
- The notebook stops before pushing unless all checks pass: exact columns, no empty fields, no question in two splits (within or across datasets), no leftover damage from any cleaning step, expected test sizes, and validation and test identical to the version already published.

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| MedQUAD | 13,125 | 1,636 | 1,584 |
| MedMCQA | 146,226 | 16,248 | 4,126 |
| ChatDoctor | 58,147 | 7,270 | 7,269 |
| PubMedQA | 30,664 (450 expert + 30,214 artificial) | 50 | 500 |
| MedQA USMLE | 9,160 | 1,018 | 1,273 |
| **Total** | **257,322** | **26,222** | **14,752** |

The dataset is published on the Hugging Face Hub as [`PrajwalS21/medical-qa-sft-dataset`](https://huggingface.co/datasets/PrajwalS21/medical-qa-sft-dataset), with a dataset card (sources, licences, processing and checks) kept in [`dataset_card/README.md`](dataset_card/README.md). Train is published in full; the training mix is built when training.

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
├── dataset_card/
│   └── README.md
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

Data exploration is complete for all five datasets, each with a further analysis section (duplicates, damaged text, token lengths). Preprocessing is complete for all five datasets, and the merged dataset is published on the Hugging Face Hub.
