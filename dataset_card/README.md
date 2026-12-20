---
license: other
license_name: mixed-source-licences
language:
- en
task_categories:
- question-answering
- text-generation
tags:
- medical
- instruction-tuning
- alpaca
size_categories:
- 100K<n<1M
pretty_name: Medical Q&A SFT Dataset
dataset_info:
  features:
  - name: instruction
    dtype: large_string
  - name: input
    dtype: large_string
  - name: output
    dtype: large_string
  - name: dataset
    dtype: large_string
  - name: category
    dtype: large_string
  splits:
  - name: train
    num_bytes: 256826060
    num_examples: 257322
  - name: validation
    num_bytes: 23576293
    num_examples: 26222
  - name: test
    num_bytes: 15075713
    num_examples: 14752
  download_size: 158178889
  dataset_size: 295478066
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
  - split: validation
    path: data/validation-*
  - split: test
    path: data/test-*
---

# Medical Q&A SFT Dataset

298,296 English medical question and answer pairs from five public datasets, cleaned and converted to one Alpaca format (`instruction`, `input`, `output`). It was built to fine-tune `HuggingFaceTB/SmolLM2-360M` with full supervised fine-tuning, and its test split is used to benchmark that model against larger ones.

Code: [github.com/PrajwalSathyanarayana/smollm2-medical-sft](https://github.com/PrajwalSathyanarayana/smollm2-medical-sft), notebook `notebooks/02_data_preprocessing.ipynb`.

**Not medical advice.** The answers come from public datasets, including replies written by online doctors, and some are wrong or out of date. Do not use this data, or a model trained on it, to make health decisions.

## Contents

| dataset | train | validation | test |
|---|---:|---:|---:|
| MedQUAD | 13,125 | 1,636 | 1,584 |
| MedMCQA | 146,226 | 16,248 | 4,126 |
| ChatDoctor | 58,147 | 7,270 | 7,269 |
| PubMedQA | 30,664 (450 expert + 30,214 artificial) | 50 | 500 |
| MedQA USMLE | 9,160 | 1,018 | 1,273 |
| **total** | **257,322** | **26,222** | **14,752** |

The train split is published as it is, with no caps, sampling or repeats. Any mixing between datasets, including how many PubMedQA artificial rows to use, is left to the training step. Validation and test contain only expert-labelled or official rows.

## Fields

| field | meaning |
|---|---|
| `instruction` | the question (ChatDoctor: one fixed sentence asking the model to answer as a doctor) |
| `input` | extra context: the answer options for MCQ rows, the abstract for PubMedQA, the patient's message for ChatDoctor, empty for MedQUAD |
| `output` | the target answer |
| `dataset` | source: `medquad`, `medmcqa`, `chatdoctor`, `pubmedqa`, `medqa`, or `pubmedqa_artificial` for the rule-labelled PubMedQA rows (train only) |
| `category` | the source's own label: question type (MedQUAD), subject (MedMCQA), yes / no / maybe (PubMedQA; yes / no only for the artificial rows), `step1` or `step2&3` (MedQA), empty (ChatDoctor) |

Only `instruction`, `input` and `output` are meant for training. `dataset` and `category` are there to report results per source and per category.

Example (MedQA, test):

```
instruction: A healthy 23-year-old male is undergoing an exercise stress test as part of his physiology class. If blood were to be sampled at different locations before and after the stress test, which area of the body would contain the lowest oxygen content at both time points?
input:       A. Inferior vena cava
             B. Coronary sinus
             C. Pulmonary artery
             D. Pulmonary vein
output:      The correct answer is Coronary sinus.
```

## Sources and licences

| dataset | source used | licence |
|---|---|---|
| MedQUAD | [abachaa/MedQuAD](https://github.com/abachaa/MedQuAD) (XML from NIH websites) | CC BY 4.0 |
| MedMCQA | [openlifescienceai/medmcqa](https://huggingface.co/datasets/openlifescienceai/medmcqa) | Apache 2.0 |
| ChatDoctor | [lavita/ChatDoctor-HealthCareMagic-100k](https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k) | not stated (see below) |
| PubMedQA | [qiaojin/PubMedQA](https://huggingface.co/datasets/qiaojin/PubMedQA), configs `pqa_labeled` (expert) and `pqa_artificial` (train only) | MIT |
| MedQA USMLE | [GBaker/MedQA-USMLE-4-options](https://huggingface.co/datasets/GBaker/MedQA-USMLE-4-options) | CC BY 4.0 |

Each part keeps its source's licence, so the dataset as a whole is marked `other`. If you use a part, follow its licence and credit its authors.

**ChatDoctor caveat.** The `lavita` copy states no licence. The original [ChatDoctor repository](https://github.com/Kent0n-Li/ChatDoctor) is labelled Apache 2.0, but its README says commercial and clinical use is prohibited, and its conversations were collected from the HealthCareMagic website, whose terms for reuse are not stated. Treat the ChatDoctor rows as research-only and non-commercial.

## Citations

If you use this dataset, please cite the papers of the sources you use. These are the citations each source's authors ask for on their own pages.

```bibtex
@article{BenAbacha-BMC-2019,
  author  = {Asma {Ben Abacha} and Dina Demner-Fushman},
  title   = {A Question-Entailment Approach to Question Answering},
  journal = {BMC Bioinformatics},
  volume  = {20},
  number  = {1},
  pages   = {511:1--511:23},
  year    = {2019}
}

@InProceedings{pmlr-v174-pal22a,
  title     = {MedMCQA: A Large-scale Multi-Subject Multi-Choice Dataset for Medical domain Question Answering},
  author    = {Pal, Ankit and Umapathi, Logesh Kumar and Sankarasubbu, Malaikannan},
  booktitle = {Proceedings of the Conference on Health, Inference, and Learning},
  pages     = {248--260},
  year      = {2022},
  volume    = {174},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR}
}

@article{li2023chatdoctor,
  title   = {ChatDoctor: A Medical Chat Model Fine-Tuned on a Large Language Model Meta-AI (LLaMA) Using Medical Domain Knowledge},
  author  = {Li, Yunxiang and Li, Zihan and Zhang, Kai and Dan, Ruilong and Jiang, Steve and Zhang, You},
  journal = {Cureus},
  volume  = {15},
  number  = {6},
  year    = {2023}
}

@inproceedings{jin2019pubmedqa,
  title     = {PubMedQA: A Dataset for Biomedical Research Question Answering},
  author    = {Jin, Qiao and Dhingra, Bhuwan and Liu, Zhengping and Cohen, William and Lu, Xinghua},
  booktitle = {Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)},
  pages     = {2567--2577},
  year      = {2019}
}

@article{jin2020disease,
  title   = {What Disease does this Patient Have? A Large-scale Open Domain Question Answering Dataset from Medical Exams},
  author  = {Jin, Di and Pan, Eileen and Oufattole, Nassim and Weng, Wei-Hung and Fang, Hanyi and Szolovits, Peter},
  journal = {arXiv preprint arXiv:2009.13081},
  year    = {2020}
}
```

## How each dataset was processed

No text in this dataset was generated by a language model. Cleaning drops rows or removes damaged text. The only text added is fixed format wording ("The correct answer is ...", the PubMedQA decision word) and the MedMCQA "All of the above" rewrite, all built from the source's own labels and options. MCQ answers are always written out as the option's text, never a bare letter.

### MedQUAD

- Parsed from the MedQuAD XML; rows with empty answers were removed (some MedQuAD sources ship questions without answers): 16,407 rows.
- Dropped 14 rows with no disease name (broken questions such as "What is (are)  ?") and 48 exact duplicate question and answer pairs: 16,345 rows.
- Tidied answer spacing left over from the XML (each bullet on its own line, no indentation, single spaces). Wording is unchanged.
- **Split 80/10/10 grouped by disease**, so every question about one disease is in the same split and the test set only has diseases unseen in training. Spelling variants ("Alagille Syndrome" / "Alagille syndrome") count as one disease.
- `input` is empty; `category` is the question type (`information`, `symptoms`, `treatment`, ...).

### MedMCQA

- The official test split has no answers, so the **official validation split is our test set**. Train and validation both come from the official train split (182,822 rows).
- Dropped questions that refer to an image the dataset does not include (438 train, 12 test).
- Repeated questions (same question and options, ignoring case, punctuation and option order): 849 rows in 380 groups whose copies disagree on the answer were dropped; for the rest, one copy was kept (17,752 extra copies dropped).
- "All of the above" answers were rewritten as the text of the other options (3,463 train, 59 test); other answers of this kind ("None of the above", "Both") were dropped (1,309 train, 42 test).
- Explanations: removed the letter prefixes that point at an option by letter ("Ans. is 'd' i.e.", "A i.e. ...", "(D) ...") and turned stray "o" bullets into proper bullets.
- Dropped 3 test rows whose question and options also appear in train.
- Split the remaining 162,474 rows 90/10 into train and validation, grouped on the question and options.
- `input` is the options as "A. ..." lines; `output` is "The correct answer is [option text]." followed by a blank line and the explanation when there is one (about 88% of train and validation rows, 53% of test). `category` is the subject.

### ChatDoctor

112,165 rows of patient messages and replies from online doctors. The scraping and anonymisation of the original data left a lot of damage, so most of the work here is removal.

Rows dropped, in order:

| rule | rows dropped | rows left |
|---|---:|---:|
| empty patient message | 9 | 112,156 |
| reply appears more than once (canned or cut-off) | 3,507 | 108,649 |
| reply under 300 characters (content lost) | 4,763 | 103,886 |
| reply ends mid-sentence ("I would advise the following") | 2,285 | 101,601 |
| reply has an email, link or phone number | 1,635 | 99,966 |
| patient message missing or cut off | 622 | 99,344 |
| patient message has an email, link or phone number | 86 | 99,258 |
| reply has a word replaced by "Chat Doctor." (see below) | 26,572 | 72,686 |

- The anonymiser replaced every word containing "dr" with "Chat Doctor." ("irritable bowel syn Chat Doctor." for syndrome, "anti-inflammatory Chat Doctor." for drugs). The lost words cannot be recovered, so those replies were dropped.
- Removed sentences that name the service ("Welcome to Chat Doctor") and a trailing "Chat Doctor." signature. Other greetings and sign-offs stay.
- Removed three garbled openings that the anonymiser left at the start of replies ("Hi, dairy have gone through your question.", "Degree understand your concerns went through your details.", "HIT hank for asking"): 4,507 replies.
- Removed "my name is [name]" from 1,466 patient messages.
- Split 80/10/10 at random, grouped on the patient message so a repeated message never sits in two splits.
- `category` is empty.

### PubMedQA

- 1,000 expert-labelled questions, each from a different paper.
- **The official 500-row test set** (question IDs from the authors' [GitHub repository](https://github.com/pubmedqa/pubmedqa)) is our test set, so results are comparable with published ones. The other 500 were split 450/50 into train and validation, keeping the yes / no / maybe balance.
- `input` is the abstract without its conclusion, one paragraph per line with its section label ("METHODS: ...").
- `output` is the decision, then the authors' conclusion: "No. Our data showed no difference...". The decision word ("Yes.", "No." or "Maybe.") comes from the dataset's own label and is added because only 7 of the 1,000 conclusions say yes or no themselves.
- `category` is the decision.

#### Artificial rows (train only)

- 211,269 rows that the PubMedQA authors generated by rule, with no language model: an article title that states a finding becomes a question by moving or adding "is / are / does / do", and the label is "no" when the title's verb is negated, otherwise "yes". The authors describe the labels as noisy; they are 92.8% "yes" and never "maybe". In their paper, training on these rows before the expert rows raised BioBERT's accuracy on the official test from 56.98% to 66.90%.
- None of the 211,269 papers are in the expert set, so none can be in our validation or test.
- Tidied spacing left by the title-to-question conversion in 31,725 questions ("( PCOS )" to "(PCOS)", "violence , HSV-2" to "violence, HSV-2") and removed square brackets around translated titles. Wording and letter case are unchanged, so some acronyms keep a lowered first letter ("cD30").
- Dropped 6 rows whose repeated questions disagree on the answer and 138 extra copies of other repeated questions.
- **Balanced:** all 15,107 "no" rows plus a random 15,107 "yes" rows (seed 42), 30,214 in total. The other 180,911 "yes" rows are not included.
- Same format as the expert PubMedQA rows. `dataset` is `pubmedqa_artificial`; `category` is the label.

### MedQA USMLE

- 4-option US medical licensing exam questions: 10,178 train and 1,273 test rows. **The official test set is kept as it is.**
- No rows dropped. Questions that mention an image are kept: they are long clinical cases whose text usually holds enough clues, and published text-only results include them.
- Validation is 10% of the official train, keeping the Step 1 / Step 2&3 balance.
- Same format as MedMCQA, without an explanation: "The correct answer is [option text]."
- `category` is `step1` or `step2&3`.

### All datasets

Every text field was normalised:
- Unicode NFKC (odd spaces become normal spaces, ligatures such as "ﬁ" become "fi"). Side effect: superscripts become digits ("mm³" becomes "mm3").
- Invisible soft hyphens removed.
- Cyrillic letters that look like Latin ones ("А 60-уеаr-old Ніѕраnіс mаn" in MedQA) mapped to Latin.
- Escape codes written out as text ("\u00a0") turned back into the character.

This changed 1 MedQUAD, 6,610 MedMCQA, 2,128 ChatDoctor, 118 PubMedQA, 3,144 PubMedQA artificial and 367 MedQA fields.

## Checks

The dataset was only pushed after these checks passed:
- every split has exactly the five columns, all text;
- no empty `instruction` or `output`; `input` is empty only for MedQUAD;
- **no question appears in two splits**, within or across datasets (compared on normalised instruction plus input);
- no leftover damage: no "Chat Doctor" or "HealthcareMagic", contact details, garbled openings or "my name is" in ChatDoctor; no letter prefixes in MedMCQA explanations; no spacing damage in PubMedQA artificial questions; no escape codes, soft hyphens or Cyrillic look-alikes anywhere;
- the test sets have the expected sizes;
- validation and test are identical, row for row, to the previously published version.

## Limitations

- Answers are only as good as their sources. ChatDoctor replies are from individual online doctors and are not reviewed; MedMCQA explanations vary a lot in quality and some are terse notes.
- MedMCQA (from Indian medical entrance exams) is 57% of the published train split, so a model trained on all of it sees mostly short exam-style questions.
- PubMedQA artificial labels are rule-made and noisy, and have no "maybe". Only the 450 expert training rows teach "maybe".
- MedQA questions that refer to an image are kept without the image.
- English only.

## Usage

```python
from datasets import load_dataset

ds = load_dataset("PrajwalS21/medical-qa-sft-dataset")
test_pubmedqa = ds["test"].filter(lambda row: row["dataset"] == "pubmedqa")
expert_train = ds["train"].filter(lambda row: row["dataset"] != "pubmedqa_artificial")
```
