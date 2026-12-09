# HeadlineSorter: News Topic Classifier

Predict the topic section of a news headline from the headline text only.

A small news site sorts hundreds of headlines a day into sections by hand. This project builds a first topic classifier for it: a TF-IDF + logistic regression baseline and a fine-tuned `distilbert-base-uncased`. Both are compared on the same held-out test headlines, the model's mistakes are read one by one, and the model is saved with a prediction script and a model card. It is the HeadlineSorter guided project of AMIT Course 4 (Deep Learning, NLP, Deployment & Career Readiness), Topic 14: NLP & Transformers, built along with the guided video series.

## Project plan

### Requirements checklist

- [x] Stratified train/validation/test split with seed 42
- [x] Test set used exactly once, at the end
- [x] TF-IDF baseline and fine-tuned DistilBERT both scored with macro F1 on the same test rows
- [x] predict.py prints topic names with scores for new headlines
- [x] errors_to_review.csv lists the fine-tuned model's test mistakes
- [x] model_card.md documents the model, its limits and licences
- [x] No tokens or secrets committed

### Rules

- Main metric: macro F1. Accuracy is reported as a second number.
- Every decision is made on the validation set only.
- The test set is scored once, at the end, for both models.

### Key decisions

- Random seed: 42, for the split, the training subset and the Trainer
- Split: stratified, 70% train / 15% validation / 15% test, after removing exact duplicate rows
- Floor: most-frequent dummy classifier
- Baseline: TF-IDF in one scikit-learn pipeline, fitted on training data only
- Transformer: DistilBERT fine-tuned on a 2,000-example training subset, 2 epochs, learning rate 2e-5

### Phases

1. Setup and data check
2. TF-IDF baseline
3. Tokenise and fine-tune
4. Test evaluation and error analysis
5. predict.py, model card and README

### Notebook outline: headline_classifier.ipynb

1. Data check
2. Split
3. Baseline
4. Tokenise
5. Fine-tune
6. Final test
7. Error analysis

### Repository layout

- headline_classifier.ipynb
- predict.py
- errors_to_review.csv
- model_card.md
- README.md
- requirements.txt
- figures/confusion_matrix_test.png
- .gitignore

Never committed: .venv/, the saved model folder, training checkpoints, `headlines.csv` (course material, see Reproduction steps), and any token or secret.

## Results

### Data and settings

| Item | Value |
|---|---|
| Dataset file | `headlines.csv` (course material c4-t14-gpm), columns `Headline` and `Topic` |
| Label names | Business, Health, Sports, Technology, World |
| Rows | 3,640, with no missing values; the 40 exact duplicate rows were removed, leaving 3,600 |
| Split sizes | train 2,520, validation 540, test 540; no headline is in more than one split |
| Training subset | 2,000 headlines from the training split, sampled with seed 42 |
| Baseline | `TfidfVectorizer(ngram_range=(1, 2))` + `LogisticRegression(max_iter=1000)`; the n-gram setting was chosen on validation from four candidates |
| Model | `distilbert-base-uncased` with its own `AutoTokenizer`, truncation, dynamic padding with `DataCollatorWithPadding`, `id2label` / `label2id` from the label names |
| Hyperparameters | learning rate 2e-5, 2 epochs, training batch size 16, evaluation batch size 64, seed 42, optimizer adamw_torch_fused, linear scheduler, weight decay 0.0, 0 warmup steps, truncation at 512 tokens |
| Best checkpoint | evaluated on validation after every epoch and reloaded at the end: epoch 1, validation macro F1 0.926 |
| Training loss | 0.7066 after epoch 1, 0.2906 after epoch 2 |

### Test results

Both models were scored once, on the same 540 test headlines and with the same label order:

| Model | Split | Macro F1 | Accuracy |
|---|---|---|---|
| TF-IDF + logistic regression (baseline) | test | 0.899 | 0.906 |
| DistilBERT (fine-tuned) | test | 0.904 | 0.907 |

On the validation split, the baseline reached a macro F1 of 0.929 and DistilBERT 0.926. The dummy floor, which always predicts Business, scored 0.084.

**The improvement is small.** DistilBERT is ahead by 0.005 macro F1 and 0.002 accuracy on the test split, which is one more correct headline out of 540. With one split and one seed, this is not a reliable difference.

| Cost (2-core CPU) | Training time (s) | Prediction time per headline (ms) | Size on disk (MB) |
|---|---|---|---|
| TF-IDF baseline | 0.081 | 0.013 | 0.139 |
| DistilBERT (fine-tuned) | 119.024 | 6.044 | 267.842 |

Prediction time was measured on the validation headlines, so the test split was used only once. The times change slightly from run to run.

![DistilBERT confusion matrix on the test split](figures/confusion_matrix_test.png)

Rows are true topics and columns are predicted topics. The most common mistake is a Sports headline predicted as Business (11 headlines). Technology has the lowest recall (0.814).

## Error types

I read all 50 headlines the fine-tuned model got wrong on the test split and tagged each one in `errors_to_review.csv`. The file is sorted by confidence, highest first.

| error_type | Headlines | Confidence range |
|---|---|---|
| ambiguous topic | 26 | 0.456 to 0.908 |
| label noise | 24 | 0.859 to 0.952 |

- **label noise:** the headline plainly belongs to the predicted topic, so the model is right and the label is wrong. For example, "Retail sales in Alexandria jump 9% in October" is labelled Sports. The 19 most confident errors are all of this type.
- **ambiguous topic:** crossover headlines that fit two topics, such as sponsorship deals and stadium naming rights (Sports or Business), AI research spending (Business or Technology), health apps (Health or Technology) and UN vaccine shipments (World or Health).
- The 11 Sports headlines predicted as Business are 7 sponsorship or naming-rights headlines and 4 wrong labels.
- No error came from a very short headline, missing context or unusual wording.

**Fix first:** relabel. Review the training headlines where the model confidently disagrees with the label. For crossover headlines, agree an editorial rule (for example, sponsorship deals go to Business) or allow a second topic.

## Reproduction steps

You need Python 3.10 or newer (the saved run used Python 3.13 and PyTorch 2.15.0 on CPU). Open a terminal in the project folder.

**1. Create and activate a virtual environment**

Windows (PowerShell; if scripts are blocked, use Command Prompt with `.venv\Scripts\activate`):

```
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS and Linux:

```
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install PyTorch, then the libraries**

```
python -m pip install --upgrade pip
pip install torch
pip install -r requirements.txt
```

On Linux without an NVIDIA GPU, install the CPU build instead of `pip install torch`, to avoid a very large download:

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

**3. Add the data**

Copy `headlines.csv` from the course material (c4-t14-gpm) into the project folder. It is not in this repository because its dataset card permits use only for this course project.

**4. Run the notebook from top to bottom**

```
jupyter nbconvert --to notebook --execute --inplace headline_classifier.ipynb
```

Or open `headline_classifier.ipynb` in VS Code, pick the `.venv` kernel and choose Run All. The run takes about 3 minutes on a 2-core CPU. On first use it downloads `distilbert-base-uncased` from the Hugging Face Hub (a public model, no token needed). It writes `errors_to_review.csv` and `figures/confusion_matrix_test.png`, and saves the model with its tokenizer in `headline-sorter-model/`.

**5. Classify new headlines**

```
python predict.py
```

Output of the saved run:

```
Topics: Business, Health, Sports, Technology, World
Sports      0.941  Striker scores twice as Alexandria side wins the derby
Business    0.889  Airline shares drop after fuel costs rise for a second month
Health      0.851  Hospital in Giza starts free eye tests for school children
Technology  0.865  Phone maker fixes battery bug with a new software update
World       0.915  Foreign ministers meet in Cairo to ease border tensions
Business    0.836  Football club agrees shirt sponsorship worth $5 million with a bank
```

The last headline fits both Sports and Business. The model chose Business, which matches its most common confusion on the test split.

## Model choice

I would choose the TF-IDF baseline for this dataset. On the test split, DistilBERT is ahead by only one headline (macro F1 0.904 against 0.899), and on validation the baseline was slightly ahead (0.929 against 0.926), so the two are level within the noise of a single split. The baseline trains in 0.081 s instead of 119.024 s, predicts a headline in 0.013 ms instead of 6.044 ms, and takes 0.139 MB instead of 267.842 MB. Almost half of DistilBERT's test errors (24 of 50) are wrong labels rather than model mistakes, so cleaning the labels would help both models more than a larger model would. DistilBERT is worth trying again on real headlines, whose varied wording the TF-IDF baseline cannot cover with repeated template words.
