# BERT Feedback Sentiment Classification

Fine-tunes [`google-bert/bert-base-uncased`](https://huggingface.co/google-bert/bert-base-uncased) to classify short English e-commerce customer feedback as **Negative**, **Neutral** or **Positive**, using the [`vinojcardoza/feedback-sentiment-classification`](https://huggingface.co/datasets/vinojcardoza/feedback-sentiment-classification) dataset.

The trained model is published on the Hugging Face Hub: [`vinojcardoza/bert-base-uncased-feedback-sentiment-classification`](https://huggingface.co/vinojcardoza/bert-base-uncased-feedback-sentiment-classification).

## Quick start: use the published model

```python
from transformers import pipeline

classifier = pipeline(
    "text-classification",
    model="vinojcardoza/bert-base-uncased-feedback-sentiment-classification",
)

classifier([
    "The product was delivered on time",
    "Item received damaged",
    "Item is good but delivered late",
])
# [{'label': 'Positive', 'score': 0.998},
#  {'label': 'Negative', 'score': 0.995},
#  {'label': 'Neutral',  'score': 0.993}]
```

Pass `truncation=True` for inputs longer than 512 tokens.

## Dataset

Each row has `id`, `text`, `label` (int) and `label_text`.

| Label id | Name     |
|----------|----------|
| 0        | Negative |
| 1        | Neutral  |
| 2        | Positive |

| Split      | Rows  | Used for                     |
|------------|-------|------------------------------|
| train      | 4,418 | Training                     |
| validation | 629   | Evaluation after every epoch |
| test       | 629   | Final held-out evaluation    |

The published model was trained on 4,418 training comments (890 Negative, 541 Neutral, 2,987 Positive), 1,703 of which are synthetic, and tested on 629 comments.

## Train it yourself

### Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Run

```bash
python main.py
```

The script:

1. Downloads the dataset and the `bert-base-uncased` tokenizer and weights.
2. Tokenizes every split (truncated, padded to the longest text in the split).
3. Fine-tunes BERT with a 3-class classification head on the best available device: Apple Silicon (MPS), NVIDIA GPU (CUDA) or CPU.
4. Evaluates on the validation split after each epoch, then on the test split, and prints `test_accuracy` and `test_f1` (weighted F1).
5. Saves the model and tokenizer to `feedback-sentiment-classification-model/`.
6. Runs a few example predictions.

### Training hyperparameters

| Setting        | Value                          |
|----------------|--------------------------------|
| Epochs         | 4                              |
| Learning rate  | 2e-5, linear decay             |
| Batch size     | 32 (train and eval)            |
| Optimizer      | AdamW (`adamw_torch_fused`)    |
| Weight decay   | 0.01                           |
| Seed           | 42                             |

### Output folders

- `feedback-sentiment-classification-training/`: checkpoints and logs from training
- `feedback-sentiment-classification-model/`: the final model and tokenizer

Load your local model the same way as the published one, with `model="feedback-sentiment-classification-model"`.

## Results

Results of the published model on the test split (629 comments):

| Class        | Precision | Recall | F1    | Count |
|--------------|-----------|--------|-------|-------|
| Negative     | 0.750     | 0.600  | 0.667 | 15    |
| Neutral      | 0.710     | 0.423  | 0.530 | 52    |
| Positive     | 0.952     | 0.993  | 0.972 | 562   |
| Macro avg    | 0.804     | 0.672  | 0.723 | 629   |
| Weighted avg | 0.927     | 0.936  | 0.928 | 629   |

Test accuracy: **0.936**. On the validation split: accuracy 0.951, macro F1 0.784, weighted F1 0.945.

## Limitations

- The test split is heavily imbalanced: 89% of it is Positive, so always predicting Positive would already score 0.893 accuracy. Judge the model by its per-class and macro scores, not accuracy alone.
- Neutral (F1 0.530) and Negative (F1 0.667) are much weaker than Positive. Neutral feedback is often classified as another class.
- The model was trained on short English e-commerce feedback. Expect lower quality on other languages, domains or long texts.

## Framework versions

The published model was trained with:

- Transformers 5.27.1
- PyTorch 2.16.0
- Datasets 5.2.0
- Tokenizers 0.23.3

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md), and please follow the [Code of Conduct](CODE_OF_CONDUCT.md). To report a security problem, see [SECURITY.md](SECURITY.md).

## License

Licensed under the [Apache License 2.0](LICENSE). The base model (`bert-base-uncased`) and the dataset are also licensed under Apache 2.0.
