"""Fine-tune BERT to classify customer feedback sentiment.

Loads the ``vinojcardoza/feedback-sentiment-classification`` dataset from the
Hugging Face Hub, fine-tunes ``bert-base-uncased`` to predict one of three
labels (0 = Negative, 1 = Neutral, 2 = Positive), saves the trained model to
``feedback-sentiment-classification-model/`` and runs a few example
predictions with it.
"""

from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoConfig,
    TrainingArguments,
    Trainer,
    pipeline,
)
from sklearn.metrics import accuracy_score, f1_score
import torch
import pandas as pd

# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

# A DatasetDict with "train", "validation" and "test" splits. Each row has
# "id", "text", "label" (int) and "label_text" (string).
dataset = load_dataset("vinojcardoza/feedback-sentiment-classification")

# Label names come from the dataset's ClassLabel feature, so the mapping
# always matches the integer labels in the data.
labels = dataset["train"].features["label"].names  # ['Negative', 'Neutral', 'Positive']

# Mappings between label ids and names. Saving them in the model config makes
# predictions return "positive" instead of "LABEL_2".
id2label = dict(enumerate(labels))

label2id = {name: i for i, name in id2label.items()}

# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

# Pretrained checkpoint to fine-tune. The uncased model expects lowercase
# text, which matches this dataset.
model_checkpoint = "bert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

# Tokenize every split. batch_size=None processes each split as one batch, so
# padding=True pads every text to the longest text in that split.
encoded = dataset.map(
    lambda batch: tokenizer(batch["text"], truncation=True, padding=True),
    batched=True,
    batch_size=None,
)

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

# Base BERT without a classification head. It is replaced by the
# sequence-classification model below.
model = AutoModel.from_pretrained(model_checkpoint)

# Pick the fastest available device: Apple Silicon GPU (MPS), NVIDIA GPU
# (CUDA), or CPU.
if torch.backends.mps.is_built():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

# Model config with the label mappings. The number of labels (3) is taken from
# id2label.
config = AutoConfig.from_pretrained(
    model_checkpoint, label2id=label2id, id2label=id2label
)

# BERT with a newly initialised classification head on top, moved to the
# chosen device.
model = AutoModelForSequenceClassification.from_pretrained(
    model_checkpoint, config=config
).to(device)

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

batch_size = 32

# Folder for training checkpoints and logs.
training_directory = "feedback-sentiment-classification-training"

training_args = TrainingArguments(
    output_dir=training_directory,
    num_train_epochs=4,
    learning_rate=2e-5,
    per_device_eval_batch_size=batch_size,
    per_device_train_batch_size=batch_size,
    weight_decay=0.01,  # L2-style regularisation to reduce overfitting
    eval_strategy="epoch",  # evaluate on the validation split after each epoch
    disable_tqdm=False,  # show progress bars
)


def compute_metrics(pred):
    """Compute evaluation metrics from the Trainer's predictions.

    Args:
        pred: An ``EvalPrediction`` with ``predictions`` (logits of shape
            ``[n_samples, n_labels]``) and ``label_ids`` (true labels).

    Returns:
        dict: ``accuracy`` and ``f1``. ``f1`` is the F1 score averaged over
        classes, weighted by how many examples each class has.
    """
    labels = pred.label_ids
    # The predicted class is the one with the highest logit.
    preds = pred.predictions.argmax(-1)

    f1 = f1_score(labels, preds, average="weighted")
    acc = accuracy_score(labels, preds)

    return {"accuracy": acc, "f1": f1}


trainer = Trainer(
    model=model,
    args=training_args,
    compute_metrics=compute_metrics,
    train_dataset=encoded["train"],
    eval_dataset=encoded["validation"],
    processing_class=tokenizer,  # saved with the model so it can be reloaded
)

trainer.train()

# Final score on the held-out test split, which is never used during training.
# Prints test_accuracy and test_f1 (weighted F1) for the final model.
test_results = trainer.evaluate(encoded["test"], metric_key_prefix="test")
print(test_results)

# Save the final model and tokenizer, ready to load or upload to the Hub.
trainer.save_model("feedback-sentiment-classification-model")

# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

# Load the saved model into a text-classification pipeline and try it on a
# few example sentences.
classifier = pipeline(
    "text-classification", model="feedback-sentiment-classification-model"
)

output = classifier(
    [
        "The product was delivered on time",
        "Item received damaged",
        "Seller was communicative",
        "Item is good but delivered late",
    ]
)

# Each result is {"label": <predicted label>, "score": <confidence>}.
print(output)
