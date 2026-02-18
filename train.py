# Step 1: Load & inspect datasets
import pandas as pd

fake_df = pd.read_csv("dataset/Fake.csv")
real_df = pd.read_csv("dataset/True.csv")
wel_df = pd.read_csv("dataset/WELFake_Dataset.csv")

print("ISOT Fake Sample:", fake_df.head())
print("ISOT Real Sample:", real_df.head())
print("WELFake Sample:", wel_df.head())
print("WELFake Columns:", wel_df.columns)

# Step 2: Standardize columns & labels

# Drop unnecessary column
if 'Unnamed: 0' in wel_df.columns:
    wel_df = wel_df.drop(columns=['Unnamed: 0'])

# Convert WELFake labels
wel_df['label'] = wel_df['label'].apply(lambda x: 0 if str(x).lower() == 'fake' else 1)

# Check if ISOT has label column
if 'label' not in fake_df.columns:
    fake_df['label'] = 0
if 'label' not in real_df.columns:
    real_df['label'] = 1

# Quick check
print("ISOT Fake labels:\n", fake_df['label'].value_counts())
print("ISOT Real labels:\n", real_df['label'].value_counts())
print("WELFake labels:\n", wel_df['label'].value_counts())


# Step 3: Combine datasets
isot_df = pd.concat([fake_df, real_df], ignore_index=True)  # ISOT combined
combined_df = pd.concat([isot_df, wel_df], ignore_index=True)  # add WELFake

# Quick check
print("Combined dataset shape:", combined_df.shape)
print("Label counts:\n", combined_df['label'].value_counts())


# ==========================
# Step 4: Preprocessing & Domain Adaptation
# ==========================
# Combine title + text into one column
combined_df['content'] = (combined_df['title'].fillna('') + ' ' + combined_df['text'].fillna('')).str.lower()

# Remove nulls
combined_df = combined_df.dropna(subset=['content', 'label'])

print("After cleaning:", combined_df.shape)
print(combined_df.head())

# ===== Domain Adaptation (optional) =====
# Example: shorten long text or mimic chat style
# You can customize this for your project
import random

# 1️⃣ Shorten text safely
def shorten_text_safe(text, max_sentences=3):
    """
    Keep the first few sentences, but don't remove too much context.
    Chat messages are usually short, so 2-3 sentences is safe.
    """
    sentences = text.split('.')
    # Keep only sentences that are not empty
    sentences = [s.strip() for s in sentences if s.strip()]
    shortened = '. '.join(sentences[:max_sentences])
    return shortened.strip()

# 2️⃣ Slang replacement safely
def slangify_safe(text):
    """
    Replace only common words that appear in chat messages.
    Avoid changing important keywords like names, dates, numbers.
    """
    replacements = {
        'government': 'gov',
        'president': 'pres',
        'are not': "aren't",
        'do not': "don't",
        'cannot': "can't",
        'information': 'info',
        'message': 'msg',
        'people': 'ppl'
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text

# 3️⃣ Optional emojis, low probability
def add_emojis_safe(text, prob=0.05):
    """
    Add emojis in ~5% of messages, just to simulate chat style.
    Low probability avoids confusing the model.
    """
    emojis = ['😲', '⚠️', '😂', '😡', '🔥', '💯']
    if random.random() < prob:
        text += ' ' + random.choice(emojis)
    return text

# 4️⃣ Combined safe domain adaptation
def adapt_to_chat_style_safe(text):
    text = shorten_text_safe(text)
    text = slangify_safe(text)
    text = add_emojis_safe(text)
    return text

# 5️⃣ Apply to your dataset
combined_df['content'] = combined_df['content'].apply(adapt_to_chat_style_safe)

# 6️⃣ Inspect results
print("Domain adaptation sample:")
print(combined_df[['content', 'label']].head(10))

#
from sklearn.model_selection import train_test_split

# Split 90% train, 10% validation
train_texts, val_texts, train_labels, val_labels = train_test_split(
    combined_df['content'].tolist(),
    combined_df['label'].tolist(),
    test_size=0.1,           # 10% validation
    random_state=42,
    stratify=combined_df['label']  # keep fake/real ratio same in both sets
)

print("Train size:", len(train_texts))
print("Validation size:", len(val_texts))

from transformers import DistilBertTokenizerFast

# ==========================
# Step 4: Tokenization (CPU-optimized)
# ==========================
tokenizer = DistilBertTokenizerFast.from_pretrained('distilbert-base-uncased')

def tokenize(texts, max_length=128, batch_size=5000):  # batch tokenization for speed
    all_input_ids = []
    all_attention_mask = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i+batch_size]
        enc = tokenizer(batch, padding='max_length', truncation=True,
                        max_length=max_length, return_tensors='pt')
        all_input_ids.append(enc['input_ids'])
        all_attention_mask.append(enc['attention_mask'])
    input_ids = torch.cat(all_input_ids, dim=0)
    attention_mask = torch.cat(all_attention_mask, dim=0)
    return {'input_ids': input_ids, 'attention_mask': attention_mask}

# Tokenize train & validation
train_encodings = tokenize(train_texts, max_length=128)
val_encodings = tokenize(val_texts, max_length=128)

import torch
from torch.utils.data import Dataset

class NewsDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        # Return one item (input_ids, attention_mask, label)
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

# Create datasets
train_dataset = NewsDataset(train_encodings, train_labels)
val_dataset = NewsDataset(val_encodings, val_labels)

# Quick check
print("Sample from train dataset:", train_dataset[0])

# Now you can proceed to model training using Hugging Face's Trainer or your custom training loop.
from transformers import DistilBertForSequenceClassification

# Load model
model = DistilBertForSequenceClassification.from_pretrained(
    'distilbert-base-uncased',  # pre-trained DistilBERT
    num_labels=2                # 2 classes: fake or real
)
# ==========================
# Class Weights
# ==========================
import torch
from torch import nn

from sklearn.utils.class_weight import compute_class_weight
import numpy as np

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_labels),
    y=train_labels
)

class_weights = torch.tensor(class_weights, dtype=torch.float)
print("Class weights:", class_weights)

# ==========================
# Metrics
# ==========================
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)  # choose class with highest probability
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {'accuracy': acc, 'f1': f1, 'precision': precision, 'recall': recall}
# ==========================
# Training Arguments 
# ==========================
from transformers import TrainingArguments

training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=8,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    eval_strategy='epoch',          # MUST use this (your version)
    save_strategy='epoch',
    learning_rate=3e-5,             # Lower LR for full dataset
    load_best_model_at_end=True,
    metric_for_best_model='accuracy',
    save_total_limit=2,
    logging_dir='./logs',
    logging_steps=100,              # Log every 100 steps (cleaner for big dataset)
    report_to="none"                # Keep same as subset version
)

# ==========================
# Custom Trainer (Weighted Loss)
# ==========================

from transformers import Trainer
from transformers import EarlyStoppingCallback

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        loss_fct = nn.CrossEntropyLoss(weight=class_weights.to(model.device))
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

# ==========================
# Start Training
# ==========================
trainer.train()