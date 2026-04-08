# Parallel Sense Tagger (RoBERTa-based)

## Overview

**Parallel Sense Tagger** is an NLP project for **Word Sense Disambiguation (WSD)**.  
The system automatically predicts the correct meaning of ambiguous words in **English-Vietnamese** sentences, leveraging context-aware token-level predictions.

This project emphasizes efficiency with **parallelized preprocessing and training**, making it scalable for large text datasets.

---

## Model

The model is fine-tuned from **XLM-RoBERTa / RoBERTa-base** using Hugging Face Transformers and PyTorch.

- **Pipeline type:** `token-classification`
- **Hugging Face Model:** [Eng-Viet Parallel Sense Tagger](https://huggingface.co/kytrungchauwork/eng_viet_parrallel_sense_tagger)

---

## Dataset

The parallel English-Vietnamese dataset contains sentences annotated with word senses for token-level classification.

- **Languages:** English (en), Vietnamese (vi)  
- **Task:** Word Sense Disambiguation / Token Classification  
- **Size:** ~[10K–100K examples]  
- **Format:** CSV or JSONL  
- **Hugging Face Dataset:** [Eng-Viet Parallel Sense Dataset](https://huggingface.co/datasets/kytrungchauwork/eng_viet_paralell_sense_tagger)

---

## Features

- Fine-tuned RoBERTa model for token-level sense tagging  
- Context-aware word sense disambiguation  
- Parallelized data preprocessing and training  
- Scalable design for large text datasets  
- Supports English-Vietnamese parallel sentences  

---

## Tech Stack

- Python  
- PyTorch  
- Hugging Face Transformers  
- Multiprocessing / Parallel Computing  

---

## Example Usage

```python
from transformers import AutoTokenizer, AutoModelForTokenClassification

# Load model & tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "kytrungchauwork/eng_viet_parrallel_sense_tagger"
)
model = AutoModelForTokenClassification.from_pretrained(
    "kytrungchauwork/eng_viet_parrallel_sense_tagger"
)

# Example sentence
text = "The bank is near the river."
inputs = tokenizer(text, return_tensors="pt")
outputs = model(**inputs)
