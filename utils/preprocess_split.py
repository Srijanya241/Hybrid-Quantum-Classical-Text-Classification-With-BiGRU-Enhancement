# utils/preprocess_split.py

import pandas as pd
import numpy as np
import os
import re
import string
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical
from sentence_transformers import SentenceTransformer

# Cache storage
DATA_CACHE = {}

# Load BERT Embedding Model
bert_model = SentenceTransformer('sentence-transformers/bert-base-nli-mean-tokens')
print("BERT Model Loaded Successfully")

# ---------- Text Cleaning Function ----------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ---------- Main Preprocessing Function ----------
def load_and_preprocess(dataset_path="Dataset/moviereviews.csv",
                        return_full_data=False,
                        use_cache=True):

    global DATA_CACHE

    # If previously loaded
    if use_cache and DATA_CACHE:
        if return_full_data:
            return (
                DATA_CACHE["X_train"], DATA_CACHE["X_test"],
                DATA_CACHE["y_train"], DATA_CACHE["y_test"]
            )
        else:
            return DATA_CACHE["split_info"], DATA_CACHE["label_counts"]

    # Load CSV
    df = pd.read_csv(dataset_path)

    # Clean text
    df["review"] = df["review"].astype(str).apply(clean_text)

    # Label Distribution
    label_counts = df["label"].value_counts().to_dict()

    # Convert labels: pos → 0, neg → 1
    df["label_encoded"] = df["label"].map({"pos": 0, "neg": 1})

    # ------- Load Cached BERT Embeddings If Exists -------
    if os.path.exists("model/bert_X.npy") and os.path.exists("model/bert_Y.npy"):
        X = np.load("model/bert_X.npy")
        Y = np.load("model/bert_Y.npy")
    else:
        texts = df["review"].tolist()
        Y = df["label_encoded"].values

        # Generate BERT embeddings (batch processing — fast)
        X = bert_model.encode(texts, convert_to_numpy=True)

        # Save embeddings
        np.save("model/bert_X.npy", X)
        np.save("model/bert_Y.npy", Y)

    print("BERT Embeddings Shape:", X.shape)

    # Shuffle data
    indices = np.arange(len(X))
    np.random.shuffle(indices)
    X = X[indices]
    Y = Y[indices]

    # One-hot encode labels
    Y = to_categorical(Y, num_classes=2)

    # Train/Test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )

    # Dashboard Summary
    split_info = {
        "Total Samples": df.shape[0],
        "Embedding Size": X.shape[1],
        "Training Samples": X_train.shape[0],
        "Test Samples": X_test.shape[0],
        "Number of Classes": Y.shape[1]
    }

    # Cache results
    DATA_CACHE = {
        "split_info": split_info,
        "label_counts": label_counts,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }

    if return_full_data:
        return X_train, X_test, y_train, y_test
    else:
        return split_info, label_counts
