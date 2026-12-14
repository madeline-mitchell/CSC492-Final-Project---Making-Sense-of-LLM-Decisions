import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import logging
import pandas as pd
import string
import re
from utils import *
from sklearn.model_selection import train_test_split
import torch
from torch.nn.utils.rnn import pad_sequence

logger = logging.getLogger(__name__)

SEPARATORS_LIST = [
    '.', ',', '?', '!', ':', ';', '</s>', '/', '!', '(', ')', '[', ']', '{', '}', '<', '>', '|',
    '\\', '-', '_', '+', '=', '*', '&', '^', '%', '$', '#', '@', '!', '~', '`', ' ', '\t',
    '\n', '\r', '\x0b', '\x0c'
]



def preprocess_text(text):
    """
    Cleans text by:
    - Removing newlines and extra spaces
    - Replacing multiple consecutive punctuation marks (e.g., '!!', '...') with a single one
    - Ensuring that mixed punctuation sequences (e.g., '.!', '!?') are replaced with the first occurrence
    - Replacing multiple dots '..' or '...' with a single '.'

    Args:
        text (str): Input text to be cleaned.
    
    Returns:
        str: Cleaned text.
    """
    # Remove newline characters and multiple spaces
    text = text.replace("?.", ".").replace("!.", "!").replace("\"", " ").replace("\\n", " ").replace("\n", " ").replace("\t", " ").strip()
    text = re.sub(r"\s{2,}", " ", text)  # Replace multiple spaces with a single space

    # Replace sequences of different punctuation marks with the first one in the sequence
    text = re.sub(r"([?!,;:]){2,}", r"\1", text)  # Keeps only the first punctuation mark in a sequence

    # Specifically handle multiple dots ".." or "..." by collapsing them to a single "."
    text = re.sub(r"\.{2,}", ".", text)  # Convert all instances of '..' or more to a single '.'

    # Remove unnecessary spaces before punctuation (e.g., "Hello , world !" → "Hello, world!")
    text = re.sub(r"\s+([?.!,;:])", r"\1", text)
    allowed_punctuation = {'.', '!', '?'}
    
    # Remove all punctuation except allowed ones
    text = ''.join(char if char not in string.punctuation or char in allowed_punctuation else '' for char in text)
    
    return text




def load_data(data_file):
    df = pd.read_csv(data_file)
    texts = df['review'].tolist()
    labels = df['sentiment'].tolist()
    return texts, labels

def load_imdb_data(data_file):
    df = pd.read_csv(data_file)
    texts = df['review'].tolist()
    labels = [1 if sentiment == "positive" else 0 for sentiment in df['sentiment'].tolist()]
    return texts, labels

def get_data(dataset):
    base = ""
    if dataset == "IMDB":
        texts, labels = load_imdb_data(os.path.join(base, "IMDB", "IMDB_Dataset.csv"))
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.5, random_state=42
        )
    elif dataset in ["Hotel", "Amazon", "Rotten_Tomatoes", "Steam",
                     "Yelp", "go_emotion", "Consumer", "ISEAR", "DBPedia"]:
        train_file = os.path.join(base, dataset, "train.csv")
        test_file = os.path.join(base, dataset, "test.csv")
        train_texts, train_labels = load_data(train_file)
        val_texts, val_labels = load_data(test_file)
    else:
        raise ValueError(f"Dataset {dataset} not supported.")
    
    return train_texts, val_texts, train_labels, val_labels



class ReviewDataset(Dataset):
    def __init__(self, dataset, split='train', sample_size=None):
        train_texts, val_texts, train_labels, val_labels = get_data(dataset)
        if split == 'train':
            self.texts = train_texts
            self.labels = train_labels
        elif split in ['val', 'test']:
            self.texts = val_texts
            self.labels = val_labels
        else:
            raise ValueError("split must be 'train' or 'val'")
        if sample_size == 0:
            if split == 'train':
                self.texts = train_texts
                self.labels = train_labels
            elif split in ['val', 'test']:
                self.texts = val_texts
                self.labels = val_labels
        # Optionally subsample the data if sample_size is provided
        elif sample_size is not None and sample_size < len(self.texts):
            # np.random.seed(42) 
            indices = np.random.choice(len(self.texts), sample_size, replace=False)
            self.texts = [self.texts[i] for i in indices]
            self.labels = [self.labels[i] for i in indices]

    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = clean_sentence(preprocess_text(process(self.texts[idx])))
        label = self.labels[idx]
        # Construct the prompt (adjust as needed)
        prompt = (
            f" Classify the sentiment of the following review as either 1 (positive) or 0 (negative). "
            f"Provide only the integer (0 or 1) as your response, with no additional explanation. "
            f"Review: {text} "
            f"Answer: "
        )
        return {
            'prompt': prompt,
            'review': text,
            'ground_truth': label
        }







import torch
from torch.utils.data import Dataset
import ast


class AugmentedReviewDataset(Dataset):
    def __init__(self, data):
        self.data = data


    def __getitem__(self, idx):
        sample = self.data[idx]
        return {
            "review_texts": sample["review_texts"],
            "pseudo_label": torch.tensor(sample["pseudo_label"]),
            "review_token_offsets": sample["review_token_offsets"],
            "review_token_scores": torch.tensor(sample["review_token_scores"]),
            "review_tokens": sample["review_tokens"]
        }

    def __len__(self):
        return len(self.data)


def custom_collate_fn(batch):
    batch_dict = {}
    for key in batch[0].keys():
        values = [d[key] for d in batch]
        
        # For keys that should remain as raw lists (like review_texts, review_token_offsets, and review_tokens),
        # simply pass the list through.
        if key in ["review_texts", "review_token_offsets", "review_tokens"]:
            batch_dict[key] = values
        # If the value is a tensor, either stack them if shapes are equal or pad if not.
        elif isinstance(values[0], torch.Tensor):
            if all(v.shape == values[0].shape for v in values):
                batch_dict[key] = torch.stack(values)
            else:
                from torch.nn.utils.rnn import pad_sequence
                batch_dict[key] = pad_sequence(values, batch_first=True, padding_value=0)
        # If the value is a float or int, convert to a float tensor.
        elif isinstance(values[0], (float, int)):
            batch_dict[key] = torch.tensor(values, dtype=torch.float32)
        # If the value is an empty list, pass it through.
        elif isinstance(values[0], list) and len(values[0]) == 0:
            batch_dict[key] = values
        # If the value is a list of floats, pad them.
        elif isinstance(values[0], list) and len(values[0]) > 0 and isinstance(values[0][0], float):
            from torch.nn.utils.rnn import pad_sequence
            tensor_values = [torch.tensor(v, dtype=torch.float32) for v in values]
            batch_dict[key] = pad_sequence(tensor_values, batch_first=True, padding_value=0)
        # If the value is a list of ints, pad them.
        elif isinstance(values[0], list) and len(values[0]) > 0 and isinstance(values[0][0], int):
            from torch.nn.utils.rnn import pad_sequence
            tensor_values = [torch.tensor(v, dtype=torch.long) for v in values]
            batch_dict[key] = pad_sequence(tensor_values, batch_first=True, padding_value=0)
        # If the value is a string, keep it as a list.
        elif isinstance(values[0], str):
            batch_dict[key] = values
        else:
            raise ValueError(f"Unsupported data type for key '{key}': {type(values[0])}")
    return batch_dict

