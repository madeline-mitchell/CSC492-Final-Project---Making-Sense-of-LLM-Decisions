import os
import torch

import logging
import string
logger = logging.getLogger(__name__)
import statistics
import math
import re
import torch
import os
from torch.utils.data import DataLoader, Dataset
device = 'cuda' if torch.cuda.is_available() else 'cpu'
import numpy as np
import re




import regex as re # important - not using the usual re module
# from sklearn.metrics.pairwise import cosine_similarity


SEPARATORS_LIST = [
    '.', ',', '?', '!', ':', ';', '</s>', '/', '!', '(', ')', '[', ']', '{', '}', '<', '>', '|',
    '\\', '-', '_', '+', '=', '*', '&', '^', '%', '$', '#', '@', '!', '~', '`', ' ', '\t',
    '\n', '\r', '\x0b', '\x0c'
]

alphabets= "([A-Za-z])"
# prefixes = "(Mr|St|Mrs|Ms|Dr)[.]"
suffixes = "(Inc|Ltd|Jr|Sr|Co)"
starters = "(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
acronyms = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
websites = "[.](com|net|org|io|gov|edu|me)"
digits = "([0-9])"
multiple_dots = r'\.{2,}'
prefixes = "(Mr|St|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|Mt)[.]"

def build_prompt(review_text, dataset="IMDB"):
    if dataset in ["IMDB", "Hotel"]:
        prompt = (
                f" Classify the sentiment of the following review as either A (positive) or B (negative). "
                f"Provide only the letter (A or B) as your response, with no additional explanation. "
                f"Review: {review_text} "
                f"Answer: "
            )
    elif dataset == "DBPedia":
        prompt = (
            f"Classify the following Reveiw into one of the categories: 1 (Person), 2 (Animal), 3 (Building), or 4 (Natural Place). "
            f"Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            f"Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            f"Review: {review_text}\n"
            f"Output: "
        )
    elif dataset == "Consumer":
        prompt = (
            f" Classify the following Reveiw into one of the categories: 1 (Checking or Savings Account), 2 (Credit Card or Prepaid Card), 3 (Debt Collection), or 4 (Mortgage). "
            f"Respond with only the corresponding integer (1, 2, 3, or 4) and no explanation. "
            f"Your answer must be exactly one of: 1, 2, 3, or 4.\n"
            f"Review: {review_text}\n"
            f"Output: "
        )
    return prompt


def remove_words(text, words_to_remove):
    """
    Removes specific words from a given text.

    :param text: Input text
    :type text: str
    :param words_to_remove: List of words to remove
    :type words_to_remove: list[str]
    :return: Text without specified words
    :rtype: str
    """
    # Create regex pattern to match full words only
    pattern = r'\b(?:' + '|'.join(re.escape(word) for word in words_to_remove) + r')\b'
    
    # Replace matched words with empty string
    cleaned_text = re.sub(pattern, '', text, flags=re.IGNORECASE)

    # Remove extra spaces
    cleaned_text = re.sub(r'\s+', ' ', cleaned_text).strip()
    
    return cleaned_text


def process(text):
    """
    Split the text into sentences.

    If the text contains substrings "<prd>" or "<stop>", they would lead 
    to incorrect splitting because they are used as markers for splitting.

    :param text: text to be split into sentences
    :type text: str

    :return: list of sentences
    :rtype: list[str]
    """
    text = text.lower().split()
    # stops = set(['i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd", 'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it', "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this', 'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some', 'such', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don', "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y'])
    # text = [w for w in text if not w in stops]
    text = " ".join(text)
    text = " " + text + "  "
    text = text.replace("\n"," ")
    text = re.sub(prefixes,"\\1<prd>",text)
    text = re.sub(websites,"<prd>\\1",text)
    text = re.sub(digits + "[.]" + digits,"\\1<prd>\\2",text)
    text = re.sub(multiple_dots, lambda match: "<prd>" * len(match.group(0)) + "<stop>", text)
    if "Ph.D" in text: text = text.replace("Ph.D.","Ph<prd>D<prd>")
    text = re.sub("\s" + alphabets + "[.] "," \\1<prd> ",text)
    text = re.sub(acronyms+" "+starters,"\\1<stop> \\2",text)
    text = re.sub(alphabets + "[.]" + alphabets + "[.]" + alphabets + "[.]","\\1<prd>\\2<prd>\\3<prd>",text)
    text = re.sub(alphabets + "[.]" + alphabets + "[.]","\\1<prd>\\2<prd>",text)
    text = re.sub(" "+suffixes+"[.] "+starters," \\1<stop> \\2",text)
    text = re.sub(" "+suffixes+"[.]"," \\1<prd>",text)
    text = re.sub(" " + alphabets + "[.]"," \\1<prd>",text)
    text = re.sub('<.*?>', ' ', text)
    if "”" in text: text = text.replace("”","")
    if "\"" in text: text = text.replace("\"","")
    # if "!" in text: text = text.replace("!\"","\"!")
    # if "?" in text: text = text.replace("?\"","\"?")
    if "e.g." in text: text = text.replace("e.g.","") 
    if "i.e." in text: text = text.replace("i.e.","")
    if "..." in text: text = text.replace("...","")
    if "<br>" in text: text = text.replace("<br>", "")
    if "br " in text: text = text.replace("br ", "")
    if "mr." in text: text = text.replace("mr.", "")
    if "<br />" in text: text = text.replace("<br />", "")
    if "(" in text: text = text.replace("(", "")
    if ")" in text: text = text.replace(")", "")
    if "\"\"" in text: text = text.replace("\"\"", "")
    if "\"\'" in text: text = text.replace("\"\'", "")
    if "\"" in text: text = text.replace("\"", "")
    if "*" in text: text = text.replace("*", "")
    if "," in text: text = text.replace(",", " ")
    if "\'" in text: text = text.replace("\'", "")
    if "-" in text: text = text.replace("-", "")
    if "_" in text: text = text.replace("-", "")
    if "<br /><br />" in text: text = text.replace("<br /><br />", "")
    text = text.replace("<prd>",".")
    words_to_remove = ["the", "of"]
    text = remove_words(text, words_to_remove)
    # Replace multiple consecutive punctuation marks (., ?, !) with only the last one
    text = re.sub(r'(\.+|\!+|\?+)(?=[\.\!\?])', '', text)  # Remove duplicates except last one

    # Ensure sentence-ending punctuation is followed by a space for splitting
    text = re.sub(r'([.?!])', r'\1 ', text)

    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    # text = text.replace(".","<stop>")
    # text = text.replace("?","<stop>")
    # text = text.replace("!","<stop>")
    # text = text.replace(";","<stop>")
    # text = text.replace(":","<stop>")
    # # if "<stop>" in text: text = text.replace("<stop>", " ")
    # sentences = text.split("<stop>")
    # sentences = [s.strip() for s in sentences]
    # if sentences and not sentences[-1]: sentences = sentences[:-1]
    # return sentences
    return text







def sinusoidal_length_penalty(sentence_length, optimal_length=5, amplitude=1.0, phase_shift=0.0):
    """
    Calculates a penalty based on the length of a sentence using a sinusoidal function.
    Additionally, sentences shorter than the optimal length are penalized further.
    
    The function now returns a penalty value between 0 and 1, where:
      - 0 indicates no penalty (ideal length)
      - 1 indicates maximum penalty.
      
    Parameters:
        sentence_length (int): The number of words in the sentence.
        optimal_length (int): The sentence length that is considered optimal.
        amplitude (float): The amplitude of the sinusoidal function.
        phase_shift (float): The phase shift applied to the sinusoidal function.

    Returns:
        float: A penalty value between 0 and 1.
    """
    # Compute the base score using the sinusoidal function.
    length_difference = sentence_length - optimal_length
    base_score = amplitude * math.cos((math.pi / 2) * length_difference + phase_shift)
    
    # Normalize the score to be between 0 and 1.
    base_score = (base_score + 1) / 2

    # If the sentence is shorter than optimal, apply an additional penalty by scaling the score.
    if sentence_length < optimal_length:
        scaling_factor = sentence_length / optimal_length  # Linear scaling.
        final_score = base_score * scaling_factor
    else:
        final_score = 1

    # Convert the score to a penalty value: a higher penalty means a lower score.
    penalty = 1 - final_score
    return penalty



def normalize_token_scores(token_score_list):
    """
    Normalizes token scores to a [0, 1] range using min-max normalization.

    Parameters:
        token_score_list: List of (token, score) tuples.

    Returns:
        List of (token, normalized_score) tuples.
    """
    scores = [score for _, score in token_score_list]
    min_score = min(scores)
    max_score = max(scores)
    range_score = max_score - min_score if max_score != min_score else 1
    normalized_token_scores = [
        (token, (score - min_score) / range_score) for token, score in token_score_list
    ]
    return normalized_token_scores


def compute_sentence_score(sentence, method="average"):
    """
    Computes the score of a sentence based on the specified aggregation method.
    
    Parameters:
        sentence: List of (token, score) tuples representing the sentence.
        method: Aggregation method to compute the sentence score ('sum' or 'average').
    
    Returns:
        The aggregated sentence score.
    """
    scores = [score for _, score in sentence]
    if method == "sum":
        return sum(scores)
    elif method == "average":
        return statistics.mean(scores) if scores else 0
    else:
        raise ValueError("Unsupported aggregation method. Choose 'sum' or 'average'.")


def filter_relevant_sentences(token_score_list, tokenizer, agg_method="average", length_penalty=0.5):
    """
    Filters sentences using a composite score that balances relevancy and sentence length.
    
    The composite score is calculated as:
        composite_score = average_score * log(1 + length) - length_penalty * length
    
    Parameters:
        token_score_list: List of (token, score) tuples.
        agg_method: Aggregation method to compute the sentence score ('sum' or 'average').
        length_penalty: Penalty factor to adjust the influence of sentence length.
    
    Returns:
        A tuple of (relevant_sentences, threshold) where relevant_sentences is a list of
        (sentence_text, composite_score) tuples.
    """
    token_score_list = normalize_token_scores(token_score_list)
    sentences = split_into_sentences(token_score_list)

    if not sentences:
        logging.info("Warning: No sentences found after splitting tokens.")
        logging.info(token_score_list)
        return [], 0  

    # Compute composite scores
    sentence_scores = []
    for sentence in sentences:
        if not sentence:
            continue  
        avg_score = compute_sentence_score(sentence, method=agg_method)
        length = len(sentence)
        composite_score = avg_score# * math.log(1 + length) #- length_penalty * length
        sentence_scores.append(composite_score)

    if not sentence_scores:
        print("Warning: No valid sentence scores computed.")
        return [], 0  

    # Select top-3 highest-scoring sentences
    sorted_sentences = sorted(zip(sentences, sentence_scores), key=lambda x: x[1], reverse=True)
    top_3_sentences = sorted_sentences#[:3]  # Keep only the top 3

    relevant_sentences = [
        (tokenizer.convert_tokens_to_string([token for token, _ in sentence]), score)
        for sentence, score in top_3_sentences
    ]

    return relevant_sentences, min(score for _, score in top_3_sentences) if top_3_sentences else 0


def split_into_sentences(token_score_list):
    """
    Splits the token_score_list into a list of sentences and retains only sentences with more than three words.
    
    Parameters:
        token_score_list: List of (token, score) tuples.
    
    Returns:
        A list of sentences, where each sentence is a list of (token, score) tuples.
    """
    sentences = []
    current_sentence = []
    for token, score in token_score_list:
        current_sentence.append((token, score))
        if token in {".", "!", "?"}:  # Assuming these are sentence delimiters
            if len([t for t, _ in current_sentence if t not in {".", "!", "?"}]) > 3:
                sentences.append(current_sentence)
            current_sentence = []
    if current_sentence and len([t for t, _ in current_sentence if t not in {".", "!", "?"}]) > 3:
        sentences.append(current_sentence)
    return sentences





def clean_tokenized_text(tokenized_text):
    """
    Removes special characters like 'Ġ' and 'Ċ' from tokenized text.

    Args:
        tokenized_text (list): List of tokenized words.

    Returns:
        list: Cleaned text without special characters.
    """
    return [token.replace('Ġ', '_').replace('Ċ', '\n').strip() for token in tokenized_text]

# # Example usage
# cleaned_text = clean_tokenized_text(input_text_tokenized)
# print(" ".join(cleaned_text))  # Join tokens to recreate the cleaned sentence

import string

def remove_punctuation_but_keep_special(text, special_tokens=None):
    """
    Removes all punctuation from the given text but keeps specified special tokens.

    Args:
        text (str): The input text.
        special_tokens (list): List of tokens to preserve (e.g., ['[INST]', '[/INST]']).

    Returns:
        str: Text with punctuation removed, except for special tokens.
    """
    if special_tokens is None:
        special_tokens = []

    # Create a temporary placeholder for special tokens
    for i, token in enumerate(special_tokens):
        text = text.replace(token, f"__SPECIAL{i}__")

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Restore special tokens
    for i, token in enumerate(special_tokens):
        text = text.replace(f"__SPECIAL{i}__", token)

    return text


def get_input_text_word_indices(prompt_template, input_text):
    # Fill the prompt with input_text
    full_prompt = prompt_template.format(input_text=input_text)
    
    # Split full prompt into words
    full_words = full_prompt.split()
    
    # Split input_text into words
    input_words = input_text.split()
    
    # Find the starting index of `input_text` in word list
    input_start_idx = None
    for i in range(len(full_words) - len(input_words) + 1):
        if full_words[i:i+len(input_words)] == input_words:
            input_start_idx = i
            break
    
    if input_start_idx is None:
        raise ValueError("Input text not found in prompt.")

    # Compute the ending index
    input_end_idx = input_start_idx + len(input_words) - 1  # End index in word count

    return input_start_idx, input_end_idx


def split_sentences(text):
    """Splits text into sentences using `.`, `!`, and `?` as delimiters while preserving delimiters."""
    sentences = re.split(r'([.!?])', text)  # Split but keep the punctuation
    merged_sentences = []
    for i in range(0, len(sentences) - 1, 2):  # Merge text with following punctuation
        merged_sentences.append(sentences[i].strip() + sentences[i + 1].strip())
    if len(sentences) % 2 == 1:  # Handle cases where there is text without a trailing punctuation
        merged_sentences.append(sentences[-1].strip())
    return [s for s in merged_sentences if s]  # Remove empty strings


def clean_sentence(text):
    """
    Splits text into sentences, filters out those with 3 or fewer words, 
    and combines the remaining sentences back into a single text.

    :param text: Input text to be cleaned.
    :type text: str

    :return: Cleaned text with only sentences that have more than 3 words.
    :rtype: str
    """
    sentences = split_sentences(text)
    cleaned_sentences = [s.strip() for s in sentences if len(s.strip().split()) > 3]
    return " ".join(cleaned_sentences)  # Combine sentences back into text



import os
import csv
import json
import logging
import torch



def load_json(filename):
    """
    Loads JSON data from a file. If the file does not exist, is empty, or has invalid JSON,
    returns an empty dictionary.
    """
    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as f:
                data = f.read().strip()
                if not data:
                    return {}
                return json.loads(data)
        except json.decoder.JSONDecodeError as e:
            logging.warning(f"Could not decode JSON from {filename}: {e}")
            return {}
    else:
        return {}

# Helper: recursively convert tensors (and tuples) to native Python lists
def tensor_to_list(obj):
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    elif isinstance(obj, tuple):
        return [tensor_to_list(x) for x in obj]
    elif isinstance(obj, list):
        return [tensor_to_list(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: tensor_to_list(v) for k, v in obj.items()}
    else:
        return obj

# Helper: Load augmented samples from CSV/JSON files
# def load_augmented_samples(csv_filename, offsets_filename, scores_filename):
#     augmented_samples = []
#     # Load review texts and pseudo labels from CSV.
#     reviews = {}
#     if os.path.exists(csv_filename):
#         with open(csv_filename, "r", newline="", encoding="utf-8") as csvfile:
#             reader = csv.DictReader(csvfile)
#             for row in reader:
#                 reviews[row["review_text"]] = row["pseudo_label"]
#     else:
#         logging.warning(f"CSV file {csv_filename} does not exist.")

#     # Load token offsets from JSON.
#     if os.path.exists(offsets_filename):
#         with open(offsets_filename, "r", encoding="utf-8") as f:
#             offsets_data = json.load(f)
#     else:
#         logging.warning(f"Offsets file {offsets_filename} does not exist.")
#         offsets_data = {}

#     # Load token scores from JSON.
#     if os.path.exists(scores_filename):
#         with open(scores_filename, "r", encoding="utf-8") as f:
#             scores_data = json.load(f)
#     else:
#         logging.warning(f"Scores file {scores_filename} does not exist.")
#         scores_data = {}

#     # Combine data: each sample is a dict with keys "review_texts", "pseudo_label",
#     # "review_token_offsets", "review_token_scores".
#     for review_text, pseudo_label in reviews.items():
#         sample = {
#             "review_texts": review_text,
#             "pseudo_label": pseudo_label,
#             "review_token_offsets": offsets_data.get(review_text, None),
#             "review_token_scores": scores_data.get(review_text, None)
#         }
#         augmented_samples.append(sample)
#     return augmented_samples
def load_augmented_samples(json_filename):
    """
    Loads augmented samples from a single JSON file.
    """
    with open(json_filename, "r") as f:
        data = json.load(f)
        return data  # This is already a list of dicts

# Helper: Save augmented samples to disk.
def save_augmented_samples(augmented_samples, csv_filename, offsets_filename, scores_filename):
    # Save review texts and pseudo labels in CSV.
    existing_reviews = set()
    if os.path.exists(csv_filename):
        with open(csv_filename, "r", newline="", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                existing_reviews.add(row["review_text"])
    else:
        with open(csv_filename, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["review_text", "pseudo_label"])

    new_rows = []
    for sample in augmented_samples:
        text = sample["review_texts"]
        label = sample["pseudo_label"]
        if text not in existing_reviews:
            new_rows.append([text, label])
            existing_reviews.add(text)
    if new_rows:
        with open(csv_filename, "a", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerows(new_rows)
        logging.info(f"Saved {len(new_rows)} new review texts and pseudo labels to {csv_filename}")
    else:
        logging.info("No new review texts to save in CSV file.")

    def load_json(filename):
        if os.path.exists(filename):
            try:
                with open(filename, "r", encoding="utf-8") as f:
                    data = f.read().strip()
                    if not data:
                        return {}
                    return json.loads(data)
            except json.decoder.JSONDecodeError as e:
                logging.warning(f"Error decoding JSON from {filename}: {e}")
                return {}
        return {}

    # Save review token offsets.
    offsets_data = load_json(offsets_filename)
    new_offsets = {}
    for sample in augmented_samples:
        text = sample["review_texts"]
        offsets = sample["review_token_offsets"]
        if text not in offsets_data:
            new_offsets[text] = offsets
    if new_offsets:
        offsets_data.update(new_offsets)
        offsets_data = tensor_to_list(offsets_data)
        with open(offsets_filename, "w", encoding="utf-8") as f:
            json.dump(offsets_data, f, indent=4)
        logging.info(f"Saved new review token offsets for {len(new_offsets)} reviews to {offsets_filename}")
    else:
        logging.info("No new review token offsets to save.")

    # Save review token scores.
    scores_data = load_json(scores_filename)
    new_scores = {}
    for sample in augmented_samples:
        text = sample["review_texts"]
        scores = sample["review_token_scores"]
        if text not in scores_data:
            new_scores[text] = scores
    if new_scores:
        scores_data.update(new_scores)
        scores_data = tensor_to_list(scores_data)
        with open(scores_filename, "w", encoding="utf-8") as f:
            json.dump(scores_data, f, indent=4)
        logging.info(f"Saved new review token scores for {len(new_scores)} reviews to {scores_filename}")
    else:
        logging.info("No new review token scores to save.")

# Helper: Load or create augmented samples.
def get_or_create_augmented_samples(augmented_samples, csv_filename, offsets_filename, scores_filename):
    if os.path.exists(csv_filename) and os.path.exists(offsets_filename) and os.path.exists(scores_filename):
        logging.info("Augmented sample files exist. Loading augmented samples.")
        return load_augmented_samples(csv_filename, offsets_filename, scores_filename)
    else:
        logging.info("Augmented sample files do not exist; saving new augmented samples.")
        converted_samples = tensor_to_list(augmented_samples)
        save_augmented_samples(converted_samples, csv_filename, offsets_filename, scores_filename)
        return converted_samples



def sharpen_scores_tensor(normalized_scores, temperature=10.0):
    """
    Applies a temperature softmax transformation to a tensor of normalized scores to make them more discriminative.
    This function returns the result as a torch tensor with the scores re-normalized to sum to 1.
    
    Args:
        normalized_scores (torch.Tensor): A 1D tensor of normalized scores (summing to 1).
        temperature (float): Temperature parameter for the softmax. Lower values (< 1) yield a sharper distribution,
                             while higher values (> 1) yield a smoother distribution.
    
    Returns:
        torch.Tensor: A tensor of sharpened scores that sum to 1.
    """
    # Ensure the scores are floats and avoid log(0)
    normalized_scores = normalized_scores.float()
    eps = 1e-12
    normalized_scores = normalized_scores + eps
    
    # Apply temperature softmax: softmax(log(scores)/temperature)
    sharpened = torch.softmax(torch.log(normalized_scores) / temperature, dim=0)
    return sharpened



def gumbel_sigmoid(logits, tau=0.08, eps=1e-10):
    """
    Applies a Gumbel-sigmoid with hard sampling (i.e., outputs 0 or 1)
    using the straight-through estimator.
    """
    # Sample Gumbel noise
    U = torch.rand_like(logits)
    gumbel_noise = -torch.log(-torch.log(U + eps) + eps)
    # Compute the soft Gumbel-sigmoid output
    y_soft = torch.sigmoid((logits + gumbel_noise) / tau)
    # Create hard binary decisions with threshold 0.5
    y_hard = (y_soft > 0.5).float()
    # Use straight-through estimator: forward pass uses hard sample,
    # but backward pass gradients flow through y_soft.
    y_hard = y_soft + (y_hard - y_soft).detach()
    return y_hard, y_soft


def count_sentences(text):
    """Counts the number of sentences based on punctuation heuristics."""
    sentences = re.split(r"[.!?]+\s+", text.strip())  # Split on sentence-ending punctuation
    return len([s for s in sentences if s])  # Remove empty strings




def extract_sentences(text):
    """
    Splits the text into sentences using a simple regex.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s for s in sentences if s]



def check_and_create_folder(path):
    if not os.path.exists(path):
        os.makedirs(path)
        print(f"Created directory: {path}")
    else:
        print(f"Directory already exists: {path}")


class TextClassificationDataset_(Dataset):
    def __init__(self, texts):
        self.texts = texts
    def __len__(self):
        return len(self.texts)
    def __getitem__(self, idx):
        text = self.texts[idx]
        return {'original_text': text}