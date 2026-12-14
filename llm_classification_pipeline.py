#!/usr/bin/env python
import os
import json
import logging
import argparse
from tqdm import tqdm
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Subset, Dataset
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import pickle
import re
import random
from torch.utils.data import Subset
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
OUTPUT_DIR = "/relevancy_maps_/"

from utils import *
from dataset_loader import *
from evaluation import *
from relevancy_map import *
# from sentence_embedding import *
from SurrogateModel import *
from visualization import *
from PROMPT_TEMPLATES import PROMPT_TEMPLATES

# Import LLM wrappers.
from llm_wrappers import LLM, MISTRAL, QWEN, GEMMA

def get_review_offsets(prompt):
    """
    Determine the start and end indices of the review text within the prompt
    using a regex pattern.
    """
    # logger.info(prompt)
    pattern = r"Review:\s*(.*?)\s*Output:"
    match = re.search(pattern, prompt)
    if match:
        review_text = match.group(1)
        review_start = match.start(1)
        review_end = match.end(1)

        return review_start-1, review_end
    else:
        logger.warning("Review boundaries not found in prompt, using full prompt")
        return 0, len(prompt)

class ReviewDataset(Dataset):
    def __init__(self, dataset, split='train', sample_size=None, prompt_template=None):
        train_texts, val_texts, train_labels, val_labels = get_data(dataset)
        if split == 'train':
            self.texts = train_texts
            self.labels = train_labels
        elif split in ['val', 'test']:
            self.texts = val_texts
            self.labels = val_labels
        else:
            raise ValueError("split must be 'train' or 'val'")
        if sample_size is not None and sample_size < len(self.texts):
            indices = np.random.choice(len(self.texts), sample_size, replace=False)
            self.texts = [self.texts[i] for i in indices]
            self.labels = [self.labels[i] for i in indices]
        self.prompt_template = prompt_template

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = clean_sentence(preprocess_text(process(self.texts[idx])))
        label = self.labels[idx]
        if self.prompt_template:
            prompt = self.prompt_template.format(review=text)
        else:
            prompt = f"Classify the sentiment of the following review as either 1 (positive) or 0 (negative). Review: {text} Answer: "
        return {'prompt': prompt, 'review': text, 'ground_truth': label}

def process_samples(dataloader, llm, tokenizer, model, token_ids, dataset_name, OUTPUT_DIR, base_indices=None):
    augmented_samples = []
    for idx, batch in enumerate(tqdm(dataloader, total=len(dataloader), desc="Processing samples")):
        original_index = base_indices[idx] if base_indices is not None else idx
        prompt = batch['prompt'][0]
        review_text = batch['review'][0]
        ground_truth = batch['ground_truth'][0]
        if count_sentences(review_text) < 3:
            logger.info(f"Skipping sample {original_index} due to insufficient sentence count.")
            continue
        if count_sentences(review_text) > 8:
            logger.info(f"Skipping sample {original_index} due to excessive sentence count.")
            continue
        # Use regex to determine review boundaries dynamically.
        review_start, review_end = get_review_offsets(prompt)

        input_tokens = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, return_offsets_mapping=True)
        input_ids = input_tokens["input_ids"].to(model.device)
        offsets = input_tokens["offset_mapping"]

        outputs = llm.get_output(prompt)
        logits = outputs.scores[-1] if isinstance(outputs.scores, tuple) else outputs.scores
        prompt_length = int(input_tokens["attention_mask"][0].sum().item())
        output_ids = outputs.sequences[0, prompt_length:].tolist()
        generated_text = tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        logger.info(f"Generated text: {generated_text}")

        if dataset_name in ["IMDB", "Hotel"]:
            logit_0 = logits[0, token_ids["A"]].item()
            logit_1 = logits[0, token_ids["B"]].item()
            logits_subset = torch.tensor([logit_0, logit_1])
            probs = F.softmax(logits_subset, dim=0)
            predicted_class = generated_text if generated_text in ['A', 'B'] else None
        elif dataset_name in ["DBPedia", "Consumer"]:
            logit_A = logits[0, token_ids["1"]].item()
            logit_B = logits[0, token_ids["2"]].item()
            logit_C = logits[0, token_ids["3"]].item()
            logit_D = logits[0, token_ids["4"]].item()
            logits_subset = torch.tensor([logit_A, logit_B, logit_C, logit_D])
            probs = F.softmax(logits_subset, dim=0)
            predicted_class = generated_text if generated_text in ['1', '2', '3', '4'] else None
        else:
            predicted_class = None

        if predicted_class is None:
            logger.info(f"Skipping sample {original_index} because generated text '{generated_text}' is not a valid label.")
            continue

        input_ids_list = input_ids.reshape(-1).tolist()
        input_text_tokenized = clean_tokenized_text(tokenizer.convert_ids_to_tokens(input_ids_list))
        output_ids_decoded = [tokenizer.decode(oid).strip() for oid in output_ids]
        relevancy_map = construct_relevancy_map(tokenizer=tokenizer, model=model, input_ids=input_ids,
                                                 tokens=output_ids_decoded, outputs=outputs, output_ids=output_ids,
                                                 apply_normalization=True)
        all_figs, relevancy_scores, input_words, relevancy_scores_words = handle_text_relevancy(
            relevancy_map, input_text_tokenized, ground_truth, OUTPUT_DIR
        )
        # logger.info(f"Input words: {input_words}")
        # logger.info(f"Relevancy scores: {relevancy_scores_words}")
        review_token_ids = []
        review_token_offsets = []
        review_token_scores = []
        for token_id, (start, end), score in zip(input_ids_list, offsets.squeeze(), relevancy_scores):
            if start == end == 0:
                continue
            # Only include tokens that fall within the review text boundaries.
            if start >= review_start and end <= review_end:
                review_token_ids.append(token_id)
                review_token_offsets.append((start, end))
                review_token_scores.append(score.item())
        shifted_review_token_offsets = [(start - review_start, end - review_start) for (start, end) in review_token_offsets]
        review_tokens = tokenizer.convert_ids_to_tokens(review_token_ids)
        sample = {
            'original_index': original_index,
            'review_texts': review_text,
            'pseudo_label': torch.tensor(probs, dtype=torch.float32),
            'review_token_offsets': shifted_review_token_offsets,
            'review_token_scores': review_token_scores,
            'review_tokens': review_tokens,
            "input_words": input_words,
            'relevancy_scores_words': torch.tensor(relevancy_scores_words, dtype=torch.float32),
        }
        augmented_samples.append(sample)
    return augmented_samples

def save_augmented_samples_to_json(samples, json_filename):
    existing_samples = []
    if os.path.exists(json_filename):
        with open(json_filename, "r", encoding="utf-8") as f:
            try:
                existing_samples = json.load(f)
            except json.JSONDecodeError:
                existing_samples = []
    existing_samples.extend(samples)
    with open(json_filename, "w", encoding="utf-8") as f:
        json.dump(existing_samples, f, indent=2)

def get_llm(model_name, verbose=True):

    if model_name == "Llama-3.2-3B":
        llm = LLM("meta-llama/" + model_name, verbose=verbose)
    elif model_name == "Llama-3.1-8B-Instruct":
        llm = LLM("meta-llama/" + model_name, verbose=verbose)
        # logger.info(f" {llm.model} ")
    elif model_name == "Mistral-7B-Instruct-v0.3" or model_name == "Mistral-7B-Instruct-v0.2":
        llm = MISTRAL(model_name, verbose=verbose)
        # logger.info(f" {llm.model} ")
    elif model_name in ["Qwen2.5-7B-Instruct-1M"]:
        llm = QWEN("Qwen/" + model_name, verbose=verbose)
    elif model_name in ["gemma-2-9b-it", "Gemma-12B"]:
        llm = GEMMA("google/" + model_name, verbose=verbose)
    else:
        raise ValueError(f"Model {model_name} is not supported.")
    tokenizer = llm.tokenizer
    return llm, tokenizer, None, None, llm.model

def process_split(args, split, texts, labels, base_dir, chunk_size=1800, chunk_idx=None, prompt_template=None):
    dataset = ReviewDataset(dataset=args.dataset, split=split, prompt_template=prompt_template)
    total_samples = len(dataset)
    num_chunks = (total_samples + chunk_size - 1) // chunk_size
    logger.info(f"{split.capitalize()} dataset has {total_samples} samples split into {num_chunks} chunk(s).")
    json_filename = os.path.join(base_dir, split, "review_data_augmented_for_relevancy.json")
    if chunk_idx is not None:
        if chunk_idx < 1 or chunk_idx > num_chunks:
            logger.error(f"Chunk index {chunk_idx} is out of range. There are only {num_chunks} chunk(s).")
            return
        chunks_to_process = [chunk_idx - 1]
    else:
        chunks_to_process = range(num_chunks)
    
    llm, tokenizer, _, _, model = get_llm(args.model, verbose=True)
    model.config.output_attentions = True

    if args.dataset in ["IMDB", "Hotel"]:
        token_ids = {"A": tokenizer.convert_tokens_to_ids("A"),
                    "B": tokenizer.convert_tokens_to_ids("B")}
    elif args.dataset in ["DBPedia", "Consumer"]:
        token_ids = {"1": tokenizer.convert_tokens_to_ids("1"),
                    "2": tokenizer.convert_tokens_to_ids("2"),
                    "3": tokenizer.convert_tokens_to_ids("3"),
                    "4": tokenizer.convert_tokens_to_ids("4")}
    else:
        token_ids = {}

    for idx in chunks_to_process:
        start_idx = idx * chunk_size
        end_idx = min(start_idx + chunk_size, total_samples)
        subset_indices = list(range(start_idx, end_idx))
        subset = Subset(dataset, subset_indices)
        dataloader = DataLoader(subset, batch_size=1, shuffle=False)
        augmented_samples = process_samples(dataloader, llm, tokenizer, model, token_ids, args.dataset, OUTPUT_DIR, base_indices=subset_indices)
        converted_samples = tensor_to_list(augmented_samples)
        save_augmented_samples_to_json(converted_samples, json_filename)
        logger.info(f"{split.capitalize()} augmented chunk {idx+1} processed and appended to JSON: {json_filename}")

def main(args):
    logger.info("Loading raw data...")
    train_texts, val_texts, train_labels, val_labels = get_data(args.dataset)
    logger.info(f"Raw data loaded: {len(train_texts)} training samples, {len(val_texts)} test samples.")
    base_dir = os.path.join("datasets", args.dataset, args.model)
    os.makedirs(os.path.join(base_dir, "train"), exist_ok=True)
    if args.split == "test":
        os.makedirs(os.path.join(base_dir, "test"), exist_ok=True)
    
    model_prompts = PROMPT_TEMPLATES.get(args.model, {})
    prompt_template = model_prompts.get(args.dataset, model_prompts.get("default"))
    
    if args.split == "train":
        texts, labels = train_texts, train_labels
    else:
        texts, labels = val_texts, val_labels

    process_split(args, args.split, texts, labels, base_dir, chunk_size=100, chunk_idx=args.chunk_idx, prompt_template=prompt_template)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Split raw train/test data into chunks, process a specified chunk using LLM classification, and continuously append augmented samples into a single JSON file."
    )
    parser.add_argument("--dataset", type=str, required=True,
                        help="Dataset identifier (e.g., IMDB, Hotel, DBPedia, Consumer)")
    parser.add_argument("--model", type=str, required=True,
                        help="Model identifier (e.g., Llama-3.2-3B, Llama-3.2-11B-Vision-Instruct, Mistral-7B-Instruct-v0.3, Qwen-2.5, Qwen-2.5-7B-Instruct)")
    parser.add_argument("--split", type=str, required=True, choices=["train", "test"],
                        help="Which split to process (train or test)")
    parser.add_argument("--chunk_idx", type=int, required=True,
                        help="Chunk index to process (1-indexed)")
    args = parser.parse_args()
    main(args)
