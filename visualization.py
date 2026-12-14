import os
import torch
import logging
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from PIL import Image
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import logging
import pandas as pd
from scipy import stats
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
SEPARATORS_LIST = [
    '.', '..', ',', '?', '!', ':', ';', '</s>', '/', '!', '(', ')', '[', ']', '{', '}', '<', '>', '|',
    '\\', '-', '_', '+', '=', '*', '&', '^', '%', '$', '#', '@', '!', '~', '`', ' ', '\t',
    '\n', '\r', '\x0b', '\x0c', '$$', '<|end_of_text|>', '<|begin_of_text|>', '<|eot_id|>'
]

def save_relevancy_maps(word_rel_map, generated_text, output_dir, idx, recovered_image):
    """
    Saves the relevancy maps as heatmap images.

    Args:
        word_rel_map (dict): Dictionary containing relevancy maps.
        generated_text (str): The generated response text.
        output_dir (str): Directory to save the relevancy maps.
        idx (int): Index of the current data point.
        recovered_image (PIL.Image.Image or None): The original image to overlay heatmaps on.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save Word-level Relevancy Maps
    llama_rel_map = word_rel_map.get("llama", {})
    for word, rel_tensor in llama_rel_map.items():
        if word in SEPARATORS_LIST:
            continue
        rel_numpy = rel_tensor.cpu().numpy()
        heatmap_image = draw_heatmap_on_image(rel_numpy, recovered_image=recovered_image, normalize=True)
        heatmap_path = os.path.join(output_dir, f"{idx}_llama_{word}.png")
        heatmap_image.save(heatmap_path)
        logging.info(f"Saved word relevancy map for '{word}' at {heatmap_path}")
    
    # Save Token-level Relevancy Maps
    llama_token_rel_map = word_rel_map.get("llama_token", {})
    for token, rel_tensor in llama_token_rel_map.items():
        rel_numpy = rel_tensor.cpu().numpy()
        heatmap_image = draw_heatmap_on_image(rel_numpy, recovered_image=recovered_image, normalize=True)
        # Clean token for filename
        token_clean = token.replace('▁', '').replace('_', '')
        heatmap_path = os.path.join(output_dir, f"{idx}_llama_token_{token_clean}.png")
        heatmap_image.save(heatmap_path)
        logging.info(f"Saved token relevancy map for '{token}' at {heatmap_path}")

# ------------------------------
# Visualization Functions
# ------------------------------



import numpy as np
import matplotlib.pyplot as plt

def handle_text_relevancy(word_rel_maps, input_text_tokenized, ground_truth, output_dir=None):
    
    input_text_tokenized_all = input_text_tokenized.copy()
    logger.info(f"Input text tokenized: {input_text_tokenized_all}")
    word_rel_map = word_rel_maps["llama_token"]
    all_figs = []

    for word, rel_map in word_rel_map.items():
        if word in SEPARATORS_LIST:
            continue

        fig, ax = plt.subplots(figsize=(15, 25))  # Adjust figure size for better visibility

        # Get relevancy scores
        current_relevency = rel_map[-1, :].clone().cpu()
        logger.info(f"Current relevancy: {current_relevency.shape}")
        assert len(current_relevency) == len(input_text_tokenized_all), \
            f"Mismatch in length: relevancy score ({len(current_relevency)}) vs tokens ({len(input_text_tokenized_all)})"

        # Convert token relevancy to word-level relevancy
        input_text_tokenized_word, current_relevency_word = convert_token2word(
            current_relevency, input_text_tokenized_all, SEPARATORS_LIST
        )
        logger.info(f"Input text tokenized words: {input_text_tokenized_word}")
        logger.info(f"Current relevancy word: {current_relevency_word}")
        # Extract relevant words and reverse to keep first word at the top
        input_words = input_text_tokenized_word[30:-2][::-1]  # Reverse order
        relevancy_scores = current_relevency_word[30:-2].flip(0)  # Reverse tensor

        # Create spaced Y positions to increase word separation
        y_positions = np.arange(len(input_words)) * 1.5  # Adjust spacing factor as needed

        # Draw horizontal bar chart with word spacing
        ax.barh(y_positions, relevancy_scores, color='skyblue', align='center')

        # Set tick labels with proper spacing
        ax.set_yticks(y_positions)
        ax.set_yticklabels(input_words, fontsize=12)

        # Ensure proper margins so labels do not get cut off
        ax.margins(y=0.002)  # Adjust Y-axis margin

        # Add title and labels
        ground_truth_map = {0: "negative", 1: "positive"}
        ground_truth_label = ground_truth_map.get(ground_truth.item(), "unknown")  # Handle unexpected cases

        ax.set_title(f'Output Token: {word.strip("▁").strip("_")}, Ground Truth: {ground_truth_label}', fontsize=25)
        ax.set_xlabel('Relevancy Score', fontsize=25)
        ax.set_ylabel('Input Tokens', fontsize=25)

        fig_pil = fig2img(fig)
        all_figs.append(fig_pil)

    return all_figs, current_relevency, input_text_tokenized_word[30:-2], current_relevency_word[30:-2]


def convert_token2word(R_i_i, tokens, separators_list):
    """
    Converts token-level relevancy scores into word-level relevancy scores.

    Args:
        R_i_i (torch.Tensor): relevancy scores per token, shape (T,)
        tokens (List[str]): the raw token strings from your tokenizer
        separators_list (List[str]): tokens to ignore (e.g. punctuation)

    Returns:
        List[str], torch.Tensor: word list and their avg. relevancy scores
    """
    words = []
    rels  = []

    current_word  = None
    current_score = 0.0
    count         = 0

    for token, score in zip(tokens, R_i_i):
        # skip any special markers
        if token in ("<|begin_of_text|>", "<|end_of_text|>"):
            continue

        # strip leading ▁ for comparison
        bare = token[1:] if token.startswith("▁") else token

        # if this bare token is in your separators, flush+skip
        if bare in separators_list:
            if current_word is not None:
                words.append(current_word)
                rels.append(current_score / count)
                current_word, current_score, count = None, 0.0, 0
            continue

        if token.startswith("▁"):
            # new word boundary
            if current_word is not None:
                words.append(current_word)
                rels.append(current_score / count)
            current_word  = bare
            current_score = score
            count         = 1
        else:
            # continuation subword
            if current_word is None:
                # weird fallback — start a new word
                current_word  = bare
                current_score = score
                count         = 1
            else:
                current_word  += bare
                current_score += score
                count         += 1

    # final flush
    if current_word is not None:
        words.append(current_word)
        rels.append(current_score / count)

    return words, torch.tensor(rels)


# def convert_token2word(R_i_i, tokens, separators_list):
#     """
#     Converts token-level relevancy scores into word-level relevancy scores.

#     Args:
#         R_i_i (torch.Tensor): Relevancy scores for each token (1D tensor).
#         tokens (list): List of tokenized input strings.
#         separators_list (list): List of separator tokens to ignore.

#     Returns:
#         list, torch.Tensor: List of words and their corresponding relevancy scores.
#     """
#     current_word = ""
#     current_rel_score = 0.0
#     current_count = 0

#     word_rel_maps = {}  # Dictionary to store words and their aggregated relevancy scores

#     for token, rel_score in zip(tokens, R_i_i):

#         if token == "<|end_of_text|>" or token == "<|begin_of_text|>" :
#             continue

#         if not token.startswith('_') and current_word:  # Subword continuation
#             current_word += token  # Append the subword without the leading '_'
#             current_rel_score += rel_score
#             current_count += 1

#         elif not token.startswith('_') and token in separators_list :
#             # Ignore separators and special tokens
#             if current_word:
#                 word_rel_maps[current_word] = current_rel_score / current_count
#             current_word = ""
#             current_rel_score = 0.0
#             current_count = 0
#         else:
#             # Store the previous word if it exists
#             if current_word:
#                 word_rel_maps[current_word] = current_rel_score / current_count
#             # Start a new word
#             current_word = token[1:]
#             current_rel_score = rel_score
#             current_count = 1

#     # Handle the last word
#     if current_word:
#         word_rel_maps[current_word] = current_rel_score / current_count

#     return list(word_rel_maps.keys()), torch.tensor(list(word_rel_maps.values()))


def fig2img(fig):
    """Convert a Matplotlib figure to a PIL Image and return it"""
    import io
    buf = io.BytesIO()
    fig.savefig(buf)
    buf.seek(0)
    img = Image.open(buf)
    return img


def save_all_figs(all_figs, save_directory, idx):
    """
    Save all figures in the all_figs list to the specified directory.

    Args:
        all_figs (list): List of PIL Image objects.
        save_directory (str): Path to the directory where the images will be saved.
    """
    import os

    # Ensure the directory exists
    os.makedirs(save_directory, exist_ok=True)

    # Iterate over figures and save them
    for i, fig in enumerate(all_figs):
        save_path = os.path.join(save_directory, f"figure_{idx}_{i + 1}.png")
        fig.save(save_path, format="PNG")
        # print(f"Saved figure {i + 1} to {save_path}")




def generate_html_highlighted_text(input_text_tokenized_word, current_relevency_word):
    """
    Generates an HTML string that highlights words based on their relevancy scores.
    
    Args:
        input_text_tokenized_word (list): List of words from the tokenized input.
        current_relevency_word (torch.Tensor): Corresponding relevancy scores.

    Returns:
        str: HTML formatted string with color-coded words.
    """
    # Normalize relevancy scores to a range [0, 1] for color intensity
    scores = current_relevency_word.cpu().numpy()
    min_score, max_score = np.min(scores), np.max(scores)
    normalized_scores = (scores - min_score) / (max_score - min_score + 1e-8)  # Avoid division by zero

    # Generate HTML with inline CSS styles
    highlighted_text = ""
    for word, score in zip(input_text_tokenized_word, normalized_scores):
        # Convert score to a color (darker red for higher relevance)
        intensity = int(255 * (1 - score))  # 255 is light, 0 is dark red
        color = f"rgb(255, {intensity}, {intensity})"
        highlighted_text += f'<span style="background-color: {color}; padding: 2px 4px; margin: 2px;">{word}</span> '

    # Wrap in a simple HTML template
    html_template = f"""
    <html>
    <head>
        <style>
            body {{ font-family: Arial, sans-serif; font-size: 16px; }}
        </style>
    </head>
    <body>
        <p>{highlighted_text}</p>
    </body>
    </html>
    """

    return html_template
