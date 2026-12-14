import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from PIL import Image
import logging
import torch.nn.functional as F
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import logging
import pandas as pd
from scipy import stats
logger = logging.getLogger(__name__)
SEPARATORS_LIST = [
    '.', ',', '?', '!', ':', ';', '</s>', '/', '!', '(', ')', '[', ']', '{', '}', '<', '>', '|',
    '\\', '-', '_', '+', '=', '*', '&', '^', '%', '$', '#', '@', '!', '~', '`', ' ', '\t',
    '\n', '\r', '\x0b', '\x0c', '$$', '<|end_of_text|>', '<|begin_of_text|>', '<|eot_id|>'
]


def compute_word_rel_map(tokens, target_index, R_i_i, separators_list, 
                         current_rel_map, current_count, current_word, word_rel_maps):

    if target_index == 0:
        current_word = tokens[target_index]
        current_rel_map = R_i_i
        current_count = 1
    else:
        if tokens[target_index] in separators_list:
            # Store the current word's relevancy map before starting a new word
            word_rel_maps[current_word] = current_rel_map / current_count if current_count > 0 else current_rel_map
            current_word = tokens[target_index]  # Start a new word with the separator
            current_rel_map = R_i_i  # Reset relevancy map for new word
            current_count = 1
        elif not tokens[target_index].startswith('▁'):
            # Continue adding to the current word
            current_word += tokens[target_index]

            # If current_rel_map is smaller, pad it with zeros
            if current_rel_map.shape[0] < R_i_i.shape[0]:
                padding = (0, R_i_i.shape[1] - current_rel_map.shape[1], 0, R_i_i.shape[0] - current_rel_map.shape[0])
                current_rel_map = F.pad(current_rel_map, padding, "constant", 0)
            
            current_rel_map += R_i_i
            current_count += 1
        else:
            # Store previous word's relevancy before starting a new word
            word_rel_maps[current_word] = current_rel_map / current_count if current_count > 0 else current_rel_map
            current_word = tokens[target_index]  # New word starts
            current_rel_map = R_i_i
            current_count = 1
    
    return word_rel_maps, current_rel_map, current_count, current_word


def construct_relevancy_map(tokenizer, model, input_ids, tokens, outputs, output_ids, apply_normalization=True):
    enc_attn_weights = model.enc_attn_weights

    device = outputs.attentions[-1][0][0].device
    rel_maps = []
    num_generated_tokens = len(outputs.attentions)
    num_self_att_layers = len(outputs.attentions[0])
    # if len(enc_attn_weights) == 2 * num_generated_tokens * num_self_att_layers:
    # # Assume that the second half is the desired set
    #     enc_attn_weights = enc_attn_weights[num_self_att_layers:]

    assert num_generated_tokens == len(outputs.scores)
    assert num_generated_tokens*num_self_att_layers == len(enc_attn_weights), f'{num_generated_tokens}x{num_self_att_layers} != {len(enc_attn_weights)}'

    enc_attn_weights = [enc_attn_weights[i*num_self_att_layers : (i+1)*num_self_att_layers] for i in range(num_generated_tokens)]
    assert len(tokens) == len(outputs.scores), f'Length of tokens {len(tokens)} is not equal to the length of outputs.scores {len(outputs.scores)}\ntokens: {tokens}'
    clean_tokens = []
    word_rel_maps_llama = {}
    word_counts = {}

    privious_cam = []

    current_rel_map = None
    current_word = None

    current_count = 0
    rel_maps_dict = {}
    for target_index in range(len(outputs.scores)): #the last token is </s>
        clean_tokens.append(tokens[target_index])
        token_logits = outputs.scores[target_index]
        token_id = torch.tensor(output_ids[target_index]).to(device)
        if token_id != output_ids[target_index]:
            logger.info(f'The token_id_max_score is not the same as the output_id')
        assert token_id == output_ids[target_index], "The token_id_max_score is not the same as the output_id"
        token_id_one_hot = torch.nn.functional.one_hot(token_id, num_classes=token_logits.size(-1)).float()
        token_id_one_hot = token_id_one_hot.view(1, -1)
        token_id_one_hot.requires_grad_(True)
        model.zero_grad()
        token_logits.backward(gradient=token_id_one_hot, retain_graph=True)

        R_i_i_init = torch.eye(enc_attn_weights[target_index][0].shape[-1], enc_attn_weights[target_index][0].shape[-1]).to(token_logits.device).float()
        # compute relevancy map accourding to rule #6
        R_i_i, privious_cam = handle_self_attention_image(R_i_i_init, enc_attn_weights[target_index], privious_cam)

        if apply_normalization:
            R_i_i = handle_residual(R_i_i)
        else:
            R_i_i = R_i_i - torch.eye(enc_attn_weights[target_index][0].shape[-1], enc_attn_weights[target_index][0].shape[-1]).to(token_logits.device).float()
        rel_maps.append(R_i_i)
        if tokens[target_index] in rel_maps_dict.keys():
            tokens[target_index] = tokens[target_index] + '_'
        rel_maps_dict[tokens[target_index]] = R_i_i
        # If the token is a part of the current word, add its relevancy map to the current word's relevancy map
        word_rel_maps_llama, current_rel_map, current_count, current_word = compute_word_rel_map(
            tokens, target_index, R_i_i, SEPARATORS_LIST, 
            current_rel_map, current_count, current_word, word_rel_maps_llama)
    # Store the last word's relevancy map
    word_rel_maps_llama[current_word] = current_rel_map / current_count
    word_rel_maps = {
        "llama": word_rel_maps_llama,
        "llama_token":rel_maps_dict,
    }

    return word_rel_maps




def avg_heads(cam, grad):

    cam = cam.reshape(-1, cam.shape[-2], cam.shape[-1])
    grad = grad.reshape(-1, grad.shape[-2], grad.shape[-1])

    cam = grad * cam
    cam = cam.clamp(min=0).mean(dim=0)
    return cam

# rule 6 from paper
def handle_self_attention_image(R_i_i, enc_attn_weights, privious_cam=[]):
    if privious_cam:
        device = privious_cam[-1].device
    else:
        device = None
    for i, blk in enumerate(enc_attn_weights):
        if blk is None:
            logger.warning(f"Attention weight is None at layer {i}.")
            continue
        if blk.grad is None:
            logger.warning(f"Attention  gradient is None at layer {i}.")
            continue
        grad = blk.grad.float().detach()
        cam = blk.float().detach()  # the attention of one layer
        if device is None:
            device = cam.device
        cam = avg_heads(cam.to(device), grad.to(device))
        if len(privious_cam) != 0 and cam.shape[0] == 1:
            len_seq, all_len_seq = privious_cam[i].shape
            assert len_seq == all_len_seq, "The privious CAMs are not square"
            new_column = torch.zeros(len_seq, 1).to(cam.device)
            privious_cam[i] = torch.cat((privious_cam[i], new_column), dim=1)
            privious_cam[i] = torch.cat((privious_cam[i], cam), dim=0)
            cam = privious_cam[i]
        elif cam.shape[0] != 1:
            privious_cam.append(cam)
        assert cam.shape == R_i_i.shape, "The attention weights and the relevancy map are not the same size"
        R_i_i += torch.matmul(cam, R_i_i)
        del grad, cam
    return R_i_i, privious_cam


def handle_residual(orig_self_attention):

    self_attention = orig_self_attention.clone()
    diag_idx = range(self_attention.shape[-1])
    self_attention -= torch.eye(self_attention.shape[-1]).to(self_attention.device)
    assert self_attention[diag_idx, diag_idx].min() >= 0
    sum_rows = self_attention.sum(dim=-1, keepdim=True)
    sum_rows[sum_rows == 0] = 1 # replace all elements equal to zero by 1
    self_attention = self_attention / sum_rows# this has nan elements ue to divoding by zero
    self_attention += torch.eye(self_attention.shape[-1]).to(self_attention.device)
    return self_attention
