import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
import numpy as np
import os
from transformers import BitsAndBytesConfig
from transformers import AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import logging
from utils import *
import re
from transformers import T5EncoderModel
from llm_wrappers import *
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from FlagEmbedding import FlagModel
import pandas as pd
from sklearn.cluster import KMeans

def average_pool(last_hidden_states, attention_mask):
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]


class BERTClassifier(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.model_zoo = ['all-mpnet-base-v2']
        self.bert_model_name = args.bert

        # Load encoder & tokenizer
        if self.bert_model_name in self.model_zoo:
            self.bert = AutoModel.from_pretrained('sentence-transformers/' + self.bert_model_name)
            self.tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/' + self.bert_model_name)
            for param in self.bert.parameters():
                param.requires_grad = False
            # for param in self.bert.encoder.layer[-1].parameters():
            #     param.requires_grad = False
        elif self.bert_model_name in ['sentence-t5-base']:
            self.bert = T5EncoderModel.from_pretrained('sentence-transformers/' + self.bert_model_name)
            self.tokenizer = AutoTokenizer.from_pretrained('sentence-transformers/' + self.bert_model_name)
            for param in self.bert.parameters():
                param.requires_grad = False
        elif self.bert_model_name == 'Llama-3.2-3B':
            llama = LLM(model_name="meta-llama/Llama-3.2-3B", load_in_4bit=False, verbose=True, hook=False)
            self.bert = llama.model
            self.tokenizer = llama.tokenizer
            for param in self.bert.parameters():
                param.requires_grad = False
        elif self.bert_model_name == 'bge-m3':
            self.bert = SentenceTransformer('BAAI/bge-m3')
            self.tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-m3')
        elif self.bert_model_name == 'bge-small-en-v1.5':
            self.bert = SentenceTransformer('BAAI/bge-small-en-v1.5')
            self.tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-small-en-v1.5')
        elif self.bert_model_name == 'bge-large-en-v1.5':
            self.bert = AutoModel.from_pretrained('BAAI/bge-large-en-v1.5')
            self.tokenizer = AutoTokenizer.from_pretrained('BAAI/bge-large-en-v1.5')

        elif self.bert_model_name == 'gte-large':
            self.bert = AutoModel.from_pretrained('thenlper/gte-large')
            self.tokenizer = AutoTokenizer.from_pretrained('thenlper/gte-large')
        elif self.bert_model_name == 'multilingual-e5-large':
            self.tokenizer = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-large')
            self.bert = AutoModel.from_pretrained('intfloat/multilingual-e5-large').to(device)
        elif self.bert_model_name == 'jina-embeddings-v2-base-en':
            self.tokenizer = AutoTokenizer.from_pretrained('jinaai/jina-embeddings-v2-base-en')
            self.bert = AutoModel.from_pretrained('jinaai/jina-embeddings-v2-base-en').to(device)
        # Model specs
        # print(self.bert)
        for param in self.bert.parameters():
            param.requires_grad = False
        self.args = args

        self.P = args.prototype_num
        self.max_length = args.max_length
        self.loss_type = args.loss_type

        # 1) Load fixed prototype centers *before* anything else
        spec_folder = os.path.join(args.dataset_folder, args.dataset, args.bert)
        centers = np.load(os.path.join(
            spec_folder,
            f"{args.dataset}_cluster_{self.P}_centers.npy"
        ))

        self.training = None
        self.hidden_dim    = centers.shape[1]

        # 2) Now load your sentence‐pool CSV using the correct names
        csv_path = os.path.join(
            self.args.dataset_folder,
            self.args.dataset,
            self.bert_model_name,                              # not args.bert_model_name
            f"{self.args.dataset}_cluster_{self.P}_to_sub_sentence.csv"
        )
        self.sentence_pool = pd.read_csv(csv_path, header=None).values


        # Load fixed prototype centers
        spec_folder = os.path.join(args.dataset_folder, args.dataset, args.bert)

        centers = np.load(os.path.join(spec_folder,
                            f"{args.dataset}_cluster_{self.P}_centers.npy"))
        self.prototype_vectors = nn.Parameter(
            torch.tensor(centers, dtype=torch.float32), requires_grad=False
        )
        self.curr_centers = None
        # 3) Finally build the (P, M, D) tensor
        self.prototype_sentence_emb = self.get_proto_sentence_emb()
        # ensure it lives on the same device as our prototypes
        # self.sentence_pool = pd.read_csv(os.path.join(self.model_spec_folder, str(args.data_set)+"_cluster_"+str(self.num_prototypes)+"_to_sub_sentence.csv"), index_col=0, header=None).to_numpy()
        self.prototype_sentence_emb = self.prototype_sentence_emb.to(self.prototype_vectors.device)

        self.hidden_dim = self.prototype_vectors.shape[1]
        # Classification head & normalization
        D = self.hidden_dim

        self.self_attn = nn.MultiheadAttention(
            embed_dim=D,
            num_heads=1,
            batch_first=True
        )
        self.fc = nn.Linear(self.P, args.num_classes)


    def attn_pool(self, token_embs, token_mask, token_scores):
        # token_embs: (1, S, D)
        B, S, D = token_embs.shape
        # mask: True for padding
        key_padding = ~token_mask.bool()
        # target distribution
        target = token_scores / (token_scores.sum(-1, keepdim=True) + 1e-9)
        # additive bias
        bias = token_scores.clamp(min=1e-9).log().squeeze(0) 
        attn_mask = bias.unsqueeze(0).expand(S, -1)

        # self-attention
        context, attn_weights = self.self_attn(
            query=token_embs,
            key=token_embs,
            value=token_embs,
            key_padding_mask=key_padding,
            attn_mask=attn_mask
        )  # context: (1,S,D); attn_weights: (1, num_heads, S, S)
        # logging.info(f"attn_weights: {attn_weights.shape}")

        attn_map = attn_weights        # (1, S, S)
        
        importance_map = attn_map.sum(dim=1, keepdim=True)  # (1,1,S)
        importance = importance_map.squeeze(1)     # (1,S)

        # pool by importance
        alpha = torch.softmax(importance, dim=-1) + target       # (1,S)
        # logging.info(f"alpha: {alpha.shape}")
        pooled = (alpha.unsqueeze(-1) * token_embs).sum(1)   # (1,D)

        return pooled, alpha, None


    def cluster(self, train_dataloader):
        hidden_representation_sub_sentences = None
        if self.bert_model_name in self.model_zoo:
            bert = SentenceTransformer('sentence-transformers/' + self.bert_model_name)
            bert.eval()

        elif self.bert_model_name == "Llama-3.2-3B":
            # Integrate our custom LLMWithEmbeddings model here.
            bert = LLMWithEmbeddings(model_name="meta-llama/Llama-3.2-3B", load_in_4bit=True, verbose=True)
        elif self.bert_model_name == "bge-large-en":
            bert = SentenceTransformer('BAAI/bge-large-en')
        elif self.bert_model_name == "bge-m3":
            bert = SentenceTransformer('BAAI/bge-m3')
        elif self.bert_model_name == "multilingual-e5-large":
            tokenizer = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-large')
            bert = AutoModel.from_pretrained('intfloat/multilingual-e5-large').to(device)
        elif self.bert_model_name == "gte-large":
            bert = SentenceTransformer('thenlper/gte-large')
        elif self.bert_model_name == "jina-embeddings-v2-base-en":
            bert = AutoModel.from_pretrained('jinaai/jina-embeddings-v2-base-en', trust_remote_code=True)
        for i, batch in enumerate(train_dataloader):
            if self.bert_model_name in self.model_zoo:
                Z = bert.encode(batch["review_texts"], normalize_embeddings=True, convert_to_tensor=True)
            elif self.bert_model_name == "USE":
                embeddings = bert(batch["review_texts"])  # Get embeddings from USE
                Z = torch.tensor(np.array(embeddings), dtype=torch.float32)
            elif self.bert_model_name == "Llama-3.2-3B":
                with torch.no_grad():
                    # Extract the combined embedding for each text in the batch using our custom LLM.
                    texts = batch["review_texts"]
                    batch_embeddings = []
                    # For each text, extract the combined embedding.
                    for text in texts:
                        emb = bert.extract_combined_embedding(text, layer_indices=[-2], pooling='mean', combine_method='average')
                        batch_embeddings.append(emb.unsqueeze(0))
                    Z = torch.cat(batch_embeddings, dim=0)
                    Z = F.normalize(Z, p=2, dim=1)
            elif self.bert_model_name in [ "bge-large-en", "bge-m3"]:
                with torch.no_grad():
                    instruction = "Given a web search query, retrieve relevant passages that answer the query:"
                    Z = torch.tensor(bert.encode([instruction + q for q in batch["review_texts"]] , normalize_embeddings=True), dtype=torch.float32)
            elif self.bert_model_name == "gte-large":
                    Z = bert.encode(batch["review_texts"], normalize_embeddings=True, convert_to_tensor=True)
            elif self.bert_model_name == "multilingual-e5-large":
                with torch.no_grad():
                    inputs = tokenizer(batch["review_texts"], padding=True, truncation=True, return_tensors="pt").to(device)
                    outputs = bert(**inputs)
                    Z = average_pool(outputs.last_hidden_state, inputs['attention_mask'])
                    Z = F.normalize(Z, p=2, dim=1)
            elif self.bert_model_name == "jina-embeddings-v2-base-en":
                with torch.no_grad():
                    Z = bert.encode(batch["review_texts"], convert_to_tensor=True)
                    Z = F.normalize(Z, p=2, dim=1)
            if hidden_representation_sub_sentences is None:
                hidden_representation_sub_sentences = Z.detach().cpu().numpy()
            else:
                hidden_representation_sub_sentences = np.concatenate(
                    (hidden_representation_sub_sentences, Z.detach().cpu().numpy()), axis=0)
        kmeans = KMeans(n_clusters=self.P, random_state=41, n_init="auto", max_iter=400).fit(hidden_representation_sub_sentences)
        return kmeans.cluster_centers_
    def mean_pooling(
        self,
        token_embs: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).float()
        return torch.sum(token_embs * mask, dim=1) / torch.clamp(mask.sum(1), min=1e-9)

    def reweight_embeddings(
        self,
        review_texts,
        review_token_offsets,
        review_token_scores
    ):
        """
        Returns List[B] of List[(sentence_embedding: Tensor(1,D), sentence_importance: Tensor)]
        """
        if isinstance(review_token_offsets, (list, tuple)) and \
            review_token_offsets and \
            not isinstance(review_token_offsets[0], (list, tuple)):
            review_token_offsets = [review_token_offsets]
        # If scores is just a single list of floats, wrap it too.
        if isinstance(review_token_scores, (list, tuple)) and \
            review_token_scores and \
            not isinstance(review_token_scores[0], (list, tuple)):
            review_token_scores = [review_token_scores]
        # ───────────────────────────────────────────────────────────────────────────

        device = self.prototype_vectors.device
        # Tokenize batch once
        encoded = self.tokenizer(
            review_texts,
            return_tensors='pt',
            return_offsets_mapping=True,
            return_special_tokens_mask=True,
            truncation=True,
            padding='max_length',
            max_length=self.max_length
        ).to(device)
        input_ids = encoded['input_ids'].to(device)
        attention_mask = encoded['attention_mask'].to(device)
        offsets = encoded['offset_mapping']                         # (B, seq_len, 2)
        special_mask = encoded['special_tokens_mask'].to(device)    # (B, seq_len)

        # Get token embeddings
        if self.bert_model_name in ['bge-small-en-v1.5', 'bge-m3']:
            out = self.bert(encoded)
            token_embs = out.token_embeddings                      # (B, seq_len, D)
        elif self.bert_model_name in ['bge-large-en-v1.5', 'bge-small-en-v1.5', 'jina-embeddings-v2-base-en']:
            model_output = self.bert(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            # last_hidden_state is size (B, seq_len, D); hidden_states[-1] if you prefer
            token_embs = model_output.last_hidden_state
        elif self.bert_model_name in ['sentence-t5-base']:
            out = self.bert(input_ids, attention_mask=attention_mask)
            token_embs = out.last_hidden_state                     # (B, seq_len, D)
        elif self.bert_model_name in ['multilingual-e5-large']:
            out = self.bert(input_ids, attention_mask=attention_mask)
            token_embs = out.last_hidden_state                     # (B, seq_len, D)
        else:
            mo = self.bert(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            token_embs = mo.hidden_states[-1]                      # (B, seq_len, D)

        batch_sent_embs = []
        B, seq_len, D = token_embs.size()
        for i in range(B):
            text = review_texts[i]

            # Align review token offsets/scores
            r_offs = torch.tensor(review_token_offsets[i], dtype=torch.long)
            r_offs = r_offs - r_offs[0,0]
            info  = list(zip(r_offs.tolist(), torch.tensor(review_token_scores[i], dtype=torch.float32)))

            bert_offs = offsets[i].tolist()
            special   = special_mask[i].unsqueeze(0)
            emb       = token_embs[i].unsqueeze(0)                  # (1, seq_len, D)

            # Sentence split
            sents = extract_sentences(text)
            bounds, pos0 = [], 0
            for s in sents:
                j = text.find(s, pos0)
                if j < 0: j = pos0
                bounds.append((j, j + len(s)))
                pos0 = j + len(s)

            sent_list = []
            for (s_start, s_end), s in zip(bounds, sents):
                # Sentence importance
                idxs = [k for k,((a,b),sc) in enumerate(info) if max(a,s_start)<min(b,s_end)]
                scores = [info[k][1] for k in idxs]
                imp = torch.tensor(sum(scores)/len(scores), dtype=torch.float32) if scores else torch.tensor(0.0)

                # BERT token indices
                bert_idxs = [j for j,(a,b) in enumerate(bert_offs)
                            if not (a==0 and b==0) and a<s_end and b>s_start]
                if not bert_idxs:
                    sent_emb = torch.zeros((1, D), device=device)
                else:
                    # Build masks & align scores
                    mask = torch.zeros((1, seq_len), dtype=torch.bool, device=device)
                    for j in bert_idxs: mask[0,j] = True
                    combined = mask | special.bool()

                    bert_scores = torch.zeros((1, seq_len), device=device)
                    for j in bert_idxs:
                        a0,a1 = bert_offs[j]
                        ov = [sc for ((a,b),sc) in info if max(a,a0)<min(b,a1)]
                        bert_scores[0,j] = sum(ov)/len(ov) if ov else 0.0

                    sent_emb, alpha, _ = self.attn_pool(emb, combined, bert_scores)
                    # logging.info(f"alpha: {alpha.shape}")
                    # logging.info(bert_scores.shape)
                    # loss_imp_batch[i] += loss_imp
                sent_list.append((sent_emb, bert_scores.unsqueeze(0).to(device)))
            batch_sent_embs.append(sent_list)

        return batch_sent_embs, None

    @torch.no_grad()
    def get_proto_sentence_emb(self):
        """
        Build a (P, M, D) tensor of prototype‑cluster sentence embeddings.
        Ensures every input to the tokenizer is a Python str.
        """
        device = self.prototype_vectors.device
        P, M = self.sentence_pool.shape

        # 1) Flatten and cast every entry to str (replace NaNs or non‑strings with "")
        flat = self.sentence_pool.reshape(-1)
        flat_sents = []
        for s in flat:
            if isinstance(s, str):
                flat_sents.append(s)
            elif pd.isna(s):
                flat_sents.append("")         # empty fallback
            else:
                flat_sents.append(str(s))

        # 2) Tokenize the entire list
        encoded = self.tokenizer(
            flat_sents,
            return_tensors='pt',
            padding='longest',
            truncation=True,
            max_length=self.max_length
        ).to(device)

        # 3) Encode to last hidden state
        out = self.bert(
            encoded['input_ids'],
            attention_mask=encoded['attention_mask'],
            output_hidden_states=True
        )
        token_embs = getattr(out, 'last_hidden_state', out.hidden_states[-1])  # (P*M, L, D)

        # 4) Mean‑pool over tokens
        sent_embs = self.mean_pooling(token_embs, encoded['attention_mask'])   # (P*M, D)

        # 5) Reshape back to (P, M, D)
        return sent_embs.view(P, M, self.hidden_dim)




    def pad_sentence_embeddings(self, reweighted):
        B = len(reweighted)
        T_max = max(len(s) for s in reweighted)
        D = reweighted[0][0][0].size(-1)
        device = self.prototype_vectors.device
        sent_embs = torch.zeros(B, T_max, D, device=device)
        sent_imps = torch.zeros(B, T_max,    device=device)
        mask      = torch.zeros(B, T_max, dtype=torch.bool, device=device)

        for i, sents in enumerate(reweighted):
            for j, (emb, imp) in enumerate(sents):
                # logging.info(f"imp: {imp.sum()}")
                sent_embs[i,j] = emb.squeeze(0)
                sent_imps[i,j] = imp.sum()
                # logging.info(f"sent_imps[i]: {imp.sum()}")
                mask[i,j]      = True
            # logging.info(f"sent_imps[i]: {sent_imps[i].sum()}")

        return sent_embs.to(device), sent_imps, mask

    def forward(self, texts, offsets, scores, labels=None, sent_mask=None):

            batch_sents, _    = self.reweight_embeddings(texts, offsets, scores)
            sent_embs, sent_imps, mask = self.pad_sentence_embeddings(batch_sents)
            # logging.info(f"sent_imps: {sent_imps.shape}")
            B,T,D = sent_embs.shape

            imp = sharpen_scores_tensor(sent_imps.unsqueeze(-1),
                                        self.args.sharpen_gamma).squeeze(-1)
            if sent_mask is not None:
                # mask: padding; sent_mask: your occlusion (broadcast to batch)
                combined_mask = mask.float() * sent_mask.unsqueeze(0)
                imp = imp * combined_mask
            else:
                imp = imp * mask.float()
            flat = sent_embs.view(-1,D)
            flat = F.normalize(flat, p=2, dim=-1)
            sent_embs = flat.view(B,T,D)
            seeds = self.prototype_vectors.unsqueeze(0).expand(B, -1, -1)  # (B, P, D)
            aligned = F.normalize(seeds,p=2,dim=-1).view(B,self.P,D)

            sims_loc = sent_embs @ aligned.transpose(1,2)  # (B, T, P)

            weighted = sims_loc * imp.unsqueeze(-1)
            agg_sim  = weighted.sum(1) / (imp.sum(1, keepdim=True) + 1e-9)  # (B,P)
            logits   = self.fc(agg_sim)
            probs    = F.softmax(logits, dim=-1)
            if labels is not None:
                if sent_mask is None:
                    labels     = labels.to(device)
                    loss_ce    = F.cross_entropy(logits, labels)
                    normalized_prototypes = F.normalize(self.prototype_vectors, p=2, dim=-1)
                    proto_sims = torch.matmul(normalized_prototypes, normalized_prototypes.t())
                    mask_reg = 1 - torch.eye(proto_sims.shape[0], device=proto_sims.device)
                    loss_diversity = (proto_sims * mask_reg).abs().mean()
                    closest_sims, _ = sims_soft.view(-1, self.prototype_vectors.shape[0]).max(dim=0)
                    loss_proto = -closest_sims.mean()
                    loss = loss_ce + self.args.lambda1 * loss_proto + self.args.lambda2 * loss_diversity
                    return logits, loss
            return logits


    
    
class PositiveLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight_param = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.bias = None

    def forward(self, x):
        weight = torch.exp(self.weight_param)  # Ensures weights are > 0
        return F.linear(x, weight, self.bias)
