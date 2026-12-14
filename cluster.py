import os
import re
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import pickle
import joblib
import matplotlib.pyplot as plt
import tensorflow_hub as hub
from torch.utils.data import DataLoader
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from utils import process, check_and_create_folder, TextClassificationDataset_
from transformers import AutoTokenizer, AutoModel
# List of available BERT models for the non-llama branches.
bert_zoo = ['all-mpnet-base-v2', 'all-distilroberta-v1', 'all-MiniLM-L12-v2', 'all-MiniLM-L6-v2', 'sentence-t5-base']


from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
def average_pool(last_hidden_states,
                 attention_mask):
    last_hidden = last_hidden_states.masked_fill(~attention_mask[..., None].bool(), 0.0)
    return last_hidden.sum(dim=1) / attention_mask.sum(dim=1)[..., None]

def get_quantile(texts):
    len_text = []
    len_sub_sent = []
    
    for index, text in enumerate(texts):
        len_text.append(len(text.split()))
    q25 = np.quantile(np.array(len_text), 0.20)
    q75 = np.quantile(np.array(len_text), 0.80)
    for index, text in enumerate(texts):
        if q25 <= len(text.split()) and q75 >= len(text.split()):
            sub_sent = split_into_sentences(text)
            for i in sub_sent:
                len_sub_sent.append(len(i.split()))
    q25_sub = np.quantile(np.array(len_sub_sent), 0.20)
    q75_sub = np.quantile(np.array(len_sub_sent), 0.80)
    return q25 , q75, q25_sub, q75_sub

class LLM:
    """LLM wrapper class for Llama models with attention hooks."""
    def __init__(self, model_name="meta-llama/Llama-3.2-3B", load_in_4bit=True, device_map="auto",
                 max_new_tokens=1, temperature=0, repetition_penalty=1.2, top_p=0.9, top_k=50,
                 do_sample=False, cache_dir='./cache/', verbose=False):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.top_p = top_p
        self.top_k = top_k
        self.do_sample = do_sample
        self.verbose = verbose

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=load_in_4bit,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            cache_dir=cache_dir,
            quantization_config=bnb_config,
            trust_remote_code=True,
            attn_implementation="eager",
        )

        self.model.config.output_attentions = True
        if self.model.config.pad_token_id is None:
            self.model.config.pad_token_id = self.model.config.eos_token_id
        self.model.enc_attn_weights = []
        self.attention_maps = {}
        # self._register_attention_hooks()

        if self.verbose:
            print(f"Model '{self.model_name}' loaded successfully.")



        # for name, module in self.model.named_modules():
        #     if name.startswith("model.layers") and name.endswith("self_attn"):
        #         module.register_forward_hook(attention_hook(name))

    def get_output(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_ids = inputs["input_ids"]
        self.model.enc_attn_weights.clear()
        outputs = self.model.generate(
            input_ids=input_ids,
            do_sample=self.do_sample,
            temperature=self.temperature,
            top_p=self.top_p,
            max_new_tokens=self.max_new_tokens,
            repetition_penalty=self.repetition_penalty,
            top_k=self.top_k,
            output_attentions=True,
            output_scores=True,
            return_dict_in_generate=True,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=[self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|eot_id|>")],
            return_legacy_cache=True
        )
        return outputs
def instance_process(text):
    text = process__(text)
    if "<stop>" in text: text = text.replace("<stop>", " ")
    return text

def process__(text): 
    alphabets= "([A-Za-z])"
    # prefixes = "(Mr|St|Mrs|Ms|Dr)[.]"
    suffixes = "(Inc|Ltd|Jr|Sr|Co)"
    starters = "(Mr|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|He\s|She\s|It\s|They\s|Their\s|Our\s|We\s|But\s|However\s|That\s|This\s|Wherever)"
    acronyms = "([A-Z][.][A-Z][.](?:[A-Z][.])?)"
    websites = "[.](com|net|org|io|gov|edu|me)"
    digits = "([0-9])"
    multiple_dots = r'\.{2,}'
    prefixes = "(Mr|St|Mrs|Ms|Dr|Prof|Capt|Cpt|Lt|Mt)[.]"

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
    if ".”" in text: text = text.replace(".”","”.")
    # if "\"" in text: text = text.replace(".\"","\".")
    if "!" in text: text = text.replace("!\"","\"!")
    if "?" in text: text = text.replace("?\"","\"?")
    if "e.g." in text: text = text.replace("e.g.","e<prd>g<prd>") 
    if "i.e." in text: text = text.replace("i.e.","i<prd>e<prd>")
    if "..." in text: text = text.replace("...","<prd><prd><prd>")
    if "<br>" in text: text = text.replace("<br>", "")
    if "<br />" in text: text = text.replace("<br />", "")
    if "(" in text: text = text.replace("(", "")
    if ")" in text: text = text.replace(")", "")
    if "\"\"" in text: text = text.replace("\"\"", "")
    if "\"\'" in text: text = text.replace("\"\'", "")
    if "\"" in text: text = text.replace("\"", "")
    if "/" in text: text = text.replace("/", "")
    text = text.replace(".",".<stop>")
    text = text.replace("?","?<stop>")
    text = text.replace("!","!<stop>")
    text = text.replace("<prd>",".")
    return text


def calculate_WSS(points, kmax):
    sse = []
    for k in range(1, kmax+1):
        kmeans = KMeans(n_clusters = k).fit(points)
        centroids = kmeans.cluster_centers_
        pred_clusters = kmeans.predict(points)
        curr_sse = 0
        # calculate square of Euclidean distance of each point from its cluster center and add to current WSS
        for i in range(len(points)):
            curr_center = centroids[pred_clusters[i]]
            curr_sse += (points[i, 0] - curr_center[0]) ** 2 + (points[i, 1] - curr_center[1]) ** 2

        sse.append(curr_sse)
    return sse


def split_into_sentences(text):
    text = process__(text)
    sentences = text.split("<stop>")
    sentences = [s.strip() for s in sentences]
    if sentences and not sentences[-1]: sentences = sentences[:-1]
    return sentences

class LLMWithEmbeddings(LLM):
    def get_hidden_states(self, text):
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)
        return outputs.hidden_states

    def extract_embedding(self, text, layer_index=-1, pooling='mean'):
        hidden_states = self.get_hidden_states(text)
        layer_state = hidden_states[layer_index]
        if pooling == 'mean':
            embedding = layer_state.mean(dim=1)
        elif pooling == 'max':
            embedding, _ = layer_state.max(dim=1)
        else:
            raise ValueError("Pooling strategy not supported. Use 'mean' or 'max'.")
        return embedding.squeeze()
    
    def extract_combined_embedding(self, text, layer_indices, pooling='mean', combine_method='average'):
        hidden_states = self.get_hidden_states(text)
        embeddings = []
        for li in layer_indices:
            layer_state = hidden_states[li]
            if pooling == 'mean':
                emb = layer_state.mean(dim=1)
            elif pooling == 'max':
                emb, _ = layer_state.max(dim=1)
            else:
                raise ValueError("Pooling strategy not supported. Use 'mean' or 'max'.")
            embeddings.append(emb)
        
        if combine_method == 'average':
            combined = torch.stack(embeddings, dim=0).mean(dim=0)
        elif combine_method == 'concatenate':
            combined = torch.cat(embeddings, dim=-1)
        elif combine_method == 'weighted_sum':
            weights = torch.ones(len(embeddings), device=embeddings[0].device) / len(embeddings)
            combined = torch.stack(embeddings, dim=0)
            combined = (combined * weights.view(-1, 1)).sum(dim=0)
        else:
            raise ValueError("Combine method not supported. Use 'average', 'concatenate', or 'weighted_sum'.")
        
        return combined.squeeze()

# -------------------------
# Modified get_sub_sentence_embeddings using LLMWithEmbeddings for "llama"
# -------------------------
def get_sub_sentence_embeddings(dataset_name, base_folder, bert_name, emb_file_name, sub_sentences):
    dataset_folder = os.path.join(base_folder, dataset_name)
    model_spec_folder = os.path.join(dataset_folder, bert_model_name)
    check_and_create_folder(base_folder)
    check_and_create_folder(dataset_folder)
    check_and_create_folder(model_spec_folder)
    emb_path = os.path.join(model_spec_folder, emb_file_name)
    
    if not os.path.exists(emb_path):
        train_dataset = TextClassificationDataset_(sub_sentences)
        train_dataloader = DataLoader(train_dataset, batch_size=64, shuffle=False)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        hidden_representation_sub_sentences = None

        if bert_name in bert_zoo:
            bert = SentenceTransformer('sentence-transformers/' + bert_name)
            bert.eval()
        elif bert_name == "USE":
            bert = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
        elif bert_name == "Llama-3.2-3B":
            # Integrate our custom LLMWithEmbeddings model here.
            bert = LLMWithEmbeddings(model_name="meta-llama/Llama-3.2-3B", load_in_4bit=True, verbose=True)
        elif bert_name == "bge-large-en-v1.5":
            bert = SentenceTransformer('BAAI/bge-large-en-v1.5')
        elif bert_name == "bge-m3":
            bert = SentenceTransformer('BAAI/bge-m3')
        elif bert_name == "multilingual-e5-large":
            tokenizer = AutoTokenizer.from_pretrained('intfloat/multilingual-e5-large')
            bert = AutoModel.from_pretrained('intfloat/multilingual-e5-large').to(device)
        elif bert_name == "gte-large":
            bert = SentenceTransformer('thenlper/gte-large')
        elif bert_name == "jina-embeddings-v2-base-en":
            bert = AutoModel.from_pretrained('jinaai/jina-embeddings-v2-base-en', trust_remote_code=True)
        # Process the dataset in batches.
        for i, batch in enumerate(train_dataloader):
            if bert_name in bert_zoo:
                Z = bert.encode(batch["original_text"], normalize_embeddings=True, convert_to_tensor=True)
            elif bert_name == "USE":
                embeddings = bert(batch["original_text"])  # Get embeddings from USE
                Z = torch.tensor(np.array(embeddings), dtype=torch.float32)
            elif bert_name == "Llama-3.2-3B":
                with torch.no_grad():
                    # Extract the combined embedding for each text in the batch using our custom LLM.
                    texts = batch["original_text"]
                    batch_embeddings = []
                    # For each text, extract the combined embedding.
                    for text in texts:
                        emb = bert.extract_combined_embedding(text, layer_indices=[-2], pooling='mean', combine_method='average')
                        batch_embeddings.append(emb.unsqueeze(0))
                    Z = torch.cat(batch_embeddings, dim=0)
                    Z = F.normalize(Z, p=2, dim=1)
            elif bert_name in [ "bge-large-en-v1.5", "bge-m3"]:
                with torch.no_grad():
                    instruction = "Given a web search query, retrieve relevant passages that answer the query:"
                    Z = torch.tensor(bert.encode([instruction + q for q in batch["original_text"]] , normalize_embeddings=True), dtype=torch.float32)
            elif bert_name == "gte-large":
                    Z = bert.encode(batch["original_text"], normalize_embeddings=True, convert_to_tensor=True)
            elif bert_name == "multilingual-e5-large":
                with torch.no_grad():
                    inputs = tokenizer(batch["original_text"], padding=True, truncation=True, return_tensors="pt").to(device)
                    outputs = bert(**inputs)
                    Z = average_pool(outputs.last_hidden_state, inputs['attention_mask'])
                    Z = F.normalize(Z, p=2, dim=1)
            elif bert_name == "jina-embeddings-v2-base-en":
                with torch.no_grad():
                    Z = bert.encode(batch["original_text"], convert_to_tensor=True)
                    Z = F.normalize(Z, p=2, dim=1)
            if hidden_representation_sub_sentences is None:
                hidden_representation_sub_sentences = Z.detach().cpu().numpy()
            else:
                hidden_representation_sub_sentences = np.concatenate(
                    (hidden_representation_sub_sentences, Z.detach().cpu().numpy()), axis=0)
        np.save(emb_path, hidden_representation_sub_sentences)
    else:
        hidden_representation_sub_sentences = np.load(emb_path)
    return hidden_representation_sub_sentences

# -------------------------
# Other functions (e.g. get_sub_sentences, clustering, etc.) remain unchanged.
# For example:
def get_sub_sentences(dataset_name, base_folder, sub_sentences_file_name):
    dataset_folder = os.path.join(base_folder, dataset_name)
    check_and_create_folder(dataset_folder)
    data_file = os.path.join(dataset_folder, "train.csv")
    df_texts = pd.read_csv(data_file)
    texts = df_texts['review'].tolist()
    sub_sentence_dic = []
    sub_sentences = []
    # (Using your get_quantile and split_into_sentences functions)
    q25, q75, q25_sub, q75_sub = get_quantile(texts)
    q25_sub = 5
    q75_sub = 20
    for index, text in enumerate(texts):
        if q25 <= len(text.split()) and q75 >= len(text.split()):
            sub_sent = split_into_sentences(text)
            for sub in sub_sent:
                if 15 <= len(sub.split()) and 30 >= len(sub.split()):
                    sub_sentences.append(sub)
                    sub_sentence_dic.append(instance_process(text))
    sub_sentences_np_array = np.asarray(sub_sentences)
    sub_sentence_dic_np = np.asarray(sub_sentence_dic)
    sub_sentences_df = pd.DataFrame(sub_sentences_np_array, columns=['review'])
    sub_sentences_df.to_csv(os.path.join(dataset_folder, sub_sentences_file_name), index=True)
    return sub_sentences, sub_sentences_np_array, sub_sentences_df, sub_sentence_dic_np

# (Other helper functions such as process__, split_into_sentences, get_quantile, etc. remain the same.)

# -------------------------
# Main Execution: Loop over datasets, extract embeddings, and perform clustering.


def clustering(nclusters, hidden_representation_sub_sentences, dataset_name, base_folder, bert_model_name):
    dataset_folder = os.path.join(base_folder, dataset_name)
    model_spec_folder = os.path.join(dataset_folder, bert_model_name)
    check_and_create_folder(base_folder)
    check_and_create_folder(dataset_folder)
    check_and_create_folder(model_spec_folder) 

    for ncluster in nclusters:
        file_template =  str(dataset_name)+'_cluster_' + str(ncluster)
        kmeans = KMeans(n_clusters=ncluster, random_state=41, n_init="auto", max_iter=400).fit(hidden_representation_sub_sentences)
        joblib.dump(kmeans, os.path.join(model_spec_folder, str(dataset_name)+"_kmeans_" + str(ncluster) + ".joblib"))
        np.save(os.path.join(model_spec_folder, file_template + '_label'), kmeans.labels_)
        np.save(os.path.join(model_spec_folder, file_template + '_centers'), kmeans.cluster_centers_)
        # cluster_2_sub_sentence = {}
        # corr_Instance_cluster_center = {}
        # prototype_Index = {}
        # centroids = kmeans.cluster_centers_
        # pred_clusters = kmeans.labels_
        # X_dist = kmeans.transform(hidden_representation_sub_sentences)**2
        # center_dists = np.array([X_dist[i][x] for i,x in enumerate(pred_clusters)])
        # Occurance_count = {}
        # Intance_concept = {}
        # P_include_instance = {}
        # for label in np.unique(kmeans.labels_):
        #     X_label_indices = np.where(pred_clusters==label)[0]
        #     min_label_idx = X_label_indices[np.argsort(center_dists[pred_clusters==label])[:10]]
        #     for  idx in list(sub_sentence_dic_np[min_label_idx]):
        #         if idx in Occurance_count.keys():
        #             Occurance_count[idx] += 1
        #             Intance_concept[idx].append(label)
        #         else:
        #             Occurance_count[idx] = 1
        #             Intance_concept[idx] = [label]
        #     cluster_2_sub_sentence[label] = list(sub_sentences_np_array[min_label_idx])
        #     corr_Instance_cluster_center[label] = list(sub_sentence_dic_np[min_label_idx])

        # for instance in Occurance_count.keys():
        #     if len(set(Intance_concept[instance])) >= 3:
        #         print(instance)
        #         included_p = set(Intance_concept[instance])
        #         for p in included_p:
        #             proto_sents = cluster_2_sub_sentence[p]
        #             for sent in proto_sents:
        #                 if sent in instance:
        #                     prototype_Index[sent] = p
        #                     P_include_instance[sent] = instance
        #                     print(p, sent)
        # sent_2_pNum_file = os.path.join(model_spec_folder, file_template + "_sent_2_pNum_file.pkl")
        # file_name =        os.path.join(model_spec_folder, file_template + "_pIncludedInstance_pSentence.pkl")      
        # with open(sent_2_pNum_file, 'wb') as file_:
        #     pickle.dump(prototype_Index, file_)             
        # with open(file_name, 'wb') as file:
        #     pickle.dump(P_include_instance, file)
        # cluster_2_sub_sentence_df = pd.DataFrame.from_dict(cluster_2_sub_sentence)
        # cluster_2_sub_sentence_df = cluster_2_sub_sentence_df.swapaxes("index", "columns")
        
        # corr_Instance_cluster_center_df =  pd.DataFrame.from_dict(corr_Instance_cluster_center)
        # corr_Instance_cluster_center_df = corr_Instance_cluster_center_df.swapaxes("index", "columns")
        
        # # cluster_2_sub_sentence_df.to_csv(os.path.join(model_spec_folder, file_template +  "_to_sub_sentence.csv"), index=True,header=False)
        # corr_Instance_cluster_center_df.to_csv(os.path.join(model_spec_folder, file_template +  "_corresponding_instance.csv"), index=True,header=False)



# -------------------------
if __name__ == '__main__':
    datasets = [  "DBPedia", "Consumer"]
    # Choose the model to use in the embedding extraction; for LLM integration, use "llama"
    # bert_model_name = 'sentence-t5-base'  # for non-llama models
    # For llama integration, you can simply set bert_name to "llama"
    bert_model_names = ["Llama-3.2-3B"]  # or any other model from the bert_zoo list
    
    base_folder = ''
    for dataset_name in datasets:
        for bert_model_name in bert_model_names:
            dataset_folder = os.path.join(base_folder, dataset_name)
            model_spec_folder = os.path.join(dataset_folder, bert_model_name)
            check_and_create_folder(base_folder)
            check_and_create_folder(dataset_folder)
            check_and_create_folder(model_spec_folder)
            sub_sentences, sub_sentences_np_array, sub_sentences_df, sub_sentence_dic_np = get_sub_sentences(
                dataset_name, base_folder, f"{dataset_name}_train_sub_sentences.csv")
            hidden_representation_sub_sentences = get_sub_sentence_embeddings(
                dataset_name, base_folder, bert_model_name, f"{dataset_name}_train_sub_sentences_Hidden_representation.npy", sub_sentences)
            nclusters = [10, 20, 40, 100]
            clustering(nclusters, hidden_representation_sub_sentences, dataset_name, base_folder, bert_model_name)
