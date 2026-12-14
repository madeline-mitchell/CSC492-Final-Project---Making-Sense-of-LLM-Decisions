# Making Sense of LLM Decisions: A Prototype-based Framework for Explainable Classification

> **🏆 AAAI 2026 | Oral Presentation**  
> Our paper "[Making Sense of LLM Decisions: A Prototype-based Framework for Explainable Classification](link-to-paper)" has been accepted at **AAAI 2026** and selected for **Oral Presentation**!

**ProtoSurE** is a prototype-based surrogate framework that provides faithful and interpretable sentence-level explanations for black-box Large Language Models (LLMs). It aligns input sentences with semantically meaningful prototypes to surface the reasoning behind model predictions.

---

## 📦 Installation

Clone the repo and install dependencies:
```bash
git clone https://github.com/your-username/protosure.git
cd protosure
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
## 📈 Workflow

### Step 1: Generate LLM Predictions

Run the following script to collect predictions and sentence embeddings from a target LLM:

```bash
python llm_classification_pipeline.py \
  --dataset Hotel \
  --model Mistral-7B-Instruct-v0.2 \
  --split train \
  --chunk_idx 1
```
This saves LLM predictions needed for training the surrogate model.

### Step 2: Train the Surrogate Model

Train ProtoSurE using the collected predictions:

```bash
python experiment.py \
  --dataset Hotel \
  --target_llm Mistral-7B-Instruct-v0.2 \
  --bert gte-large \
  --prototype_num 10 \
  --master_port 12345 \
  --device_ids "0" \
  --nr 0 \
  --round_count 0 \
  --master_address 127.0.0.1 \
  --log_iter 18 \
  --r_seed 42 \
  --setting "_" \
  --sample_size 16 \
  --hidden_dim 0 \
  --epoch 10 \
  --max_length 512 \
  --loss_type cross_entropy \
  --batch_size 16 \
  --learning_rate 0.002 \
  --weight_decay 0.95
```
Adjust `--dataset`, `--target_llm`, and `--bert` to explore different settings.

### 📚 Supported Datasets

- **IMDB** – Movie reviews  
- **Hotel** – Hotel feedback  
- **DBPedia** – Knowledge base entries  
- **Consumer** – Consumer complaints  

---

### 🧠 Supported LLMs

- **Llama-3.1-8B-Instruct**  
- **Llama-3.2-3B**  
- **Qwen2.5-7B-Instruct-1M**  
- **Mistral-7B-Instruct-v0.2**

