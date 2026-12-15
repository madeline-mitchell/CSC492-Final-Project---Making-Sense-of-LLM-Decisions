# Making Sense of LLM Decisions
This is a cloned repo of the code which is based on the paper "Making Sense of LLM Decisions: A Prototype-based Framework for Explainable Classification"

Paper link here: https://ojs.aaai.org/index.php/AAAI/article/view/39892/43853

# Step by Step Guide:
1. Install the dependencies listed in the software installation packages
```
pip install -r requirements.txt
```
2. Generate predictions from one of the supported LLMs
```
python llm_classification_pipeline.py \
  --dataset YOUR_DATASET \
  --model YOUR_MODEL_NAME \
  --split train \
  --chunk_idx 1
```
Replace YOUR_DATASET and YOUR_MODEL_NAME with your chosen dataset and model

3. Train the surrogate model using ProtoSurE
```
python experiment.py \
  --dataset YOUR_DATASET \
  --target_llm YOUR_MODEL_NAME \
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
Replace YOUR_DATASET and YOUR_MODEL_NAME with your chosen dataset and model

# Software Installation
The following software packages are required:
* typing_extensions
* tzdata==2023.3
* uri-template==1.3.0
* urllib3==2.2.3
* uvicorn==0.32.1
* vaderSentiment==3.3.2
* virtualenv==20.27.1
* wandb==0.12.21
* wasabi==0.10.1
* watchdog==4.0.2
* wcwidth==0.2.13
* weasel==0.3.4
* webcolors==24.8.0
* webdataset==0.2.100
* webencodings==0.5.1
* websocket-client==1.8.0
* websockets==12.0
* Werkzeug==3.0.6
* widgetsnbextension==4.0.13
* wittgenstein==0.3.4
* wordcloud==1.9.3
* wrapt==1.16.0
* xmltodict==0.13.0
* xxhash==3.5.0
* y-py==0.6.2
* yarl==1.9.2
* ypy-websocket==0.8.4
* zipp==3.16.2
* seaborn
* evaluation
* sentence_transformers
* FlagEmbedding
* tensorboard

# System Requirements
I ran this code on a NVIDIA A100-SXM4-80GB with 40gb of ram and 8 CPU cores.

# Models
This code works with these models:
* Llama-3.1-8B-Instruct
* Llama-3.2-3B
* Qwen2.5-7B-Instruct-1M
* Mistral-7B-Instruct-v0.2

And these datasets:
* IMDB – Movie reviews
* Hotel – Hotel feedback
* DBPedia – Knowledge base entries
* Consumer – Consumer complaints

# Contact
For any questions contact the author at: ty_mitchell@uri.edu
