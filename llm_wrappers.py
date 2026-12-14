import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, GenerationConfig
from huggingface_hub import login
import json
import logging
# from transformers import Qwen2_5_VLForConditionalGeneration, AutoTokenizer, AutoProcessor
# from qwen_vl_utils import process_vision_info

# func_to_enable_grad = 'forward'
# setattr(setattr(AutoModelForCausalLM, func_to_enable_grad, torch.enable_grad(getattr(AutoModelForCausalLM, func_to_enable_grad))), func_to_enable_grad, torch.enable_grad(getattr(LlavaForConditionalGeneration, func_to_enable_grad)))
logger = logging.getLogger(__name__)
from huggingface_hub import login
# from transformers import AutoProcessor, Llama4ForConditionalGeneration

# Set up cache and HF environment.
CACHE_DIR = ''  # your cache directory
os.environ['HF_HOME'] = CACHE_DIR
# from transformers import MllamaForConditionalGeneration, AutoProcessor


HF_TOKEN = os.getenv('HF_TOKEN')
#login(token="")

def get_bnb_config(load_in_4bit=True):
    return BitsAndBytesConfig(
        load_in_4bit=load_in_4bit,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

# =============================================================================
# LLM: Wrapper for Llama models with attention hooks.
# =============================================================================
class LLM:
    def __init__(self, model_name="meta-llama/Llama-3.2-3B", load_in_4bit=True, device_map="auto",
                 max_new_tokens=1, temperature=0, repetition_penalty=1.2, top_p=0.9, top_k=50,
                 do_sample=False, cache_dir=CACHE_DIR, verbose=False, hook=True):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.top_p = top_p
        self.top_k = top_k
        self.do_sample = do_sample
        self.verbose = verbose

        bnb_config_local = get_bnb_config(load_in_4bit)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map=device_map,
            cache_dir=cache_dir,
            quantization_config=bnb_config_local,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        self.model.config.output_attentions = True
        if self.model.config.pad_token_id is None:
            self.model.config.pad_token_id = self.model.config.eos_token_id

        self.model.enc_attn_weights = []
        self.attention_maps = {}
        if hook:
            self._register_attention_hooks()

        if self.verbose:
            logger.info(f"Model '{self.model_name}' loaded successfully.")

    def _register_attention_hooks(self):
        def attention_hook(name):
            def hook(module, input, output):
                if isinstance(output, tuple) and len(output) > 1:
                    attn_weights = output[1]
                    if attn_weights is not None:
                        if not attn_weights.requires_grad:
                            attn_weights.requires_grad_(True)
                        attn_weights.retain_grad()
                        self.attention_maps[name] = attn_weights
                        self.model.enc_attn_weights.append(attn_weights)
            return hook

        for name, module in self.model.named_modules():
            # logger.info(f"Registering attention hook for {name}")
            if name.startswith("model.layers") and "self_attn" in name and "rotary_emb" not in name:
                module.register_forward_hook(attention_hook(name))
                # logger.info(f"Registered attention hook for {name}")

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

# =============================================================================
# LLM3_2_V: Placeholder for vision-enabled Llama3.2 models.
# =============================================================================
class LLM4(LLM):
    """Vision-enabled LLaMA 4 model integrated into LLM framework with attention hooks."""

    def __init__(self, model_name="meta-llama/Llama-4-Scout-17B-16E", device_map="auto", load_in_4bit=True,
                 max_new_tokens=1, temperature=0, repetition_penalty=1.2, top_p=0.9, top_k=50,
                 do_sample=False, cache_dir=CACHE_DIR, verbose=False, hook=True):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.top_p = top_p
        self.top_k = top_k
        self.do_sample = do_sample
        self.verbose = verbose

        bnb_config_local = get_bnb_config(load_in_4bit)
        self.model = Llama4ForConditionalGeneration.from_pretrained(
            model_name,
            device_map=device_map,
            cache_dir=cache_dir,
            quantization_config=bnb_config_local,
            trust_remote_code=True,
            attn_implementation="flex_attention",
        )
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.enc_attn_weights = []
        self.attention_maps = {}
        if hook:
            self._register_attention_hooks()

        if self.verbose:
            logger.info(f"Vision model '{self.model_name}' loaded successfully.")

    def _register_attention_hooks(self):
        def attention_hook(name):
            def hook(module, input, output):
                if isinstance(output, tuple) and len(output) > 1:
                    attn_weights = output[1]
                    if attn_weights is not None:
                        attn_weights.retain_grad()
                        self.attention_maps[name] = attn_weights
                        self.model.enc_attn_weights.append(attn_weights)
            return hook

        for name, module in self.model.named_modules():
            if "self_attn" in name or "attention" in name:
                try:
                    module.register_forward_hook(attention_hook(name))
                except Exception as e:
                    if self.verbose:
                        logger.warning(f"Could not register hook for {name}: {e}")

    def get_output(self, prompt):
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        input_text = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)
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
# =============================================================================
# MISTRAL: Wrapper for Mistral models with attention hooks.
# =============================================================================
class MISTRAL:
    def __init__(self, model_name, load_in_4bit=True, device_map="auto",
                 max_new_tokens=1, temperature=0, repetition_penalty=1.2, top_p=0.9, top_k=50,
                 do_sample=False, cache_dir=CACHE_DIR, verbose=False):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.top_p = top_p
        self.top_k = top_k
        self.do_sample = do_sample
        self.verbose = verbose

        bnb_config_local = get_bnb_config(load_in_4bit)

        self.tokenizer = AutoTokenizer.from_pretrained("mistralai/" +model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained("mistralai/" + model_name,
            device_map=device_map,
            cache_dir=cache_dir,
            quantization_config=bnb_config_local,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        self.model.config.output_attentions = True
        if self.model.config.pad_token_id is None:
            self.model.config.pad_token_id = self.model.config.eos_token_id

        self.model.enc_attn_weights = []
        self.attention_maps = {}
        self._register_attention_hooks()

        if self.verbose:
            logger.info(f"Model '{self.model_name}' loaded successfully (Mistral).")


    def _register_attention_hooks(self):
        def attention_hook(name):
            def hook(module, input, output):
                if isinstance(output, tuple) and len(output) > 1:
                    attn_weights = output[1]
                    if attn_weights is not None:
                        # Enable gradient tracking if not already enabled
                        if not attn_weights.requires_grad:
                            attn_weights.requires_grad_(True)
                        attn_weights.retain_grad()
                        self.attention_maps[name] = attn_weights
                        self.model.enc_attn_weights.append(attn_weights)
            return hook

        for name, module in self.model.named_modules():
            if name.startswith("model.layers") and "self_attn" in name and "rotary_emb" not in name:
                module.register_forward_hook(attention_hook(name))


    def get_output(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_ids = inputs["input_ids"]
        self.model.enc_attn_weights.clear()
        self.model.train()
        with torch.enable_grad():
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
                eos_token_id=self.tokenizer.eos_token_id,
                return_legacy_cache=True
            )

        return outputs

# =============================================================================
# QWEN: Wrapper for Qwen models with attention hooks.
# =============================================================================
class QWEN:
    def __init__(self, model_name, load_in_4bit=False, device_map="auto",
                 max_new_tokens=1, temperature=0, repetition_penalty=1.2, top_p=0.9, top_k=50,
                 do_sample=False, cache_dir=CACHE_DIR, verbose=False):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.top_p = top_p
        self.top_k = top_k
        self.do_sample = do_sample
        self.verbose = verbose

        bnb_config_local = get_bnb_config(load_in_4bit)

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(model_name,
            device_map=device_map,
            cache_dir=cache_dir,
            quantization_config=bnb_config_local,
            trust_remote_code=True,
            attn_implementation="eager",
        )
        self.model.config.output_attentions = True
        if self.model.config.pad_token_id is None:
            self.model.config.pad_token_id = self.model.config.eos_token_id

        self.model.enc_attn_weights = []
        self.attention_maps = {}
        self._register_attention_hooks()
        # logging.info(self.model)
        if self.verbose:
            logger.info(f"Model '{self.model_name}' loaded successfully (QWEN).")

    def _register_attention_hooks(self):
        def attention_hook(name):
            def hook(module, input, output):
                if isinstance(output, tuple) and len(output) > 1:
                    attn_weights = output[1]
                    if attn_weights is not None:
                        # Enable gradient tracking if not already enabled
                        if not attn_weights.requires_grad:
                            attn_weights.requires_grad_(True)
                        attn_weights.retain_grad()
                        self.attention_maps[name] = attn_weights
                        self.model.enc_attn_weights.append(attn_weights)
            return hook

        for name, module in self.model.named_modules():
            if name.startswith("model.layers") and "self_attn" in name:
                # logging.info(f"Registering attention hook for {name}")
                module.register_forward_hook(attention_hook(name))

    def get_output(self, prompt):
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        input_ids = inputs["input_ids"]
        self.model.enc_attn_weights.clear()
        torch.autograd.set_detect_anomaly(True)
        # print(self.model.generate.__code__.co_filename)
        self.model.train()
        with torch.enable_grad():
            # Enable gradient tracking for the model.
            self.model.zero_grad()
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
                eos_token_id=self.tokenizer.eos_token_id,
                return_legacy_cache=True
            )

        return outputs

# # =============================================================================
# # GEMMA: Wrapper for Gemma 2 models with attention hooks.
# # This class uses AutoTokenizer and AutoModelForCausalLM similar to the public usage code.
# # =============================================================================
class GEMMA:
    """LLM wrapper class for Gemma 2 models."""
    def __init__(self, model_name, load_in_4bit=True, device_map="auto",
                 max_new_tokens=1, temperature=0, repetition_penalty=1.2, top_p=0.9, top_k=50,
                 do_sample=False, cache_dir=CACHE_DIR, verbose=False):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.top_p = top_p
        self.top_k = top_k
        self.do_sample = do_sample
        self.verbose = verbose

        bnb_config_local = get_bnb_config(load_in_4bit)

        self.tokenizer = AutoTokenizer.from_pretrained("google/" + model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            "google/" + model_name,
            device_map=device_map,
            cache_dir=cache_dir,
            quantization_config=bnb_config_local,
            trust_remote_code=True,
        )
        self.model.eval()
        self.model.config.output_attentions = True
        if self.model.config.pad_token_id is None:
            self.model.config.pad_token_id = self.model.config.eos_token_id

        self.model.enc_attn_weights = []
        self.attention_maps = {}

        # Register the attention hooks as a method of the class
        self.register_attention_hooks()

        print(self.model)
        if self.verbose:
            logger.info(f"Model '{self.model_name}' loaded successfully (GEMMA).")

    def register_attention_hooks(self):
        """Registers hooks to capture attention weights."""
        def attention_hook(name):
            def hook(module, input, output):
                if isinstance(output, tuple) and len(output) > 1:
                    attn_weights = output[1]
                    if attn_weights is not None:
                        # Enable gradient tracking if not already enabled
                        if not attn_weights.requires_grad:
                            attn_weights.requires_grad_(True)
                        attn_weights.retain_grad()
                        self.attention_maps[name] = attn_weights
                        self.model.enc_attn_weights.append(attn_weights)
            return hook

        # Register the hook on modules whose names contain "self_attn" in model.layers
        for name, module in self.model.named_modules():
            if name.startswith("model.layers") and "self_attn" in name:
                module.register_forward_hook(attention_hook(name))


    def get_output(self, prompt):
        # Use a simple text prompt for Gemma 2.
        input_text = prompt
        inputs = self.tokenizer(input_text, return_tensors="pt").to(self.model.device)
        self.model.enc_attn_weights.clear()
        self.model.train()
        outputs = self.model.generate(
            input_ids=inputs["input_ids"],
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
