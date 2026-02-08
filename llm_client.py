"""
LLM client for interacting with open-source LLM using Hugging Face Transformers
"""
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    T5ForConditionalGeneration,
    AutoModelForSeq2SeqLM,
    pipeline
)
import config
from typing import List, Dict
import warnings
warnings.filterwarnings("ignore")


class LLMClient:
    """Client for interacting with open-source LLM using Hugging Face Transformers"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.LLM_MODEL
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.is_t5_model = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model()
    
    def _load_model(self):
        """Load the model and tokenizer"""
        try:
            print(f"Loading model: {self.model_name} on {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Check if this is a T5/Seq2Seq model or CausalLM model
            is_t5_model = "t5" in self.model_name.lower() or "flan" in self.model_name.lower()
            
            # For some models, we need to set pad_token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            # Load model with appropriate settings
            model_kwargs = {
                "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
                "low_cpu_mem_usage": True
            }
            
            if is_t5_model:
                # Use Seq2Seq model for T5/FLAN models
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name,
                    **model_kwargs
                )
                pipeline_type = "text2text-generation"
            else:
                # Use CausalLM for GPT-style models
                if self.device == "cuda":
                    model_kwargs["device_map"] = "auto"
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    **model_kwargs
                )
                pipeline_type = "text-generation"
            
            if self.device == "cpu" and not is_t5_model:
                self.model = self.model.to(self.device)
            
            # Create pipeline for easier generation
            pipeline_kwargs = {
                "model": self.model,
                "tokenizer": self.tokenizer,
                "device": 0 if self.device == "cuda" else -1,
                "temperature": config.TEMPERATURE,
                "do_sample": True,
            }
            
            if pipeline_type == "text-generation":
                pipeline_kwargs["max_new_tokens"] = config.MAX_NEW_TOKENS
                pipeline_kwargs["pad_token_id"] = self.tokenizer.eos_token_id
            else:  # text2text-generation (T5)
                pipeline_kwargs["max_length"] = config.MAX_NEW_TOKENS
            
            self.pipeline = pipeline(pipeline_type, **pipeline_kwargs)
            self.is_t5_model = is_t5_model
            print(f"Model loaded successfully!")
        except Exception as e:
            print(f"Error loading model: {str(e)}")
            print("Falling back to GPT-2...")
            # Fallback to a very small model
            try:
                self.model_name = "gpt2"
                self.is_t5_model = False
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                if self.tokenizer.pad_token is None:
                    self.tokenizer.pad_token = self.tokenizer.eos_token
                self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
                self.model = self.model.to(self.device)
                self.pipeline = pipeline(
                    "text-generation",
                    model=self.model,
                    tokenizer=self.tokenizer,
                    device=-1,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    temperature=config.TEMPERATURE,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            except Exception as e2:
                raise Exception(f"Failed to load model: {str(e2)}")
    
    def generate(self, prompt: str, context: List[Dict] = None) -> str:
        """Generate response using the LLM with optional RAG context"""
        
        # Build the prompt with context
        if context:
            context_text = "\n\n".join([
                f"Document {i+1}:\n{result['text']}"
                for i, result in enumerate(context)
            ])
            if self.is_t5_model:
                # T5 models work better with explicit task formatting
                full_prompt = f"question: {prompt} context: {context_text}"
            else:
                full_prompt = f"""Use the following context to answer the question. If the answer is not in the context, say so.

Context:
{context_text}

Question: {prompt}

Answer:"""
        else:
            if self.is_t5_model:
                full_prompt = f"question: {prompt}"
            else:
                full_prompt = prompt
        
        try:
            if self.pipeline is None:
                return "Error: Model not loaded. Please check the model name and try again."
            
            # Generate response
            if self.is_t5_model:
                # T5 models return the generated text directly
                outputs = self.pipeline(
                    full_prompt,
                    max_length=config.MAX_NEW_TOKENS,
                    temperature=config.TEMPERATURE,
                    do_sample=True,
                    num_return_sequences=1,
                )
                response = outputs[0]['generated_text'].strip()
            else:
                # CausalLM models need prompt removal
                outputs = self.pipeline(
                    full_prompt,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    temperature=config.TEMPERATURE,
                    do_sample=True,
                    num_return_sequences=1,
                    truncation=True
                )
                generated_text = outputs[0]['generated_text']
                
                # Remove the input prompt from the output
                if generated_text.startswith(full_prompt):
                    response = generated_text[len(full_prompt):].strip()
                else:
                    response = generated_text.strip()
            
            return response if response else "No response generated."
            
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def list_models(self) -> List[str]:
        """List some popular available models"""
        return [
            "google/flan-t5-base",
            "google/flan-t5-small",
            "TinyLlama/TinyLlama-1.1B-Chat-v1",
            "microsoft/phi-2",
            "gpt2",
            "distilgpt2"
        ]
    
    def check_connection(self) -> bool:
        """Check if model is loaded"""
        return self.model is not None and self.tokenizer is not None

