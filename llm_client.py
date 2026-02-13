"""
LLM client for interacting with open-source LLM using Hugging Face Transformers
"""

import torch
import re
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSeq2SeqLM,
    pipeline,
)
from openai import OpenAI
import config
from typing import List, Dict
import warnings

warnings.filterwarnings("ignore")


class LLMClient:
    """Client for interacting with LLMs (local via HF or remote via OpenAI)"""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.LLM_MODEL
        self.tokenizer = None
        self.model = None
        self.pipeline = None
        self.is_t5_model = False
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # OpenAI Setup
        self.use_openai = config.USE_OPENAI
        self.openai_client = None
        if self.use_openai and config.OPENAI_API_KEY:
            self.openai_client = OpenAI(api_key=config.OPENAI_API_KEY)
            print(f"Using OpenAI model: {config.OPENAI_MODEL}")
        else:
            self._load_model()

    def _load_model(self):
        """Load the model and tokenizer from HF with GPU/CPU optimization"""
        try:
            print(f"Loading model: {self.model_name} on {self.device}...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name, trust_remote_code=True
            )

            # Detect Seq2Seq (T5/FLAN) vs CausalLM (Qwen/Phi/GPT)
            is_t5_model = any(
                m in self.model_name.lower() for m in ["t5", "flan", "bart", "led"]
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            model_kwargs = {
                "torch_dtype": torch.float16
                if self.device == "cuda"
                else torch.float32,
                "low_cpu_mem_usage": True,
            }

            if self.device == "cuda":
                model_kwargs["device_map"] = "auto"

            if is_t5_model:
                print("Architecture: Seq2Seq (T5-style)")
                self.model = AutoModelForSeq2SeqLM.from_pretrained(
                    self.model_name, trust_remote_code=True, **model_kwargs
                )
                pipeline_type = "text2text-generation"
            else:
                print("Architecture: CausalLM (GPT/Qwen-style)")
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, trust_remote_code=True, **model_kwargs
                )
                pipeline_type = "text-generation"

            if self.device == "cpu" and not is_t5_model:
                self.model = self.model.to(self.device)

            # Create pipeline for easier generation
            pipeline_kwargs = {
                "model": self.model,
                "tokenizer": self.tokenizer,
                "device": 0
                if self.device == "cuda" and "device_map" not in model_kwargs
                else -1,
                "temperature": config.TEMPERATURE,
                "do_sample": config.TEMPERATURE > 0,
            }

            if "device_map" in model_kwargs:
                pipeline_kwargs.pop("device")

            if pipeline_type == "text-generation":
                pipeline_kwargs["max_new_tokens"] = config.MAX_NEW_TOKENS
                pipeline_kwargs["pad_token_id"] = self.tokenizer.eos_token_id
            else:
                pipeline_kwargs["max_length"] = config.MAX_NEW_TOKENS

            self.pipeline = pipeline(pipeline_type, **pipeline_kwargs)
            self.is_t5_model = is_t5_model
            print(f"Success: {self.model_name} loaded.")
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
                    pad_token_id=self.tokenizer.eos_token_id,
                )
            except Exception as e2:
                raise Exception(f"Failed to load model: {str(e2)}")

    def generate(self, prompt: str, context: List[Dict] = None) -> str:
        """Generate response with strict grounding and inline citations"""

        # Build the prompt with context and grounding constraints
        if context:
            context_items = []
            for i, result in enumerate(context):
                meta = result.get("metadata", {})
                source_id = f"Source {i + 1}"
                title = meta.get("filename", meta.get("source", "Unknown Document"))
                section = meta.get("section", "Main")
                page = meta.get("page", "Unknown")

                context_items.append(
                    f"[{source_id}] Title: {title} | Section: {section} | Page: {page}\n"
                    f"Content: {result['text']}"
                )

            context_text = "\n\n".join(context_items)

            grounding_instructions = (
                "Instructions:\n"
                "1. Answer using ONLY the provided context.\n"
                "2. Do not Include inline citations like [Source 1].\n"
                "3. If unknown, say 'Not available in the provided context.'\n"
                "4. Write math expressions in PLAIN INLINE TEXT format. NO LaTeX symbols.\n"
                "5. Do NOT use $, $$, \\frac, \\( \\), etc. Use standard characters (e.g., Kn = Wo / Wc).\n"
                "6. Do NOT use block brackets [ ] for math; keep equations short and inline.\n"
                "7. Preserve variable names exactly (e.g., Wo, Wc, Kn).\n"
                "8. Only report formulas that exist in the context."
            )

            # Unified structured prompt for all architectures
            full_prompt = (
                f"{grounding_instructions}\n\n"
                f"CONTEXT:\n{context_text}\n\n"
                f"QUESTION: {prompt}\n\n"
                f"ANSWER:"
            )
        else:
            full_prompt = f"Question: {prompt}\nAnswer:" if self.is_t5_model else prompt

        try:
            # Handle OpenAI generation
            if self.openai_client:
                messages = [
                    {"role": "system", "content": grounding_instructions},
                    {
                        "role": "user",
                        "content": f"CONTEXT: {context_text}\n\nQUESTION: {prompt}"
                        if context
                        else prompt,
                    },
                ]

                response_obj = self.openai_client.chat.completions.create(
                    model=config.OPENAI_MODEL,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=config.MAX_NEW_TOKENS,
                )
                response = response_obj.choices[0].message.content
            else:
                if self.pipeline is None:
                    return "Error: Local model not loaded and OpenAI not enabled."

                # Generate response with local model
                outputs = self.pipeline(
                    full_prompt,
                    max_new_tokens=config.MAX_NEW_TOKENS,
                    temperature=0.0,
                    do_sample=False,
                    truncation=True,
                )

                generated_text = (
                    outputs[0]["generated_text"]
                    if not self.is_t5_model
                    else outputs[0]["generated_text"]
                )

                if not self.is_t5_model:
                    if generated_text.startswith(full_prompt):
                        response = generated_text[len(full_prompt) :].strip()
                    else:
                        if "Answer:" in generated_text:
                            response = generated_text.split("Answer:")[-1].strip()
                        else:
                            response = generated_text.strip()
                else:
                    response = generated_text.strip()

            response = response if response else "No response generated."

            if context and response and "Not available" not in response:
                verification_score = self._verify_response(response, context)
                if verification_score < 0.3:
                    return f"Note: Low confidence in grounding. {response}"

            return response

        except Exception as e:
            return f"Error generating response: {str(e)}"

    def _normalize_formulas(self, text: str) -> str:
        """Refactored: Convert LaTeX to plain text for simplified rendering"""
        text = re.sub(r"\\frac\{(.*?)\}\{(.*?)\}", r"\1 / \2", text)

        text = re.sub(r"\\\[(.*?)\\\]", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"\\\((.*?)\\\)", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"\$\$(.*?)\$\$", r"\1", text, flags=re.DOTALL)
        text = re.sub(r"(?<!\\)\$(.*?)\$", r"\1", text)

        text = re.sub(r"\s+", " ", text)

        return text.strip()

    def _verify_response(self, response: str, context: List[Dict]) -> float:
        """Verify if key terms in response are present in context"""
        response_words = set(re.findall(r"\w+", response.lower()))
        tech_words = {
            w for w in response_words if len(w) > 5 or any(c.isdigit() for c in w)
        }

        if not tech_words:
            return 1.0

        context_text = " ".join([c["text"] for c in context]).lower()
        matched = sum(1 for w in tech_words if w in context_text)

        return matched / len(tech_words)

    def list_models(self) -> List[str]:
        """List some popular available models"""
        return [
            "Qwen/Qwen2.5-1.5B-Instruct",
            "TinyLlama/TinyLlama-1.1B-Chat-v1",
            "google/flan-t5-base",
            "microsoft/phi-3-mini-4k-instruct",
            "microsoft/phi-2",
            "gpt2",
            "distilgpt2",
        ]

    def check_connection(self) -> bool:
        """Check if model is loaded"""
        return self.model is not None and self.tokenizer is not None
