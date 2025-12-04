from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional, Dict, Any
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from mini_routing_qwen import PROMPT_TEMPLATE, LABEL_MAP, MOE_STATS

class PromptRequest(BaseModel):
    prompt: str

class ModelResponse(BaseModel):
    generated_text: str
    token_experts: dict
    expert_stats: dict

app = FastAPI()

device = "cuda" if torch.cuda.is_available() else "cpu"
model_name = "Qwen/Qwen1.5-MoE-A2.7B"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True, dtype=torch.bfloat16).to(device)
model.eval()

@app.post("/generate", response_model=ModelResponse)
async def generate_response(request: PromptRequest):
    try:
        prompt = request.prompt
        formatted_prompt = PROMPT_TEMPLATE.format(text=prompt)

        inputs = tokenizer(formatted_prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=50)
        
        generated_text = tokenizer.decode(output[0], skip_special_tokens=True)

        # Collect token experts and statistics
        token_experts = {i: MOE_STATS.get(f"layer_{i}", {}).get("expert_hits", None) for i in range(len(MOE_STATS))}
        expert_stats = {key: {"hits": value["expert_hits"].tolist(), "gate_sum": value["expert_gate_sum"].tolist()} for key, value in MOE_STATS.items()}

        return ModelResponse(generated_text=generated_text, token_experts=token_experts, expert_stats=expert_stats)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

class ModelWrapper:
    """
    Thin wrapper that loads the tokenizer+model and exposes a generate(prompt) method.
    App code can import ModelWrapper and instantiate a single shared instance.
    """
    def __init__(self, model_name: str = "Qwen/Qwen1.5-MoE-A2.7B", device: Optional[str] = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name

        # load tokenizer & model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            # dtype selection left to caller GPU/CPU
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        ).to(self.device)
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int = 50) -> Dict[str, Any]:
        """
        Generate text for the given prompt and return:
          - generated_text (str)
          - token_experts (per-layer aggregated expert hits if available)
          - expert_stats (per-layer dict with hits/gate_sum/token_count where available)
        Note: token-level expert assignments require the logging hooks in mini_routing_qwen to have run
        for the corresponding forward pass. MOE_STATS holds aggregated counters across runs.
        """
        formatted = PROMPT_TEMPLATE.format(text=prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt", padding=True, truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, pad_token_id=self.tokenizer.pad_token_id, eos_token_id=self.tokenizer.eos_token_id)

        gen_text = self.tokenizer.decode(out_ids[0], skip_special_tokens=True)

        # Build readable MOE stats snapshot (aggregated per-layer)
        token_experts = {}
        expert_stats = {}
        for layer_key, s in MOE_STATS.items():
            hits = s.get("expert_hits", None)
            gate_sum = s.get("expert_gate_sum", None)
            token_count = s.get("token_count", 0)
            token_experts[layer_key] = hits.tolist() if (hits is not None and isinstance(hits, torch.Tensor)) else None
            expert_stats[layer_key] = {
                "hits": hits.tolist() if (hits is not None and isinstance(hits, torch.Tensor)) else None,
                "gate_sum": gate_sum.tolist() if (gate_sum is not None and isinstance(gate_sum, torch.Tensor)) else None,
                "token_count": int(token_count),
            }

        return {
            "generated_text": gen_text,
            "token_experts": token_experts,
            "expert_stats": expert_stats,
        }