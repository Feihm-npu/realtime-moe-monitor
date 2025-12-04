from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any
import model_wrapper  # Assuming model_wrapper.py contains the necessary functions

app = FastAPI()

class PromptRequest(BaseModel):
    prompt: str

class ModelResponse(BaseModel):
    output: str
    token_experts: List[Dict[str, Any]]
    expert_stats: Dict[str, Any]

@app.post("/api/predict", response_model=ModelResponse)
async def predict(prompt_request: PromptRequest):
    try:
        output, token_experts, expert_stats = model_wrapper.process_prompt(prompt_request.prompt)
        return ModelResponse(output=output, token_experts=token_experts, expert_stats=expert_stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/stats", response_model=Dict[str, Any])
async def get_stats():
    try:
        stats = model_wrapper.get_expert_usage_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))