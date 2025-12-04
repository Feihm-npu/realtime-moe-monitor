from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from model_wrapper import ModelWrapper

app = FastAPI()
model_wrapper = ModelWrapper()

class PromptRequest(BaseModel):
    prompt: str

class ModelResponse(BaseModel):
    output: str
    token_experts: dict
    expert_stats: dict

@app.post("/generate", response_model=ModelResponse)
async def generate_response(request: PromptRequest):
    try:
        output, token_experts, expert_stats = model_wrapper.process_prompt(request.prompt)
        return ModelResponse(output=output, token_experts=token_experts, expert_stats=expert_stats)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    return {"message": "Welcome to the MoE Model API. Use the /generate endpoint to get model outputs."}