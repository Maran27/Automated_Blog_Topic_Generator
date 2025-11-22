from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

# Initialize FastAPI app
app = FastAPI()

# Load the Hugging Face model (e.g., GPT-2 or similar)
generator = pipeline("text-generation", model="gpt2")

# Request Model
class BlogRequest(BaseModel):
    keywords: str
    audience: str
    tone: str

# Endpoint for topic generation
@app.post("/generate-topics/")
async def generate_topics(request: BlogRequest):
    # Generate blog topics
    prompt = f"Generate blog topics about {request.keywords} for {request.audience} with a {request.tone} tone."
    topics = generator(prompt, max_length=50, num_return_sequences=3)

    # Extract generated text
    results = [topic['generated_text'] for topic in topics]
    return {"topics": results}
