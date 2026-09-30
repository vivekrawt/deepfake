from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from predictor import Predictor
from PIL import Image
import os
from dotenv import load_dotenv
import io

load_dotenv()

app = FastAPI(title="Praman AI Models API")

# Setup CORS to allow Next.js frontend to communicate
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], # In production, restrict to Vercel/NextJS domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WEIGHTS_PATH = os.getenv("MODEL_WEIGHTS_PATH", "../model.safetensors")
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", 10))

# Initialize the model singleton
try:
    predictor_instance = Predictor(WEIGHTS_PATH)
except Exception as e:
    print(f"Failed to load predictor: {e}")
    predictor_instance = None

@app.post("/predict")
async def predict_image(file: UploadFile = File(...)):
    if not predictor_instance:
        raise HTTPException(status_code=500, detail="Model is not initialized.")
        
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File provided is not an image.")
        
    try:
        contents = await file.read()
        
        # File size check
        if len(contents) > MAX_FILE_SIZE_MB * 1024 * 1024:
            raise HTTPException(status_code=400, detail=f"File exceeds maximum size of {MAX_FILE_SIZE_MB}MB.")
            
        image = Image.open(io.BytesIO(contents))
        
        # Predict
        result = predictor_instance.predict(image)
        
        # No file is saved to disk, so no manual cleanup needed! The Image is held in memory temporarily.
        return result
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("FASTAPI_PORT", 8000))
    uvicorn.run("main:app", host="0.0.0.0", port=port, reload=True)
