import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
from safetensors.torch import load_file
import os

class Predictor:
    def __init__(self, weights_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        print("Loading processor...")
        self.processor = AutoImageProcessor.from_pretrained("Ateeqq/ai-vs-human-image-detector")
        
        print("Initializing architecture...")
        self.model = AutoModelForImageClassification.from_pretrained(
            "Ateeqq/ai-vs-human-image-detector", 
            num_labels=2,
            ignore_mismatched_sizes=True
        )
        
        print(f"Loading custom weights from {weights_path}...")
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Model weights not found at: {weights_path}")
            
        state_dict = load_file(weights_path)
        
        self.model.load_state_dict(state_dict, strict=False)
        self.model.to(self.device)
        self.model.eval()
        
        self.labels = {0: "Human/Real", 1: "AI-Generated"}

    def predict(self, image: Image.Image):
        image = image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = F.softmax(logits, dim=-1)
            predicted_class = torch.argmax(probabilities, dim=-1).item()
            confidence = probabilities[0][predicted_class].item() * 100
            
            # Determine Risk Level based on prediction and confidence
            risk_level = "Low"
            prediction_label = self.labels.get(predicted_class, "Unknown")
            
            # Simple heuristic for risk level based on MVP draft
            if prediction_label == "AI-Generated":
                if confidence > 75:
                    risk_level = "High"
                elif confidence > 50:
                    risk_level = "Medium"
            elif prediction_label == "Human/Real" and confidence < 75:
                risk_level = "Low" # Still uncertain but real
                
        return {
            "prediction": prediction_label,
            "confidence": round(confidence, 2),
            "risk_level": risk_level
        }
