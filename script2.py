import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification
from PIL import Image
import os

def check_image_accuracy(image_path):
    # 1. Hardware setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    print("Loading AI Image Detector from Hugging Face (yaya36095/ai-source-detector)...")

    # 2. Load the processor and model directly from the cloud repository
    processor = AutoImageProcessor.from_pretrained("yaya36095/ai-source-detector")
    
    model = AutoModelForImageClassification.from_pretrained(
        "yaya36095/ai-source-detector", 
        torch_dtype="auto"
    ).to(device)
    
    model.eval() # Lock the model for inference

    # 3. Validate and load the image
    print(f"\nAnalyzing image: {image_path}")
    if not os.path.exists(image_path):
        print("Error: Could not find the image. Please check the file path and try again.")
        return

    try:
        img = Image.open(image_path).convert('RGB')
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    # 4. Prepare the image and run inference
    inputs = processor(img, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        
        # Extract the winning class and its confidence score
        predicted_class_id = logits.argmax(-1).item()
        label = model.config.id2label[predicted_class_id]
        confidence = probabilities[0][predicted_class_id].item() * 100

    # 5. Output the results
    print("\n" + "="*45)
    print(f"Prediction:  {label.upper()}")
    print(f"Confidence:  {confidence:.2f}%")
    print("="*45 + "\n")

if __name__ == '__main__':
    # Interactive prompt with drag-and-drop cleaning
    user_input = input("Enter the full path to the image you want to test: ").strip('"').strip("'")
    
    check_image_accuracy(user_input)