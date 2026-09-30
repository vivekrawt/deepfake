import torch
from transformers import AutoImageProcessor, CvtForImageClassification
from PIL import Image
import os

def detect_ai_image(image_path, weights_path):
    # 1. Load the Hugging Face processor (handles resizing and normalization automatically)
    print("\nLoading processor...")
    processor = AutoImageProcessor.from_pretrained("microsoft/cvt-13")
    
    # 2. Initialize the base CvT-13 architecture for binary classification (2 labels)
    print("Initializing CvT-13 architecture...")
    model = CvtForImageClassification.from_pretrained(
        "microsoft/cvt-13", 
        num_labels=2,
        ignore_mismatched_sizes=True # Ignores the original 1000-class ImageNet head
    )
    
    # 3. Load your downloaded .pth weights
    print(f"Loading custom weights from {weights_path}...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(weights_path, map_location=device)
    
    # Check if the author saved the weights inside a nested dictionary
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
        
    # Apply weights to the model
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval() # Set model to evaluation mode

    # 4. Process the image
    print(f"Processing image: {image_path}...")
    if not os.path.exists(image_path):
        print(f"Error: Could not find an image at '{image_path}'. Please check the path and try again.")
        return

    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    inputs = processor(images=image, return_tensors="pt").to(device)
    
    # 5. Make the prediction
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1)
        predicted_class = torch.argmax(probabilities, dim=-1).item()
        confidence = probabilities[0][predicted_class].item() * 100
        
    # Standard classification mapping based on the author's directory tips
    labels = {0: "Real", 1: "AI-Generated / Fake"}
    
    print("\n" + "="*35)
    print(f"Prediction:  {labels.get(predicted_class, 'Unknown')}")
    print(f"Confidence:  {confidence:.2f}%")
    print("="*35 + "\n")

if __name__ == "__main__":
    # The weights file path can stay hardcoded since it rarely changes
    WEIGHTS_FILE = "model_epoch_24.pth"
    
    # Ask for the image path at runtime
    user_input = input("Enter the full path to the image you want to test: ")
    
    # Clean up the path (removes accidental quotes if you drag-and-drop the file into the terminal)
    TEST_IMAGE = user_input.strip('"').strip("'")
    
    detect_ai_image(TEST_IMAGE, WEIGHTS_FILE)