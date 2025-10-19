"""
FastAPI Application for CNN Image Classification
Provides endpoint for classifying CIFAR-10 style images
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Dict
import torch
import torchvision.transforms as transforms
from PIL import Image
import io
import numpy as np
from .assignment_cnn import get_assignment_model, CIFAR10_CLASSES

# Initialize FastAPI app
app = FastAPI(
    title="CNN Image Classifier API",
    description="API for classifying images using a Convolutional Neural Network trained on CIFAR-10",
    version="1.0.0"
)

# Global variables for model
model = None
device = None
transform = None

# Response models
class ClassificationResponse(BaseModel):
    """Response model for image classification"""
    predicted_class: str
    confidence: float
    all_predictions: Dict[str, float]
    image_size: List[int]

class HealthResponse(BaseModel):
    """Response model for health check"""
    status: str
    model_loaded: bool
    device: str
    available_classes: List[str]


def load_model():
    """Load the trained CNN model"""
    global model, device, transform
    
    # Detect device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Define image transformation pipeline
    # Assignment requires 64x64 input, so we resize input images to match
    transform = transforms.Compose([
        transforms.Resize((64, 64)),  # Resize to 64×64 as per assignment specs
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # Normalize to [-1, 1]
    ])
    
    # Load the trained model
    try:
        model = get_assignment_model(
            num_classes=10,
            pretrained_path="assignment_cnn_cifar10.pth"
        )
        model = model.to(device)
        model.eval()
        print("Model loaded successfully!")
    except FileNotFoundError:
        print("WARNING: Model weights file not found. Model will need to be trained first.")
        print("Run: python train_model.py")
        model = None
    except Exception as e:
        print(f"Error loading model: {e}")
        model = None


# Load model on startup
@app.on_event("startup")
async def startup_event():
    """Load model when the application starts"""
    load_model()


@app.get("/", response_model=HealthResponse)
async def root():
    """
    Root endpoint - Health check and API information
    
    Returns:
        API status and model information
    """
    return HealthResponse(
        status="running",
        model_loaded=model is not None,
        device=str(device) if device else "unknown",
        available_classes=CIFAR10_CLASSES
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Health check endpoint
    
    Returns:
        System health status
    """
    return HealthResponse(
        status="healthy" if model is not None else "model_not_loaded",
        model_loaded=model is not None,
        device=str(device) if device else "unknown",
        available_classes=CIFAR10_CLASSES
    )


@app.post("/classify", response_model=ClassificationResponse)
async def classify_image(file: UploadFile = File(...)):
    """
    Classify an uploaded image using the trained CNN model
    
    Args:
        file: Image file (JPEG, PNG, etc.)
        
    Returns:
        Classification results with predicted class and confidence scores
        
    Raises:
        HTTPException: If model not loaded or invalid image format
    """
    # Check if model is loaded
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first by running: python train_model.py"
        )
    
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Please upload an image file."
        )
    
    try:
        # Read and process image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary (handles RGBA, grayscale, etc.)
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        # Store original size
        original_size = list(image.size)
        
        # Apply transformations
        image_tensor = transform(image)
        image_tensor = image_tensor.unsqueeze(0)  # Add batch dimension
        image_tensor = image_tensor.to(device)
        
        # Perform inference
        with torch.no_grad():
            outputs = model(image_tensor)
            # Apply softmax to get probabilities
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            probabilities = probabilities.cpu().numpy()[0]
        
        # Get predicted class
        predicted_idx = np.argmax(probabilities)
        predicted_class = CIFAR10_CLASSES[predicted_idx]
        confidence = float(probabilities[predicted_idx])
        
        # Create dictionary of all class probabilities
        all_predictions = {
            CIFAR10_CLASSES[i]: float(probabilities[i])
            for i in range(len(CIFAR10_CLASSES))
        }
        
        return ClassificationResponse(
            predicted_class=predicted_class,
            confidence=confidence,
            all_predictions=all_predictions,
            image_size=original_size
        )
        
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


@app.post("/classify_batch")
async def classify_batch(files: List[UploadFile] = File(...)):
    """
    Classify multiple images in batch
    
    Args:
        files: List of image files
        
    Returns:
        List of classification results for each image
    """
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please train the model first."
        )
    
    if len(files) > 10:
        raise HTTPException(
            status_code=400,
            detail="Maximum 10 images allowed per batch request"
        )
    
    results = []
    
    for idx, file in enumerate(files):
        try:
            result = await classify_image(file)
            results.append({
                "filename": file.filename,
                "index": idx,
                "classification": result.dict()
            })
        except Exception as e:
            results.append({
                "filename": file.filename,
                "index": idx,
                "error": str(e)
            })
    
    return {"results": results, "total_processed": len(results)}


@app.get("/classes")
async def get_classes():
    """
    Get list of available classification classes
    
    Returns:
        List of CIFAR-10 class names
    """
    return {
        "classes": CIFAR10_CLASSES,
        "total_classes": len(CIFAR10_CLASSES)
    }


@app.post("/reload_model")
async def reload_model():
    """
    Reload the model (useful after retraining)
    
    Returns:
        Status of model reload operation
    """
    try:
        load_model()
        return {
            "status": "success",
            "message": "Model reloaded successfully",
            "model_loaded": model is not None
        }
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error reloading model: {str(e)}"
        )


