# Assignment 2 - CNN Image Classifier API

## 📋 Overview

This project implements a Convolutional Neural Network (CNN) for image classification using PyTorch and deploys it as a REST API using FastAPI.

## 📁 Project Structure

```
Assignment_2_Final_Submission/
├── app/
│   ├── __init__.py
│   ├── assignment_cnn.py          # CNN Architecture Implementation
│   └── main.py                    # FastAPI Application
├── train_assignment_model.py      # Training Script
├── test_api.py                    # API Testing Script
├── assignment_cnn_cifar10.pth     # Trained Model Weights (3.2 MB)
├── Dockerfile                     # Docker Configuration
├── docker-compose.yml             # Docker Compose Setup
├── pyproject.toml                 # Project Configuration (Dependencies)
├── uv.lock                        # Locked dependency versions (uv)
└── README.md                      # This File
```

## 🏗️ CNN Architecture

### Model Specification

The CNN follows the exact assignment specification:

```
Input: 64×64×3 RGB images

Layer 1: Conv2D (16 filters, 3×3, stride 1, padding 1) + ReLU
Layer 2: MaxPool2D (2×2, stride 2) → Output: 32×32×16
Layer 3: Conv2D (32 filters, 3×3, stride 1, padding 1) + ReLU
Layer 4: MaxPool2D (2×2, stride 2) → Output: 16×16×32
Layer 5: Flatten → 8192 features
Layer 6: Fully Connected (100 units) + ReLU
Layer 7: Fully Connected (10 units) → Output: 10 classes
```

**Key Features:**
- 2 Convolutional layers (16 → 32 filters)
- 2 MaxPooling layers
- No BatchNormalization
- No Dropout
- Total Parameters: ~820K

## 📊 Model Performance

### Training Results
- **Dataset**: CIFAR-10 (resized from 32×32 to 64×64)
- **Training Samples**: 50,000
- **Test Samples**: 10,000
- **Epochs**: 10
- **Batch Size**: 32
- **Learning Rate**: 0.001
- **Optimizer**: Adam
- **Loss Function**: CrossEntropyLoss

### Accuracy
- **Test Accuracy**: 65.45%
- **Training Accuracy**: 94.31%

### Per-Class Performance

| Class | Accuracy | Performance |
|-------|----------|-------------|
| Ship | 80.00% | ⭐ Excellent |
| Frog | 75.50% | ⭐ Excellent |
| Automobile | 73.50% | ⭐ Excellent |
| Airplane | 72.10% | ⭐ Excellent |
| Horse | 69.50% | ✅ Good |
| Truck | 69.20% | ✅ Good |
| Dog | 58.20% | ⚠️ Moderate |
| Deer | 57.80% | ⚠️ Moderate |
| Bird | 52.80% | ⚠️ Moderate |
| Cat | 45.90% | ❗ Challenging |

## 🚀 Getting Started

### Prerequisites

- Python 3.12 or higher
- uv package manager (recommended) or pip
- (Optional) Docker for containerized deployment

To install uv:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### Installation

#### Option 1: Local Installation

```bash
# Navigate to project directory
cd Assignment_2_Final_Submission

# Install dependencies using uv
uv sync

# Or install in development mode
uv sync --all-extras
```

#### Option 2: Docker Installation

```bash
# Build Docker image
docker build -t cnn-classifier .

# Run container
docker run -p 8000:8000 cnn-classifier
```

## 📚 Usage

### Training the Model

```bash
python train_assignment_model.py
```

**Output**: `assignment_cnn_cifar10.pth` (already included)

### Starting the API Server

```bash
# Using uv (recommended)
uv run uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# Or directly
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

API will be available at: **http://localhost:8000**

### Testing the API

```bash
# Run automated test suite
uv run python test_api.py
```

Expected output: **4/4 tests passing**

## 🌐 API Endpoints

### 1. Root / Health Check

```bash
GET http://localhost:8000/
GET http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cpu",
  "available_classes": ["airplane", "automobile", ...]
}
```

### 2. Classify Image

```bash
POST http://localhost:8000/classify
Content-Type: multipart/form-data
```

**Example with curl:**
```bash
curl -X POST "http://localhost:8000/classify" \
  -F "file=@your_image.jpg"
```

**Example with Python:**
```python
import requests

url = "http://localhost:8000/classify"
files = {"file": open("image.jpg", "rb")}
response = requests.post(url, files=files)
print(response.json())
```

**Response:**
```json
{
  "predicted_class": "cat",
  "confidence": 0.87,
  "all_predictions": {
    "airplane": 0.01,
    "automobile": 0.02,
    "bird": 0.03,
    "cat": 0.87,
    "deer": 0.01,
    "dog": 0.04,
    "frog": 0.01,
    "horse": 0.01,
    "ship": 0.00,
    "truck": 0.00
  },
  "image_size": [640, 480]
}
```

### 3. Batch Classification

```bash
POST http://localhost:8000/classify_batch
Content-Type: multipart/form-data
```

Upload multiple images (max 10) for batch processing.

### 4. Get Available Classes

```bash
GET http://localhost:8000/classes
```

**Response:**
```json
{
  "classes": ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"],
  "total_classes": 10
}
```

### 5. Interactive API Documentation

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

## 🐳 Docker Deployment

### Using Docker

```bash
# Build image
docker build -t cnn-classifier .

# Run container
docker run -d -p 8000:8000 --name cnn-api cnn-classifier

# Check logs
docker logs -f cnn-api

# Stop container
docker stop cnn-api
```

### Using Docker Compose

```bash
# Start services
docker-compose up -d

# View logs
docker-compose logs -f

# Stop services
docker-compose down
```

## 🧪 Testing

### Automated Testing

```bash
python test_api.py
```

**Test Coverage:**
- ✅ Health check endpoint
- ✅ Get classes endpoint
- ✅ Single image classification
- ✅ Batch image classification

### Manual Testing

```python
import requests
from PIL import Image
import io

# Create test image
img = Image.new('RGB', (200, 200), color='blue')
img_bytes = io.BytesIO()
img.save(img_bytes, format='JPEG')
img_bytes.seek(0)

# Send request
url = "http://localhost:8000/classify"
files = {"file": ("test.jpg", img_bytes, "image/jpeg")}
response = requests.post(url, files=files)

# Print results
print(response.json())
```

## 📊 Model Details

### Architecture Verification

```python
from app.assignment_cnn import AssignmentCNN
import torch

# Create model
model = AssignmentCNN()

# Test with 64×64 input
sample_input = torch.randn(1, 3, 64, 64)
output = model(sample_input)

print(f"Input shape: {sample_input.shape}")   # [1, 3, 64, 64]
print(f"Output shape: {output.shape}")         # [1, 10]
print(model)
```

### Training Script Usage

```python
from train_assignment_model import train_assignment_model

# Train with custom parameters
model, accuracy = train_assignment_model(
    epochs=10,
    batch_size=32,
    learning_rate=0.001,
    save_path="my_model.pth"
)
```

## 🔧 Configuration

### Dependencies (pyproject.toml + uv.lock)

Dependencies are managed using `uv` package manager:

```toml
[project]
dependencies = [
    "fastapi>=0.104.0",
    "uvicorn[standard]>=0.24.0",
    "torch>=2.0.0",
    "torchvision>=0.15.0",
    "pillow>=10.0.0",
    "numpy>=1.24.0",
    "python-multipart>=0.0.6",
]
```

Exact versions are locked in `uv.lock` for reproducibility.

### Environment Variables

```bash
# Optional: Force CPU usage
export CUDA_VISIBLE_DEVICES=""
```

## 📝 Code Examples

### Load and Use Model

```python
from app.assignment_cnn import get_assignment_model
import torch
from PIL import Image
import torchvision.transforms as transforms

# Load model
model = get_assignment_model(pretrained_path="assignment_cnn_cifar10.pth")
model.eval()

# Prepare image
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

image = Image.open("test.jpg")
image_tensor = transform(image).unsqueeze(0)

# Predict
with torch.no_grad():
    output = model(image_tensor)
    probabilities = torch.nn.functional.softmax(output, dim=1)
    predicted_class = torch.argmax(probabilities, dim=1).item()

print(f"Predicted class: {predicted_class}")
```

### API Client

```python
import requests

class CNNClassifierClient:
    def __init__(self, base_url="http://localhost:8000"):
        self.base_url = base_url
    
    def classify(self, image_path):
        url = f"{self.base_url}/classify"
        with open(image_path, "rb") as f:
            files = {"file": f}
            response = requests.post(url, files=files)
        return response.json()
    
    def health_check(self):
        url = f"{self.base_url}/health"
        response = requests.get(url)
        return response.json()

# Usage
client = CNNClassifierClient()
result = client.classify("image.jpg")
print(result["predicted_class"])
```

## 🐛 Troubleshooting

### Issue: Model not loading

```bash
# Check if model file exists
ls -lh assignment_cnn_cifar10.pth
# Should show: ~3.2 MB

# Verify it's in the correct location
pwd
```

### Issue: Import errors

```bash
# Reinstall dependencies with uv
uv sync --reinstall
```

### Issue: Port already in use

```bash
# Use different port
uvicorn app.main:app --port 8001

# Or kill existing process
lsof -ti:8000 | xargs kill -9
```

### Issue: CUDA out of memory

The model uses CPU by default. If you enabled CUDA:

```python
# In train_assignment_model.py, force CPU:
device = torch.device("cpu")
```

## 📈 Performance Notes

### Why 65% Accuracy?

This is expected for the assignment specification:
1. **Simple architecture**: Only 2 convolutional layers
2. **No regularization**: No BatchNorm or Dropout
3. **Overfitting**: Train accuracy (94%) >> Test accuracy (65%)
4. **64×64 input**: Requires more parameters than available

This demonstrates understanding of:
- Basic CNN architecture
- The importance of regularization
- Trade-offs between model complexity and performance

## 🎓 CIFAR-10 Classes

The model can classify 10 categories:

1. **airplane** ✈️
2. **automobile** 🚗
3. **bird** 🐦
4. **cat** 🐱
5. **deer** 🦌
6. **dog** 🐶
7. **frog** 🐸
8. **horse** 🐴
9. **ship** 🚢
10. **truck** 🚚

## 📄 License

This project is for educational purposes as part of Columbia University coursework.


---

## Quick Reference Commands

```bash
# Install using uv
uv sync

# Train (already done)
uv run python train_assignment_model.py

# Start API
uv run uvicorn app.main:app --port 8000

# Test API
uv run python test_api.py

# Docker
docker-compose up -d

# Interactive docs
open http://localhost:8000/docs
```

**Status**: ✅ Ready to Use
