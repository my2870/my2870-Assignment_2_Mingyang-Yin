"""
CNN Model for Assignment 2 - Exact Architecture as Specified
Input: 64×64×3 RGB images
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AssignmentCNN(nn.Module):
    """
    CNN Architecture exactly as specified in Assignment 2
    
    Architecture:
    - Input: 64×64×3 RGB image
    - Conv2D: 16 filters, 3×3, stride 1, padding 1, ReLU
    - MaxPool2D: 2×2, stride 2
    - Conv2D: 32 filters, 3×3, stride 1, padding 1, ReLU
    - MaxPool2D: 2×2, stride 2
    - Flatten
    - FC: 100 units, ReLU
    - FC: 10 units (output classes)
    """
    
    def __init__(self, num_classes=10):
        super(AssignmentCNN, self).__init__()
        
        # Layer 1: Conv2D with 16 filters, kernel 3×3, stride 1, padding 1
        # Input: (3, 64, 64) -> Output: (16, 64, 64)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, 
                               kernel_size=3, stride=1, padding=1)
        
        # Layer 2: MaxPooling 2×2, stride 2
        # Input: (16, 64, 64) -> Output: (16, 32, 32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Layer 3: Conv2D with 32 filters, kernel 3×3, stride 1, padding 1
        # Input: (16, 32, 32) -> Output: (32, 32, 32)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32,
                               kernel_size=3, stride=1, padding=1)
        
        # Layer 4: MaxPooling 2×2, stride 2
        # Input: (32, 32, 32) -> Output: (32, 16, 16)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # After pooling: 32 * 16 * 16 = 8192 features
        
        # Layer 5: Flatten (handled in forward)
        
        # Layer 6: Fully connected with 100 units
        self.fc1 = nn.Linear(32 * 16 * 16, 100)
        
        # Layer 7: Output layer with num_classes units
        self.fc2 = nn.Linear(100, num_classes)
    
    def forward(self, x):
        """
        Forward pass through the network
        
        Args:
            x: Input tensor of shape (batch_size, 3, 64, 64)
            
        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        # Conv layer 1 + ReLU + MaxPool
        x = self.conv1(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        # Conv layer 2 + ReLU + MaxPool
        x = self.conv2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        # Flatten
        x = x.view(-1, 32 * 16 * 16)
        
        # Fully connected layer 1 + ReLU
        x = self.fc1(x)
        x = F.relu(x)
        
        # Output layer
        x = self.fc2(x)
        
        return x


# CIFAR-10 class names
CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck"
]


def get_assignment_model(num_classes=10, pretrained_path=None):
    """
    Factory function to create the assignment-specified model
    
    Args:
        num_classes: Number of output classes (default: 10 for CIFAR-10)
        pretrained_path: Path to pretrained weights file (.pth)
        
    Returns:
        Model instance (with loaded weights if pretrained_path provided)
    """
    model = AssignmentCNN(num_classes=num_classes)
    
    # Load pretrained weights if provided
    if pretrained_path:
        model.load_state_dict(torch.load(pretrained_path, map_location=torch.device('cpu')))
        model.eval()  # Set to evaluation mode
    
    return model


if __name__ == "__main__":
    # Test the model
    model = AssignmentCNN()
    print("Assignment CNN Architecture:")
    print(model)
    print("\n" + "="*60)
    
    # Test with a sample input
    sample_input = torch.randn(1, 3, 64, 64)
    output = model(sample_input)
    print(f"Input shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: torch.Size([1, 10])")
    print(f"Match: {output.shape == torch.Size([1, 10])}")


