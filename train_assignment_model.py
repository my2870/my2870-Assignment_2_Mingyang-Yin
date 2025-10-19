"""
Training Script for Assignment 2 CNN
Uses the EXACT architecture specified in the assignment
Input: 64×64×3 (CIFAR-10 resized from 32×32 to 64×64)
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from app.assignment_cnn import AssignmentCNN, CIFAR10_CLASSES


def train_assignment_model(
    epochs=10,
    batch_size=32,
    learning_rate=0.001,
    save_path="assignment_cnn_cifar10.pth",
    device=None
):
    """
    Train the Assignment 2 CNN model on CIFAR-10 dataset
    
    Args:
        epochs: Number of training epochs
        batch_size: Batch size for training
        learning_rate: Learning rate for optimizer
        save_path: Path to save trained model weights
        device: Device to train on (cuda/cpu), auto-detected if None
    """
    
    # Auto-detect device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("="*70)
    print("ASSIGNMENT 2 - CNN Training")
    print("="*70)
    print(f"Training on device: {device}")
    print(f"Epochs: {epochs}, Batch size: {batch_size}, LR: {learning_rate}")
    print("="*70)
    
    # IMPORTANT: Resize CIFAR-10 from 32×32 to 64×64 as required
    transform_train = transforms.Compose([
        transforms.Resize((64, 64)),  # Resize to 64×64 as specified
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    transform_test = transforms.Compose([
        transforms.Resize((64, 64)),  # Resize to 64×64
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    print("Loading CIFAR-10 dataset...")
    print("Resizing images from 32×32 to 64×64 as per assignment specs...")
    
    train_dataset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=True, 
        download=True, 
        transform=transform_train
    )
    
    test_dataset = torchvision.datasets.CIFAR10(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform_test
    )
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    print("="*70)
    
    # Initialize model with assignment architecture
    model = AssignmentCNN(num_classes=10)
    model = model.to(device)
    
    print("Model Architecture (Assignment Specification):")
    print(model)
    print("="*70)
    
    # Verify input/output shapes
    sample_input = torch.randn(1, 3, 64, 64).to(device)
    sample_output = model(sample_input)
    print(f"✓ Input shape verified: {sample_input.shape}")
    print(f"✓ Output shape verified: {sample_output.shape}")
    print("="*70)
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    
    # Training loop
    print("Starting training...")
    print("="*70)
    
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for i, data in enumerate(train_loader, 0):
            inputs, labels = data
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Zero gradients
            optimizer.zero_grad()
            
            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Print progress every 100 batches
            if i % 100 == 99:
                accuracy = 100 * correct / total
                avg_loss = running_loss / 100
                print(f"[Epoch {epoch + 1:2d}, Batch {i + 1:4d}] "
                      f"Loss: {avg_loss:.3f}, Accuracy: {accuracy:.2f}%")
                running_loss = 0.0
        
        # Evaluate on test set after each epoch
        test_accuracy = evaluate_model(model, test_loader, device)
        print(f"Epoch {epoch + 1} completed. Test Accuracy: {test_accuracy:.2f}%")
        print("-"*70)
    
    print("="*70)
    print("Training Completed!")
    print("="*70)
    
    # Final evaluation
    final_accuracy = evaluate_model(model, test_loader, device)
    print(f"Final Test Accuracy: {final_accuracy:.2f}%")
    
    # Evaluate per class
    print("\nPer-class accuracy:")
    print("-"*40)
    evaluate_per_class(model, test_loader, device)
    
    # Save the model
    torch.save(model.state_dict(), save_path)
    print("="*70)
    print(f"✓ Model weights saved to: {save_path}")
    print("="*70)
    
    return model, final_accuracy


def evaluate_model(model, test_loader, device):
    """Evaluate model accuracy on test set"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    accuracy = 100 * correct / total
    return accuracy


def evaluate_per_class(model, test_loader, device):
    """Evaluate per-class accuracy"""
    model.eval()
    class_correct = [0] * 10
    class_total = [0] * 10
    
    with torch.no_grad():
        for data in test_loader:
            images, labels = data
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            for i in range(len(labels)):
                label = labels[i].item()
                class_correct[label] += (predicted[i] == labels[i]).item()
                class_total[label] += 1
    
    for i in range(10):
        accuracy = 100 * class_correct[i] / class_total[i]
        print(f"{CIFAR10_CLASSES[i]:12s}: {accuracy:.2f}%")
    
    overall = 100 * sum(class_correct) / sum(class_total)
    print("-"*40)
    print(f"Overall     : {overall:.2f}%")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("ASSIGNMENT 2 - Training CNN on CIFAR-10 (64×64)")
    print("="*70)
    print("Architecture: Exactly as specified in assignment")
    print("Dataset: CIFAR-10 (resized to 64×64)")
    print("="*70 + "\n")
    
    model, accuracy = train_assignment_model(
        epochs=10,
        batch_size=32,
        learning_rate=0.001,
        save_path="assignment_cnn_cifar10.pth"
    )
    
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    print(f"✓ Model trained successfully")
    print(f"✓ Final accuracy: {accuracy:.2f}%")
    print(f"✓ Model saved: assignment_cnn_cifar10.pth")
    print(f"✓ Ready for API deployment")
    print("="*70)


