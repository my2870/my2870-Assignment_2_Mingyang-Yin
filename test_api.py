"""
Test script for CNN Image Classifier API
Tests all endpoints and provides example usage
"""

import requests
import io
from PIL import Image
import json


BASE_URL = "http://localhost:8000"


def test_health_check():
    """Test health check endpoint"""
    print("\n" + "="*60)
    print("Testing Health Check Endpoint")
    print("="*60)
    
    try:
        response = requests.get(f"{BASE_URL}/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {json.dumps(response.json(), indent=2)}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_get_classes():
    """Test get classes endpoint"""
    print("\n" + "="*60)
    print("Testing Get Classes Endpoint")
    print("="*60)
    
    try:
        response = requests.get(f"{BASE_URL}/classes")
        print(f"Status Code: {response.status_code}")
        data = response.json()
        print(f"Available Classes: {data['classes']}")
        print(f"Total Classes: {data['total_classes']}")
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def create_test_image(color='red', size=(64, 64)):
    """Create a simple test image"""
    colors = {
        'red': (255, 0, 0),
        'green': (0, 255, 0),
        'blue': (0, 0, 255),
        'yellow': (255, 255, 0),
        'purple': (128, 0, 128),
        'orange': (255, 165, 0)
    }
    
    img = Image.new('RGB', size, color=colors.get(color, (255, 255, 255)))
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='JPEG')
    img_bytes.seek(0)
    return img_bytes


def test_classify_single_image():
    """Test single image classification"""
    print("\n" + "="*60)
    print("Testing Single Image Classification")
    print("="*60)
    
    try:
        # Create a test image
        img_bytes = create_test_image('blue', size=(100, 100))
        
        # Send request
        files = {"file": ("test.jpg", img_bytes, "image/jpeg")}
        response = requests.post(f"{BASE_URL}/classify", files=files)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"\nPredicted Class: {data['predicted_class']}")
            print(f"Confidence: {data['confidence']:.2%}")
            print(f"Original Image Size: {data['image_size']}")
            print(f"\nTop 3 Predictions:")
            
            # Sort predictions by probability
            sorted_preds = sorted(
                data['all_predictions'].items(),
                key=lambda x: x[1],
                reverse=True
            )[:3]
            
            for i, (cls, prob) in enumerate(sorted_preds, 1):
                print(f"  {i}. {cls:12s}: {prob:.2%}")
        else:
            print(f"Error Response: {response.text}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_classify_batch():
    """Test batch image classification"""
    print("\n" + "="*60)
    print("Testing Batch Image Classification")
    print("="*60)
    
    try:
        # Create multiple test images
        colors = ['red', 'green', 'blue']
        files = []
        
        for i, color in enumerate(colors):
            img_bytes = create_test_image(color, size=(80, 80))
            files.append(("files", (f"test_{color}.jpg", img_bytes, "image/jpeg")))
        
        # Send request
        response = requests.post(f"{BASE_URL}/classify_batch", files=files)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"Total Processed: {data['total_processed']}")
            print("\nResults:")
            
            for result in data['results']:
                if 'error' in result:
                    print(f"  {result['filename']}: ERROR - {result['error']}")
                else:
                    cls_data = result['classification']
                    print(f"  {result['filename']}: {cls_data['predicted_class']} "
                          f"({cls_data['confidence']:.2%})")
        else:
            print(f"Error Response: {response.text}")
        
        return response.status_code == 200
    except Exception as e:
        print(f"Error: {e}")
        return False


def test_with_actual_image(image_path):
    """Test with an actual image file"""
    print("\n" + "="*60)
    print(f"Testing with Actual Image: {image_path}")
    print("="*60)
    
    try:
        with open(image_path, 'rb') as f:
            files = {"file": f}
            response = requests.post(f"{BASE_URL}/classify", files=files)
        
        print(f"Status Code: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"\nPredicted Class: {data['predicted_class']}")
            print(f"Confidence: {data['confidence']:.2%}")
            print(f"Image Size: {data['image_size']}")
            
            print(f"\nAll Predictions:")
            sorted_preds = sorted(
                data['all_predictions'].items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            for cls, prob in sorted_preds:
                bar = '█' * int(prob * 50)
                print(f"  {cls:12s}: {bar} {prob:.2%}")
        else:
            print(f"Error Response: {response.text}")
        
        return response.status_code == 200
    except FileNotFoundError:
        print(f"Error: File not found - {image_path}")
        return False
    except Exception as e:
        print(f"Error: {e}")
        return False


def run_all_tests():
    """Run all API tests"""
    print("\n" + "="*60)
    print("CNN Image Classifier API - Test Suite")
    print("="*60)
    print(f"Testing API at: {BASE_URL}")
    
    results = {
        "Health Check": test_health_check(),
        "Get Classes": test_get_classes(),
        "Single Image Classification": test_classify_single_image(),
        "Batch Classification": test_classify_batch()
    }
    
    # Summary
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{test_name:30s}: {status}")
    
    total = len(results)
    passed = sum(results.values())
    print(f"\nTotal: {passed}/{total} tests passed")
    
    return all(results.values())


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Test with specific image file
        image_path = sys.argv[1]
        test_with_actual_image(image_path)
    else:
        # Run all tests
        success = run_all_tests()
        sys.exit(0 if success else 1)


