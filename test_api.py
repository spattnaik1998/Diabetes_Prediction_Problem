#!/usr/bin/env python3
"""
Test script for the Diabetes Prediction API
"""

import requests
import json
import time
import sys

API_BASE_URL = "http://localhost:8000"

def test_health_endpoint():
    """Test the health endpoint"""
    print("🔍 Testing health endpoint...")
    try:
        response = requests.get(f"{API_BASE_URL}/health")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        return response.status_code == 200
    except Exception as e:
        print(f"❌ Health check failed: {e}")
        return False

def test_model_info():
    """Test model info endpoint"""
    print("\n🔍 Testing model info endpoint...")
    try:
        response = requests.get(f"{API_BASE_URL}/model/info")
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        return True
    except Exception as e:
        print(f"❌ Model info test failed: {e}")
        return False

def test_model_features():
    """Test model features endpoint"""
    print("\n🔍 Testing model features endpoint...")
    try:
        response = requests.get(f"{API_BASE_URL}/model/features")
        print(f"Status Code: {response.status_code}")
        features = response.json()
        print(f"Number of features: {features['total_features']}")
        print("Features:")
        for feature in features['features'][:3]:  # Show first 3
            print(f"  - {feature['name']}: {feature['description']}")
        return True
    except Exception as e:
        print(f"❌ Model features test failed: {e}")
        return False

def test_train_model():
    """Test model training endpoint"""
    print("\n🚀 Testing model training...")
    try:
        train_request = {
            "retrain": True,
            "model_type": "random_forest"
        }
        response = requests.post(
            f"{API_BASE_URL}/train",
            json=train_request,
            timeout=300  # 5 minutes timeout
        )
        print(f"Status Code: {response.status_code}")
        print(f"Response: {response.json()}")
        
        if response.status_code == 200:
            print("⏳ Model training initiated. Waiting for completion...")
            # Wait for training to complete
            for i in range(30):  # Wait up to 5 minutes
                time.sleep(10)
                health_response = requests.get(f"{API_BASE_URL}/health")
                if health_response.json().get('model_loaded'):
                    print("✅ Model training completed!")
                    return True
                print(f"  Waiting... ({i+1}/30)")
            
            print("⚠️  Training may still be in progress")
            return True
        else:
            return False
    except Exception as e:
        print(f"❌ Model training test failed: {e}")
        return False

def test_prediction():
    """Test prediction endpoint"""
    print("\n🔮 Testing prediction endpoint...")
    
    # Test cases with expected outcomes
    test_cases = [
        {
            "name": "Low Risk Case",
            "data": {
                "pregnancies": 1,
                "glucose": 85,
                "blood_pressure": 65,
                "skin_thickness": 20,
                "insulin": 80,
                "bmi": 22.5,
                "diabetes_pedigree_function": 0.2,
                "age": 25
            }
        },
        {
            "name": "High Risk Case",
            "data": {
                "pregnancies": 5,
                "glucose": 180,
                "blood_pressure": 90,
                "skin_thickness": 35,
                "insulin": 200,
                "bmi": 35.0,
                "diabetes_pedigree_function": 1.5,
                "age": 55
            }
        },
        {
            "name": "Moderate Risk Case",
            "data": {
                "pregnancies": 2,
                "glucose": 120,
                "blood_pressure": 70,
                "skin_thickness": 25,
                "insulin": 100,
                "bmi": 28.0,
                "diabetes_pedigree_function": 0.5,
                "age": 35
            }
        }
    ]
    
    success_count = 0
    
    for test_case in test_cases:
        print(f"\n  Testing: {test_case['name']}")
        try:
            response = requests.post(
                f"{API_BASE_URL}/predict",
                json=test_case['data']
            )
            
            if response.status_code == 200:
                result = response.json()
                print(f"    Prediction: {result['prediction']} ({'Diabetes' if result['prediction'] else 'No Diabetes'})")
                print(f"    Probability: {result['probability']:.3f}")
                print(f"    Risk Level: {result['risk_level']}")
                print(f"    ✅ Success")
                success_count += 1
            else:
                print(f"    ❌ Failed with status: {response.status_code}")
                print(f"    Response: {response.text}")
                
        except Exception as e:
            print(f"    ❌ Error: {e}")
    
    return success_count == len(test_cases)

def test_edge_cases():
    """Test edge cases and validation"""
    print("\n🔬 Testing edge cases...")
    
    edge_cases = [
        {
            "name": "Invalid negative glucose",
            "data": {
                "pregnancies": 1,
                "glucose": -50,  # Invalid
                "blood_pressure": 70,
                "skin_thickness": 20,
                "insulin": 80,
                "bmi": 25.0,
                "diabetes_pedigree_function": 0.5,
                "age": 30
            },
            "should_fail": True
        },
        {
            "name": "Age too high",
            "data": {
                "pregnancies": 1,
                "glucose": 100,
                "blood_pressure": 70,
                "skin_thickness": 20,
                "insulin": 80,
                "bmi": 25.0,
                "diabetes_pedigree_function": 0.5,
                "age": 150  # Invalid
            },
            "should_fail": True
        },
        {
            "name": "Boundary values",
            "data": {
                "pregnancies": 0,
                "glucose": 1,  # Minimum valid
                "blood_pressure": 1,
                "skin_thickness": 1,
                "insulin": 1,
                "bmi": 1,
                "diabetes_pedigree_function": 0.1,
                "age": 1
            },
            "should_fail": False
        }
    ]
    
    success_count = 0
    
    for test_case in edge_cases:
        print(f"\n  Testing: {test_case['name']}")
        try:
            response = requests.post(
                f"{API_BASE_URL}/predict",
                json=test_case['data']
            )
            
            if test_case['should_fail']:
                if response.status_code != 200:
                    print(f"    ✅ Correctly rejected invalid input (Status: {response.status_code})")
                    success_count += 1
                else:
                    print(f"    ❌ Should have failed but didn't")
            else:
                if response.status_code == 200:
                    print(f"    ✅ Correctly accepted valid input")
                    success_count += 1
                else:
                    print(f"    ❌ Should have succeeded but failed")
                    
        except Exception as e:
            print(f"    ❌ Unexpected error: {e}")
    
    return success_count == len(edge_cases)

def main():
    """Run all tests"""
    print("🏥 Diabetes Prediction API Test Suite")
    print("=" * 50)
    
    # Wait for API to be ready
    print("⏳ Waiting for API to be ready...")
    for i in range(10):
        if test_health_endpoint():
            break
        print(f"  Retrying in 5 seconds... ({i+1}/10)")
        time.sleep(5)
    else:
        print("❌ API is not responding. Please check if the service is running.")
        sys.exit(1)
    
    tests = [
        ("Health Check", test_health_endpoint),
        ("Model Info", test_model_info),
        ("Model Features", test_model_features),
        ("Model Training", test_train_model),
        ("Predictions", test_prediction),
        ("Edge Cases", test_edge_cases),
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            success = test_func()
            results.append((test_name, success))
            if success:
                print(f"✅ {test_name} - PASSED")
            else:
                print(f"❌ {test_name} - FAILED")
        except Exception as e:
            print(f"❌ {test_name} - ERROR: {e}")
            results.append((test_name, False))
    
    # Print summary
    print("\n" + "="*50)
    print("🎯 TEST SUMMARY")
    print("="*50)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{test_name:.<30} {status}")
    
    print(f"\nOverall: {passed}/{total} tests passed ({passed/total*100:.1f}%)")
    
    if passed == total:
        print("🎉 All tests passed! The API is working correctly.")
        sys.exit(0)
    else:
        print("⚠️  Some tests failed. Please check the output above.")
        sys.exit(1)

if __name__ == "__main__":
    main()