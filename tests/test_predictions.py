"""
Test Suite for Diet Recommendation Model
Validates model predictions and output quality
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from inference.predictor import DietPredictor
import re

def test_model_loading():
    """Test that model loads correctly"""
    print("\n" + "="*60)
    print("TEST 1: Model Loading")
    print("="*60)
    
    try:
        MODEL_PATH = "../model/diet-gpt2-lora"
        predictor = DietPredictor(MODEL_PATH)
        print("✅ Model loaded successfully")
        return predictor
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return None

def test_basic_prediction(predictor):
    """Test basic meal plan generation"""
    print("\n" + "="*60)
    print("TEST 2: Basic Prediction")
    print("="*60)
    
    try:
        result = predictor.predict(
            ingredients=["Chicken Breast", "Brown Rice", "Broccoli", "Eggs", "Salmon"],
            protein_target=150,
            num_meals=3,
            diet_type="none"
        )
        
        print("Input:")
        print("- Ingredients: Chicken Breast, Brown Rice, Broccoli, Eggs, Salmon")
        print("- Protein: 150g")
        print("- Meals: 3")
        print("\nOutput:")
        print(result[:500] + "..." if len(result) > 500 else result)
        
        # Validate output structure
        assert "**" in result, "Missing meal headers"
        assert "protein" in result.lower(), "Missing protein information"
        print("\n✅ Basic prediction works")
        return True
        
    except Exception as e:
        print(f"❌ Prediction failed: {e}")
        return False

def test_vegetarian_diet(predictor):
    """Test vegetarian diet restriction"""
    print("\n" + "="*60)
    print("TEST 3: Vegetarian Diet")
    print("="*60)
    
    try:
        result = predictor.predict(
            ingredients=["Eggs", "Greek Yogurt", "Lentils", "Quinoa", "Spinach", "Almonds"],
            protein_target=120,
            num_meals=3,
            diet_type="vegetarian"
        )
        
        # Check no meat in output
        meat_words = ["chicken", "beef", "salmon", "tuna", "turkey"]
        has_meat = any(word in result.lower() for word in meat_words)
        
        if has_meat:
            print("❌ Found meat in vegetarian plan")
            return False
        
        print("✅ Vegetarian diet respected")
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def test_high_protein(predictor):
    """Test high protein target"""
    print("\n" + "="*60)
    print("TEST 4: High Protein Target (200g)")
    print("="*60)
    
    try:
        result = predictor.predict(
            ingredients=["Chicken Breast", "Tuna", "Eggs", "Greek Yogurt", 
                        "Cottage Cheese", "Protein Powder", "Almonds"],
            protein_target=200,
            num_meals=4,
            diet_type="high_protein"
        )
        
        # Try to extract total protein
        protein_match = re.search(r'DAILY TOTALS.*?(\d+\.?\d*)g protein', result, re.IGNORECASE)
        
        if protein_match:
            total_protein = float(protein_match.group(1))
            print(f"\nTotal protein generated: {total_protein}g (target: 200g)")
            
            if abs(total_protein - 200) <= 20:  # Within 20g tolerance
                print("✅ High protein target achieved")
                return True
            else:
                print("⚠️  Protein total outside tolerance")
                return False
        else:
            print("⚠️  Could not parse protein total")
            return False
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False

def test_parsing(predictor):
    """Test meal plan parsing"""
    print("\n" + "="*60)
    print("TEST 5: Output Parsing")
    print("="*60)
    
    try:
        result = predictor.predict(
            ingredients=["Chicken Breast", "Brown Rice", "Broccoli"],
            protein_target=150,
            num_meals=3,
            diet_type="none"
        )
        
        parsed = predictor.parse_meal_plan(result)
        
        print(f"Parsed {len(parsed['meals'])} meals")
        print(f"Daily totals: {parsed['totals']}")
        
        if len(parsed['meals']) >= 2:
            print("✅ Parsing works correctly")
            return True
        else:
            print("❌ Parsing failed - not enough meals")
            return False
        
    except Exception as e:
        print(f"❌ Parsing test failed: {e}")
        return False

def test_multiple_diet_types(predictor):
    """Test all diet types"""
    print("\n" + "="*60)
    print("TEST 6: All Diet Types")
    print("="*60)
    
    diet_types = ["none", "vegetarian", "vegan", "keto"]
    results = {}
    
    for diet in diet_types:
        try:
            result = predictor.predict(
                ingredients=["Tofu", "Quinoa", "Avocado", "Almonds", "Spinach", 
                            "Chickpeas", "Olive Oil", "Sweet Potato"],
                protein_target=120,
                num_meals=3,
                diet_type=diet
            )
            results[diet] = "✅ Pass"
            print(f"{diet.capitalize()}: ✅")
        except Exception as e:
            results[diet] = f"❌ Fail: {e}"
            print(f"{diet.capitalize()}: ❌")
    
    all_passed = all("✅" in v for v in results.values())
    return all_passed

def run_all_tests():
    """Run complete test suite"""
    print("\n" + "="*60)
    print("DIET RECOMMENDATION MODEL - TEST SUITE")
    print("="*60)
    
    # Load model
    predictor = test_model_loading()
    if predictor is None:
        print("\n❌ Cannot proceed - model loading failed")
        return
    
    # Run tests
    tests = [
        ("Basic Prediction", lambda: test_basic_prediction(predictor)),
        ("Vegetarian Diet", lambda: test_vegetarian_diet(predictor)),
        ("High Protein", lambda: test_high_protein(predictor)),
        ("Output Parsing", lambda: test_parsing(predictor)),
        ("All Diet Types", lambda: test_multiple_diet_types(predictor)),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ {test_name} crashed: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    for test_name, passed in results:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{test_name}: {status}")
    
    total = len(results)
    passed = sum(1 for _, p in results if p)
    
    print(f"\nTotal: {passed}/{total} tests passed ({passed/total*100:.0f}%)")
    
    if passed == total:
        print("\n🎉 All tests passed!")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")

if __name__ == "__main__":
    run_all_tests()
