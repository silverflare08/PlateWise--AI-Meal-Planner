"""
Interactive Demo Script
Showcases the diet recommendation model
"""

import sys
import os

# Add paths
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from inference.predictor import DietPredictor

def print_header(text):
    """Print formatted header"""
    print("\n" + "="*60)
    print(text.center(60))
    print("="*60 + "\n")

def demo_basic():
    """Demo 1: Basic meal plan"""
    print_header("DEMO 1: Basic Meal Plan")
    
    print("Generating 3-meal plan for 150g protein...")
    print("Ingredients: Chicken, Rice, Broccoli, Eggs, Salmon\n")
    
    result = predictor.predict(
        ingredients=["Chicken Breast", "Brown Rice", "Broccoli", "Eggs", "Salmon"],
        protein_target=150,
        num_meals=3,
        diet_type="none"
    )
    
    print(result)
    input("\nPress Enter to continue...")

def demo_vegetarian():
    """Demo 2: Vegetarian diet"""
    print_header("DEMO 2: Vegetarian Diet")
    
    print("Generating vegetarian meal plan...")
    print("Ingredients: Eggs, Tofu, Quinoa, Lentils, Spinach, Almonds\n")
    
    result = predictor.predict(
        ingredients=["Eggs", "Greek Yogurt", "Tofu", "Quinoa", "Lentils", "Spinach", "Almonds"],
        protein_target=120,
        num_meals=3,
        diet_type="vegetarian"
    )
    
    print(result)
    input("\nPress Enter to continue...")

def demo_high_protein():
    """Demo 3: High protein"""
    print_header("DEMO 3: High Protein (200g)")
    
    print("Generating 4-meal plan for 200g protein...")
    print("Ingredients: Chicken, Tuna, Eggs, Greek Yogurt, Cottage Cheese\n")
    
    result = predictor.predict(
        ingredients=["Chicken Breast", "Tuna", "Eggs", "Greek Yogurt", 
                    "Cottage Cheese", "Almonds", "Broccoli"],
        protein_target=200,
        num_meals=4,
        diet_type="high_protein"
    )
    
    print(result)
    input("\nPress Enter to continue...")

def demo_custom():
    """Demo 4: Custom input"""
    print_header("DEMO 4: Your Custom Meal Plan")
    
    print("Available ingredients:")
    ingredients_list = [
        "Chicken Breast", "Salmon", "Eggs", "Greek Yogurt", "Tofu",
        "Brown Rice", "Quinoa", "Sweet Potato", "Oats",
        "Broccoli", "Spinach", "Bell Peppers", "Carrots",
        "Avocado", "Almonds", "Olive Oil"
    ]
    
    for i, ing in enumerate(ingredients_list, 1):
        print(f"{i}. {ing}")
    
    # Get user input
    print("\nEnter ingredient numbers (comma-separated, e.g., 1,2,3,4,5):")
    selected_nums = input("> ").strip().split(',')
    
    try:
        selected_ingredients = [ingredients_list[int(n.strip())-1] for n in selected_nums]
    except:
        print("Invalid input. Using defaults.")
        selected_ingredients = ["Chicken Breast", "Brown Rice", "Broccoli", "Eggs"]
    
    protein = input("Protein target (80-200g, default 150): ").strip()
    protein_target = int(protein) if protein else 150
    
    meals = input("Number of meals (2-5, default 3): ").strip()
    num_meals = int(meals) if meals else 3
    
    print("\nGenerating your custom meal plan...\n")
    
    result = predictor.predict(
        ingredients=selected_ingredients,
        protein_target=protein_target,
        num_meals=num_meals,
        diet_type="none"
    )
    
    print(result)
    input("\nPress Enter to finish...")

def main():
    """Run all demos"""
    print_header("🥗 AI Diet Planner - Interactive Demo")
    
    print("This demo showcases the specialized Small Language Model")
    print("trained for personalized meal planning.")
    print("\nFeatures:")
    print("- Runs 100% offline on CPU")
    print("- No external API calls")
    print("- Generates plans in 2-4 seconds")
    print("\nPress Enter to start...")
    input()
    
    # Load model
    print("\n⏳ Loading model...")
    global predictor
    
    try:
        MODEL_PATH = os.environ.get(
            "MODEL_PATH", 
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "diet-gpt2-lora")
        )
        predictor = DietPredictor(MODEL_PATH)
        print("✅ Model loaded!\n")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        print("\nMake sure you have:")
        print("1. Trained the model (python training/train_model.py)")
        print("2. Or downloaded pre-trained weights")
        return
    
    # Run demos
    try:
        demo_basic()
        demo_vegetarian()
        demo_high_protein()
        demo_custom()
        
        print_header("Demo Complete!")
        print("✨ All demos finished successfully!")
        print("\nNext steps:")
        print("1. Try the Streamlit app: streamlit run inference/app_streamlit.py")
        print("2. Try the API: python inference/app_fastapi.py")
        print("3. Customize for your needs!")
        
    except KeyboardInterrupt:
        print("\n\nDemo interrupted. Goodbye!")
    except Exception as e:
        print(f"\n❌ Error during demo: {e}")

if __name__ == "__main__":
    main()
