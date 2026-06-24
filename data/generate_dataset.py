"""
Diet Recommendation Dataset Generator
Optimized for quick prototyping - generates 5000-10000 training examples
"""

import json
import random
from typing import List, Dict, Tuple
import itertools

# Compact ingredient database with nutritional info (per 100g unless specified)
INGREDIENTS = {
    # Proteins
    "chicken_breast": {"p": 31, "c": 0, "f": 3.6, "cal": 165},
    "salmon": {"p": 25, "c": 0, "f": 13, "cal": 208},
    "eggs": {"p": 13, "c": 1.1, "f": 11, "cal": 155},  # per 100g (2 large eggs)
    "greek_yogurt": {"p": 10, "c": 3.6, "f": 0.4, "cal": 59},
    "tofu": {"p": 8, "c": 2, "f": 4, "cal": 76},
    "turkey_breast": {"p": 29, "c": 0, "f": 1, "cal": 135},
    "tuna": {"p": 30, "c": 0, "f": 1, "cal": 132},
    "beef_sirloin": {"p": 26, "c": 0, "f": 6, "cal": 158},
    "shrimp": {"p": 24, "c": 0, "f": 0.3, "cal": 99},
    "cottage_cheese": {"p": 11, "c": 3.4, "f": 4.3, "cal": 98},
    "lentils": {"p": 9, "c": 20, "f": 0.4, "cal": 116},
    "chickpeas": {"p": 8.9, "c": 27, "f": 2.6, "cal": 164},
    "black_beans": {"p": 8.9, "c": 23, "f": 0.5, "cal": 132},
    
    # Carbs
    "brown_rice": {"p": 2.6, "c": 23, "f": 0.9, "cal": 111},
    "quinoa": {"p": 4.4, "c": 21, "f": 1.9, "cal": 120},
    "sweet_potato": {"p": 2, "c": 20, "f": 0.1, "cal": 86},
    "oats": {"p": 13, "c": 67, "f": 7, "cal": 389},  # dry weight
    "whole_wheat_bread": {"p": 9, "c": 41, "f": 3, "cal": 247},
    "white_rice": {"p": 2.7, "c": 28, "f": 0.3, "cal": 130},
    "pasta": {"p": 5, "c": 25, "f": 0.9, "cal": 131},
    "banana": {"p": 1.3, "c": 23, "f": 0.3, "cal": 89},
    
    # Vegetables
    "broccoli": {"p": 2.8, "c": 7, "f": 0.4, "cal": 34},
    "spinach": {"p": 2.9, "c": 3.6, "f": 0.4, "cal": 23},
    "bell_peppers": {"p": 1, "c": 6, "f": 0.3, "cal": 31},
    "carrots": {"p": 0.9, "c": 10, "f": 0.2, "cal": 41},
    "tomatoes": {"p": 0.9, "c": 3.9, "f": 0.2, "cal": 18},
    "asparagus": {"p": 2.2, "c": 3.9, "f": 0.1, "cal": 20},
    "cauliflower": {"p": 1.9, "c": 5, "f": 0.3, "cal": 25},
    
    # Healthy Fats
    "avocado": {"p": 2, "c": 9, "f": 15, "cal": 160},
    "almonds": {"p": 21, "c": 22, "f": 50, "cal": 579},
    "olive_oil": {"p": 0, "c": 0, "f": 100, "cal": 884},
    "peanut_butter": {"p": 25, "c": 20, "f": 50, "cal": 588},
}

# Diet types and their excluded ingredients
DIETS = {
    "none": [],
    "vegetarian": ["chicken_breast", "salmon", "tuna", "beef_sirloin", "shrimp", "turkey_breast"],
    "vegan": ["chicken_breast", "salmon", "tuna", "beef_sirloin", "shrimp", "turkey_breast", 
              "eggs", "greek_yogurt", "cottage_cheese"],
    "keto": ["banana", "oats", "whole_wheat_bread", "white_rice", "pasta", "brown_rice"],
    "high_protein": [],  # No restrictions, just high protein foods
}

def format_ingredient_name(name: str) -> str:
    """Convert snake_case to Title Case"""
    return name.replace("_", " ").title()

def calculate_nutrition(meal_ingredients: Dict[str, int]) -> Tuple[float, float, float, int]:
    """Calculate total macros from ingredients (amounts in grams)"""
    p, c, f, cal = 0, 0, 0, 0
    for ing, amount_g in meal_ingredients.items():
        nutrient = INGREDIENTS[ing]
        multiplier = amount_g / 100  # Convert to per-100g basis
        p += nutrient["p"] * multiplier
        c += nutrient["c"] * multiplier
        f += nutrient["f"] * multiplier
        cal += nutrient["cal"] * multiplier
    return round(p, 1), round(c, 1), round(f, 1), int(cal)

def generate_meal(available: List[str], target_protein: float, meal_name: str) -> Dict:
    """Generate a single meal with realistic portions"""
    
    # Categorize available ingredients
    proteins = [i for i in available if INGREDIENTS[i]["p"] > 15]
    carbs = [i for i in available if INGREDIENTS[i]["c"] > 15 and i not in proteins]
    veggies = [i for i in available if INGREDIENTS[i]["cal"] < 50]
    fats = [i for i in available if INGREDIENTS[i]["f"] > 30]
    
    meal_ingredients = {}
    
    # Add main protein (150-250g)
    if proteins:
        main_protein = random.choice(proteins)
        meal_ingredients[main_protein] = random.randint(150, 250)
    
    # Add carb source (100-200g)
    if carbs:
        carb = random.choice(carbs)
        meal_ingredients[carb] = random.randint(80, 150) if "oats" in carb else random.randint(100, 200)
    
    # Add vegetables (100-200g)
    if veggies:
        num_veggies = min(random.randint(1, 2), len(veggies))
        for veggie in random.sample(veggies, num_veggies):
            meal_ingredients[veggie] = random.randint(80, 150)
    
    # Add fat source (10-30g)
    if fats and random.random() > 0.5:
        fat = random.choice(fats)
        meal_ingredients[fat] = random.randint(5, 15) if "oil" in fat else random.randint(15, 30)
    
    p, c, f, cal = calculate_nutrition(meal_ingredients)
    
    return {
        "name": meal_name,
        "ingredients": meal_ingredients,
        "protein": p,
        "carbs": c,
        "fat": f,
        "calories": cal
    }

def generate_daily_plan(ingredients: List[str], protein_target: int, 
                        num_meals: int, diet_type: str) -> Dict:
    """Generate a complete daily meal plan"""
    
    # Filter ingredients based on diet
    excluded = DIETS.get(diet_type, [])
    available = [i for i in ingredients if i not in excluded]
    
    if len(available) < 3:
        return None  # Not enough ingredients
    
    meal_names = ["Breakfast", "Lunch", "Dinner", "Snack 1", "Snack 2", "Pre-Workout", "Post-Workout"]
    selected_meals = meal_names[:num_meals]
    
    protein_per_meal = protein_target / num_meals
    
    meals = []
    total_p, total_c, total_f, total_cal = 0, 0, 0, 0
    
    for meal_name in selected_meals:
        meal = generate_meal(available, protein_per_meal, meal_name)
        meals.append(meal)
        total_p += meal["protein"]
        total_c += meal["carbs"]
        total_f += meal["fat"]
        total_cal += meal["calories"]
    
    return {
        "meals": meals,
        "totals": {
            "protein": round(total_p, 1),
            "carbs": round(total_c, 1),
            "fat": round(total_f, 1),
            "calories": int(total_cal)
        }
    }

def format_output(plan: Dict) -> str:
    """Format meal plan as training output"""
    output = "**DAILY MEAL PLAN**\n\n"
    
    for i, meal in enumerate(plan["meals"], 1):
        output += f"**{meal['name']}**\n"
        for ing, amount in meal["ingredients"].items():
            output += f"- {amount}g {format_ingredient_name(ing)}\n"
        output += f"*Nutrition: {meal['protein']}g protein, {meal['carbs']}g carbs, {meal['fat']}g fat, {meal['calories']} calories*\n\n"
    
    totals = plan["totals"]
    output += f"**DAILY TOTALS:** {totals['protein']}g protein | {totals['carbs']}g carbs | {totals['fat']}g fat | {totals['calories']} calories"
    
    return output

def generate_training_data(num_examples: int = 5000) -> List[Dict]:
    """Generate training dataset"""
    
    dataset = []
    all_ingredients = list(INGREDIENTS.keys())
    
    print(f"Generating {num_examples} training examples...")
    
    for i in range(num_examples):
        # Randomly select 8-15 available ingredients
        num_ingredients = random.randint(8, 15)
        selected_ingredients = random.sample(all_ingredients, num_ingredients)
        
        # Random parameters
        protein_target = random.choice([80, 100, 120, 150, 180, 200])
        num_meals = random.randint(3, 5)
        diet_type = random.choice(list(DIETS.keys()))
        
        # Generate plan
        plan = generate_daily_plan(selected_ingredients, protein_target, num_meals, diet_type)
        
        if plan is None:
            continue
        
        # Format as training example
        input_text = (
            f"Create a {num_meals}-meal plan. "
            f"Protein target: {protein_target}g. "
            f"Diet: {diet_type}. "
            f"Available ingredients: {', '.join([format_ingredient_name(i) for i in selected_ingredients])}."
        )
        
        output_text = format_output(plan)
        
        dataset.append({
            "input": input_text,
            "output": output_text
        })
        
        if (i + 1) % 500 == 0:
            print(f"Generated {i + 1}/{num_examples} examples...")
    
    return dataset

def main():
    """Generate and save dataset"""
    
    # Generate training data
    train_data = generate_training_data(5000)
    
    # Save as JSONL
    output_file = "training_data.jsonl"
    with open(output_file, 'w') as f:
        for example in train_data:
            f.write(json.dumps(example) + '\n')
    
    print(f"\n✅ Generated {len(train_data)} examples")
    print(f"💾 Saved to: {output_file}")
    print(f"\nExample input:")
    print(train_data[0]["input"])
    print(f"\nExample output:")
    print(train_data[0]["output"][:300] + "...")

if __name__ == "__main__":
    main()
