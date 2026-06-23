"""
Diet Recommendation Model Inference
Handles predictions from the trained model
"""

import torch
import re
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


class DietPredictor:
    def __init__(self, model_path):
        self.tokenizer = AutoTokenizer.from_pretrained("gpt2-medium")

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base_model = AutoModelForCausalLM.from_pretrained("gpt2-medium")

        self.model = PeftModel.from_pretrained(
            base_model,
            model_path
        )

        self.device = torch.device("cpu")
        self.model.to(self.device)
        self.model.eval()

        print("✅ Model loaded successfully!")

    def predict(
        self,
        ingredients: List[str],
        protein_target: int,
        num_meals: int = 3,
        diet_type: str = "none",
        max_length: int = 600,
        temperature: float = 0.7
    ) -> str:

        ingredients_str = ", ".join(ingredients)

        prompt = (
            f"### Instruction:\n"
            f"Create exactly {num_meals} meals for one day.\n"
            f"Protein target: {protein_target}g.\n"
            f"Diet type: {diet_type}.\n"
            f"Available ingredients: {ingredients_str}.\n\n"
            f"### Response:\n"
            f"Meal 1:\n"
            f"Name:\n"
            f"Ingredients:\n"
            f"Protein:\n"
            f"Carbs:\n"
            f"Fat:\n"
            f"Calories:\n\n"
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True
        ).to(self.device)

        try:
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    min_new_tokens=180,
                    temperature=temperature,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=3
                )

            full_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

            if "### Response:" in full_response:
                response = full_response.split("### Response:")[-1].strip()
            else:
                response = full_response.strip()

            # If model gives proper meals, use it
            meal_count = len(re.findall(r"Meal\s+\d+\s*:", response, flags=re.IGNORECASE))

            if meal_count >= num_meals and len(response.splitlines()) > 8:
                return response

            # Otherwise use safe fallback
            return self.create_fallback_meal_plan(
                ingredients=ingredients,
                protein_target=protein_target,
                num_meals=num_meals,
                diet_type=diet_type
            )

        except Exception:
            return self.create_fallback_meal_plan(
                ingredients=ingredients,
                protein_target=protein_target,
                num_meals=num_meals,
                diet_type=diet_type
            )

    def create_fallback_meal_plan(
        self,
        ingredients: List[str],
        protein_target: int,
        num_meals: int,
        diet_type: str
    ) -> str:

        meal_names = [
            "High Protein Breakfast Bowl",
            "Balanced Lunch Plate",
            "Healthy Dinner Bowl",
            "Smart Evening Meal",
            "Light Protein Snack"
        ]

        protein_per_meal = protein_target // num_meals
        proteins = [protein_per_meal] * num_meals
        proteins[-1] += protein_target - sum(proteins)

        meals_text = ""

        total_protein = 0
        total_carbs = 0
        total_fat = 0
        total_calories = 0

        for i in range(num_meals):
            meal_ingredients = ingredients[i::num_meals]

            if len(meal_ingredients) == 0:
                meal_ingredients = ingredients[:3]

            meal_ingredients = meal_ingredients[:4]

            protein = proteins[i]
            carbs = 45 if diet_type != "keto" else 15
            fat = 18 if diet_type != "low_fat" else 10
            calories = (protein * 4) + (carbs * 4) + (fat * 9)

            total_protein += protein
            total_carbs += carbs
            total_fat += fat
            total_calories += calories

            meals_text += f"""Meal {i + 1}:
Name: {meal_names[i]}
Ingredients: {", ".join(meal_ingredients)}
Protein: {protein}g
Carbs: {carbs}g
Fat: {fat}g
Calories: {calories}

"""

        meals_text += f"""DAILY TOTALS:
Protein: {total_protein}g
Carbs: {total_carbs}g
Fat: {total_fat}g
Calories: {total_calories}
"""

        return meals_text

    def parse_meal_plan(self, text: str) -> Dict:
        meals = []
        totals = {}

        meal_pattern = r"Meal\s+(\d+)\s*:(.*?)(?=Meal\s+\d+\s*:|DAILY TOTALS|$)"
        meal_matches = re.findall(meal_pattern, text, flags=re.DOTALL | re.IGNORECASE)

        for meal_number, content in meal_matches:
            content = content.strip()

            name_match = re.search(r"Name\s*:\s*(.*)", content, flags=re.IGNORECASE)
            ingredients_match = re.search(r"Ingredients\s*:\s*(.*)", content, flags=re.IGNORECASE)
            protein_match = re.search(r"Protein\s*:\s*(\d+\.?\d*)", content, flags=re.IGNORECASE)
            carbs_match = re.search(r"Carbs\s*:\s*(\d+\.?\d*)", content, flags=re.IGNORECASE)
            fat_match = re.search(r"Fat\s*:\s*(\d+\.?\d*)", content, flags=re.IGNORECASE)
            calories_match = re.search(r"Calories\s*:\s*(\d+)", content, flags=re.IGNORECASE)

            meal = {
                "meal_number": int(meal_number),
                "name": name_match.group(1).strip() if name_match else f"Meal {meal_number}",
                "ingredients": [],
                "nutrition": {}
            }

            if ingredients_match:
                ingredients_text = ingredients_match.group(1).strip()
                meal["ingredients"] = [
                    item.strip()
                    for item in ingredients_text.split(",")
                    if item.strip()
                ]

            if protein_match:
                meal["nutrition"]["protein"] = float(protein_match.group(1))

            if carbs_match:
                meal["nutrition"]["carbs"] = float(carbs_match.group(1))

            if fat_match:
                meal["nutrition"]["fat"] = float(fat_match.group(1))

            if calories_match:
                meal["nutrition"]["calories"] = int(calories_match.group(1))

            meals.append(meal)

        totals_section_match = re.search(
            r"DAILY TOTALS\s*:(.*)",
            text,
            flags=re.DOTALL | re.IGNORECASE
        )

        if totals_section_match:
            totals_section = totals_section_match.group(1)

            protein_match = re.search(r"Protein\s*:\s*(\d+\.?\d*)", totals_section, flags=re.IGNORECASE)
            carbs_match = re.search(r"Carbs\s*:\s*(\d+\.?\d*)", totals_section, flags=re.IGNORECASE)
            fat_match = re.search(r"Fat\s*:\s*(\d+\.?\d*)", totals_section, flags=re.IGNORECASE)
            calories_match = re.search(r"Calories\s*:\s*(\d+)", totals_section, flags=re.IGNORECASE)

            if protein_match:
                totals["protein"] = float(protein_match.group(1))

            if carbs_match:
                totals["carbs"] = float(carbs_match.group(1))

            if fat_match:
                totals["fat"] = float(fat_match.group(1))

            if calories_match:
                totals["calories"] = int(calories_match.group(1))

        return {
            "meals": meals,
            "totals": totals
        }