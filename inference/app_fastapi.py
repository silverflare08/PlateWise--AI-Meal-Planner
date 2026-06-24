"""
Diet Recommendation API - FastAPI
Production-ready REST API for meal planning
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from predictor import DietPredictor

# Initialize FastAPI app
app = FastAPI(
    title="Diet Recommendation API",
    description="AI-powered meal planning API using specialized SLM",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model on startup
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "diet-gpt2-lora")
)

predictor = None

@app.on_event("startup")
async def load_model():
    """Load model on startup"""
    global predictor
    try:
        predictor = DietPredictor(MODEL_PATH)
        print("✅ Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        raise

# Request/Response models
class MealPlanRequest(BaseModel):
    """Request schema for meal plan generation"""
    
    ingredients: List[str] = Field(
        ...,
        min_length=3,
        max_length=20,
        description="List of available ingredients",
        examples=[["Chicken Breast", "Brown Rice", "Broccoli", "Eggs", "Salmon"]]
    )
    
    protein_target: int = Field(
        150,
        ge=80,
        le=250,
        description="Daily protein target in grams"
    )
    
    num_meals: int = Field(
        3,
        ge=2,
        le=5,
        description="Number of meals per day"
    )
    
    diet_type: str = Field(
        "none",
        description="Dietary restriction",
        pattern="^(none|vegetarian|vegan|keto|high_protein)$"
    )
    
    temperature: Optional[float] = Field(
        0.7,
        ge=0.1,
        le=1.0,
        description="Sampling temperature (higher = more creative)"
    )

class NutritionInfo(BaseModel):
    """Nutritional information"""
    protein: float
    carbs: float
    fat: float
    calories: int

class Meal(BaseModel):
    """Single meal info"""
    name: str
    ingredients: List[str]
    nutrition: Optional[NutritionInfo]

class MealPlanResponse(BaseModel):
    """Response schema for meal plan"""
    success: bool
    meal_plan_text: str
    meals: Optional[List[Meal]]
    daily_totals: Optional[NutritionInfo]

# API Endpoints

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "running",
        "model": "diet-gpt2-lora",
        "version": "1.0.0",
        "endpoints": ["/generate", "/health"]
    }

@app.get("/health")
async def health_check():
    """Detailed health check"""
    return {
        "status": "healthy" if predictor is not None else "unhealthy",
        "model_loaded": predictor is not None,
        "model_path": MODEL_PATH
    }

@app.post("/generate", response_model=MealPlanResponse)
async def generate_meal_plan(request: MealPlanRequest):
    """
    Generate personalized meal plan
    
    Args:
        request: Meal plan request with ingredients and preferences
    
    Returns:
        Generated meal plan with nutritional information
    """
    
    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please try again later."
        )
    
    try:
        # Generate meal plan
        meal_plan_text = predictor.predict(
            ingredients=request.ingredients,
            protein_target=request.protein_target,
            num_meals=request.num_meals,
            diet_type=request.diet_type,
            temperature=request.temperature or 0.7
        )
        
        # Parse structure
        try:
            parsed = predictor.parse_meal_plan(meal_plan_text)
            
            meals = []
            for meal in parsed.get("meals", []):
                nutrition = None
                if meal.get("nutrition"):
                    nutrition = NutritionInfo(**meal["nutrition"])
                
                meals.append(Meal(
                    name=meal.get("name", ""),
                    ingredients=meal.get("ingredients", []),
                    nutrition=nutrition
                ))
            
            daily_totals = None
            if parsed.get("totals"):
                daily_totals = NutritionInfo(**parsed["totals"])
            
            return MealPlanResponse(
                success=True,
                meal_plan_text=meal_plan_text,
                meals=meals if meals else None,
                daily_totals=daily_totals
            )
            
        except Exception as parse_error:
            # Return text only if parsing fails
            return MealPlanResponse(
                success=True,
                meal_plan_text=meal_plan_text,
                meals=None,
                daily_totals=None
            )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error generating meal plan: {str(e)}"
        )

@app.get("/ingredients")
async def get_available_ingredients():
    """Get list of supported ingredients"""
    ingredients = [
        "Chicken Breast", "Salmon", "Eggs", "Greek Yogurt", "Tofu",
        "Turkey Breast", "Tuna", "Beef Sirloin", "Shrimp", "Cottage Cheese",
        "Lentils", "Chickpeas", "Black Beans",
        "Brown Rice", "Quinoa", "Sweet Potato", "Oats", "Whole Wheat Bread",
        "White Rice", "Pasta", "Banana",
        "Broccoli", "Spinach", "Bell Peppers", "Carrots", "Tomatoes",
        "Asparagus", "Cauliflower",
        "Avocado", "Almonds", "Olive Oil", "Peanut Butter"
    ]
    return {"ingredients": ingredients}

# Run with: uvicorn app_fastapi:app --reload
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
