"""
Diet Recommendation App - Streamlit Interface
User-friendly web interface for meal planning
"""

import streamlit as st
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from predictor import DietPredictor

# Page configuration
st.set_page_config(
    page_title="PlateWise",
    page_icon="🥗",
    layout="wide"
)
st.markdown("""
<style>
    .meal-card {
        background: #f4fbf6;
        padding: 22px;
        border-radius: 18px;
        border: 1px solid #d8eadc;
        border-left: 5px solid #9bcfa8;
        box-shadow: 0 4px 14px rgba(0,0,0,0.04);
        margin-bottom: 18px;
        color: #26352b !important;
    }

    .meal-card * {
        color: #26352b !important;
    }

    .meal-title {
        font-size: 22px;
        font-weight: 700;
        color: #234b2e !important;
        margin-bottom: 10px;
    }

    .meal-card p {
        font-size: 16px;
        line-height: 1.6;
        color: #34463a !important;
    }

    .meal-card b {
        color: #1f4d2b !important;
    }

    .small-chip {
        display: inline-block;
        background: #edf7ef;
        color: #2c5a36 !important;
        padding: 6px 12px;
        border-radius: 999px;
        margin: 4px;
        font-size: 14px;
        font-weight: 500;
        border: 1px solid #d7eadb;
    }
</style>
""", unsafe_allow_html=True)

# Initialize model (cached)
@st.cache_resource
def load_model():
    MODEL_PATH = os.environ.get(
        "MODEL_PATH", 
        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "model", "diet-gpt2-lora")
    )
    try:
        return DietPredictor(MODEL_PATH)
    except Exception as e:
        return None

# Ingredient database
ALL_INGREDIENTS = [
    "Chicken Breast", "Salmon", "Eggs", "Greek Yogurt", "Tofu",
    "Turkey Breast", "Tuna", "Beef Sirloin", "Shrimp", "Cottage Cheese",
    "Lentils", "Chickpeas", "Black Beans",
    "Brown Rice", "Quinoa", "Sweet Potato", "Oats", "Whole Wheat Bread",
    "White Rice", "Pasta", "Banana",
    "Broccoli", "Spinach", "Bell Peppers", "Carrots", "Tomatoes",
    "Asparagus", "Cauliflower",
    "Avocado", "Almonds", "Olive Oil", "Peanut Butter"
]

def main():
    # Header
    st.title("🥗 PlateWise ")
    st.markdown("**Generate personalized meal plans with a specialized Small Language Model**")
    st.markdown("---")
    
    # Sidebar - Model Info
    with st.sidebar:
        st.header("🥗 PlateWise")
        st.markdown("""
                     Your personal AI meal planner.
     **How it works:**
    1. Select ingredients  
    2. Choose your goal  
    3. Generate your meal plan  
       
        
        **Features:**
        - 🚀 100% offline inference
        - 🎯 Specialized for nutrition
        - ⚡ Fast CPU predictions
        - 🔒 No external APIs
        
        **⚙️Model Details:**
        - Training: LoRA fine-tuning
        - Dataset: 5000+ meal plans
        """)
        
        st.markdown("---")
        st.subheader("💡 Tips")
        st.markdown("""
    - Select at least 6 ingredients  
    - Use 3 meals for best output  
    - Keep protein target realistic  
    - Use vegetarian/vegan only when needed  
    """)
    
    
    # Main interface
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Input Parameters")
        
        # Ingredient selection
        st.subheader("Select Available Ingredients")
        selected_ingredients = st.multiselect(
            "Choose 6-15 ingredients you have:",
            options=ALL_INGREDIENTS,
            default=["Chicken Breast", "Brown Rice", "Broccoli", "Eggs", 
                     "Sweet Potato", "Salmon", "Spinach", "Almonds"],
            help="Select ingredients you want to use in your meal plan"
        )
        st.markdown("#### Selected Ingredients")

        ingredient_html = ""
        for item in selected_ingredients:
            ingredient_html += f'<span class="small-chip">{item}</span>'

        st.markdown(ingredient_html, unsafe_allow_html=True)
        
        if len(selected_ingredients) < 3:
            st.warning("⚠️ Please select at least 3 ingredients")
            return
    
    with col2:
        st.header("🎯 Goals")
        
        # Protein target
        protein_target = st.slider(
            "Daily Protein Target (g)",
            min_value=80,
            max_value=200,
            value=150,
            step=10,
            help="How much protein you want per day"
        )
        
        # Number of meals
        num_meals = st.selectbox(
            "Number of Meals",
            options=[2, 3, 4, 5],
            index=1,
            help="How many meals to spread throughout the day"
        )
        
        # Diet type
        diet_type = st.selectbox(
            "Diet Type",
            options=["none", "vegetarian", "vegan", "keto", "high_protein"],
            format_func=lambda x: x.replace("_", " ").title() if x != "none" else "No Restrictions",
            help="Dietary restrictions or preferences"
        )
        
        # Temperature
       
    temperature = st.slider(
        "Creativity Level",
        min_value=0.3,
        max_value=1.0,
        value=0.7,
        step=0.1,
        help="Lower = more stable, Higher = more creative"
    )
        
    
    st.markdown("---")
    
    # Generate button
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 3])
    
    with col_btn1:
        generate_button = st.button("🚀 Generate Meal Plan", type="primary", use_container_width=True)
    
    with col_btn2:
        if st.button("🔄 Clear", use_container_width=True):
            st.rerun()
    
    # Generation
    if generate_button:
        if len(selected_ingredients) < 3:
            st.error("❌ Please select at least 3 ingredients!")
            return
        
        with st.spinner("🤖 Generating your personalized meal plan..."):
            try:
                # Load model
                predictor = load_model()
                
                if predictor is None:
                    st.error("❌ Model not found! You need to train the model first.")
                    st.info("Run these commands to train:\n\n"
                            "```bash\ncd data && python generate_dataset.py\n"
                            "cd ../training && python train_model.py\n```")
                    return
                
                # Generate
                meal_plan = predictor.predict(
                    ingredients=selected_ingredients,
                    protein_target=protein_target,
                    num_meals=num_meals,
                    diet_type=diet_type,
                    temperature=temperature
                )
                
                # Display results
                st.success("✅ Meal plan generated successfully!")
                st.markdown("---")
                st.header("🍽️ Your Personalized Meal Plan")
                
                # Show meal plan
                parsed = predictor.parse_meal_plan(meal_plan)

                if parsed["meals"]:
                    for meal in parsed["meals"]:
                        nutrition = meal.get("nutrition", {})
                        ingredients_list = meal.get("ingredients", [])

                        meal_number = meal.get("meal_number", "-")
                        meal_name = meal.get("name", f"Meal {meal_number}")

                        ingredients_text = ", ".join(ingredients_list) if ingredients_list else "Ingredients not available"

                        protein = nutrition.get("protein", "-")
                        carbs = nutrition.get("carbs", "-")
                        fat = nutrition.get("fat", "-")
                        calories = nutrition.get("calories", "-")

                        st.markdown(f"""
                        <div class="meal-card">
                            <div class="meal-title">Meal {meal_number}: {meal_name}</div>
                            <p><b>Ingredients:</b> {ingredients_text}</p>
                            <p>
                                <b>Protein:</b> {protein}g &nbsp; | &nbsp;
                                <b>Carbs:</b> {carbs}g &nbsp; | &nbsp;
                                <b>Fat:</b> {fat}g &nbsp; | &nbsp;
                                <b>Calories:</b> {calories}
                            </p>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.warning("Could not convert meal plan into cards. Showing raw output below:")
                    st.markdown(meal_plan)


                
                # Parse and show summary
                try:
                    parsed = predictor.parse_meal_plan(meal_plan)
                    
                    if parsed["totals"]:
                        st.markdown("---")
                        st.subheader("📊 Nutritional Summary")
                        
                        col_p, col_c, col_f, col_cal = st.columns(4)
                        
                        with col_p:
                            st.metric("Protein", f"{parsed['totals']['protein']}g")
                        with col_c:
                            st.metric("Carbs", f"{parsed['totals']['carbs']}g")
                        with col_f:
                            st.metric("Fat", f"{parsed['totals']['fat']}g")
                        with col_cal:
                            st.metric("Calories", f"{parsed['totals']['calories']}")
                        
                        # Target comparison
                        protein_diff = parsed['totals']['protein'] - protein_target
                        if abs(protein_diff) <= 10:
                            st.success(f"✅ Protein target achieved! ({protein_diff:+.0f}g from target)")
                        elif protein_diff > 0:
                            st.info(f"ℹ️ Slightly above protein target ({protein_diff:+.0f}g)")
                        else:
                            st.warning(f"⚠️ Below protein target ({protein_diff:.0f}g)")
                
                except Exception as e:
                    st.info("Meal plan generated, but couldn't parse nutritional summary")
                
                # Download option
                st.markdown("---")
                st.download_button(
                    label="📥 Download Meal Plan",
                    data=meal_plan,
                    file_name="my_meal_plan.txt",
                    mime="text/plain"
                )
                
            except Exception as e:
                st.error(f"❌ Error generating meal plan: {str(e)}")
                st.info("Make sure the model is properly loaded and try again.")

if __name__ == "__main__":
    main()
