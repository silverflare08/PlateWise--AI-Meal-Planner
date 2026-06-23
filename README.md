# 🥗 PlateWise — AI-Powered Personalized Meal Planner

> A specialized Small Language Model (SLM) fine-tuned on 5,000+ meal plans to generate personalized, nutrition-aware meal plans — fully offline, no external APIs required.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Inference-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?logo=huggingface&logoColor=black)
![LoRA](https://img.shields.io/badge/Fine--tuning-LoRA%20%2F%20PEFT-brightgreen)


---

## 🌟 Overview

**PlateWise** is an end-to-end AI meal planning application. Users select available ingredients, set a daily protein target, and the model generates a complete multi-meal plan with per-meal and daily nutritional breakdowns.

All inference runs **100% locally on CPU** — no cloud calls, no subscriptions, no data sent anywhere.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🤖 **Custom SLM** | GPT-2 Medium fine-tuned with LoRA on 5,000+ nutrition-specific meal plans |
| 🚀 **Fully Offline** | All inference runs locally on CPU — no API keys needed |
| 🎯 **Goal-Aware** | Targets your exact daily protein goal, split across meals |
| 🥦 **Diet Flexibility** | Supports None, Vegetarian, Vegan, Keto, and High-Protein modes |
| 🍽️ **Multi-Meal Plans** | Generates 2–5 structured meals per day |
| 📊 **Nutrition Tracking** | Per-meal and daily totals: Protein, Carbs, Fat, Calories |
| 🎨 **Clean UI** | Streamlit-based interface with styled meal cards |
| 📥 **Export** | Download your generated meal plan as a `.txt` file |
| 🔄 **Fallback System** | Guaranteed structured output even if the model underperforms |
| 🎛️ **Creativity Control** | Adjustable temperature slider for stable vs. diverse outputs |

---

## 🔬 How It Works

### 1. Dataset Generation
A synthetic dataset of 5,000+ structured meal plans is created covering diverse ingredient combinations, protein targets (80–200g), diet types, and meal counts. Each sample is a prompt–response pair formatted for causal language modeling.

### 2. Fine-Tuning with LoRA
GPT-2 Medium is fine-tuned using **LoRA (PEFT)**, which trains a small set of adapter parameters instead of the full model. This makes training fast and lightweight while keeping the base model frozen.


### 3. Inference
At generation time, `DietPredictor` builds the structured prompt, runs `model.generate()`, and post-processes the output. If the model fails to produce a valid structured plan, a deterministic **fallback generator** kicks in to guarantee a well-formed response.

### 4. Parsing
`parse_meal_plan()` uses regex to extract structured fields (meal name, ingredients, macros) from raw model output and returns a clean Python dict for the UI to render.

---

## 🛠 Installation

### Prerequisites
- Python 3.8+
- pip

### Clone and Install

```bash
git clone https://github.com/silverflare08/PlateWise--AI-Meal-Planner.git
pip install -r requirements.txt
```

## 🚀 Running the App

```bash
streamlit run app_streamlit.py
```

Then open your browser at `http://localhost:8501`.

---

## 📖 Usage

1. **Select Ingredients** — Choose 6–15 ingredients from the multiselect dropdown (defaults are pre-filled).
2. **Set Protein Target** — Use the slider to set your daily protein goal (80–200g).
3. **Choose Meals** — Select how many meals to spread throughout the day (2–5).
4. **Pick Diet Type** — Choose from No Restrictions, Vegetarian, Vegan, Keto, or High Protein.
5. **Adjust Creativity** — Slide the creativity level: lower for consistent outputs, higher for variety.
6. **Generate** — Click **🚀 Generate Meal Plan** and wait a few seconds.
7. **Review & Download** — Browse meal cards with macros, check the nutritional summary, and download your plan.

---

## 🧰 Tech Stack

| Component | Technology |
|---|---|
| **Language Model** | GPT-2 Medium (HuggingFace Transformers) |
| **Fine-Tuning** | LoRA via HuggingFace PEFT |
| **Inference** | PyTorch (CPU) |
| **UI** | Streamlit |
| **Parsing** | Python `re` (regex) |
| **Language** | Python 3.8+ |

---

📄 License

This project is licensed under the MIT License — see the LICENSE file for details.

