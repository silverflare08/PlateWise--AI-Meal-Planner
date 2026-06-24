"""
Training Script for Diet Recommendation SLM
CPU-optimized using GPT-2 Medium + LoRA
"""

import json
import torch
from transformers import (
    GPT2LMHeadModel, 
    GPT2Tokenizer, 
    Trainer, 
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import os

# Configuration
MODEL_NAME = "gpt2-medium"  # 355M parameters - good balance
OUTPUT_DIR = "model/diet-gpt2-lora"
DATA_PATH = "data/training_data.jsonl"
# Force the script to use the GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {DEVICE}")
# Training hyperparameters (optimized for CPU)
EPOCHS = 3
BATCH_SIZE = 2  # Small batch for CPU
LEARNING_RATE = 2e-4
MAX_LENGTH = 512

# LoRA configuration (parameter-efficient fine-tuning)
LORA_CONFIG = LoraConfig(
    r=8,  # LoRA rank
    lora_alpha=16,
    target_modules=["c_attn"],  # Target attention layers
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

def load_and_prepare_data(tokenizer):
    """Load training data and tokenize"""
    
    print("📚 Loading training data...")
    examples = []
    with open(DATA_PATH, 'r') as f:
        for line in f:
            examples.append(json.loads(line))
    
    print(f"Loaded {len(examples)} training examples")
    
    # Format as prompt-completion pairs
    def format_example(example):
        prompt = f"### Instruction:\n{example['input']}\n\n### Response:\n"
        completion = example['output']
        return {"text": prompt + completion}
    
    formatted_data = [format_example(ex) for ex in examples]
    
    # Create HuggingFace dataset
    dataset = Dataset.from_list(formatted_data)
    
    # Tokenize
    def tokenize_function(examples):
        outputs = tokenizer(
            examples["text"],
            truncation=True,
            max_length=MAX_LENGTH,
            padding="max_length",
            return_tensors="pt"
        )
        outputs["labels"] = outputs["input_ids"].clone()
        return outputs
    
    print("🔤 Tokenizing dataset...")
    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names
    )
    
    return tokenized_dataset

def train_model():
    """Main training function"""
    
    print("🚀 Starting training process...")
    print(f"Model: {MODEL_NAME}")
    print(f"Training on:{DEVICE}")
    print(f"LoRA: Enabled (parameter-efficient)")
    
    # Load tokenizer and model
    print("\n📥 Loading tokenizer and model...")
    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    
    model = GPT2LMHeadModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32  # Use float32 for CPU
    )
    
    # Apply LoRA
    print("🔧 Applying LoRA configuration...")
    model = get_peft_model(model, LORA_CONFIG).to(DEVICE)
    model.print_trainable_parameters()
   
    
    # Prepare data
    train_dataset = load_and_prepare_data(tokenizer)
    
    # Training arguments (CPU-optimized)
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=4,  # Simulate larger batch
        learning_rate=LEARNING_RATE,
        warmup_steps=100,
        logging_steps=50,
        save_steps=500,
        save_total_limit=2,
        fp16=True,  # No mixed precision on CPU
        report_to="none",  # Disable wandb/tensorboard
        dataloader_num_workers=0,  # No multiprocessing on CPU
        remove_unused_columns=False,
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM, not masked LM
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
    )
    
    # Train!
    print("\n🏋️ Training started...")
    print(f"Total examples: {len(train_dataset)}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Estimated training time on CPU: ~2-4 hours\n")
    
    trainer.train()
    
    # Save final model
    print("\n💾 Saving model...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    
    print(f"✅ Training complete!")
    print(f"Model saved to: {OUTPUT_DIR}")
    print("\n📦 To use this model:")
    print(f"1. Upload '{OUTPUT_DIR}' folder to Google Drive")
    print(f"2. Share the Drive link in your GitHub README")

def quick_test(model_path=OUTPUT_DIR):
    """Test the trained model"""
    
    print("\n🧪 Testing trained model...")
    
    tokenizer = GPT2Tokenizer.from_pretrained(model_path)
    model = GPT2LMHeadModel.from_pretrained(model_path)
    
    test_input = (
        "### Instruction:\n"
        "Create a 3-meal plan. Protein target: 150g. Diet: none. "
        "Available ingredients: Chicken Breast, Brown Rice, Broccoli, Eggs, Almonds, Salmon, Sweet Potato.\n\n"
        "### Response:\n"
    )
    
    inputs = tokenizer(test_input, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=400,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print("\n" + "="*50)
    print(response)
    print("="*50)

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        quick_test()
    else:
        train_model()
        
        # Run quick test after training
        response = input("\nRun quick test? (y/n): ")
        if response.lower() == 'y':
            quick_test()
