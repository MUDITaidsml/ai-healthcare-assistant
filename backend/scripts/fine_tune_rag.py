import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

def fine_tune_model():
    """
    Fine-tune a small LLM (TinyLlama) on medical data using LoRA.
    """
    print("Starting fine-tuning process...")
    
    # Configuration
    model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    new_model_name = "TinyLlama-Medical-RAG-Finetuned"
    
    # Load Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    # Load Dataset (Example: using a subset of a medical dataset or creating one)
    # For demonstration, we'll create a dummy dataset from the project's disease database
    # In a real scenario, you'd load 'medalpaca/medical_meadow_medical_flashcards' or similar
    
    print("Loading dataset...")
    # Simulating dataset loading for the script
    # dataset = load_dataset("json", data_files="data/disease_docs.json") 
    # For now, we will just print instructions as we don't have a large dataset file ready
    print("NOTE: To run actual training, ensure you have a 'train.jsonl' with medical Q&A pairs.")
    
    # Quantization Config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    # Load Base Model
    print(f"Loading base model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto"
    )
    
    # LoRA Config
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    # Training Arguments
    training_args = TrainingArguments(
        output_dir="./results",
        num_train_epochs=1,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=1,
        learning_rate=2e-4,
        weight_decay=0.001,
        fp16=True,
        logging_steps=25,
        save_steps=50,
    )
    
    # Trainer (Placeholder - requires actual dataset object)
    # trainer = SFTTrainer(
    #     model=model,
    #     train_dataset=dataset,
    #     peft_config=peft_config,
    #     dataset_text_field="text",
    #     tokenizer=tokenizer,
    #     args=training_args,
    # )
    
    # trainer.train()
    # trainer.model.save_pretrained(new_model_name)
    
    print("Fine-tuning script structure created. Uncomment training lines when dataset is ready.")
    print(f"Model would be saved to: {new_model_name}")

if __name__ == "__main__":
    fine_tune_model()
