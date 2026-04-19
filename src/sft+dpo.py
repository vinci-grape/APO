from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer
import torch
import argparse
from datasets import load_from_disk


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help='the model to use for code generation.', required=True, type=str)
    parser.add_argument('--task', help='the specific task the model will perform.', required=True, type=str)
       
    args = parser.parse_args()
    model = AutoModelForCausalLM.from_pretrained(f"./saved_models/{args.task}/{args.model}-SFT", torch_dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(f"./saved_models/{args.task}/{args.model}-SFT")

    output_dir = f"./saved_models/{args.task}/{args.model}-SFT+DPO"
    dataset = load_from_disk(f"./datasets/{args.task}/dpo_data")
    
    training_args = DPOConfig(
        output_dir=output_dir,
        bf16=True,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=5,
        learning_rate=5e-6,
        logging_steps=1, 
        max_length=2048,
        save_strategy="epoch",
        beta=0.2
    )

    trainer = DPOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer
    )
    trainer.train()
    trainer.save_model(training_args.output_dir)