from trl import SFTConfig, SFTTrainer, DataCollatorForCompletionOnlyLM
from transformers import AutoModelForCausalLM, AutoTokenizer
import argparse
import torch
from datasets import load_from_disk

model_names = {
    "Qwen": "Qwen/Qwen2.5-Coder-1.5B-Instruct", 
    "Qwen-7B": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "DeepSeek": "deepseek-ai/deepseek-coder-1.3b-instruct",
    "DeepSeek-6.7B": "deepseek-ai/deepseek-coder-6.7b-instruct",
    "Llama": "unsloth/Llama-3.2-1B-Instruct",
    "Magicoder-6.7B": "ise-uiuc/Magicoder-DS-6.7B",
}
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help='the model to use for code generation.', required=True, type=str)
    parser.add_argument('--task', help='the specific task the model will perform.', required=True, type=str)

    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(model_names[args.model], attn_implementation="flash_attention_2", torch_dtype=torch.bfloat16, device_map="auto")
    
    if args.model == "Qwen" or args.model == "Qwen-7B":
        tokenizer = AutoTokenizer.from_pretrained(model_names[args.model], padding_side="left")
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_names[args.model])
        
    response_template = "ANSWER USING PYTHON:"
    
    output_dir = f"./saved_models/{args.task}/{args.model}-SFT"
    dataset = load_from_disk(f"./datasets/{args.task}/sft_data")
    dataset = dataset.shuffle(seed=42)

    collator = DataCollatorForCompletionOnlyLM(response_template=response_template, tokenizer=tokenizer)

    training_args = SFTConfig(
        output_dir=output_dir,
        bf16=True,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        num_train_epochs=5,
        logging_steps=1,
        learning_rate=2e-5,
        max_length=2048,
        save_strategy="epoch",
    )
    
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        data_collator=collator,
    )
    trainer.train()
    trainer.save_model(training_args.output_dir)