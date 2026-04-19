import os
import json
import argparse
from tqdm import tqdm
from model import Model
from datasets import load_from_disk


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help='model to use for code generation.', required=True, type=str)
    parser.add_argument('--sample', help='', type=int, default=5)
    parser.add_argument('--type', help='', type=str, default="Ori")
    parser.add_argument('--task', help='', type=str, default="efficiency")
       
    args = parser.parse_args()
    
    model = Model(model=args.model, type=args.type, task=args.task)

    dataset = load_from_disk(f"./datasets/APPS")["test"]
    train_test_split = dataset.train_test_split(test_size=0.2, shuffle=True, seed=42)
    valid_test_split = train_test_split["test"].train_test_split(test_size=0.5, shuffle=True, seed=42)
    test_dataset = valid_test_split["test"]

    os.makedirs(f'./results/{args.task}/{args.model}-{args.type}', exist_ok=True)
    output_file = f'./results/{args.task}/{args.model}-{args.type}/all_codes.json'
    result = {}
    if os.path.exists(output_file):
        with open(output_file, "r") as file:
            result = json.load(file)

    for idx, sample in tqdm(enumerate(test_dataset), total=len(test_dataset)):
        task_id = str(sample["problem_id"])
        if task_id in result.keys(): continue

        prompt = "\nQUESTION:\n"
        prompt += sample["question"]
        starter_code = sample["starter_code"]
        if not starter_code:
            starter_code = None
        if starter_code != None:
            data = starter_code
            data = "\n" + data #+ "\n"
            prompt += data
        else:
            pass
        data = json.loads(sample["input_output"])
        if not data.get("fn_name"):
            prompt += "\nUse Standard Input format"#\n"
        else:
            prompt += "\nUse Call-Based format"#\n"
        
        prompt += "\nANSWER USING PYTHON:\n"     
        generations = model.chat(prompt=prompt, sample=args.sample)
        result[task_id] = generations

        with open(output_file, 'w') as f:
            json.dump(result, f, indent=4)