import re
import os
import sys
import json
import tempfile
import argparse
import numpy as np
from tqdm import tqdm
from io import StringIO
from pylint.lint import Run
from cirron import Collector
from testing_util import run_test
from datasets import load_from_disk
from radon.complexity import cc_visit
from transformers import AutoTokenizer
from delete_comment import delete_comment
from pylint.reporters.text import TextReporter

sys.setrecursionlimit(5000)
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B")

def get_efficiency(task_id, test):
    with Collector() as collector:
        results = run_test(task_id, test)
    if all(result == True for result in results):
        return int(collector.counters.instruction_count)
    else:
        return None


def extract_pylint_errors(pylint_output):
    error_pattern = re.compile(r'([R]\d{4}):') 
    errors = error_pattern.findall(pylint_output)
    return errors


def detect_smell(code):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as temp:
        temp.write(code)
        temp_path = temp.name
    try:
        pylint_output = StringIO()
        reporter = TextReporter(pylint_output)
        Run([temp_path], reporter=reporter, exit=False)
        
        output = pylint_output.getvalue()
        errors = extract_pylint_errors(output)
        
        if errors:
            return list(set(errors))
        else:
            return []
            
    finally:
        os.unlink(temp_path)


def valid_efficiency(data_path):
    all_results = json.load(open(f"{data_path}/all_results.json"))
    all_codes = json.load(open(f"{data_path}/all_codes.json"))
    
    apps = load_from_disk("./datasets/APPS")["test"]
    train_test_split = apps.train_test_split(test_size=0.2, shuffle=True, seed=42)
    valid_test_split = train_test_split["test"].train_test_split(test_size=0.5, shuffle=True, seed=42)
    dataset = valid_test_split["test"]
    
    results = {}
    for sample in tqdm(dataset, total=len(dataset)):
        task_id = str(sample["problem_id"])
        results[task_id] = []
        
        try:
            solutions = json.loads(sample["solutions"])
        except:
            solutions = []
        
        if task_id not in apps:
            apps[task_id] = []
            for solution in solutions:
                e = get_efficiency(str(task_id), solution)
                if e != None:
                    apps[task_id].append(e)

        if len(apps[task_id]) == 0:
            efficiency = float("inf")
        else:
            efficiency = sum(apps[task_id]) / len(apps[task_id])
        
        for completion_id, code in enumerate(all_codes[str(task_id)][:5]):
            code_block_pattern = re.compile(r'```python(.*?)```', re.DOTALL)
            code_block_match = code_block_pattern.search(code)
            if code_block_match: 
                code = code_block_match.group(1).strip()
            else:
                code_block_pattern = re.compile(r'```(.*?)```', re.DOTALL)
                code_block_match = code_block_pattern.search(code)
                code = code_block_match.group(1).strip() if code_block_match else code
                
            if all(result == True for result in all_results[str(task_id)][completion_id]):
                e = get_efficiency(str(task_id), code)
                if e != None:
                    results[task_id].append([e, e < efficiency])
                else:
                    results[task_id].append(False)    
            else:
                results[task_id].append(False)

        with open(f"{data_path}/all_results_efficiency.json", 'w') as f:
            json.dump(results, f)
                       
        
def valid_smell(data_path):
    all_results = json.load(open(f"{data_path}/all_results.json"))
    all_codes = json.load(open(f"{data_path}/all_codes.json"))

    apps = load_from_disk("./datasets/APPS")["test"]
    train_test_split = apps.train_test_split(test_size=0.2, shuffle=True, seed=42)
    valid_test_split = train_test_split["test"].train_test_split(test_size=0.5, shuffle=True, seed=42)
    dataset = valid_test_split["test"]

    results = {}
    for sample in tqdm(dataset, total=len(dataset)):
        task_id = str(sample["problem_id"])
        results[task_id] = []

        for completion_id, code in enumerate(all_codes[str(task_id)][:5]):
            code_block_pattern = re.compile(r'```python(.*?)```', re.DOTALL)
            code_block_match = code_block_pattern.search(code)
            if code_block_match: 
                code = code_block_match.group(1).strip()
            else:
                code_block_pattern = re.compile(r'```(.*?)```', re.DOTALL)
                code_block_match = code_block_pattern.search(code)
                code = code_block_match.group(1).strip() if code_block_match else code
            s = detect_smell(code)
            if all(result == True for result in all_results[str(task_id)][completion_id]):
                results[task_id].append(s)
            else:
                results[task_id].append(False)

        with open(f"{data_path}/all_results_smell.json", 'w') as f:
            json.dump(results, f)
            

def get_length(code: str) -> int:
    return len(tokenizer.encode(code))


def valid_length(data_path):
    
    all_results = json.load(open(f"{data_path}/all_results.json"))
    all_codes = json.load(open(f"{data_path}/all_codes.json"))

    apps = load_from_disk("./datasets/APPS")["test"]
    train_test_split = apps.train_test_split(test_size=0.2, shuffle=True, seed=42)
    valid_test_split = train_test_split["test"].train_test_split(test_size=0.5, shuffle=True, seed=42)
    dataset = valid_test_split["test"]
        
    results = {}
    for sample in tqdm(dataset, total=len(dataset)):
        task_id = str(sample["problem_id"])
        
        try:
            solutions = json.loads(sample["solutions"])
        except:
            solutions = []
        
        length = [get_length(delete_comment(solution).strip()) for solution in solutions]

        if len(length) == 0:
            length = float("inf")
        else:
            length = sum(length) / len(length)
            
        results[task_id] = []

        for completion_id, code in enumerate(all_codes[str(task_id)][:5]):
            code_block_pattern = re.compile(r'```python(.*?)```', re.DOTALL)
            code_block_match = code_block_pattern.search(code)
            if code_block_match: 
                code = code_block_match.group(1).strip()
            else:
                code_block_pattern = re.compile(r'```(.*?)```', re.DOTALL)
                code_block_match = code_block_pattern.search(code)
                code = code_block_match.group(1).strip() if code_block_match else code
            if all(result == True for result in all_results[str(task_id)][completion_id]):
                l = get_length(delete_comment(code).strip())
                results[task_id].append([l, l < length])
            else:
                results[task_id].append(False)

        with open(f"{data_path}/all_results_conciseness.json", 'w') as f:
            json.dump(results, f)


def valid_complexity(data_path):
    all_results = json.load(open(f"{data_path}/all_results.json"))
    all_codes = json.load(open(f"{data_path}/all_codes.json"))
    
    apps = load_from_disk("./datasets/APPS")["test"]
    train_test_split = apps.train_test_split(test_size=0.2, shuffle=True, seed=42)
    valid_test_split = train_test_split["test"].train_test_split(test_size=0.5, shuffle=True, seed=42)
    dataset = valid_test_split["test"]

    results = {}
    for sample in tqdm(dataset, total=len(dataset)):
        task_id = str(sample["problem_id"])
        
        try:
            solutions = json.loads(sample["solutions"])
        except:
            solutions = []
        
        results[task_id] = []
        
        
        complexity_list = []
        
        for code in solutions:
            try:
                complexity_list.append(sum([r.complexity for r in cc_visit(code)]))
            except:
                pass

        if complexity_list == []:
            complexity_list = [float('inf')]

        for completion_id, code in enumerate(all_codes[str(task_id)][:5]):
            code_block_pattern = re.compile(r'```python(.*?)```', re.DOTALL)
            code_block_match = code_block_pattern.search(code)
            if code_block_match: 
                code = code_block_match.group(1).strip()
            else:
                code_block_pattern = re.compile(r'```(.*?)```', re.DOTALL)
                code_block_match = code_block_pattern.search(code)
                code = code_block_match.group(1).strip() if code_block_match else code
            if all(result == True for result in all_results[str(task_id)][completion_id]):
                try:
                    complexity = sum([r.complexity for r in cc_visit(code)])
                except:
                    complexity = float('inf')
                results[task_id].append([complexity, complexity < (sum(complexity_list)/len(complexity_list))])
                
            else:
                results[task_id].append(False)

        with open(f"{data_path}/all_results_complexity.json", 'w') as f:
            json.dump(results, f)
            

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--save', help='', type=str)
    parser.add_argument('--task', help='', type=str)
    args = parser.parse_args()
    if args.task == "smell":
        valid_smell(args.save)
    elif args.task == "efficiency":
        valid_efficiency(args.save)
    elif args.task == "complexity":
        valid_complexity(args.save)
    elif args.task == "conciseness":
        valid_length(args.save)