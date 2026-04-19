from dotenv import load_dotenv
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

load_dotenv()

model_names = {
    "Qwen": "Qwen/Qwen2.5-Coder-1.5B-Instruct", 
    "Qwen-7B": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "DeepSeek": "deepseek-ai/deepseek-coder-1.3b-instruct",
    "DeepSeek-6.7B": "deepseek-ai/deepseek-coder-6.7b-instruct",
    "Llama": "unsloth/Llama-3.2-1B-Instruct",
    "Magicoder-6.7B": "ise-uiuc/Magicoder-DS-6.7B",
}

class Model:
    def __init__(self, model, type, task):
        model_paths = {
            "Ori": model_names[model],
            "SFT": f"./saved_models/{task}/{model}-SFT",
            "DPO": f"./saved_models/{task}/{model}-DPO",
            "SFT+DPO": f"./saved_models/{task}/{model}-SFT+DPO",
            "APO": f"./saved_models/{task}/{model}-APO",
        }
        model_name = model_paths.get(type)
        if model_name is None:
            raise ValueError("Invalid size or type combination")
        
        self.llm = LLM(model=model_name, dtype="auto", max_model_len=4096, gpu_memory_utilization=0.3)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)


    def chat(self, prompt, sample):
        responses = []
        messages = [
            {"role": "user", "content": prompt}
        ]
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        sampling_params = SamplingParams(max_tokens=512, n=sample)
        outputs = self.llm.generate([text], sampling_params, use_tqdm=False)
        for output in outputs[0].outputs:
            responses.append(output.text)

        return responses