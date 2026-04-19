from datasets import load_from_disk
from trl import DPOConfig, DPOTrainer, DataCollatorForCompletionOnlyLM
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
import argparse
import torch
import matplotlib.pyplot as plt
from datasets import load_from_disk
from contextlib import contextmanager, nullcontext
from transformers.utils import is_peft_available, is_torch_xpu_available
import torch.amp as amp
from typing import Any, Callable, Literal, Optional, Union
from transformers import (
    AutoModelForCausalLM,
    BaseImageProcessor,
    DataCollator,
    FeatureExtractionMixin,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    ProcessorMixin,
    Trainer,
    is_comet_available,
    is_wandb_available,
)
import torch.nn as nn

model_names = {
    "Qwen": "Qwen/Qwen2.5-Coder-1.5B-Instruct", 
    "Qwen-7B": "Qwen/Qwen2.5-Coder-7B-Instruct",
    "DeepSeek": "deepseek-ai/deepseek-coder-1.3b-instruct",
    "DeepSeek-6.7B": "deepseek-ai/deepseek-coder-6.7b-instruct",
    "Llama": "unsloth/Llama-3.2-1B-Instruct",
    "Magicoder-6.7B": "ise-uiuc/Magicoder-DS-6.7B",
}

class APOTrainer(DPOTrainer):
    def get_batch_loss_metrics(
        self,
        model,
        batch: dict[str, Union[list, torch.LongTensor]],
        train_eval: Literal["train", "eval"] = "train",
    ):
        """Compute the DPO loss and other metrics for the given batch of inputs for train or test."""
        metrics = {}
        model_output = self.concatenated_forward(model, batch)
        
        # if ref_chosen_logps and ref_rejected_logps in batch use them, otherwise use the reference model
        if "ref_chosen_logps" in batch and "ref_rejected_logps" in batch:
            ref_chosen_logps = batch["ref_chosen_logps"]
            ref_rejected_logps = batch["ref_rejected_logps"]
        else:
            ref_chosen_logps, ref_rejected_logps = self.compute_ref_log_probs(batch)
        
        losses, chosen_rewards, rejected_rewards = self.dpo_loss(
            model_output["chosen_logps"], model_output["rejected_logps"], ref_chosen_logps, ref_rejected_logps
        )

        if torch.isnan(model_output["nll_loss"]):
            self.args.rpo_alpha = 1
        else:
            self.args.rpo_alpha = torch.exp(-model_output["nll_loss"])

        reward_accuracies = (chosen_rewards > rejected_rewards).float()

        if self.args.rpo_alpha is not None:
            losses = self.args.rpo_alpha * losses + (1 - self.args.rpo_alpha) * model_output["nll_loss"]  # RPO loss from V3 of the paper

        if self.use_weighting:
            losses = losses * model_output["policy_weights"]

        if self.aux_loss_enabled:
            losses = losses + self.aux_loss_coef * model_output["aux_loss"]

        prefix = "eval_" if train_eval == "eval" else ""
        metrics[f"{prefix}rewards/chosen"] = self.accelerator.gather_for_metrics(chosen_rewards).mean().item()
        metrics[f"{prefix}rewards/rejected"] = self.accelerator.gather_for_metrics(rejected_rewards).mean().item()
        metrics[f"{prefix}rewards/accuracies"] = self.accelerator.gather_for_metrics(reward_accuracies).mean().item()
        metrics[f"{prefix}rewards/margins"] = (
            self.accelerator.gather_for_metrics(chosen_rewards - rejected_rewards).mean().item()
        )
        metrics[f"{prefix}logps/chosen"] = (
            self.accelerator.gather_for_metrics(model_output["chosen_logps"]).detach().mean().item()
        )
        metrics[f"{prefix}logps/rejected"] = (
            self.accelerator.gather_for_metrics(model_output["rejected_logps"]).detach().mean().item()
        )
        metrics[f"{prefix}logits/chosen"] = (
            self.accelerator.gather_for_metrics(model_output["mean_chosen_logits"]).detach().mean().item()
        )
        metrics[f"{prefix}logits/rejected"] = (
            self.accelerator.gather_for_metrics(model_output["mean_rejected_logits"]).detach().mean().item()
        )
        if self.args.rpo_alpha is not None:
            metrics[f"{prefix}nll_loss"] = (
                self.accelerator.gather_for_metrics(model_output["nll_loss"]).detach().mean().item()
            )
        if self.aux_loss_enabled:
            metrics[f"{prefix}aux_loss"] = (
                self.accelerator.gather_for_metrics(model_output["aux_loss"]).detach().mean().item()
            )

        return losses.mean(), metrics
    
    def compute_loss(
        self,
        model: Union[PreTrainedModel, nn.Module],
        inputs: dict[str, Union[torch.Tensor, Any]],
        return_outputs=False,
        num_items_in_batch=None,
    ) -> Union[torch.Tensor, tuple[torch.Tensor, dict[str, torch.Tensor]]]:
        device_type = "xpu" if is_torch_xpu_available() else "cuda"
        compute_loss_context_manager = (
            amp.autocast(device_type) if self._peft_has_been_casted_to_bf16 else nullcontext()
        )
        with compute_loss_context_manager:
            loss, metrics = self.get_batch_loss_metrics(model, inputs, train_eval="train")

        # Make sure to move the loss to the device the original accumulating loss is at back in the `Trainer` class:
        loss = loss.to(self.args.device)
        
        # force log the metrics
        self.store_metrics(metrics, train_eval="train")

        if return_outputs:
            return loss, metrics

        return loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', help='the model to use for code generation.', required=True, type=str)
    parser.add_argument('--task', help='the specific task the model will perform.', required=True, type=str)
       
    args = parser.parse_args()

    model = AutoModelForCausalLM.from_pretrained(model_names[args.model], torch_dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(model_names[args.model])
  
    output_dir = f"./saved_models/{args.task}/{args.model}-APO"
    dataset = load_from_disk(f"./datasets/{args.task}/dpo_data")
    dataset = dataset.shuffle(seed=42)
    
    training_args = DPOConfig(
        output_dir=output_dir,
        bf16=True,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=1,
        num_train_epochs=5,
        learning_rate=2e-5,
        logging_steps=1, 
        max_length=2048,
        save_strategy="epoch",
        beta=0.2,
        rpo_alpha=0.1
    )

    trainer = APOTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer
    )
    
    trainer.train()
    trainer.save_model(training_args.output_dir)