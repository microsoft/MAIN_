# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

from functools import partial

import torch
from torch.optim.lr_scheduler import LambdaLR
from transformers import Trainer


def _get_linear_schedule_with_warmup_lr_lambda(
    current_step: int,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
    final_lr: float = 1e-6,
):
    if current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    return max(
        final_lr,
        float(num_training_steps - current_step)
        / float(max(1, num_training_steps - num_warmup_steps)),
    )


def get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps,
    num_training_steps,
    last_epoch=-1,
    final_lr: float = 1e-6,
):
    """
    Create a schedule with a learning rate that decreases linearly from the initial lr set in the optimizer to 0, after
    a warmup period during which it increases linearly from 0 to the initial lr set in the optimizer.

    Args:
        optimizer ([`~torch.optim.Optimizer`]):
            The optimizer for which to schedule the learning rate.
        num_warmup_steps (`int`):
            The number of steps for the warmup phase.
        num_training_steps (`int`):
            The total number of training steps.
        last_epoch (`int`, *optional*, defaults to -1):
            The index of the last epoch when resuming training.

    Return:
        `torch.optim.lr_scheduler.LambdaLR` with the appropriate schedule.
    """

    lr_lambda = partial(
        _get_linear_schedule_with_warmup_lr_lambda,
        num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps,
        final_lr=final_lr,
    )
    return LambdaLR(optimizer, lr_lambda, last_epoch)


class ScheduledTrainer(Trainer):
    def create_scheduler(
        self, num_training_steps: int, optimizer: torch.optim.Optimizer = None
    ):
        """
        Setup the scheduler. The optimizer of the trainer must have been set up either before this method is called or
        passed as an argument.

        Args:
            num_training_steps (int): The number of training steps to do.
        """
        if self.lr_scheduler is None:
            self.lr_scheduler = get_linear_schedule_with_warmup(
                self.optimizer if optimizer is None else optimizer,
                num_warmup_steps=self.args.get_warmup_steps(num_training_steps),
                num_training_steps=num_training_steps,
                final_lr=self.args.final_lr,
            )
            self._created_lr_scheduler = True
        return self.lr_scheduler
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        from torch.nn import CrossEntropyLoss
        import os
        iteration = os.environ.get("iteration", "True") 
        if iteration == 'True':
            K = os.environ.get("k", None)
            N = os.environ.get("n", None)
            print('two dataset when compute loss')
            train_len = len(inputs['input_ids'][0]) // 2
            input_ids = inputs['input_ids']
            labels = inputs['labels']
            attention_mask = inputs['attention_mask']

            combined_input_ids = torch.cat([input_ids[:, :train_len], input_ids[:, train_len:]], dim=0)
            combined_labels = torch.cat([labels[:, :train_len], labels[:, train_len:]], dim=0)
            combined_attention_mask = torch.cat([attention_mask[:, :train_len], attention_mask[:, train_len:]], dim=0)

            outputs = model(input_ids=combined_input_ids, labels=combined_labels, attention_mask=combined_attention_mask)
            combined_logits = outputs["logits"]

            train_labels = labels[:, :train_len]
            seed_labels = labels[:, train_len:]
              

            lm_logits = combined_logits[:input_ids.size(0), :, :]
            lm_logits2 = combined_logits[input_ids.size(0):, :, :]
            loss = None

            train_labels = train_labels.to(lm_logits.device)
            shift_logits = lm_logits[..., :-1, :].contiguous()
            shift_labels = train_labels[..., 1:].contiguous()
         
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
            )

            if lm_logits2 is not None:
                seed_labels = seed_labels.to(lm_logits.device)
                shift_labels = seed_labels[..., 1:].contiguous()
                shift_logits2 = lm_logits2[..., :-1, :].contiguous()
                aux_loss = loss_fct(shift_logits2.view(-1, shift_logits2.size(-1)), shift_labels.view(-1))
            if N is not None and K is not None:
                K, N = int(K), int(N)
                a = 1 * aux_loss / (loss + 5 * aux_loss)
                loss = ( 1 - a ) * loss + a * aux_loss
                print(f'align factor a: {a}')
                
            else:
                print('0.5 and 0.5')
                loss = 0.5 * loss + 0.5 * aux_loss  # Combine primary and auxiliary losses
        else:
            print('just one dataset when compute loss')
            model_output = model(**inputs)
            lm_logits = model_output["logits"]
            loss = None
            labels = inputs["labels"]
            if labels is not None:
                labels = labels.to(lm_logits.device)
                shift_logits = lm_logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss_fct = CrossEntropyLoss()
                loss = loss_fct(
                    shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1)
                )
        return (loss, lm_logits) if return_outputs else loss

    def compute_loss2(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        """
        How the loss is computed by Trainer. By default, all models return the loss in the first element.

        Subclass and override for custom behavior.
        """
        #if (self.label_smoother is not None or self.compute_loss_func is not None) and "labels" in inputs:
        if (self.label_smoother is not None) and "labels" in inputs:
            labels = inputs.pop("labels")
            print(True)
        else:
            labels = None

        if labels is not None:
            unwrapped_model = self.accelerator.unwrap_model(model)
            if _is_peft_model(unwrapped_model):
                model_name = unwrapped_model.base_model.model._get_name()
            else:
                model_name = unwrapped_model._get_name()
            # User-defined compute_loss function
            #if self.compute_loss_func is not None:
            if False:
                loss = self.compute_loss_func(outputs, labels, num_items_in_batch=num_items_in_batch)
            elif model_name in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
                loss = self.label_smoother(outputs, labels, shift_labels=True)
            else:
                loss = self.label_smoother(outputs, labels)
        else:
            if isinstance(outputs, dict) and "loss" not in outputs:
                raise ValueError(
                    "The model did not return a loss from the inputs, only the following keys: "
                    f"{','.join(outputs.keys())}. For reference, the inputs it received are {','.join(inputs.keys())}."
                )
            # We don't use .loss here since the model may return tuples instead of ModelOutput.
            loss = outputs["loss"] if isinstance(outputs, dict) else outputs[0]

        return (loss, outputs) if return_outputs else loss

    def training_step2(self, model, inputs, num_items_in_batch=None):
        """
        Perform a training step on a batch of inputs.

        Subclass and override to inject custom behavior.

        Args:
            model (`nn.Module`):
                The model to train.
            inputs (`Dict[str, Union[torch.Tensor, Any]]`):
                The inputs and targets of the model.

                The dictionary will be unpacked before being fed to the model. Most models expect the targets under the
                argument `labels`. Check your model's documentation for all accepted arguments.

        Return:
            `torch.Tensor`: The tensor with training loss on this batch.
        """
        if "input_ids" in inputs:
            decoded_texts = self.tokenizer.batch_decode(inputs["input_ids"], skip_special_tokens=True)
            print(f"Decoded input texts: {decoded_texts}")
        model.train()
        if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
            self.optimizer.train()

        inputs = self._prepare_inputs(inputs)
        if is_sagemaker_mp_enabled():
            loss_mb = smp_forward_backward(model, inputs, self.args.gradient_accumulation_steps)
            return loss_mb.reduce_mean().detach().to(self.args.device)

        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)

        del inputs
        if (
            self.args.torch_empty_cache_steps is not None
            and self.state.global_step % self.args.torch_empty_cache_steps == 0
        ):
            if is_torch_xpu_available():
                torch.xpu.empty_cache()
            elif is_torch_mlu_available():
                torch.mlu.empty_cache()
            elif is_torch_musa_available():
                torch.musa.empty_cache()
            elif is_torch_npu_available():
                torch.npu.empty_cache()
            elif is_torch_mps_available(min_version="2.0"):
                torch.mps.empty_cache()
            else:
                torch.cuda.empty_cache()

        kwargs = {}

        # For LOMO optimizers you need to explicitly use the learnign rate
        if self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
            kwargs["learning_rate"] = self._get_learning_rate()

        if self.args.n_gpu > 1:
            loss = loss.mean()  # mean() to average on multi-gpu parallel training

        if self.use_apex:
            with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            self.accelerator.backward(loss, **kwargs)
            # Finally we need to normalize the loss for reporting
            if num_items_in_batch is None:
                return loss.detach() / self.args.gradient_accumulation_steps
            return loss.detach()
