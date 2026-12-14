"""
Shared evaluation loop for logprob-based multiple-choice tasks.

All 7 classification datasets (BoolQ, ARC, OBQA, PIQA, SIQA, QNLI, MultiNLI)
use the same pattern:
  1. Load a HuggingFace dataset split
  2. Convert each example to (prompt, gold_label, candidate_choices)
  3. Pick the candidate with the highest average log-probability

Subclass BaseLogprobEval and implement:
  - load_eval_dataset() -> datasets.Dataset
  - example_to_prompt_gold_choices(ex, use_chat_template) -> (prompt, gold, choices)

The base class handles the rest: model.eval(), device detection, tqdm, accuracy.
"""

import logging
from abc import ABC, abstractmethod

import torch
from tqdm import tqdm

from .data_common import format_label_for_prompt, select_best_choice

logger = logging.getLogger(__name__)


class BaseLogprobEval(ABC):
    """Abstract base for logprob-based multiple-choice evaluation."""

    dataset_label: str = ""  # shown in tqdm progress bar

    @abstractmethod
    def load_eval_dataset(self):
        """Return the HuggingFace Dataset split to evaluate on."""

    @abstractmethod
    def example_to_prompt_gold_choices(self, ex, use_chat_template: bool):
        """
        Convert one dataset example into evaluation inputs.

        Returns:
            prompt:  str (plain text) or list[dict] (chat messages).
                     If a list, the base class applies tokenizer.apply_chat_template().
            gold:    str — the correct label to compare predictions against.
            choices: list[str] — candidate labels passed to format_label_for_prompt().
        """

    def normalize_pred(self, pred: str) -> str:
        """Override to normalise the predicted label before comparison."""
        return pred.strip()

    def normalize_gold(self, gold: str) -> str:
        """Override to normalise the gold label before comparison."""
        return gold

    @torch.no_grad()
    def evaluate(self, model, tokenizer, batch_size: int = 32, use_logprob: bool = True) -> float:
        """
        Run evaluation and return accuracy in [0, 1].

        Args:
            model:       HuggingFace PreTrainedModel (causal LM or encoder-decoder).
            tokenizer:   Corresponding tokenizer.
            batch_size:  Number of examples per batch (only affects progress reporting;
                         logprob scoring is done example-by-example).
            use_logprob: If False and the model is an encoder-decoder, falls back to
                         generation (subclasses must override _predict_generation).
        """
        dataset = self.load_eval_dataset()
        device = next(model.parameters()).device
        model.eval()

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        is_enc_dec = getattr(model.config, "is_encoder_decoder", False)
        use_logprob = use_logprob and not is_enc_dec
        use_chat_template = hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None

        records = []
        for ex in dataset:
            raw_prompt, gold, choices = self.example_to_prompt_gold_choices(ex, use_chat_template)
            if isinstance(raw_prompt, list):
                prompt = tokenizer.apply_chat_template(
                    raw_prompt, tokenize=False, add_generation_prompt=True
                )
            else:
                prompt = raw_prompt
            records.append((prompt, gold, choices))

        correct = 0
        evaluated = 0
        desc = f"Evaluating {self.dataset_label}" if self.dataset_label else "Evaluating"

        for i in tqdm(range(0, len(records), batch_size), desc=desc):
            batch = records[i : i + batch_size]

            if use_logprob:
                for prompt, gold, choices in batch:
                    logprob_choices = [format_label_for_prompt(prompt, c) for c in choices]
                    pred_label, _ = select_best_choice(prompt, logprob_choices, model, tokenizer)
                    pred = self.normalize_pred(pred_label)
                    norm_gold = self.normalize_gold(gold)
                    evaluated += 1
                    correct += int(pred == norm_gold)
            else:
                for prompt, gold, choices in batch:
                    pred_text = self._predict_generation(model, tokenizer, prompt, device)
                    pred = self.normalize_pred(pred_text)
                    norm_gold = self.normalize_gold(gold)
                    evaluated += 1
                    correct += int(pred == norm_gold)

        acc = float(correct / evaluated) if evaluated else 0.0
        logger.info("ACC %s: %.4f", self.dataset_label or self.__class__.__name__, acc)
        print(f"ACC: {acc:.4f}")
        return acc

    def _predict_generation(self, model, tokenizer, prompt: str, device, max_new_tokens: int = 10) -> str:
        """Single-example generation fallback. Override for custom generation params."""
        enc = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=1024,
            add_special_tokens=False,
        ).to(device)
        gen = model.generate(
            **enc,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
        )
        if getattr(model.config, "is_encoder_decoder", False):
            out_ids = gen[0]
        else:
            out_ids = gen[0, enc["input_ids"].shape[1]:]
        return tokenizer.decode(out_ids, skip_special_tokens=True)
