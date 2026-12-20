import re
from math_verify import parse, verify

def _extract_text(completion):
    if isinstance(completion, list):
        return completion[0]["content"]
    return str(completion)

def format_reward(completions, **kwargs):
    rewards = []
    for c in completions:
        text = _extract_text(c)
        has_think = "<think>" in text and "</think>" in text
        after_think = text.split("</think>", 1)[-1] if "</think>" in text else ""
        has_boxed = bool(re.search(r"\\boxed\{.+\}", after_think, re.DOTALL))
        rewards.append(0.2 if (has_think and has_boxed) else 0.0)
    return rewards

def accuracy_reward(completions, answer, **kwargs):
    rewards = []
    for c, gold in zip(completions, answer):
        text = _extract_text(c)
        pred_section = text.split("</think>", 1)[-1] if "</think>" in text else text
        try:
            parsed_gold = parse(f"${gold}$" if "$" not in str(gold) else str(gold))
            parsed_pred = parse(pred_section)
            rewards.append(1.0 if verify(parsed_gold, parsed_pred) else 0.0)
        except Exception:
            rewards.append(0.0)
    return rewards
