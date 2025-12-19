import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().split())


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur.append(min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def reward_fn(pred: str, target: str) -> float:
    pred_n = _normalize_text(pred)
    target_n = _normalize_text(target)
    if not target_n:
        return 1.0 if not pred_n else 0.0
    dist = _levenshtein(pred_n, target_n)
    return 1.0 - (dist / max(len(pred_n), len(target_n)))


def load_dataset(path: Path) -> tuple[list[list[dict]], list[str]]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    convs = [item["messages"][:-1] for item in items]
    targets = [item["messages"][-1]["content"] for item in items]
    return convs, targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("outputs/model"))
    parser.add_argument(
        "--test-path", type=Path, default=Path("data/string_ops_test.jsonl")
    )
    parser.add_argument("--max-new-tokens", type=int, default=200)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_dir)
    device = torch.device("cpu")
    model.to(device)
    model.eval()

    test_convs, test_targets = load_dataset(args.test_path)
    test_prompts = [
        tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False)
        for c in test_convs
    ]
    test_inputs = tokenizer(
        test_prompts,
        return_tensors="pt",
        padding=True,
        padding_side="left",
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids=test_inputs.input_ids,
            attention_mask=test_inputs.attention_mask,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            return_dict_in_generate=True,
        )

    generated_ids = outputs.sequences[:, test_inputs.input_ids.shape[-1] :]
    decoded = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
    rewards = [reward_fn(pred, target) for pred, target in zip(decoded, test_targets)]

    avg_reward = sum(rewards) / max(len(rewards), 1)
    print(f"test_reward={avg_reward:.4f}")


if __name__ == "__main__":
    main()
