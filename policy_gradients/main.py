import json
from os import environ
from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.utils import GenerateOutput

login(token=environ.get("HF_TOKEN"))

tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-270m-it")
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained("google/gemma-3-270m-it")
device = torch.device("cpu")
model.to(device)

DATASET_PATH = Path(__file__).parent / "data" / "string_ops.jsonl"
TESTSET_PATH = Path(__file__).parent / "data" / "string_ops_test.jsonl"
OUTPUT_DIR = Path(__file__).parent / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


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


train_convs, train_targets = load_dataset(DATASET_PATH)
test_convs, test_targets = load_dataset(TESTSET_PATH)

train_prompts = [
    tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False)
    for c in train_convs
]
test_prompts = [
    tokenizer.apply_chat_template(c, add_generation_prompt=True, tokenize=False)
    for c in test_convs
]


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


train_inputs = tokenizer(
    train_prompts,
    return_tensors="pt",
    padding=True,
    padding_side="left",
).to(device)
test_inputs = tokenizer(
    test_prompts,
    return_tensors="pt",
    padding=True,
    padding_side="left",
).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
num_epochs = 5
num_samples = 4
batch_size = 8
max_new_tokens = 200

train_losses: list[float] = []
train_rewards: list[float] = []
test_rewards: list[float] = []

for epoch in range(num_epochs):
    model.train()
    num_train = train_inputs.input_ids.shape[0]  # shape = ()
    perm = torch.randperm(num_train, device=train_inputs.input_ids.device)
    epoch_loss = 0.0
    epoch_reward = 0.0
    num_batches = 0

    for start in range(0, num_train, batch_size):
        batch_idx = perm[start : start + batch_size]
        batch_inputs = train_inputs.input_ids[batch_idx]  # shape = (batch, prompt_len)
        batch_attention = train_inputs.attention_mask[
            batch_idx
        ]  # shape = (batch, prompt_len)
        batch_targets = [train_targets[i] for i in batch_idx.tolist()]

        expanded_ids = batch_inputs.repeat_interleave(
            num_samples, dim=0
        )  # shape = (batch * num_samples, prompt_len)
        expanded_attention = batch_attention.repeat_interleave(
            num_samples, dim=0
        )  # shape = (batch * num_samples, prompt_len)

        with torch.no_grad():
            outputs = cast(
                GenerateOutput,
            model.generate(
                input_ids=expanded_ids,
                attention_mask=expanded_attention,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True,
            ),
        )

        generated_ids = outputs.sequences[
            :, batch_inputs.shape[-1] :
        ]  # shape = (batch * num_samples, gen_len)

        full_ids = torch.cat(
            [expanded_ids, generated_ids], dim=1
        )  # shape = (batch * num_samples, prompt_len + gen_len)
        full_attention = torch.cat(
            [expanded_attention, torch.ones_like(generated_ids)], dim=1
        )  # shape = (batch * num_samples, prompt_len + gen_len)

        logits = model(
            input_ids=full_ids, attention_mask=full_attention
        ).logits  # shape = (batch * num_samples, prompt_len + gen_len, vocab)
        gen_logits = logits[
            :, batch_inputs.shape[-1] - 1 : -1, :
        ]  # shape = (batch * num_samples, gen_len, vocab)
        log_probs = (
            F.log_softmax(gen_logits, dim=-1)
            .gather(-1, generated_ids.unsqueeze(-1))
            .squeeze(-1)
        )  # shape = (batch * num_samples, gen_len)

        decoded = tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )  # shape = (batch * num_samples,)
        expanded_targets = [t for t in batch_targets for _ in range(num_samples)]
        rewards = torch.tensor(
            [
                reward_fn(pred, target)
                for pred, target in zip(decoded, expanded_targets)
            ],
            device=log_probs.device,
            dtype=log_probs.dtype,
        )  # shape = (batch * num_samples,)
        baseline = rewards.mean()  # shape = ()
        advantages = rewards - baseline  # shape = (batch * num_samples,)
        advantages = advantages.clamp(-1.0, 1.0)

        loss = -(log_probs.sum(dim=1) * advantages).mean()  # shape = ()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()
        epoch_reward += rewards.mean().item()
        num_batches += 1

    train_losses.append(epoch_loss / max(num_batches, 1))
    train_rewards.append(epoch_reward / max(num_batches, 1))

    model.eval()
    with torch.no_grad():
        test_outputs = cast(
            GenerateOutput,
            model.generate(
                input_ids=test_inputs.input_ids,
                attention_mask=test_inputs.attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                return_dict_in_generate=True,
            ),
        )
    test_generated = test_outputs.sequences[
        :, test_inputs.input_ids.shape[-1] :
    ]  # shape = (test_size, gen_len)
    test_decoded = tokenizer.batch_decode(
        test_generated, skip_special_tokens=True
    )  # shape = (test_size,)
    test_reward = sum(
        reward_fn(pred, target) for pred, target in zip(test_decoded, test_targets)
    ) / max(len(test_targets), 1)
    test_rewards.append(test_reward)

    print(
        f"epoch {epoch + 1}/{num_epochs} loss={train_losses[-1]:.4f} reward={train_rewards[-1]:.4f} test_reward={test_reward:.4f}"
    )

model.save_pretrained(OUTPUT_DIR / "model")
tokenizer.save_pretrained(OUTPUT_DIR / "model")

plt.figure(figsize=(7, 4))
plt.plot(train_losses, label="train_loss")
plt.xlabel("epoch")
plt.ylabel("loss")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "loss.png")
plt.close()

plt.figure(figsize=(7, 4))
plt.plot(train_rewards, label="train_reward")
plt.plot(test_rewards, label="test_reward")
plt.xlabel("epoch")
plt.ylabel("reward")
plt.legend()
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "reward.png")
plt.close()
