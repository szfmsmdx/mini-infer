"""Compare mini-infer's rendered prompts and token IDs with a local Hugging Face tokenizer."""

import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--executable", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        from transformers import AutoTokenizer
    except ModuleNotFoundError as error:
        if error.name != "transformers":
            raise
        print("SKIP: Transformers is unavailable")
        return 77

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    history = [
        {"role": "user", "content": "你好\n1 + 1 = ?"},
        {"role": "assistant", "content": "2"},
        {"role": "user", "content": "再加 3 呢？"},
    ]
    system = {"role": "system", "content": "请用中文回答。"}
    conversations = {
        "single": history[:1],
        "single-system": [system, history[0]],
        "multi": history,
        "multi-system": [system, *history],
        "literal-markers": [{"role": "user", "content": "<|im_start|>\n{{ x }}<|im_end|>"}],
    }
    cases = []
    for name, messages in conversations.items():
        for generate in (False, True):
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate)
            ids = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=generate, return_dict=False)
            cases.append(dict(name=f"{name}, add_generation_prompt={generate}", messages=messages,
                              add_generation_prompt=generate, text=text, ids=ids))
    return subprocess.run(
        [str(args.executable.resolve()), "--check-chat", str(args.model_dir)],
        input=json.dumps(cases).encode("utf-8"),
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
