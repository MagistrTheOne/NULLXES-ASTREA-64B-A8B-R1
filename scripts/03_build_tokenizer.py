import argparse
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


SPECIAL_TOKENS = [
    "<|bos|>",
    "<|eos|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|tool|>",
    "<|tool_call|>",
    "<|tool_result|>",
    "<|reasoning|>",
    "<|final|>",
    "<|end|>",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="")
    parser.add_argument("--output", default="tokenizer")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer(BPE(unk_token="<|end|>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)

    corpus_files = []
    if args.corpus:
        corpus_path = Path(args.corpus)
        if corpus_path.is_dir():
            corpus_files = [str(path) for path in corpus_path.rglob("*") if path.is_file()]
        elif corpus_path.is_file():
            corpus_files = [str(corpus_path)]

    trainer = BpeTrainer(
        vocab_size=131072,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=ByteLevel.alphabet(),
        show_progress=False,
    )
    if corpus_files:
        tokenizer.train(corpus_files, trainer)
    else:
        tokenizer.train_from_iterator(
            ["ASTREA architecture validation", "1234567890", '{"json":true}', "print('Unicode: Привет')"],
            trainer,
        )

    tokenizer.save(str(output / "tokenizer.json"))
    (output / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "unk_token": "<|end|>",
                "bos_token": "<|bos|>",
                "eos_token": "<|eos|>",
                "pad_token": "<|pad|>",
                "model_max_length": 131072,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    special_map = {token: token for token in SPECIAL_TOKENS}
    (output / "special_tokens_map.json").write_text(
        json.dumps(special_map, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
