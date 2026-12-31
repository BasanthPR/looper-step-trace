"""An offline byte-level tokenizer with Qwen's framing tokens, so tests need no download.

Copied from goalyinc/looper-cookbook (Apache-2.0), looper_cookbook/message_formatters/unit_tests/tokenizers.py,
which the published package leaves out.
"""

from collections.abc import Sequence
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

QWEN_SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
QWEN_ADDED = (
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<think>",
    "</think>",
)


def byte_level(
    specials: Sequence[str], added: Sequence[str] = (), **tokens: str
) -> PreTrainedTokenizerFast:
    """A tokenizer whose ids are bytes, one for two newlines, ``specials`` and ``added``."""
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {char: index for index, char in enumerate(alphabet)}
    vocab["ĊĊ"] = len(vocab)
    raw = Tokenizer(models.BPE(vocab=vocab, merges=[("Ċ", "Ċ")]))
    raw.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(Regex(r"\n+"), "isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ]
    )
    raw.decoder = decoders.ByteLevel()
    raw.add_special_tokens([AddedToken(token, special=True) for token in specials])
    raw.add_tokens([AddedToken(token, special=False, normalized=False) for token in added])
    return PreTrainedTokenizerFast(tokenizer_object=raw, **tokens)


def qwen() -> PreTrainedTokenizerFast:
    """The framing tokens Qwen3's, Qwen3.5's and Qwen3.8's vocabularies share."""
    return byte_level(QWEN_SPECIALS, QWEN_ADDED, eos_token="<|im_end|>", pad_token="<|endoftext|>")
