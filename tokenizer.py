from dataclasses import dataclass
from typing import List, Optional
try:
    import tiktoken  # type: ignore
except Exception:
    tiktoken = None  # lazy import check

# Reserve a few special IDs after the 0-255 byte range
BOS_ID = 256
EOS_ID = 257
PAD_ID = 258
VOCAB_SIZE = 259  # 256 bytes + 3 specials


@dataclass
class TokenizerConfig:
    add_bos: bool = False
    add_eos: bool = False


class ByteTokenizer:
    """
    A simple byte-level tokenizer.
    - Encodes UTF-8 text into byte IDs [0..255].
    - Optionally prefixes BOS and/or appends EOS.
    - Decodes by joining bytes and decoding as UTF-8 (errors ignored).
    """

    def __init__(self, config: TokenizerConfig | None = None):
        self.config = config or TokenizerConfig()

    @property
    def vocab_size(self) -> int:
        return VOCAB_SIZE

    def encode(self, text: str) -> List[int]:
        b = text.encode("utf-8", errors="ignore")
        ids = list(b)
        if self.config.add_bos:
            ids = [BOS_ID] + ids
        if self.config.add_eos:
            ids = ids + [EOS_ID]
        return ids

    def decode(self, ids: List[int]) -> str:
        # Filter out special tokens for decoding
        bytes_list = [i for i in ids if 0 <= i < 256]
        try:
            return bytes(bytes_list).decode("utf-8", errors="ignore")
        except Exception:
            return ""

    def __repr__(self) -> str:
        return f"ByteTokenizer(add_bos={self.config.add_bos}, add_eos={self.config.add_eos})"


class TiktokenTokenizer:
    """
    Wrapper around OpenAI's `tiktoken` BPE tokenizers.

    Defaults to the GPT-2 vocabulary (50257 tokens). Does not add BOS/EOS by default.
    """

    def __init__(self, name: str = "gpt2"):
        if tiktoken is None:
            raise ImportError("tiktoken is not installed. Please `pip install tiktoken`. ")
        # Prefer explicit encoding name to avoid model alias differences
        self.enc = tiktoken.get_encoding(name)

    @property
    def vocab_size(self) -> int:
        return self.enc.n_vocab

    def encode(self, text: str) -> List[int]:
        ids = self.enc.encode(text, allowed_special={"<|endoftext|>"})
        # Note: tiktoken does not have standard BOS/EOS ids for gpt2 by default
        # so we do not inject them unless using a custom scheme.
        # Keeping add_bos/add_eos flags for API compatibility.
        return ids

    def decode(self, ids: List[int]) -> str:
        try:
            return self.enc.decode(ids)
        except Exception:
            return ""

    def __repr__(self) -> str:
        return f"TiktokenTokenizer(name={self.enc.name})"
