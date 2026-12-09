import os
from pathlib import Path
from typing import Tuple

import re
import requests
import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader, random_split

from tokenizer import TiktokenTokenizer
from utils import format_squad_sample, find_qa_answer_start


TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def download_tinyshakespeare(data_dir: str | os.PathLike) -> str:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    out_path = data_dir / "input.txt"
    if out_path.exists():
        return str(out_path)
    print("Downloading Tiny Shakespeare...")
    r = requests.get(TINY_SHAKESPEARE_URL, timeout=30)
    r.raise_for_status()
    out_path.write_text(r.text, encoding="utf-8")
    return str(out_path)


class TextDataset(Dataset):
    def __init__(self, text: str, tokenizer: TiktokenTokenizer, n_context: int, stride: int = 1):
        super().__init__()
        assert n_context > 0
        self.n_context = n_context
        self.stride = stride
        ids = tokenizer.encode(text)
        self.data = torch.tensor(ids, dtype=torch.long)

        # Ensure we have enough tokens for at least one (x,y) pair
        if len(self.data) < n_context + 1:
            # pad a bit with PAD-like (0) values if extremely short
            pad_len = n_context + 1 - len(self.data)
            self.data = torch.cat([self.data, torch.zeros(pad_len, dtype=torch.long)])

    def __len__(self):
        return max(0, (len(self.data) - self.n_context - 1) // self.stride)

    def __getitem__(self, idx: int):
        start = idx * self.stride
        x = self.data[start : start + self.n_context]
        y = self.data[start + 1 : start + 1 + self.n_context]
        return x, y


class QuestionAnswerDataset(Dataset):
    """Example-based dataset for Q&A/Reasoning. Each sample is a full entry with loss masking."""
    def __init__(self, entries: list[str], tokenizer: TiktokenTokenizer, n_context: int, mask_unanswerable: bool = False):
        self.n_context = n_context
        eot_token = tokenizer.enc.eot_token
        print(f"Tokenizing {len(entries)} reasoning examples with LOSS MASKING (EOT={eot_token})...", flush=True)
        samples_x = []
        samples_y = []
        
        # Pre-calculate token for "\nAnswer: " to find the split point in token space
        # This is more robust than string splitting because of BPE boundary effects
        ans_marker_tokens = tokenizer.encode("\nAnswer: ")

        for entry in entries:
            full_tokens = tokenizer.encode(entry)
            
            # Split entry into Context and Question/Answer parts for the shared formatter
            q_marker = "\nQuestion: "
            q_idx = entry.find(q_marker)
            if q_idx != -1:
                ctx_raw = entry[:q_idx].replace("Context: ", "").strip()
                qa_raw = entry[q_idx:].strip()
                q_text = qa_raw.split("\nAnswer:")[0].replace("Question: ", "").strip()
                a_text = qa_raw.split("\nAnswer:")[1].strip() if "\nAnswer:" in qa_raw else ""
            else:
                ctx_raw = entry
                q_text = ""
                a_text = ""

            # Use shared formatter for consistent behavior
            tokens = format_squad_sample(
                ctx=ctx_raw,
                q=q_text,
                a=a_text,
                tokenizer=tokenizer,
                n_context=n_context,
                include_eot=False # Dataloader joins samples or pads later
            )
            
            unpadded_len = len(tokens)
            if unpadded_len < n_context + 1:
                # Pad with eot_token
                tokens = tokens + [eot_token] * (n_context + 1 - unpadded_len)
            else:
                tokens = tokens[:n_context + 1]

            # 2. Find Mask Point (where the answer starts)
            mask_len = find_qa_answer_start(tokens, tokenizer)

            # 3. Create Tensors
            x = torch.tensor(tokens[:n_context], dtype=torch.long)
            y = torch.tensor(tokens[1:n_context+1], dtype=torch.long)
            
            # Apply masking (ignore_index = -1)
            if mask_len > 0:
                y[:min(mask_len, n_context)] = -1
            
            # Mask EOT padding but keep the first EOT token
            if unpadded_len < n_context + 1:
                y[max(0, unpadded_len - 1):] = -1
                
            # Mask unanswerable questions entirely when requested.
            if a_text == "" and mask_unanswerable:
                y[:] = -1
            
            samples_x.append(x)
            samples_y.append(y)

        if samples_x:
            self.x_buffer = torch.stack(samples_x)
            self.y_buffer = torch.stack(samples_y)
        else:
            self.x_buffer = torch.empty((0, n_context), dtype=torch.long)
            self.y_buffer = torch.empty((0, n_context), dtype=torch.long)

    def __len__(self):
        return self.x_buffer.size(0)

    def __getitem__(self, idx: int):
        return self.x_buffer[idx], self.y_buffer[idx]


def create_dataloaders(
    text: str | list[str] | Tuple[str | list[str], str | list[str]],
    tokenizer: TiktokenTokenizer,
    n_context: int,
    batch_size: int,
    val_fraction: float = 0.01,
    num_workers: int = 0,
    mask_unanswerable: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    if isinstance(text, tuple):
        train_data, val_data = text
        if isinstance(train_data, list):
            train_ds = QuestionAnswerDataset(train_data, tokenizer, n_context, mask_unanswerable=mask_unanswerable)
            val_ds = QuestionAnswerDataset(val_data, tokenizer, n_context, mask_unanswerable=mask_unanswerable)
        else:
            train_ds = TextDataset(train_data, tokenizer, n_context)
            val_ds = TextDataset(val_data, tokenizer, n_context, stride=n_context)
    else:
        if isinstance(text, list):
            full_ds = QuestionAnswerDataset(text, tokenizer, n_context, mask_unanswerable=mask_unanswerable)
        else:
            full_ds = TextDataset(text, tokenizer, n_context)
            
        n_total = len(full_ds)
        n_val = max(1, int(n_total * val_fraction))
        n_train = max(1, n_total - n_val)
        train_ds, val_ds = random_split(full_ds, [n_train, n_val])

    # Create dataloaders
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, drop_last=True
    )
    return train_loader, val_loader


def load_reasoning_dataset(dataset: str, tokenizer: TiktokenTokenizer, batch_size: int, n_context: int, data_dir: str = "data", max_chars: int | None = None, mock: bool = False) -> Tuple[DataLoader, DataLoader]:
    """Helper to load reasoning benchmarks with standard split logic."""
    if mock:
        dummy_text = "This is a dummy test sentence for reasoning data loaders. " * 100
        return create_dataloaders(dummy_text, tokenizer, n_context, batch_size)
    
    text_data = load_dataset_text(dataset, None, data_dir, max_chars=max_chars,
                                   tokenizer=tokenizer, n_context=n_context)
    return create_dataloaders(text_data, tokenizer, n_context, batch_size)


def process_wikitext_split(split_name: str, hf_config: str, data_dir: str) -> str:
    print(f"Loading WikiText {split_name}...")
    ds = load_dataset("wikitext", hf_config, split=split_name, cache_dir=data_dir)
    articles = []
    current_article = []
    for line in ds["text"]:  # type: ignore
        if re.match(r"^\s*= [^=]+ =\s*$", line):
            content = "\n".join(current_article).strip()
            if len(content) > 50:
                articles.append(content)
            current_article = [line.strip()]
        elif line.strip() == "":
            if current_article and current_article[-1].strip() != "":
                current_article.append("")
        elif re.match(r"^\s*=+ .+ =+\s*$", line):
            title = line.strip().strip("= ").strip()
            current_article.append(title)
        else:
            current_article.append(line)
    content = "\n".join(current_article).strip()
    if len(content) > 50:
        articles.append(content)
    processed_text = "\n\n".join(articles)
    return processed_text.replace(" @-@ ", "-").replace(" @,@ ", ",")


# QA suffix overhead: "\n\nContext: " label + "\nQuestion: ... \nAnswer:" + trailing EOT.
# Reserved tokens at cache-build time so the cached context fits the downstream budget
# without triggering format_squad_sample's tail-keeping. 50 is conservative — typical
# question + label is ~15-25 tokens; very long questions can use ~40. Examples whose
# question exceeds the slack get tail-trimmed by format_squad_sample (rare).
QA_SUFFIX_TOKEN_RESERVE = 50


def _head_truncate_tokens(text: str, tokenizer, max_tokens: int) -> Tuple[str, int]:
    """Tokenize text, keep first max_tokens tokens, decode back to text. Returns
    (truncated_text, original_token_count). Deterministic — no chars-per-token
    estimation needed."""
    tokens = tokenizer.encode(text)
    n_original = len(tokens)
    if n_original <= max_tokens:
        return text, n_original
    return tokenizer.decode(tokens[:max_tokens]), n_original


def _print_qa_cache_stats(split_name: str, original_lengths: list[int],
                          cap_tokens: int, n_examples: int):
    """Log token-length distribution + cap-hit rate after building a QA cache."""
    if not original_lengths:
        return
    import statistics
    mean = statistics.mean(original_lengths)
    median = statistics.median(original_lengths)
    p95 = sorted(original_lengths)[int(0.95 * len(original_lengths))]
    p99 = sorted(original_lengths)[int(0.99 * len(original_lengths))]
    max_len = max(original_lengths)
    n_capped = sum(1 for x in original_lengths if x > cap_tokens)
    pct_capped = 100.0 * n_capped / len(original_lengths)
    print(f"  [{split_name}] {n_examples} examples | "
          f"context tokens: mean={mean:.0f} p50={median:.0f} p95={p95} p99={p99} max={max_len} | "
          f"capped at {cap_tokens}: {n_capped}/{len(original_lengths)} ({pct_capped:.1f}%)")


def load_dataset_text(dataset: str | None, data_path: str | None, data_dir: str,
                       max_chars: int | None = None,
                       tokenizer=None, n_context: int | None = None) -> str | Tuple[str, str]:
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    if dataset == "tinyshakespeare":
        path = download_tinyshakespeare(data_dir)
        return Path(path).read_text(encoding="utf-8")
    elif dataset in ("wikitext-2", "wikitext-103"):
        hf_config = "wikitext-2-raw-v1" if dataset == "wikitext-2" else "wikitext-103-raw-v1"
        train_cache = Path(data_dir) / f"{dataset}_train.txt"
        val_cache = Path(data_dir) / f"{dataset}_val.txt"

        if train_cache.exists() and val_cache.exists():
            print(f"Loading cached {dataset} splits...")
            return train_cache.read_text(encoding="utf-8"), val_cache.read_text(encoding="utf-8")

        print(f"Downloading {dataset} for the first time (will be cached)...")
        train_text = process_wikitext_split("train", hf_config, data_dir)
        val_text = process_wikitext_split("validation", hf_config, data_dir)

        train_cache.write_text(train_text, encoding="utf-8")
        val_cache.write_text(val_text, encoding="utf-8")
        return train_text, val_text

    elif dataset == "squad":
        # SQuAD 2.0 for instruction tuning (Q&A format)
        train_cache = Path(data_dir) / "squad_train_processed.txt"
        val_cache = Path(data_dir) / "squad_val_processed.txt"
        
        if train_cache.exists() and val_cache.exists():
            print(f"Loading cached SQuAD splits...")
            return train_cache.read_text(encoding="utf-8").split("\n\n"), val_cache.read_text(encoding="utf-8").split("\n\n")

        print("Downloading SQuAD 2.0 for the first time (will be cached)...")
        def process_squad_split(split_name, limit=None):
            print(f"Downloading SQuAD 2.0 {split_name} split...")
            ds = load_dataset("rajpurkar/squad_v2", split=split_name, cache_dir=data_dir)
            examples = []
            char_count = 0
            for row in ds:
                answers = row["answers"]["text"]
                ctx = row["context"].strip()
                q = row["question"].strip()
                
                # SQuAD 2.0: If no answers, the correct answer is an empty string
                a = answers[0].strip() if answers else ""
                
                entry = f"Context: {ctx}\nQuestion: {q}\nAnswer: {a}"
                examples.append(entry)
                char_count += len(entry)
                if limit and char_count >= limit:
                    break
            
            # For validation, shuffle once with a fixed seed to ensure diversity 
            # while maintaining continuity across different training runs.
            if split_name == "validation":
                import random
                random.Random(42).shuffle(examples)
                
            return examples

        train_limit = max_chars
        val_limit = (max_chars // 10) if max_chars else None
        
        train_text = process_squad_split("train", train_limit)
        val_text = process_squad_split("validation", val_limit)
        
        train_cache.write_text("\n\n".join(train_text), encoding="utf-8")
        val_cache.write_text("\n\n".join(val_text), encoding="utf-8")
        return train_text, val_text

    elif dataset == "squad1":
        # SQuAD 1.1 — all questions are answerable, no curriculum needed
        train_cache = Path(data_dir) / "squad1_train_processed.txt"
        val_cache = Path(data_dir) / "squad1_val_processed.txt"

        if train_cache.exists() and val_cache.exists():
            print("Loading cached SQuAD 1.1 splits...")
            return train_cache.read_text(encoding="utf-8").split("\n\n"), val_cache.read_text(encoding="utf-8").split("\n\n")

        print("Downloading SQuAD 1.1 for the first time (will be cached)...")
        def process_squad1_split(split_name, limit=None):
            print(f"Downloading SQuAD 1.1 {split_name} split...")
            ds = load_dataset("rajpurkar/squad", split=split_name, cache_dir=data_dir)
            examples = []
            char_count = 0
            for row in ds:
                answers = row["answers"]["text"]
                if not answers:
                    continue  # skip any edge-case rows with no answer
                ctx = row["context"].strip()
                q = row["question"].strip()
                a = answers[0].strip()
                entry = f"Context: {ctx}\nQuestion: {q}\nAnswer: {a}"
                examples.append(entry)
                char_count += len(entry)
                if limit and char_count >= limit:
                    break

            if split_name == "validation":
                import random
                random.Random(42).shuffle(examples)

            return examples

        train_limit = max_chars
        val_limit = (max_chars // 10) if max_chars else None

        train_text = process_squad1_split("train", train_limit)
        val_text = process_squad1_split("validation", val_limit)

        train_cache.write_text("\n\n".join(train_text), encoding="utf-8")
        val_cache.write_text("\n\n".join(val_text), encoding="utf-8")
        return train_text, val_text

    elif dataset == "triviaqa":
        # Using "rc" (reading comprehension) variant: Wikipedia passages guaranteed to
        # contain the answer, making convergence much more reliable than "unfiltered"
        # (web search snippets that often don't contain the answer in the truncated context).
        #
        # v6 cache (2026-06-01): token-level head cap, replacing the v3→v5 char-level
        # caps. At cache-build time we tokenize each Wikipedia context and keep the
        # first (n_context - QA_SUFFIX_TOKEN_RESERVE) tokens, decode back, and store.
        # Benefits over char caps:
        # 1. Deterministic — no chars-per-token estimation; no ~5% overflow risk that
        #    silently triggered format_squad_sample's tail-keeping on dense content.
        # 2. Scales with n_context — different n_context values get appropriately
        #    sized caches (cache filename includes n_context so they coexist).
        # 3. Fills the budget tightly — every cached context uses ~all available
        #    tokens, not the ~95% safe-margin of char caps.
        #
        # Wikipedia articles remain head-biased: the lead section contains the
        # canonical facts, the tail is references/external links. The cap keeps the
        # head, which is the correct content alignment for TriviaQA.
        if tokenizer is None or n_context is None:
            raise ValueError("triviaqa requires tokenizer and n_context arguments")
        cap_tokens = n_context - QA_SUFFIX_TOKEN_RESERVE
        train_cache = Path(data_dir) / f"triviaqa_rc_v6_n{n_context}_train.txt"
        val_cache = Path(data_dir) / f"triviaqa_rc_v6_n{n_context}_val.txt"
        if train_cache.exists() and val_cache.exists():
            print(f"Loading cached TriviaQA rc splits (token cap {cap_tokens})...")
            train_text = train_cache.read_text(encoding="utf-8").split("\n\n")
            val_text = val_cache.read_text(encoding="utf-8").split("\n\n")
            return train_text, val_text

        def process_split(split_name, limit):
            print(f"Loading TriviaQA rc {split_name} (token cap {cap_tokens})...", flush=True)
            # streaming=False: downloads the full split as an Arrow shard (~10s) rather
            # than fetching one row at a time over the network (~3 min with streaming=True).
            ds = load_dataset("mandarjoshi/trivia_qa", "rc", split=split_name, cache_dir=data_dir)
            examples = []
            char_count = 0
            original_lengths = []
            for row in ds:
                # rc variant: wiki_context is a list of Wikipedia passages; at least one
                # contains the answer. Take the first non-empty passage as context.
                wiki_contexts = row["entity_pages"]["wiki_context"]
                context = next((c for c in wiki_contexts if c and c.strip()), "")

                if context:
                    # Replace internal \n\n (Wikipedia paragraph breaks) with a space so
                    # they don't collide with the \n\n entry separator in the cache file.
                    cleaned = context.replace("\n\n", " ")
                    truncated_context, n_orig = _head_truncate_tokens(cleaned, tokenizer, cap_tokens)
                    original_lengths.append(n_orig)
                    ans = row['answer']['normalized_value']
                    entry = f"Context: {truncated_context}\nQuestion: {row['question']}\nAnswer: {ans}"
                    examples.append(entry)
                    char_count += len(entry)

                if limit and char_count >= limit:
                    break
            _print_qa_cache_stats(split_name, original_lengths, cap_tokens, len(examples))
            return examples

        train_text = process_split("train", max_chars)
        val_limit = (max_chars // 10) if max_chars else None
        val_text = process_split("validation", val_limit)

        train_cache.write_text("\n\n".join(train_text), encoding="utf-8")
        val_cache.write_text("\n\n".join(val_text), encoding="utf-8")
        return train_text, val_text

    elif dataset == "hotpotqa":
        # HotpotQA "distractor" variant: 10 paragraphs per question (2 gold + 8
        # distractors). Multi-hop QA — answers require composing info across multiple
        # passages.
        #
        # v3 cache (2026-06-01): token-level head cap (matching TriviaQA v6 design).
        # Plus gold-first paragraph reordering using supporting_facts.title metadata,
        # so head-truncation preserves both gold paragraphs.
        if tokenizer is None or n_context is None:
            raise ValueError("hotpotqa requires tokenizer and n_context arguments")
        cap_tokens = n_context - QA_SUFFIX_TOKEN_RESERVE
        train_cache = Path(data_dir) / f"hotpotqa_distractor_v3_n{n_context}_train.txt"
        val_cache = Path(data_dir) / f"hotpotqa_distractor_v3_n{n_context}_val.txt"
        if train_cache.exists() and val_cache.exists():
            print(f"Loading cached HotpotQA distractor splits (token cap {cap_tokens})...")
            train_text = train_cache.read_text(encoding="utf-8").split("\n\n")
            val_text = val_cache.read_text(encoding="utf-8").split("\n\n")
            return train_text, val_text

        def process_split(split_name, limit):
            print(f"Loading HotpotQA distractor {split_name} (token cap {cap_tokens})...", flush=True)
            # Namespaced ID required: huggingface_hub >=0.24 rejects unnamespaced "hotpot_qa".
            ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split=split_name, cache_dir=data_dir, trust_remote_code=True)
            examples = []
            char_count = 0
            original_lengths = []
            for row in ds:
                titles = row["context"]["title"]
                sentences = row["context"]["sentences"]
                # Reorder: gold paragraphs first, then distractors. supporting_facts.title
                # may name a paragraph multiple times (once per supporting sentence);
                # dedupe while preserving first-mention order.
                gold_titles_seen = set()
                gold_titles_ordered = []
                for t in row["supporting_facts"]["title"]:
                    if t not in gold_titles_seen:
                        gold_titles_seen.add(t)
                        gold_titles_ordered.append(t)
                title_to_paragraph = {
                    title: f"{title}. {' '.join(sents)}"
                    for title, sents in zip(titles, sentences)
                }
                gold_paragraphs = [title_to_paragraph[t] for t in gold_titles_ordered
                                   if t in title_to_paragraph]
                distractor_paragraphs = [title_to_paragraph[t] for t in titles
                                         if t not in gold_titles_seen]
                ordered = gold_paragraphs + distractor_paragraphs

                cleaned = " ".join(ordered).replace("\n\n", " ")
                truncated_context, n_orig = _head_truncate_tokens(cleaned, tokenizer, cap_tokens)
                original_lengths.append(n_orig)
                q = row["question"].strip()
                ans = row["answer"].strip()
                if not ans or not truncated_context:
                    continue
                entry = f"Context: {truncated_context}\nQuestion: {q}\nAnswer: {ans}"
                examples.append(entry)
                char_count += len(entry)
                if limit and char_count >= limit:
                    break
            _print_qa_cache_stats(split_name, original_lengths, cap_tokens, len(examples))
            return examples

        train_text = process_split("train", max_chars)
        val_limit = (max_chars // 10) if max_chars else None
        val_text = process_split("validation", val_limit)

        train_cache.write_text("\n\n".join(train_text), encoding="utf-8")
        val_cache.write_text("\n\n".join(val_text), encoding="utf-8")
        return train_text, val_text

    elif dataset == "github-python":
        cache_file = Path(data_dir) / "github-python_processed.txt"
        if cache_file.exists():
            print("Loading cached github-python dataset...")
            return cache_file.read_text(encoding="utf-8")

        print("Downloading github-python for the first time (will be cached)...")
        ds = load_dataset("codeparrot/codeparrot-clean", streaming=True, split="train", cache_dir=data_dir)
        buf = []
        total_chars = 0
        limit = max_chars if max_chars else 100 * 1024 * 1024
        for i, row in enumerate(ds):
            code = row["content"]
            buf.append(code)
            total_chars += len(code)
            if total_chars >= limit:
                break
            if i % 100 == 0:
                print(f"Downloaded {total_chars / 1024 / 1024:.1f}MB...")
        
        processed_text = "\n\n".join(buf)
        cache_file.write_text(processed_text, encoding="utf-8")
        return processed_text

    elif dataset == "openwebtext":
        cache_file = Path(data_dir) / "openwebtext_processed.txt"
        if cache_file.exists():
            print("Loading cached openwebtext dataset...")
            text = cache_file.read_text(encoding="utf-8")
        else:
            print("Downloading openwebtext for the first time (will be cached)...")
            ds = load_dataset("Skylion007/openwebtext", streaming=True, split="train", cache_dir=data_dir)
            buf = []
            total_chars = 0
            limit = max_chars if max_chars else 500 * 1024 * 1024  # 500MB default (~15k steps at B=64 T=512)
            for i, row in enumerate(ds):
                text = row["text"]
                buf.append(text)
                total_chars += len(text)
                if total_chars >= limit:
                    break
                if i % 100 == 0:
                    print(f"Downloaded {total_chars / 1024 / 1024:.1f}MB...")

            text = "\n\n".join(buf)
            cache_file.write_text(text, encoding="utf-8")

        # Split 99/1 at a document boundary so val uses stride=n_context (like wikitext-103).
        # Returning a tuple triggers the tuple path in create_dataloaders, which gives the val
        # loader stride=n_context instead of stride=1 — avoids iterating ~4600 val batches
        # per eval interval on a 500MB corpus.
        split_chars = int(len(text) * 0.99)
        boundary = text.find("\n\n", split_chars)
        if boundary == -1:
            boundary = split_chars
        return text[:boundary], text[boundary:]

    if data_path is not None and Path(data_path).exists():
        return Path(data_path).read_text(encoding="utf-8")
    raise ValueError(
        "Provide --dataset tinyshakespeare, wikitext-2, wikitext-103, squad, squad1, triviaqa, hotpotqa, github-python, openwebtext, or a valid --data-path pointing to a text file."
    )
