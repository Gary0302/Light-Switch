"""Math and code tasks with verifiable rewards: GSM8K (final answer) and MBPP (unit tests).

Pure Python (no torch), so prompts, answer checks and the test runner can be tested anywhere.

GSM8K: few-shot prompt in the dataset's own format ("Question: ...\\nAnswer: <steps>\\n#### <n>"),
calculator annotations <<...>> removed. Reward 1 when the number after "####" equals the gold answer
(`strict`); `flex` (last number in the completion) is reported too.

MBPP: the original paper's 3-shot prompt (tasks 2, 3, 4 of the prompt split), stop at "[DONE]".
Reward 1 when the completion plus the three asserts exits with code 0 in a fresh Python process
within the time limit.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

GSM8K_REPO, GSM8K_FILE = "openai/gsm8k", "main/{split}-00000-of-00001.parquet"
MBPP_REPO, MBPP_FILE = "google-research-datasets/mbpp", "full/{split}-00000-of-00001.parquet"
MBPP_SHOT_IDS = (2, 3, 4)


@dataclass
class Problem:
    task: str
    pid: str
    prompt: str
    ref: object                      # gsm8k: gold answer string; mbpp: dict(tests, setup)
    stop: tuple = field(default_factory=tuple)


def read_parquet(repo: str, path: str) -> list[dict]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    return pq.read_table(hf_hub_download(repo, path, repo_type="dataset")).to_pylist()


def truncate(text: str, stop) -> str:
    cut = len(text)
    for s in stop:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


# ------------------------------------------------------------------ GSM8K

_CALC = re.compile(r"<<[^>]*>>")
_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
GSM8K_STOP = ("\n\n", "Question:")


def norm_num(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.strip().replace(",", "").replace("$", "").rstrip(".")
    try:
        v = float(s)
    except ValueError:
        return None
    if v != v or v in (float("inf"), float("-inf")):
        return None
    return str(int(v)) if v == int(v) else repr(v)


def gsm8k_solution(answer: str) -> str:
    return _CALC.sub("", answer).strip()


def gsm8k_gold(answer: str) -> str:
    return norm_num(answer.split("####")[-1])


def gsm8k_extract(completion: str) -> tuple[str | None, str | None]:
    strict = None
    if "####" in completion:
        m = _NUM.search(completion.split("####", 1)[1])
        strict = norm_num(m.group()) if m else None
    nums = _NUM.findall(completion)
    flex = norm_num(nums[-1]) if nums else None
    return strict, flex


def gsm8k_shots(train_rows: list[dict], n_shot: int) -> str:
    return "".join(f"Question: {r['question']}\nAnswer: {gsm8k_solution(r['answer'])}\n\n" for r in train_rows[:n_shot])


def gsm8k_problems(train_rows: list[dict], rows: list[dict], split: str, n_shot: int = 8) -> list[Problem]:
    shots = gsm8k_shots(train_rows, n_shot)
    start = n_shot if split == "train" else 0           # never ask a question that is a shot
    return [Problem("gsm8k", f"gsm8k-{split}-{i}", shots + f"Question: {r['question']}\nAnswer:",
                    gsm8k_gold(r["answer"]), GSM8K_STOP)
            for i, r in enumerate(rows) if i >= start]


def gsm8k_score(completion: str, gold: str) -> dict:
    strict, flex = gsm8k_extract(completion)
    return dict(reward=float(strict is not None and strict == gold), flex=float(flex is not None and flex == gold),
                pred=strict)


# ------------------------------------------------------------------ MBPP

MBPP_STOP = ("[DONE]", "\nYou are an expert", "[BEGIN]")


def _clean_code(code: str) -> str:
    return code.replace("\r\n", "\n").replace("\t", "    ").strip()


def mbpp_block(r: dict, with_code: bool) -> str:
    s = (f"You are an expert Python programmer, and here is your task: {r['text']} "
         f"Your code should pass these tests:\n\n" + "\n".join(r["test_list"]) + "\n[BEGIN]\n")
    if with_code:
        s += _clean_code(r["code"]) + "\n[DONE]\n\n"
    return s


def mbpp_problems(prompt_rows: list[dict], rows: list[dict], split: str, n_shot: int = 3) -> list[Problem]:
    by_id = {r["task_id"]: r for r in prompt_rows}
    shots = "".join(mbpp_block(by_id[i], True) for i in MBPP_SHOT_IDS[:n_shot])
    return [Problem("mbpp", f"mbpp-{r['task_id']}", shots + mbpp_block(r, False),
                    dict(tests=list(r["test_list"]), setup=r.get("test_setup_code") or ""), MBPP_STOP)
            for r in rows]


def _limits():  # runs in the child before exec
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    except Exception:
        pass


def run_tests(code: str, tests: list[str], setup: str = "", timeout: float = 10.0) -> bool:
    """True only if every assert ran: a random nonce printed after the last test must reach stdout,
    so a completion that exits early (sys.exit(0), os._exit(0)) does not pass."""
    nonce = os.urandom(16).hex()
    prog = "\n".join([setup, code, "", *tests, f"import sys as _s; _s.stdout.write({nonce!r}); _s.stdout.flush()", ""])
    if "\x00" in prog:  # cannot be an argv string, and Python rejects null bytes in source anyway
        return False
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "stdout")
        try:
            with open(out, "wb") as f:
                p = subprocess.run([sys.executable, "-I", "-c", prog], cwd=d, stdin=subprocess.DEVNULL,
                                   stdout=f, stderr=subprocess.DEVNULL, timeout=timeout,
                                   preexec_fn=_limits if os.name == "posix" else None,
                                   env={"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0"})
        except subprocess.TimeoutExpired:
            return False
        except (OSError, ValueError):  # e.g. an argument the OS refuses; a completion must never stop training
            return False
        if p.returncode != 0:
            return False
        with open(out, "rb") as f:
            f.seek(max(0, os.path.getsize(out) - 64))
            return f.read().decode("ascii", "ignore").endswith(nonce)


def mbpp_score(completion: str, ref: dict) -> dict:
    ok = run_tests(_clean_code(completion), ref["tests"], ref["setup"])
    return dict(reward=float(ok))


# ------------------------------------------------------------------ dispatch

def load_rows(task: str, split: str) -> list[dict]:
    """split may join several with '+', e.g. 'train+validation'."""
    repo, f = (GSM8K_REPO, GSM8K_FILE) if task == "gsm8k" else (MBPP_REPO, MBPP_FILE)
    return [r for sp in split.split("+") for r in read_parquet(repo, f.format(split=sp))]


def load_problems(task: str, split: str, n_shot: int = 8, mbpp_shots: int = 3) -> list[Problem]:
    """Few-shot (base model) or zero-shot (n_shot=0 / mbpp_shots=0, after SFT) problems."""
    if task == "gsm8k":
        train = load_rows("gsm8k", "train")
        rows = train if split == "train" else load_rows("gsm8k", split)
        return gsm8k_problems(train, rows, split, n_shot)
    if task == "mbpp":
        return mbpp_problems(load_rows("mbpp", "prompt"), load_rows("mbpp", split), split, mbpp_shots)
    raise ValueError(task)


OSS_REPO, OSS_FILE = "bigcode/self-oss-instruct-sc2-exec-filter-50k", "data/train-00000-of-00001.parquet"
_PY_BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def oss_sft_pairs() -> list[tuple[str, str]]:
    """self-oss-instruct (execution-filtered Python, ODC-By): instruction -> the response's first python
    block, in MBPP's prompt style without the test lines (the responses carry no runnable asserts, so
    this data is for SFT only)."""
    out = []
    for r in read_parquet(OSS_REPO, OSS_FILE):
        blocks = _PY_BLOCK.findall(r["response"] or "")
        if not blocks:
            continue
        text = " ".join(r["instruction"].split())
        out.append((f"You are an expert Python programmer, and here is your task: {text}\n[BEGIN]\n",
                    _clean_code(blocks[0]) + "\n[DONE]"))
    return out


def fit_length(problems: list[Problem], tok, max_prompt: int) -> tuple[list[Problem], list[str]]:
    """Drop problems whose prompt is longer than max_prompt tokens (the models were trained on 2,048)."""
    keep, dropped = [], []
    for p in problems:
        (keep if len(tok(p.prompt).input_ids) <= max_prompt else dropped).append(p)
    return keep, [p.pid for p in dropped]


def sft_pairs(task: str, rows: list[dict]) -> list[tuple[str, str]]:
    """(zero-shot prompt, target) pairs; the target ends with the task's stop marker."""
    if task == "gsm8k":
        return [(f"Question: {r['question']}\nAnswer:", f" {gsm8k_solution(r['answer'])}\n\n") for r in rows]
    return [(mbpp_block(r, False), _clean_code(r["code"]) + "\n[DONE]") for r in rows]


def score(problem: Problem, completion: str) -> dict:
    text = truncate(completion, problem.stop)
    if problem.task == "gsm8k":
        return gsm8k_score(text, problem.ref)
    return mbpp_score(text, problem.ref)


def score_many(pairs: list[tuple[Problem, str]], workers: int = 4) -> list[dict]:
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda pc: score(*pc), pairs))
