from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT.parent/'02_mxfp4_rotation/.cache'
SMALL = CACHE/'replay'
BIG = CACHE/'scale_models/qwen2.5-3b'
LLAMA = CACHE/'scale_models/llama-3.2-3b'
PROMPTS = [
    "Hello, world!", "中文测试：北京欢迎你。", "def add(a, b):\n    return a + b\n",
    "It's 2026 — we're ready!\n", "π≈3.14159265, café, naïve", "🧠🚀  数据 Science",
    "x = [i**2 for i in range(10)]\nprint(x)\n", "\t \n\n  a\r\n  b   ",
    "<|im_start|>user\nHi!<|im_end|>\n", "漢字かなカナ العربية １２３٤५"
]
PARITY_TEXT = 'The capital of France is Paris.'
