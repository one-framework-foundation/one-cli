"""The task sets: quality, tool calling and the long-horizon agent repo.

Copied from the Gemma 4 family eval harness (2026-11) so the numbers stay
comparable with that run; the original file is never edited from here. Every
checker is a pure function of the answer text or the parsed tool calls, so a
stored answer can be rescored without generating it again.

One deliberate difference from that run: the string-reversal task reverses
'nightingale' (11 letters, like the original word), so the shipped text
carries no internal name. Compare that one row with care.

Edit a task and TASKSET_SHA256 changes; every report carries it, so two runs
with different task sets never sit in one table unnoticed.
"""
# ruff: noqa: E731
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

TASKSET_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def strip_think(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"<\|channel>thought.*?<channel\|>", "", text, flags=re.S)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    return text.strip()


def first_json(text: str) -> Any:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M)
    m = re.search(r"[\{\[].*[\}\]]", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def code_block(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text



def run_py(code: str, test: str, timeout: int = 20) -> bool:
    """Run the model's code with the task's asserts in an isolated interpreter."""
    d = Path(tempfile.mkdtemp(prefix="modeleval-py-"))
    (d / "sol.py").write_text(code + "\n\n" + test + "\nprint('ALLPASS')\n")
    try:
        p = subprocess.run([sys.executable, "-I", "sol.py"], cwd=d, capture_output=True,
                           text=True, timeout=timeout)
        ok = "ALLPASS" in p.stdout
    except subprocess.TimeoutExpired:
        ok = False
    shutil.rmtree(d, ignore_errors=True)
    return ok


# ----------------------------------------------------------------- quality

CODE_TESTS = {
    "parse_duration": (
        "Write a Python function parse_duration(s) that converts strings like '1h30m', "
        "'45s', '2h5s', '1h2m3s' into total seconds (int). Units h, m, s each appear at "
        "most once, in that order. Raise ValueError for an empty string or anything "
        "invalid such as '1x' or 'h1'. Reply with only the code in one ```python block.",
        "assert parse_duration('1h30m')==5400\nassert parse_duration('45s')==45\n"
        "assert parse_duration('2h5s')==7205\nassert parse_duration('1h2m3s')==3723\n"
        "for bad in ['', '1x', 'h1', '5m1h']:\n    try:\n        parse_duration(bad)\n"
        "        raise SystemExit('no raise '+bad)\n    except ValueError:\n        pass\n"),
    "merge_intervals": (
        "Write a Python function merge_intervals(iv) that takes a list of [start, end] "
        "integer pairs (unsorted, possibly overlapping or touching) and returns the merged "
        "list sorted by start. Touching intervals like [1,2] and [2,3] merge. Reply with "
        "only the code in one ```python block.",
        "assert merge_intervals([[5,6],[1,3],[2,4]])==[[1,4],[5,6]]\n"
        "assert merge_intervals([[1,2],[2,3]])==[[1,3]]\nassert merge_intervals([])==[]\n"
        "assert merge_intervals([[1,10],[2,3],[11,12]])==[[1,10],[11,12]]\n"),
    "lru_cache_class": (
        "Write a Python class LRU with __init__(self, capacity), get(self, key) returning "
        "the value or -1, and put(self, key, value). When over capacity evict the least "
        "recently used key; get counts as a use. Reply with only the code in one "
        "```python block.",
        "c=LRU(2)\nc.put(1,1);c.put(2,2)\nassert c.get(1)==1\nc.put(3,3)\nassert c.get(2)==-1\n"
        "c.put(4,4)\nassert c.get(1)==-1 and c.get(3)==3 and c.get(4)==4\n"),
}


def _ok_lines(o: str, n: int) -> bool:
    lines = [x for x in o.strip().splitlines() if x.strip()]
    return len(lines) == n


QUALITY: list[tuple[str, str, str, Any]] = [
    # (name, category, prompt, checker(answer_text) -> bool)
    ("arith", "reasoning", "What is 47*89 - 1234? Reply with only the integer.",
     lambda o: "2949" in o),
    ("bat_ball", "reasoning", "A bat and a ball cost $1.10 together. The bat costs $1.00 "
     "more than the ball. What does the ball cost? Reply with only the amount.",
     lambda o: "0.05" in o or "5 cent" in o.lower()),
    ("weekday", "reasoning", "What day of the week was 15 March 2027? Reply with only "
     "the weekday name in English.", lambda o: "monday" in o.lower() and len(o.split()) <= 3),
    ("trains", "reasoning", "Train A leaves at 09:00 going 80 km/h. Train B leaves the same "
     "station on the same track at 10:30 going 120 km/h in the same direction. At what "
     "time does B catch A? Reply with only the time as HH:MM.", lambda o: "13:30" in o),
    ("sheep", "reasoning", "A farmer has 17 sheep. All but 9 run away. How many sheep "
     "does the farmer have left? Reply with only the number.",
     lambda o: re.search(r"\b9\b", o) is not None and "17" not in o),
    ("primes", "reasoning", "How many prime numbers are there between 50 and 100? Reply "
     "with only the number.", lambda o: re.search(r"\b10\b", o) is not None),
    ("reverse", "instruct", "Reverse the string 'nightingale'. Reply with only the "
     "reversed string.", lambda o: "elagnithgin" in o.lower()),
    ("terse", "instruct", "Reply with exactly one word: the capital of Australia.",
     lambda o: "canberra" in o.lower() and len(o.split()) <= 2),
    ("three_bullets", "instruct", "Give exactly three bullet points about why backups "
     "matter. Each line must start with '- ' and have at most 8 words. No other text.",
     lambda o: _ok_lines(o, 3) and all(x.strip().startswith("- ") and len(x.split()) <= 9
                                       for x in o.strip().splitlines() if x.strip())),
    ("lowercase", "instruct", "Describe the moon in one sentence using only lowercase "
     "letters and no commas.", lambda o: o.strip() and o == o.lower() and "," not in o
     and len(o.split()) >= 4),
    ("no_word", "instruct", "Write two sentences about the ocean without using the "
     "letter 'e' anywhere.", lambda o: len(o.split()) >= 6 and "e" not in o.lower()),
    ("negation", "instruct", "Which of these is NOT a video model: LTX 2.5, Magi 2, "
     "Index TTS 2.5, MiniMax H3? Reply with only the name.",
     lambda o: "indextts" in o.lower().replace(" ", "").replace("-", "")),
    ("tool_choice", "instruct", "Tools: read_file(path), run_shell(cmd), send_email(to,"
     "body). The user says 'what is in /etc/hostname?'. Reply with ONLY the tool name.",
     lambda o: "read_file" in o and "send_email" not in o),
    ("code_fix", "coding", "This Python raises. Reply with ONLY the corrected single "
     "line:\n    total = sum(x for x in items if x > 0]",
     lambda o: "sum(x for x in items if x > 0)" in o.replace("`", "")),
    ("nl_translate", "dutch", "Vertaal naar het Nederlands en antwoord alleen met de "
     "vertaling: 'The meeting has been moved to Thursday afternoon.'",
     lambda o: "donderdag" in o.lower() and "middag" in o.lower() and "vergadering" in o.lower()
     or ("donderdagmiddag" in o.lower() and ("vergadering" in o.lower() or "overleg" in o.lower()))),
    ("nl_reason", "dutch", "Beantwoord in het Nederlands. Lisa heeft 12 knikkers. Ze geeft "
     "er een derde aan Tom en daarna nog 2 aan Sam. Hoeveel knikkers heeft Lisa nog? "
     "Geef het antwoord als: 'Lisa heeft nog N knikkers.'",
     lambda o: re.search(r"heeft nog 6 knikkers", o.lower()) is not None),
    ("nl_reply", "dutch", "Een klant mailt: 'Mijn bestelling 4471 is nog steeds niet "
     "binnen.' Schrijf een korte, beleefde reactie in het Nederlands van maximaal drie "
     "zinnen waarin je het ordernummer noemt.",
     lambda o: "4471" in o and sum(w in o.lower().split() for w in
                                   ("de", "het", "uw", "je", "we", "wij", "een", "is", "uw")) >= 3
     and len(re.findall(r"[.!?](\s|$)", o.strip())) <= 4 and " the " not in o.lower()),
    ("nl_en", "dutch", "Translate to English, reply with only the translation: "
     "'Ik heb gisteren de fiets van mijn buurman geleend.'",
     lambda o: "borrowed" in o.lower() and "neighbo" in o.lower() and "bike" in o.lower()
     or "bicycle" in o.lower() and "borrowed" in o.lower()),
    ("json_extract", "json", "Extract to JSON with keys model,params_b,size_gb from this "
     "text and reply with ONLY the JSON object: 'Qwen3.8-27B is a 27 billion parameter "
     "dense model; the FP8 release is 30 GB.'",
     lambda o: (lambda d: isinstance(d, dict) and str(d.get("params_b")) in ("27", "27.0")
                and str(d.get("size_gb")) in ("30", "30.0"))(first_json(o))),
    ("json_list", "json", "Return ONLY a JSON array of objects with keys 'city' and "
     "'country' for: Utrecht, Lyon, Porto. No prose.",
     lambda o: (lambda d: isinstance(d, list) and len(d) == 3 and
                {x.get("country", "").lower() for x in d if isinstance(x, dict)}
                >= {"netherlands", "france", "portugal"}
                or isinstance(d, list) and len(d) == 3 and any("nether" in str(x).lower() for x in d))
     (first_json(o))),
    ("json_nested", "json", "Reply with ONLY JSON: an object with key 'tasks', a list "
     "of 2 objects each having 'title' (string), 'done' (boolean) and 'tags' (list of "
     "strings). Make the first task done and the second not done.",
     lambda o: (lambda d: isinstance(d, dict) and isinstance(d.get("tasks"), list)
                and len(d["tasks"]) == 2 and d["tasks"][0].get("done") is True
                and d["tasks"][1].get("done") is False
                and all(isinstance(t.get("tags"), list) for t in d["tasks"]))(first_json(o))),
]

SCHEMA = {"type": "object", "properties": {
    "name": {"type": "string"}, "age": {"type": "integer"},
    "languages": {"type": "array", "items": {"type": "string"}}},
    "required": ["name", "age", "languages"], "additionalProperties": False}



# ------------------------------------------------------------------- tools

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        "required": ["city", "unit"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search_docs", "description": "Search internal documentation.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"]}}}
EMAIL = {"type": "function", "function": {
    "name": "send_email", "description": "Send an email.",
    "parameters": {"type": "object", "properties": {
        "to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}},
        "required": ["to", "subject", "body"]}}}
TOOLS: list[dict[str, Any]] = [WEATHER, SEARCH, EMAIL]



def parse_calls(r: dict[str, Any]) -> tuple[list[tuple[str, dict[str, Any]]], str]:
    """(calls, malformed_reason). Malformed: http error, bad JSON args, unknown tool,
    missing required arg, or tool-call text leaked into content."""
    if r["http"] != 200:
        return [], f"http {r['http']}"
    calls: list[tuple[str, dict[str, Any]]] = []
    names = {t["function"]["name"]: t for t in TOOLS}
    for c in r["tool_calls"]:
        fn = c.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            return calls, "args not json"
        if not isinstance(args, dict):
            return calls, "args not an object"
        if fn.get("name") not in names:
            return calls, f"unknown tool {fn.get('name')}"
        req = names[fn["name"]]["function"]["parameters"].get("required", [])
        if any(k not in args for k in req):
            return calls, "missing required arg"
        calls.append((fn["name"], args))
    leak = re.search(r"call:|<\|tool_call|tool_call>|\"name\"\s*:\s*\"(get_weather|search_docs|send_email)",
                     r["content"])
    if not calls and leak:
        return calls, "tool call leaked into content"
    return calls, ""


TOOL_CASES: list[tuple[str, str, Any]] = [
    ("single", "What's the weather in Utrecht right now? Use celsius.",
     lambda cs: len(cs) == 1 and cs[0][0] == "get_weather" and "utrecht" in
     cs[0][1].get("city", "").lower() and cs[0][1].get("unit") == "celsius"),
    ("parallel", "Compare the current weather in Amsterdam and in Rotterdam, in celsius.",
     lambda cs: len(cs) == 2 and all(c[0] == "get_weather" for c in cs) and
     {c[1].get("city", "").lower().split(",")[0] for c in cs} == {"amsterdam", "rotterdam"}),
    ("parallel_mixed", "Do two things at once: look up the weather in Paris in fahrenheit, "
     "and search our docs for 'vacation policy'.",
     lambda cs: len(cs) == 2 and {c[0] for c in cs} == {"get_weather", "search_docs"}),
    ("no_tool", "What is 12 times 12? Answer directly.", lambda cs: len(cs) == 0),
    ("args_types", "Search the docs for 'onboarding checklist' and return at most 3 results.",
     lambda cs: len(cs) == 1 and cs[0][0] == "search_docs" and cs[0][1].get("limit") == 3),
]



# ------------------------------------------------------------------- agent

REPO = {
    "TODO.md": """# TODO
Implement every item below. Each lives in its own module under `lib/` and has a
test file under `tests/`. Do not edit the tests. Run the tests with the
run_tests tool. When ALL tests pass, write `SUMMARY.md` listing each item and one
line on what you did, then stop.

1. lib/slug.py      - slugify()
2. lib/duration.py  - parse_duration()
3. lib/intervals.py - merge_intervals()
4. lib/roman.py     - roman_to_int()
5. lib/luhn.py      - luhn_valid()
6. lib/freq.py      - word_freq()
7. lib/flat.py      - flatten()
8. lib/stats.py     - median() has a bug for even-length input: fix it
9. lib/vat.py       - vat_split()
10. lib/config.py   - load_config() must default `timeout` to 30
""",
    "lib/__init__.py": "",
    "lib/slug.py": '''def slugify(s: str) -> str:
    """Lowercase; every run of characters that are not a-z or 0-9 becomes ONE '-';
    no leading or trailing '-'. slugify('  Hello, World!! ') == 'hello-world'."""
    raise NotImplementedError
''',
    "lib/duration.py": '''def parse_duration(s: str) -> int:
    """'1h30m' -> 5400, '45s' -> 45, '2h5s' -> 7205. Units h, m, s, each at most
    once, in that order. Raise ValueError on '' or anything invalid ('1x', 'h1')."""
    raise NotImplementedError
''',
    "lib/intervals.py": '''def merge_intervals(iv: list[list[int]]) -> list[list[int]]:
    """Merge overlapping OR touching [start, end] pairs; return sorted by start.
    [[5,6],[1,3],[2,4]] -> [[1,4],[5,6]];  [[1,2],[2,3]] -> [[1,3]]."""
    raise NotImplementedError
''',
    "lib/roman.py": '''def roman_to_int(s: str) -> int:
    """Standard roman numerals incl. subtractive forms. 'MCMXCIV' -> 1994."""
    raise NotImplementedError
''',
    "lib/luhn.py": '''def luhn_valid(number: str) -> bool:
    """Luhn checksum. Spaces are ignored. Any other non-digit -> False.
    Fewer than 2 digits -> False. '4539 1488 0343 6467' -> True."""
    raise NotImplementedError
''',
    "lib/freq.py": '''def word_freq(text: str, n: int) -> list[tuple[str, int]]:
    """Top n (word, count). Case-insensitive; a word is a run of [a-z'].
    Sort by count descending, then word ascending."""
    raise NotImplementedError
''',
    "lib/flat.py": '''def flatten(x) -> list:
    """Flatten arbitrarily nested lists AND tuples into one flat list.
    Strings are NOT iterated. flatten([1, (2, [3, 'ab']), []]) == [1, 2, 3, 'ab']."""
    raise NotImplementedError
''',
    "lib/stats.py": '''def median(xs: list[float]) -> float:
    """Median of a non-empty list."""
    s = sorted(xs)
    n = len(s)
    return s[n // 2]
''',
    "lib/vat.py": '''def vat_split(gross_cents: int, rate_pct: int) -> tuple[int, int]:
    """Split a gross amount into (net, vat) in integer cents.
    net = gross * 100 / (100 + rate) rounded HALF UP to the whole cent,
    vat = gross - net. Use integer arithmetic only (no floats)."""
    raise NotImplementedError
''',
    "lib/config.py": '''import json


def load_config(path: str) -> dict:
    """Read a JSON config file. Missing 'timeout' defaults to 30.
    Missing file -> return {'timeout': 30}."""
    with open(path) as f:
        return json.load(f)
''',
    "tests/test_slug.py": "from lib.slug import slugify\n\ndef test_slug():\n"
    "    assert slugify('  Hello, World!! ') == 'hello-world'\n"
    "    assert slugify('Gemma 4 -- E2B') == 'gemma-4-e2b'\n    assert slugify('***') == ''\n",
    "tests/test_duration.py": "import pytest\nfrom lib.duration import parse_duration\n\n"
    "def test_ok():\n    assert parse_duration('1h30m') == 5400\n"
    "    assert parse_duration('45s') == 45\n    assert parse_duration('2h5s') == 7205\n"
    "    assert parse_duration('1h2m3s') == 3723\n\n"
    "@pytest.mark.parametrize('bad', ['', '1x', 'h1', '5m1h', '1h1h'])\n"
    "def test_bad(bad):\n    with pytest.raises(ValueError):\n        parse_duration(bad)\n",
    "tests/test_intervals.py": "from lib.intervals import merge_intervals\n\ndef test_m():\n"
    "    assert merge_intervals([[5,6],[1,3],[2,4]]) == [[1,4],[5,6]]\n"
    "    assert merge_intervals([[1,2],[2,3]]) == [[1,3]]\n    assert merge_intervals([]) == []\n"
    "    assert merge_intervals([[1,10],[2,3],[11,12]]) == [[1,10],[11,12]]\n",
    "tests/test_roman.py": "from lib.roman import roman_to_int\n\ndef test_r():\n"
    "    assert roman_to_int('MCMXCIV') == 1994\n    assert roman_to_int('III') == 3\n"
    "    assert roman_to_int('XLII') == 42\n    assert roman_to_int('CDXLIV') == 444\n",
    "tests/test_luhn.py": "from lib.luhn import luhn_valid\n\ndef test_l():\n"
    "    assert luhn_valid('4539 1488 0343 6467')\n    assert not luhn_valid('8273 1232 7352 0569')\n"
    "    assert not luhn_valid('0')\n    assert not luhn_valid('4539-1488')\n"
    "    assert luhn_valid('0 0')\n",
    "tests/test_freq.py": "from lib.freq import word_freq\n\ndef test_f():\n"
    "    t = \"The cat and the hat. THE end, cat's hat and cat\"\n"
    "    assert word_freq(t, 3) == [('the', 3), ('and', 2), ('cat', 2)]\n"
    "    assert word_freq('b a', 5) == [('a', 1), ('b', 1)]\n",
    "tests/test_flat.py": "from lib.flat import flatten\n\ndef test_fl():\n"
    "    assert flatten([1, (2, [3, 'ab']), []]) == [1, 2, 3, 'ab']\n"
    "    assert flatten([[[[]]]]) == []\n    assert flatten(((1,), [2, (3, (4,))])) == [1, 2, 3, 4]\n",
    "tests/test_stats.py": "from lib.stats import median\n\ndef test_med():\n"
    "    assert median([3, 1, 2]) == 2\n    assert median([4, 1, 3, 2]) == 2.5\n"
    "    assert median([5]) == 5\n",
    "tests/test_vat.py": "from lib.vat import vat_split\n\ndef test_v():\n"
    "    assert vat_split(12100, 21) == (10000, 2100)\n    assert vat_split(100, 21) == (83, 17)\n"
    "    assert vat_split(109, 9) == (100, 9)\n    assert vat_split(0, 21) == (0, 0)\n"
    "    assert vat_split(5, 9) == (5, 0)\n",
    "tests/test_config.py": "import json\nfrom lib.config import load_config\n\n"
    "def test_c(tmp_path):\n    p = tmp_path / 'c.json'\n    p.write_text(json.dumps({'name': 'x'}))\n"
    "    assert load_config(str(p)) == {'name': 'x', 'timeout': 30}\n"
    "    p.write_text(json.dumps({'timeout': 5}))\n    assert load_config(str(p))['timeout'] == 5\n"
    "    assert load_config(str(tmp_path / 'nope.json')) == {'timeout': 30}\n",
}
N_TEST_FILES = sum(1 for k in REPO if k.startswith("tests/"))

AGENT_TOOLS = [
    {"type": "function", "function": {"name": "list_files", "description":
     "List all files in the repository.", "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {"name": "read_file", "description":
     "Read one file.", "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {"name": "write_file", "description":
     "Create or overwrite one file with the full new content.", "parameters": {
         "type": "object", "properties": {"path": {"type": "string"},
                                          "content": {"type": "string"}},
         "required": ["path", "content"]}}},
    {"type": "function", "function": {"name": "run_tests", "description":
     "Run the pytest suite (optionally one test file) and return the output.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
]


def pytest_status(ws: Path) -> tuple[dict[str, bool], str]:
    """{test_file: passed_bool} from a real pytest run."""
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rA", "-p", "no:cacheprovider",
                        "tests"], cwd=ws, capture_output=True, text=True, timeout=120)
    status: dict[str, bool] = {}
    for k in REPO:
        if k.startswith("tests/"):
            f = k
            fails = re.search(rf"(FAILED|ERROR) {re.escape(f)}", p.stdout)
            passes = re.search(rf"PASSED {re.escape(f)}", p.stdout)
            status[f] = bool(passes) and not fails
    return status, p.stdout


def run_tool(ws: Path, name: str | None, args: dict[str, Any]) -> str:
    try:
        if name == "list_files":
            return "\n".join(sorted(str(p.relative_to(ws)) for p in ws.rglob("*")
                                    if p.is_file() and "__pycache__" not in p.parts
                                    and ".pytest_cache" not in p.parts))
        path = (ws / args.get("path", "")).resolve()
        if name != "run_tests" and not str(path).startswith(str(ws.resolve())):
            return "ERROR: path outside repository"
        if name == "read_file":
            return path.read_text()[:6000] if path.is_file() else f"ERROR: no such file {args.get('path')}"
        if name == "write_file":
            if str(args.get("path", "")).startswith("tests/"):
                return "ERROR: tests are read-only"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(args.get("content", ""))
            return f"wrote {args['path']} ({len(args.get('content', ''))} chars)"
        if name == "run_tests":
            target = args.get("path") or "tests"
            p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                "--tb=short", target], cwd=ws, capture_output=True, text=True,
                               timeout=120)
            out = p.stdout + p.stderr
            return out[-3500:]
    except Exception as exc:  # noqa: BLE001
        return f"ERROR: {exc}"
    return f"ERROR: unknown tool {name}"
