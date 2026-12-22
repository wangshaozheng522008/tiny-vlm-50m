"""Resumable local candidate inventory. No candidate is training authorization."""

from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re
import sqlite3
import unicodedata

import numpy as np

from .assessment_io import read_json, records
from .corpus_utils import file_info, identity, verify_file
from .v5_pretrain import CONFIG, OLD, publish
from .v5_sft_data import historical_admission_tasks, normalized
from .v5_sft_experiment import base_assets

QA = Path("artifacts/v5-language-sft-5k-v1")
TARGET = dict(encyclopedia=40000000, general=30000000, life=20000000, dialogue=10000000)
HAN = re.compile("[一-鿿]")
NOISE = re.compile(
    r"http|www\.|加微信|扫码|点击这里|免费领取|版权声明|\[\[|\]\]|\{\{|\}\}|�|\|\||<\||-{\w|Ã.|â€"
)


def clean(text, convert, *, chat=False):
    value = convert(unicodedata.normalize("NFKC", html.unescape(text)))
    value = re.sub(r"<[^<>\n]{1,150}>", "", value)
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if len(lines) != len(set(lines)):
        return None, "repeated_paragraph"
    value = "\n".join(lines)
    if NOISE.search(value):
        return None, "noise"
    if len(value) < (12 if chat else 110) or len(HAN.findall(value)) < (
        0.48 if chat else 0.55
    ) * len(value):
        return None, "short_or_non_zh"
    if RISK.search(value):
        return None, "risk"
    if len(set(value)) < (9 if chat else 42) or len(
        set(re.findall(".{8}", value))
    ) < 0.075 * len(value):
        return None, "low_information"
    if value[0] in ",。，、:;）)" or value[-1] not in "。!?”」』…~":
        return None, "fragment"
    return value, None


RISK = re.compile(
    r"1[3-9]\d{9}|\d{15,18}[Xx]?|[\w.-]+@[A-Za-z0-9.-]+\.[a-z]+|身份证号|联系电话|个人住址|微信号|博彩|代开发票|色情|性交|强奸|自杀方法|开盒|吸毒|毒品制作|枪支制造|杀人方法|爆炸物制作|https?://|[\x00-\x08]|\u200b|�|\\frac|<think>|[=]{3,}|[。！？!?]{5}|(.)\1{9}"
)
PRACTICAL = re.compile(
    "日常|饮食|食物|菜肴|料理|食材|早餐|烹饪|营养|厨房|烘焙|面食|甜品|甜点|糕点|小吃|煮熟|餐厅|零食|饮料|水果|蔬菜|食用|调味|油炸|面包|咖啡|住房|住宅|公寓|洗衣|家具|家庭|家用|清洁|卫生|睡眠|健身|锻炼|跑步|慢跑|瑜伽|步行|自行车|天气|气温|降雨|气候|降雪|季节|旅行|出行|旅游|景点|游客|观光|酒店|住宿|购物|商店|百货|商场|市场|零售|便利店|交通|乘车|公交|客运|巴士|航班|旅客|乘客|车票|票价|车站|列车|地铁|换乘|转乘|公共汽车|通勤|出租车|停车|驾驶|行车|工作|职业|学习|课程|学生|学校|上课|教育|教学|考试|培训|读书|阅读|图书馆|儿童|家长|孩子|亲子|育儿|养老|社交|交流|沟通|礼仪|节日|习俗|休闲|度假|露营|宠物|穿着|服装|支付|存款|消费|节能|回收|环保|园艺"
)
LIFE_TITLE = re.compile(
    "饮食|食物|料理|食材|烹饪|厨房|早餐|午餐|晚餐|面包|甜点|小吃|蔬菜|水果|食品|美食|气候|天气|降水|驾驶|洗衣|咖啡|饮料|酒店|旅行|旅游|观光|交通|购物|公交|地铁|巴士|客运|车站|车票|自行车|列车|机场|教育|学习|课程|考试|住宿|图书馆|服装|家用|家庭|育儿|礼仪|节日"
)
EXCLUDE_TITLE = re.compile(
    "消歧义|列表|年表|赛季|足球|联赛|运动员|电视剧|漫画|动画|影片|电影|小说|游戏|专辑|歌曲|艺人|演员|偶像|金融超市|软件|编程|算法|方程|函数|定理|数学|代码|计算机语言|选举|战争|战役|军队|武器"
)
NARRATIVE = re.compile(
    "当时|后来|之后|此后|为了|当年|随即|随着|然而|开始|于是|逐渐|随后|原本|次年|由于|因此|直到|结束后|这一|期间|曾经|当初|不久|最终|终于|此前|从此|尽管|成为|其中|发现|通过|过去|最初|原来"
)
TUTORIAL = re.compile(
    r"代码|编程|算法|软件教程|Mathcad|Python|JavaScript|SQL|Linux|微积分|方程|多项式|数学证明|计算公式|病例|诊断|药物剂量|投资建议|股票推荐",
    re.I,
)


def category(source, title, text):
    if source.startswith("smoltalk-"):
        if source.endswith(("advice-seeking", "planning")):
            return (
                "life" if PRACTICAL.search(text) and not TUTORIAL.search(text) else None
            )
        return "dialogue"
    if source.endswith("wikivoyage"):
        return "life" if PRACTICAL.search(text) else None
    if not EXCLUDE_TITLE.search(title):
        cues = PRACTICAL.findall(text)
        if (
            (len(cues) >= 3 and len(set(cues)) >= 2 and len(cues) * 190 >= len(text))
            or LIFE_TITLE.search(title)
            and len(cues) >= 2
        ):
            return "life"
    if len(text) >= 310 and len(set(NARRATIVE.findall(text))) >= 4:
        return "general"
    return "encyclopedia"


def dialogue(messages):
    if len(messages) < 2 or len(messages) % 2:
        return None
    parts = []
    for i, m in enumerate(messages):
        if m.get("role") != ("assistant" if i % 2 else "user"):
            return None
        content = m["content"].strip().replace("**", "")
        if len(content) < 2 or (i % 2 and not re.search("[。!！?？…~”」]$", content)):
            return None
        parts.append(("答：" if i % 2 else "问：") + content)
    return "\n".join(parts)


def paragraphs(text):
    text = re.sub(r"\(\s*[,;:]?\s*\)|（\s*）", "", text)
    accepted = []
    for line in text.splitlines():
        line = line.strip()
        if (
            len(line) < 35
            or line[0] in ",。，、:;）)(|！？"
            or line[-1] not in "。!?”」』"
            or NOISE.search(line)
            or re.search(
                r"\||[{}<>]|\[|\]|thumb|px|-{2}|引用错误|来源请求|\(,|,,|,:|,。|为,|在,|的,|^\d+\.",
                line,
            )
            or line.count("(") != line.count(")")
            or len(HAN.findall(line)) < 0.54 * len(line)
        ):
            continue
        if line not in accepted:
            accepted.append(line)
        if sum(map(len, accepted)) > 4000:
            break
    return "\n".join(accepted)


def screen():
    import ahocorasick

    matcher = ahocorasick.Automaton()

    def insert(text, risk):
        key = normalized(text)
        if key:
            matcher.add_word(key, risk or matcher.get(key, False))

    for row in historical_admission_tasks():
        insert(row["prompt"], True)
        if row.get("reference") and isinstance(row["reference"], str):
            insert(row["reference"], len(normalized(row["reference"])) >= 16)
    paths = [
        QA / "frozen/val.jsonl",
        QA / "frozen/test.jsonl",
        QA / "generalization/cases.jsonl",
    ]
    for path in paths:
        for row in records(path):
            for m in row["messages"]:
                insert(
                    m["content"],
                    m["role"] == "user" or len(normalized(m["content"])) >= 16,
                )
    matcher.make_automaton()
    return matcher, {str(p): file_info(p) for p in paths}


def signature(text):
    # Bottom-k sketch of five-character shingles. Shared minima generate candidates.
    a = np.frombuffer(text.encode("utf-32le"), dtype="<u4").astype(np.uint64)
    h = a[:-4].copy()
    for i in range(1, 5):
        h = h * 1000003 + a[i : len(h) + i]
    h ^= h >> 29
    h *= np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> 32
    return np.unique(h)[:64].tobytes()


def duplicate(db, key, text, history=False):
    digest = hashlib.sha256(text.encode()).digest()
    row = db.execute("select origin from docs where digest=?", (digest,)).fetchone()
    if row:
        return row[0] + "_exact"
    sig = signature(text)
    keys = [sig[i : i + 8] for i in range(0, min(len(sig), 48), 8)]
    if not keys:
        return "short"
    if not history:
        query = (
            "select origin,sig from docs join bands using(id) where band in ("
            + ",".join("?" * len(keys))
            + ")"
        )
        for origin, other in db.execute(query, keys):
            x, y = [set(np.frombuffer(s, dtype="<u8").tolist()) for s in (sig, other)]
            limit = min(max(x), max(y))
            if len(x & y) >= 0.75 * sum(i <= limit for i in x | y):
                return origin + "_near"
    db.execute(
        "insert into docs values(?,?,?,?)",
        (key, digest, sig, "history" if history else "new"),
    )
    db.executemany("insert into bands values(?,?)", [(v, key) for v in keys])


REGISTRY = Path("configs/v5-pretrain-sources.json")
ROOT = Path("artifacts/v5-auto-100m")


def verify_asset(entry, download=False):
    import subprocess

    p = Path(entry["path"])
    info = {k: entry[k] for k in ("sha256", "bytes")}
    if not p.exists() and download:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".part")
        for url in [entry["url"], *entry.get("mirrors", [])]:
            try:
                if not tmp.exists() or tmp.stat().st_size < entry["bytes"]:
                    subprocess.run(
                        [
                            "curl",
                            "--proto",
                            "=https",
                            "--proto-redir",
                            "=https",
                            "-fsSL",
                            "--retry",
                            "3",
                            "--connect-timeout",
                            "25",
                            "-C",
                            "-",
                            "-o",
                            str(tmp),
                            url,
                        ],
                        check=True,
                    )
                verify_file(tmp, info)
                tmp.replace(p)
                break
            except (subprocess.CalledProcessError, RuntimeError):
                if tmp.exists() and tmp.stat().st_size >= info["bytes"]:
                    tmp.unlink()
    verify_file(p, info)
    return p


def sources(download=False):
    import subprocess

    registry = read_json(REGISTRY)
    if registry["scope"] != "internal-noncommercial-research":
        raise ValueError("scope outside source licenses")
    required = {
        "wikimedia": ["CC BY-SA 4.0", "Attribution-ShareAlike 4.0 International"],
        "smoltalk": [
            "OpenCSG 模型社区许可协议",
            "Apache License",
            "Magpie was used",
            "Improved using Qwen",
            "Use Restrictions",
        ],
    }
    for policy, entries in registry["licenses"].items():
        for entry, clause in zip(entries, required[policy], strict=True):
            path = verify_asset(entry, download)
            content = (
                subprocess.check_output(["pdftotext", str(path), "-"]).decode()
                if path.suffix == ".pdf"
                else path.read_text()
            )
            if clause not in content:
                raise ValueError(f"missing license clause: {path}")
    seen = set()
    for src in registry["sources"]:
        name = src["id"]
        if (
            name in seen
            or not src["version"]
            or not registry["licenses"][src["policy"]]
        ):
            raise ValueError(name)
        seen.add(name)
        f = src["file"]
        if src["policy"] == "wikimedia":
            if (
                not f["url"].startswith("https://dumps.wikimedia.org/")
                or src["extraction"]["output"]["sha256"] != f["sha256"]
            ):
                raise ValueError("unbound wiki extraction")
            verify_asset(f)
        elif src["policy"] == "smoltalk":
            if not f["url"].startswith(
                "https://huggingface.co/datasets/opencsg/smoltalk-chinese/resolve/"
                + src["version"]
                + "/"
            ):
                raise ValueError("unbound generator")
            verify_asset(f, download)
        else:
            raise ValueError("unrecognized provenance")
    return registry


def stream(path, fmt):
    """One document per JSON array entry, text paragraph, JSONL line or Parquet row."""
    import bz2, gzip, lzma, io, shutil, tempfile
    from contextlib import ExitStack

    with ExitStack() as ctx:
        raw = ctx.enter_context(path.open("rb"))
        decoders = {".gz": gzip.GzipFile, ".xz": lzma.LZMAFile, ".bz2": bz2.BZ2File}
        if path.suffix == ".zst":
            import zstandard

            raw = ctx.enter_context(zstandard.ZstdDecompressor().stream_reader(raw))
        elif path.suffix in decoders:
            decoder = decoders[path.suffix]
            raw = ctx.enter_context(
                decoder(fileobj=raw, mode="rb")
                if decoder is gzip.GzipFile
                else decoder(raw, "rb")
            )
        if fmt == "parquet":
            import pyarrow.parquet as pq

            if path.suffix != ".parquet":
                tmp = ctx.enter_context(tempfile.TemporaryFile())
                shutil.copyfileobj(raw, tmp)
                tmp.seek(0)
                raw = tmp
            for block in pq.ParquetFile(raw).iter_batches(batch_size=128):
                yield from block.to_pylist()
        elif fmt == "json":
            import ijson

            for row in ijson.items(raw, "item"):
                yield {"text": row} if isinstance(row, str) else row
        elif fmt == "jsonl":
            for line in raw:
                yield json.loads(line)
        elif fmt == "txt":
            lines = []
            for line in io.TextIOWrapper(raw, encoding="utf8"):
                if line.strip():
                    lines.append(line)
                elif lines:
                    yield {"text": "".join(lines).strip()}
                    lines = []
            if lines:
                yield {"text": "".join(lines).strip()}
        else:
            raise ValueError(fmt)


def database(root):
    root.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(root / "inventory.sqlite", timeout=120)
    db.executescript("""
    PRAGMA journal_mode=WAL;
    PRAGMA cache_size=-160000;
    CREATE TABLE IF NOT EXISTS docs(id INTEGER PRIMARY KEY,digest BLOB UNIQUE,sig BLOB,origin TEXT);
    CREATE TABLE IF NOT EXISTS bands(band BLOB,id INTEGER,PRIMARY KEY(band,id)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS progress(name TEXT PRIMARY KEY,binding TEXT,cursor INTEGER,counts TEXT);
    CREATE TABLE IF NOT EXISTS pool(id TEXT PRIMARY KEY,source TEXT,category TEXT,text TEXT,tokens INTEGER,revision TEXT,hash TEXT);
    """)
    return db


def cursor(db, name, binding):
    row = db.execute(
        "select binding,cursor,counts from progress where name=?", (name,)
    ).fetchone()
    if row and row[0] != identity(binding):
        raise ValueError(f"source or implementation changed: {name}")
    return (row[1], Counter(json.loads(row[2]))) if row else (0, Counter())


def commit_batch(db, name, binding, start, items, process, fault=lambda *args: None):
    """Never expose an advanced cursor before all side effects commit."""
    with db:
        db.execute("begin immediate")
        pos, counts = cursor(db, name, binding)
        if start != pos:
            raise ValueError("stale producer")
        for item in items:
            process(db, pos + 1, item, counts)
            fault("after_record", pos + 1)
            pos += 1
        db.execute(
            "replace into progress values(?,?,?,?)",
            (name, identity(binding), pos, json.dumps(counts)),
        )
        fault("before_commit", pos)
    return pos, counts


def bootstrap(root=ROOT):
    from opencc import OpenCC
    from itertools import islice

    db = database(root)
    convert = OpenCC("t2s").convert

    def insert(db, line, row, counts):
        text = normalized(convert(row["text"]))
        if len(text) >= 5:
            reason = duplicate(db, seq[0], text, True)
            counts[reason or "history"] += 1
            seq[0] += 1

    seq = [db.execute("select coalesce(max(id),0)+1 from docs").fetchone()[0]]
    for name, info in read_json(REGISTRY)["history"].items():
        verify_file(Path(name), info)
        if "lineage" in name:
            continue
        pos, _ = cursor(db, name, info)
        it = islice(records(Path(name)), pos, None)
        while block := list(islice(it, 2000)):
            pos, _ = commit_batch(db, name, info, pos, block, insert)
        print(name, pos, flush=True)
    db.close()


def start_worker():
    global convert, matcher, tokenizer
    from opencc import OpenCC
    from .tokenizer import MiniLLMTokenizer

    convert = OpenCC("t2s").convert
    matcher, _ = screen()
    tokenizer = MiniLLMTokenizer.load(
        Path(read_json(CONFIG)["base"]) / "tokenizer.json"
    )


def prepare(job):
    name, start, rows, omit = job
    result = []
    chat = name.startswith("smoltalk-")
    for i, row in enumerate(rows, start + 1):
        title = convert(row.get("title", ""))
        if chat:
            if row.get("magpie_model") not in ("qwen2.5-72b", "deepseek-v2.5"):
                result.append("unknown_generator")
                continue
            text = dialogue(row.get("conversations", []))
            if (
                not text
                or TUTORIAL.search(text)
                or "作为一个AI" in text
                or len(text) > 4400
            ):
                result.append("unsuitable_chat")
                continue
        else:
            if (
                i in omit
                or len(row["text"]) < 110
                or re.search("列表|消歧义|年表|数学|算法|定理|编程", title)
            ):
                result.append("excluded_line" if i in omit else "short_or_out_of_scope")
                continue
            text = paragraphs(
                convert(unicodedata.normalize("NFKC", html.unescape(row["text"])))
            )
        text, reason = clean(text, convert if chat else str, chat=chat)
        if reason:
            result.append(reason)
            continue
        kind = category(name, title, text)
        if not kind:
            result.append("ambiguous")
            continue
        canonical = normalized(text)
        hits = set(v for _, v in matcher.iter(canonical))
        if True in hits:
            result.append("question_or_long_answer")
            continue
        n = len(tokenizer.encode_document(text, category="zh"))
        key = name + ":" + str(row.get("parent_id", i))
        revision = str(row.get("revision_id", row.get("magpie_model", "")))
        result.append((key, kind, text, n, revision, canonical, bool(hits)))
    return result


def inventory(root=ROOT):
    from itertools import islice
    import multiprocessing

    registry = sources(download=True)
    _, _, base = base_assets(read_json(CONFIG))
    bootstrap(root)
    db = database(root)
    _, heldout = screen()
    lineage = {
        (r["source_id"], r["input_line"])
        for r in records(OLD / "v5-candidate-lineage.jsonl")
    }
    seq = [db.execute("select coalesce(max(id),0)+1 from docs").fetchone()[0]]
    with multiprocessing.get_context("fork").Pool(
        5, initializer=start_worker
    ) as workers:
        for spec in registry["sources"]:
            name = spec["id"]
            binding = dict(
                source=spec,
                history=registry["history"],
                tasks=identity(historical_admission_tasks()),
                heldout=heldout,
                tokenizer=base["tokenizer"],
                rules=file_info(Path(__file__)),
            )
            pos, counts = cursor(db, name, binding)
            it = islice(stream(Path(spec["file"]["path"]), spec["format"]), pos, None)

            def process(db, line, item, counts):
                if isinstance(item, str):
                    counts[item] += 1
                    return
                key, kind, text, n, rev, canonical, common = item
                if (
                    name.endswith("wikipedia")
                    and kind in ("general", "encyclopedia")
                    and counts[kind] >= TARGET[kind] * 1.45
                ):
                    counts["reserve_full"] += 1
                    return
                reason = duplicate(db, seq[0], canonical)
                if reason:
                    counts[reason] += 1
                    return
                seq[0] += 1
                db.execute(
                    "insert into pool values(?,?,?,?,?,?,?)",
                    (key, name, kind, text, n, rev, identity(text)),
                )
                counts[kind] += n - 1
                counts["documents"] += 1
                counts["raw_tokens"] += n
                counts["common_answer_only"] += int(common)

            while True:
                jobs = []
                for j in range(10):
                    rows = list(islice(it, 200))
                    if not rows:
                        break
                    start = pos + j * 200
                    omit = {
                        line
                        for line in range(start + 1, start + len(rows) + 1)
                        if (name, line) in lineage
                    }
                    jobs.append((name, start, rows, omit))
                if not jobs:
                    break
                block = [item for sub in workers.map(prepare, jobs) for item in sub]
                pos, counts = commit_batch(db, name, binding, pos, block, process)
                if pos % 10000 == 0:
                    print(name, pos, counts, flush=True)
            publish(
                root / (name + ".json"), dict(binding=binding, rows=pos, counts=counts)
            )
            print("complete", name, pos, counts, flush=True)
    db.close()
