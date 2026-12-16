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

QA = Path('artifacts/v5-language-sft-5k-v1')
TARGET = dict(encyclopedia=40000000, general=30000000, life=20000000, dialogue=10000000)
HAN = re.compile('[一-鿿]')
NOISE = re.compile(r'http|www\.|加微信|扫码|点击这里|免费领取|版权声明|\[\[|\]\]|\{\{|\}\}|�|\|\||<\||-{\w|Ã.|â€')
LIFE = re.compile('烹饪|做饭|厨房|菜谱|日常|购物|乘车|旅行|天气|家庭|饮食|食材|早餐|洗衣|行李|公共交通|住宿|超市|家务|通勤|就餐|出行')
DIALOG = re.compile(r'(?:^|\n)(?:提问|回答|记者|问|答|主持人|读者)\s*[:：]')


def clean(text, convert):
    value = convert(unicodedata.normalize('NFKC', html.unescape(text)))
    value = re.sub(r'<[^<>\n]{1,150}>', '', value)
    lines = [line.strip() for line in value.splitlines() if line.strip()]
    if len(lines) != len(set(lines)):
        return None, 'repeated_paragraph'
    value = '\n'.join(lines)
    if NOISE.search(value):
        return None, 'noise'
    if len(value)<160 or len(HAN.findall(value)) < .62*len(value):
        return None, 'short_or_non_zh'
    if len(set(value))<55 or len(set(re.findall('.{8}',value))) < .075*len(value):
        return None, 'low_information'
    if value[0] in ',。，、:;）)' or value[-1] not in '。!?”」』':
        return None, 'fragment'
    return value, None


def category(source, title, text):
    if len(DIALOG.findall(text))>=2 and '?' in text:
        return 'dialogue'
    if LIFE.search(title) or len(set(LIFE.findall(text)))>=3:
        return 'life'
    if source.endswith('wikipedia'):
        return 'encyclopedia'
    return 'general'


def screen():
    import ahocorasick
    matcher = ahocorasick.Automaton()
    def insert(text, risk):
        key = normalized(text)
        if key:
            matcher.add_word(key, risk or matcher.get(key, False))
    for row in historical_admission_tasks():
        insert(row['prompt'], True)
        if row.get('reference') and isinstance(row['reference'], str):
            insert(row['reference'], len(normalized(row['reference']))>=16)
    paths = [QA/'frozen/val.jsonl', QA/'frozen/test.jsonl', QA/'generalization/cases.jsonl']
    for path in paths:
        for row in records(path):
            for m in row['messages']:
                insert(m['content'], m['role']=='user' or len(normalized(m['content']))>=16)
    matcher.make_automaton()
    return matcher, {str(p):file_info(p) for p in paths}


def signature(text):
    # Bottom-k sketch of five-character shingles. Shared minima generate candidates.
    a = np.frombuffer(text.encode('utf-32le'),dtype='<u4').astype(np.uint64)
    h = a[:-4].copy()
    for i in range(1,5):
        h = h*1000003+a[i:len(h)+i]
    h ^= h >> 29
    h *= np.uint64(0x9e3779b97f4a7c15)
    h ^= h >> 32
    return np.unique(h)[:64].tobytes()


def duplicate(db, key, text, history=False):
    digest = hashlib.sha256(text.encode()).digest()
    row = db.execute('select origin from docs where digest=?',(digest,)).fetchone()
    if row:
        return row[0]+'_exact'
    sig = signature(text)
    keys = [sig[i:i+8] for i in range(0,min(len(sig),48),8)]
    if not keys:
        return 'short'
    if not history:
        query = 'select origin,sig from docs join bands using(id) where band in ('+','.join('?'*len(keys))+')'
        for origin, other in db.execute(query,keys):
            x,y = [set(np.frombuffer(s,dtype='<u8').tolist()) for s in (sig,other)]
            limit = min(max(x),max(y))
            if len(x&y) >= .75*sum(i<=limit for i in x|y):
                return origin+'_near'
    db.execute('insert into docs values(?,?,?,?)',(key,digest,sig,'history' if history else 'new'))
    db.executemany('insert into bands values(?,?)',[(v,key) for v in keys])


def sources():
    approved = read_json(Path('configs/corpus_v5_source-approval.json'))
    reviews = read_json(Path('configs/corpus_v5_sources.review.json'))
    result = {}
    for row in approved['sources']:
        name = row['source_id']
        if not name.startswith('candidate-zh-'):
            continue
        source = next(s['v4_source'] for s in reviews['sources'] if s['v4_source']['source_id']==name)
        path = Path(source['paths'][0])
        info, = row['files'].values()
        verify_file(path,info)
        if row['decision']!='APPROVED' or source['license_status']!='APPROVED':
            raise ValueError(name)
        result[name] = dict(path=str(path), file=info, release=row['release'], license=source['license'])
    return result


def inventory(limit=None):
    from opencc import OpenCC
    convert = OpenCC('t2s').convert
    cfg = read_json(CONFIG)
    tokenizer, _, evidence = base_assets(cfg)
    root = Path(cfg['dataset'])
    root.mkdir(exist_ok=True,parents=True)
    matcher, heldout = screen()
    inputs = sources()
    history = [d/f'{split}.text.jsonl' for d in (OLD,OLD.parent/'minillm-corpus-v4-language-pilot-2m-v1',
               OLD.parent/'v4-language-pilot-first-training-reviewed') for split in ('train','val','test')]
    lineage = OLD/'v5-candidate-lineage.jsonl'
    excluded = {(r['source_id'],r['input_line']) for r in records(lineage)}
    binding = dict(sources=inputs, heldout=heldout, tasks=identity(historical_admission_tasks()),
                   tokenizer=evidence['tokenizer'], rules=file_info(Path(__file__)),
                   history={str(p):file_info(p) for p in [*history,lineage]})
    db = sqlite3.connect(root/'inventory.sqlite')
    db.executescript("""
    CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY, digest BLOB UNIQUE, sig BLOB, origin TEXT);
    CREATE TABLE IF NOT EXISTS bands(band BLOB,id TEXT,PRIMARY KEY(band,id)) WITHOUT ROWID;
    CREATE TABLE IF NOT EXISTS pool(id TEXT PRIMARY KEY, category TEXT, text TEXT, tokens INTEGER);
    CREATE TABLE IF NOT EXISTS progress(data TEXT);
    """)
    saved = db.execute('select data from progress').fetchone()
    stats = Counter()
    offsets = {}
    def commit():
        state = dict(binding=binding, offsets=offsets, counts=dict(stats))
        db.execute('delete from progress')
        db.execute('insert into progress values(?)',(json.dumps(state),))
        db.commit()
        publish(root/'inventory.json',state)
    if saved:
        state = json.loads(saved[0])
        if state['binding'] != binding:
            raise ValueError('changed candidate inputs')
        stats.update(state['counts'])
        offsets.update(state['offsets'])
    else:
        for p in history:
            for i,row in enumerate(records(p)):
                if row.get('language')!='en':
                    duplicate(db,f'{p}:{i}',normalized(convert(row['text'])),True)
        commit()
    for name, source in sorted(inputs.items(),key=lambda item:item[1]['file']['bytes']):
        with open(source['path'],'rb') as f:
            offset,line = offsets.get(name,[0,0])
            f.seek(offset)
            while limit is None or line<limit:
                raw = f.readline()
                if not raw:
                    break
                line += 1
                offsets[name] = [f.tell(),line]
                if line%2000==0:
                    commit()
                row = json.loads(raw)
                if (name,line) in excluded:
                    stats['history_lineage']+=1
                    continue
                value, reason = clean(row['text'],convert)
                if reason:
                    stats[reason]+=1
                    continue
                canonical = normalized(value)
                hits = set(v for _,v in matcher.iter(canonical))
                if True in hits:
                    stats['question_or_long_answer']+=1
                    continue
                if hits:
                    stats['common_answer_only']+=1
                kind = category(name,convert(row['title']),value)
                if stats[kind] >= TARGET[kind]*1.03:
                    stats['quota_skip']+=1
                    continue
                key = name+':'+str(row['parent_id'])
                reason = duplicate(db,key,canonical)
                if reason:
                    stats[reason]+=1
                    continue
                n = len(tokenizer.encode_document(value,category='zh'))
                db.execute('insert into pool values(?,?,?,?)',(key,kind,value,n))
                stats[kind]+=n-1
                stats['encoded_tokens']+=n
                stats['documents']+=1
            commit()
            print(name,line,stats,flush=True)
    db.close()
