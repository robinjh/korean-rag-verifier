"""Independent evaluation of saved retrieval and live inference evidence; no model execution."""
import json,hashlib,statistics,math
from pathlib import Path
p=Path(__file__).resolve().parent
load=lambda n:json.loads((p/n).read_text(encoding='utf-8-sig'))
queries={q['id']:q for q in load('queries.json')};docs={d['id']:d for d in load('corpus.json')};r=load('retrieval_results.json');f=load('live_fixture.json');assert len(queries)==120 and len(docs)==72 and len(f)==20
assert {q['entity'] for q in queries.values() if q['split']=='dev'}.isdisjoint({q['entity'] for q in queries.values() if q['split']=='test'})
def score(q,v):
 if not isinstance(v,dict) or v.get('answers')!=q['answers'] or not isinstance(v.get('citations'),list) or not all(isinstance(i,str) for i in v['citations']):return False
 return set(v['citations'])==set(q['gold_ids'])
for split in ('dev','test'):
 for mode,m in r[split].items():
  ids={x['id'] for x in m['rows']};assert ids=={q['id'] for q in queries.values() if q['split']==split};a=[x for x in m['rows'] if queries[x['id']]['gold_ids']];assert m['answerable_n']==len(a)
  for x in m['rows']:
   q=queries[x['id']];assert x['correct']==score(q,x['response']);assert all(i in docs for i in x['retrieved']);assert len(x['ranks'])==len(q['gold_ids']);assert all((rn<=5 and x['retrieved'][rn-1]==g) if rn is not None and rn<=5 else g not in x['retrieved'] for g,rn in zip(q['gold_ids'],x['ranks']))
  for k in (1,3,5):assert m[f'hit_all_at{k}']==sum(all(v is not None and v<=k for v in x['ranks']) for x in a)/len(a)
  assert m['deterministic_correct']==sum(score(queries[x['id']],x['response']) for x in m['rows'])
assert r['selected_mode_from_dev_only']==max(('word','char','hybrid'),key=lambda k:(r['dev'][k]['hit_all_at5'],r['dev'][k]['mrr_first'],-('word','char','hybrid').index(k)))
assert all(x['query']['split']=='test' and hashlib.sha256(x['prompt'].encode()).hexdigest()==x['prompt_sha256'] and all(docs[d['id']]==d for d in x['docs']) for x in f)
print('PASS retrieval 360 per-query records, 72 docs/120 queries, dev-only selected method, exact evidence IDs')
run=p/'runs'/'rag-20261226-v1';summary=json.loads((run/'summary.json').read_text());assert summary['fixture_sha256']==hashlib.sha256((p/'live_fixture.json').read_bytes()).hexdigest()
for model,m in summary['models'].items():
 d=run/model;pre=json.loads((d/'preflight.json').read_text());rows=[json.loads(s) for s in (d/'rows.jsonl').read_text(encoding='utf-8').splitlines()];assert len(rows)==len(f)==len(pre)==20
 raw_correct=guarded_correct=length_format=unknown_guarded=unknown_raw=0
 for x,pr,t in zip(rows,pre,f):
  q=t['query'];assert x['id']==pr['id']==q['id'] and x['prompt_sha256']==t['prompt_sha256']==pr['prompt_sha256'];assert x['input_tokens']==pr['input_tokens']==x['usage']['prompt_tokens'];assert x['usage']['prompt_tokens_details']['cached_tokens']==0 and x['timings']['cache_n']==0;assert x['timings']['prompt_n']==x['usage']['prompt_tokens'] and x['timings']['predicted_n']==x['usage']['completion_tokens'];assert score(q,x['parsed'])==x['raw_correct'] and score(q,x['guarded'])==x['guarded_correct'];raw_correct+=score(q,x['parsed']);guarded_correct+=score(q,x['guarded']);length_format+=x['parsed'] is None;unknown_guarded+=score(q,x['guarded']) and not q['answers'];unknown_raw+=score(q,x['parsed']) and not q['answers'];g=x['guarded'];idx={d['id']:d for d in t['docs']};assert all(c in idx for c in g['citations']);assert all(any(val in idx[c]['fields'].values() and idx[c]['entity']==q['entity'] for c in g['citations']) for val in g['answers']);assert bool(g['answers'])==bool(g['citations'])
 assert (raw_correct,guarded_correct,length_format,unknown_guarded,unknown_raw)==(m['raw_correct'],m['guarded_correct'],m['format_or_length'],m['unknown_guarded_abstain'],m['unknown_raw_abstain']);assert math.isclose(sum(x['elapsed_s'] for x in rows),m['wall_s'],abs_tol=1e-10)
 print('PASS',model,raw_correct,guarded_correct,'20 actual rows, cache0, citation membership, exact supported values')
