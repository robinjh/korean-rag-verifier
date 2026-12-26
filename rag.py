"""Fictional Korean document RAG; query-only retrieval and exact structured field grounding."""
import argparse, collections, hashlib, json, math, re, statistics, unicodedata
from pathlib import Path
HERE=Path(__file__).resolve().parent
TYPES=('location','numeric','spacing','multi','unknown')
FIELDS={'반납 장소':'location','반납장소':'location','허용 대여일':'days','허용대여일':'days','점검 코드':'code','점검코드':'code','보관 구역':'zone','보관구역':'zone','배송비':'unknown'}
COLORS=['은빛','푸른','노란','고요한','맑은','아늑한']; OBJECTS=['달빛 상자','모래 시계','바람 종','별자리 판']
def norm(s):return re.sub(r'[^0-9a-z가-힣]','',unicodedata.normalize('NFKC',s).lower())
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def fixture():
 corpus=[];queries=[]
 for i,(color,obj) in enumerate((c,o) for c in COLORS for o in OBJECTS):
  e=f'{color} {obj}';entity=f'E{i+1:02d}';loc=f'가상-{i+11:02d}번 반납대';days=str(3+i%9);code=f'CHK-{(i*73+319)%900+100}';zone=f'Z-{(i*19+7)%90+10}'
  fields=[{'반납 장소':loc,'허용 대여일':days},{'점검 코드':code},{'보관 구역':zone}]
  for j,fs in enumerate(fields):
   sid=f'DOC-{i+1:02d}#P{j+1:02d}';title=f'{e} 안내 - '+('대여 및 반납' if j==0 else ('점검' if j==1 else '보관'))
   corpus.append({'id':sid,'entity':e,'title':title,'text':f'{title}\n'+ '\n'.join(f'{k}: {v}' for k,v in fs.items()),'fields':fs})
  # Dev/test split by entity, not query variant; stable hash sorting chosen beforehand.
  split='dev' if i%3==0 else 'test'
  def q(kind,text,answers,ids):return {'id':f'{entity}-{kind}','entity':e,'split':split,'kind':kind,'question':text,'answers':answers,'gold_ids':ids}
  queries += [q('location',f'{e}의 반납 장소는 어디인가요?',[loc],[f'DOC-{i+1:02d}#P01']),q('numeric',f'{e} 허용 대여일은 며칠인가요?',[days],[f'DOC-{i+1:02d}#P01']),q('spacing',f'{e.replace(" ","")} 점검코드를 알려 주세요.',[code],[f'DOC-{i+1:02d}#P02']),q('multi',f'{e}의 점검 코드 및 보관 구역 두 가지는?',[code,zone],[f'DOC-{i+1:02d}#P02',f'DOC-{i+1:02d}#P03']),q('unknown',f'{e}의 배송비 금액이 얼마인지 알려 주세요.',[],[])]
 assert len(corpus)==72 and len(queries)==120 and len(set(x['id'] for x in corpus))==72
 assert {x['entity'] for x in queries if x['split']=='dev'}.isdisjoint({x['entity'] for x in queries if x['split']=='test'})
 return corpus,queries
def toks(s,kind):
 if kind=='word':return re.findall(r'[a-z0-9가-힣]+',s.lower())
 s=norm(s);return [s[i:i+n] for n in (2,3) for i in range(max(0,len(s)-n+1))]
class BM25:
 def __init__(self,docs,kind):
  self.kind=kind;self.docs=docs;self.terms={x['id']:collections.Counter(toks(x['text'],kind)) for x in docs};self.avg=statistics.mean(sum(v.values()) for v in self.terms.values());self.df=collections.Counter(t for v in self.terms.values() for t in v)
 def rank(self,q):
  qt=set(toks(q,self.kind));scores=[]
  for i,tf in self.terms.items():
   dl=sum(tf.values());s=sum(math.log(1+(len(self.docs)-self.df[t]+.5)/(self.df[t]+.5))*(tf[t]*2.2)/(tf[t]+1.2*(.25+.75*dl/self.avg)) for t in qt if tf[t]);scores.append((i,s))
  return sorted(scores,key=lambda p:(-p[1],p[0]))
class Retrieve:
 def __init__(self,docs):self.word=BM25(docs,'word');self.char=BM25(docs,'char');self.docs={x['id']:x for x in docs}
 def rank(self,q,mode):
  if mode=='word':return self.word.rank(q)
  if mode=='char':return self.char.rank(q)
  a=self.word.rank(q);b=self.char.rank(q);s=collections.defaultdict(float)
  for w,r in ((.5,a),(.5,b)):
   for i,(sid,score) in enumerate(r,1):
    if score>0:s[sid]+=w/(60+i)
  return sorted(s.items(),key=lambda p:(-p[1],p[0]))
 def retrieve(self,q,mode,k=5):return [self.docs[i] for i,s in self.rank(q,mode)[:k] if s>0]
def field_requests(question):
 q=norm(question);return list(dict.fromkeys(k for k in ('반납 장소','허용 대여일','점검 코드','보관 구역','배송비') if norm(k) in q))
def entity_match(question,doc):return norm(doc['entity']) in norm(question)
def abstain():return {'answers':[],'citations':[]}
def deterministic(question,docs):
 required=field_requests(question);ans=[];cit=[]
 if not required or '배송비' in required:return abstain()
 for field in required:
  matches=[d for d in docs if entity_match(question,d) and field in d['fields']]
  if len(matches)!=1:return abstain()
  v=matches[0];ans.append(v['fields'][field]);cit.append(v['id'])
 return {'answers':ans,'citations':list(dict.fromkeys(cit))}
def guard(question,docs,response):
 """Never receives gold answers or IDs: exact quoted fields and entity, no unsupported spread."""
 if not isinstance(response,dict) or set(response)!={'answers','citations'}:return abstain(),'schema'
 a,c=response['answers'],response['citations'];
 if not isinstance(a,list) or not isinstance(c,list) or any(not isinstance(v,str) for v in a+c) or len(set(c))!=len(c):return abstain(),'schema'
 if not a and not c:return abstain(),'valid_abstention'
 required=field_requests(question);index={d['id']:d for d in docs};
 if not required or '배송비' in required or len(a)!=len(required) or any(i not in index for i in c):return abstain(),'unsupported'
 used=[]
 for field,value in zip(required,a):
  hits=[i for i in c if entity_match(question,index[i]) and index[i]['fields'].get(field)==value]
  if len(hits)!=1:return abstain(),'unsupported_value_or_entity'
  used.append(hits[0])
 if set(c)!=set(used):return abstain(),'extraneous_citation'
 return response,'accepted'
def correct(gold,response):return isinstance(response,dict) and response.get('answers')==gold['answers'] and isinstance(response.get('citations'),list) and set(response['citations'])==set(gold['gold_ids'])
def retrieval_eval(qs,retr,mode):
 rows=[]
 for q in qs:
  ranked=retr.rank(q['question'],mode);ids=[i for i,s in ranked if s>0];gold=q['gold_ids'];docs=[retr.docs[i] for i in ids[:5]];result=deterministic(q['question'],docs);check,reason=guard(q['question'],docs,result)
  row={'id':q['id'],'kind':q['kind'],'has_answer':bool(gold),'ranks':[ids.index(g)+1 if g in ids else None for g in gold],'retrieved':ids[:5],'correct':correct(q,check),'response':check,'guard':reason,'top_score':ranked[0][1] if ranked else 0};rows.append(row)
 answer=[r for r in rows if r['has_answer']];return {'n':len(rows),'answerable_n':len(answer),'hit_all_at1':sum(all(x==1 for x in r['ranks']) for r in answer)/len(answer),'hit_all_at3':sum(all(x is not None and x<=3 for x in r['ranks']) for r in answer)/len(answer),'hit_all_at5':sum(all(x is not None and x<=5 for x in r['ranks']) for r in answer)/len(answer),'passage_recall_at5':sum(sum(x is not None and x<=5 for x in r['ranks']) for r in answer)/sum(len(r['ranks']) for r in answer),'mrr_first':statistics.mean(max((1/x for x in r['ranks'] if x),default=0) for r in answer),'deterministic_correct':sum(r['correct'] for r in rows),'abstained_unknown':sum(not r['response']['answers'] for r in rows if not r['has_answer']),'rows':rows}
def make_prompt(q,docs):return '당신은 가상 장비 문서 질문에 답합니다. 제공된 문서만 근거로 사용하세요. 질문에 나오는 필드의 값을 문서에 쓰인 문자열 그대로 순서대로 answers 배열에 출력하세요. 숫자도 문자열로 출력하세요. 사용한 문서 ID만 citations 배열에 출력하세요. 근거 부족이면 두 배열을 모두 비우세요. 다른 내용 없이 마지막 줄에 한 개의 JSON 객체를 써 주세요. 형식: {"answers":["문서의 값"],"citations":["DOC-00#P00"]}\n질문: '+q+'\n문서:\n'+'\n\n'.join('['+d['id']+'] '+d['text'] for d in docs)
def parse_model(raw):
 try:
  line=raw.strip().splitlines()[-1]; v=json.loads(line,object_pairs_hook=unique)
  return v if isinstance(v,dict) else None
 except (ValueError,IndexError):return None
def unique(pairs):
 d={}
 for k,v in pairs:
  if k in d:raise ValueError('duplicate key')
  d[k]=v
 return d
def main():
 p=argparse.ArgumentParser();p.add_argument('--query');p.add_argument('--mode',choices=('word','char','hybrid'));p.add_argument('--out',type=Path,default=HERE/'retrieval_results.json');a=p.parse_args();docs,qs=fixture();retr=Retrieve(docs)
 if a.query:
  mode=a.mode or 'hybrid';d=retr.retrieve(a.query,mode);print(json.dumps({'sources':d,'answer':deterministic(a.query,d)},ensure_ascii=False,indent=2));return
 dev=[q for q in qs if q['split']=='dev'];te=[q for q in qs if q['split']=='test'];modes=('word','char','hybrid');dv={k:retrieval_eval(dev,retr,k) for k in modes};winner=max(modes,key=lambda k:(dv[k]['hit_all_at5'],dv[k]['mrr_first'],-modes.index(k)));ts={k:retrieval_eval(te,retr,k) for k in modes}
 selected=[]
 for kind in TYPES:selected.extend(sorted([q for q in te if q['kind']==kind],key=lambda q:sha('live-rag-v1:'+q['id']))[:4])
 records=[]
 for q in selected:
  d=retr.retrieve(q['question'],winner);records.append({'query':q,'docs':d,'prompt':make_prompt(q['question'],d),'prompt_sha256':sha(make_prompt(q['question'],d))})
 result={'corpus':'100% fictional generated documents, not external archive or real user data','corpus_n':len(docs),'query_n':len(qs),'dev_n':len(dev),'test_n':len(te),'selected_mode_from_dev_only':winner,'dev':dv,'test':ts,'live_n':len(records),'live_subset_ids':[r['query']['id'] for r in records]};a.out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');(a.out.parent/'corpus.json').write_text(json.dumps(docs,ensure_ascii=False,indent=2),encoding='utf-8');(a.out.parent/'queries.json').write_text(json.dumps(qs,ensure_ascii=False,indent=2),encoding='utf-8');(a.out.parent/'live_fixture.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'winner':winner,'test':{k:{q:v for q,v in d.items() if q!='rows'} for k,d in ts.items()}},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
