"""Verified local RAG inference using previously verified managed T41 server lifecycle.
No generated code or command execution, only text/JSON responses from fictional docs.
"""
import argparse,json,sys,os,statistics,time,hashlib
from pathlib import Path
from rag import HERE,sha,guard,parse_model,correct
OLD=HERE.parent.parent/'QuantLab'/'coding-understanding-T41-5080'
sys.path.insert(0,str(OLD))
import contract_T41 as c
import run_T41 as prior
from contract_T41 import k,original,corrected,need
sys.path.pop(0)
def write(p,v):
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
def main():
 a=argparse.ArgumentParser();a.add_argument('--live',action='store_true');a.add_argument('--confirm-no-game',action='store_true');a.add_argument('--run-id',default='rag-20261226-v1');args=a.parse_args();fixture=HERE/'live_fixture.json';tasks=json.loads(fixture.read_text(encoding='utf-8'));need(len(tasks)==20 and all(sha(t['prompt'])==t['prompt_sha256'] for t in tasks),'frozen prompts');plan,psha=c.load_plan();fsha=hashlib.sha256(fixture.read_bytes()).hexdigest()
 if not args.live:print(json.dumps({'tasks':len(tasks),'fixture_sha256':fsha,'runner_plan_sha':psha,'live':False}));return 0
 need(args.confirm_no_game,'explicit no-game release required');q,_,_,_=original.dependencies();runid=q.safe_leaf(args.run_id);dest=HERE/'runs'/runid;need(not dest.exists(),'run already exists');b=q.load_lifecycle();sys.path.insert(0,str(k.EXT));from inspect_gguf_template import inspect;sys.path.pop(0)
 def stop():
  if (dest/'STOP_REQUESTED').exists():raise RuntimeError('operator stop')
 with q.lease(q.LOCK,runid):
  stop();original.strict_conflicts(q);q.require_idle(b,checker=lambda:original.strict_conflicts(q));dest.mkdir(parents=True,exist_ok=False);state=dest/'state.json';q.checkpoint(state,{'stage':'verifying assets','pid':os.getpid()});write(dest/'plan.json',{'fixture_sha256':fsha,'prior_plan_sha256':psha,'settings':c.SETTINGS,'models':plan['order'],'n':len(tasks)})
  try:
   write(dest/'runtime_verified.json',[original.checked_full_hash(x['path'],x['bytes'],x['sha256']) for x in plan['runtime_parts']]);results={}
   for spec in plan['models']:
    label=spec['label'];q.checkpoint(state,{'stage':'starting','label':label,'pid':os.getpid()});p=dest/label;p.mkdir();(p/'logs').mkdir();stop();original.strict_conflicts(q);q.require_idle(b,checker=lambda:original.strict_conflicts(q));proof=original.checked_full_hash(spec['model_path'],spec['model_bytes'],spec['model_sha256']);b.ROOT=p;run=original.local_class(q,b,stop)(label,Path(spec['model_path']),list(spec['opts']));rows=[]
    def g():run.assert_safe();original.strict_conflicts(q,run.proc.pid)
    with run:
     g()
     if label.startswith('Gemma'):
      e=corrected.llama_readiness(run,spec,stop,g,inspect,p);need(e['gpu_layers'][-1]==('43','43') and e['kv_reports']==spec['kv_allocation_expected'],'Gemma offload/KV mismatch')
     else:e=original.llama_readiness(run,spec,stop,g,inspect)
     pf=[]
     for t in tasks:
      g();stop();r=run.request('/apply-template',{'messages':[{'role':'user','content':t['prompt']}],'add_generation_prompt':True},timeout=30);need(isinstance(r.get('prompt'),str) and r['prompt'],'render failed');tok=run.request('/tokenize',{'content':r['prompt'],'add_special':True},timeout=30);ids=tok.get('tokens');need(isinstance(ids,list) and ids and all(type(i)is int for i in ids),'tokens missing');need(len(ids)+c.CAP+64<=spec['context_tokens'],'context overflow');pf.append({'id':t['query']['id'],'input_tokens':len(ids),'prompt_sha256':t['prompt_sha256'],'rendered_sha256':sha(r['prompt'])})
     write(p/'preflight.json',pf);write(p/'runtime.json',{'model_sha256':spec['model_sha256'],'runtime_evidence':e,'verified_model':proof,'effective_options':prior.safe_args(run.command),'settings':c.SETTINGS})
     with (p/'rows.jsonl').open('x',encoding='utf-8') as f:
      for i,(t,x) in enumerate(zip(tasks,pf),1):
       g();stop();r=prior.request_one(run,t['prompt']);raw=parse_model(r.get('raw','')) if r.get('finish_reason')=='stop' else None;checked,reason=guard(t['query']['question'],t['docs'],raw);row={**r,'id':t['query']['id'],'prompt_sha256':t['prompt_sha256'],'input_tokens':x['input_tokens'],'parsed':raw,'guarded':checked,'guard_reason':reason,'raw_correct':correct(t['query'],raw),'guarded_correct':correct(t['query'],checked)};f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno());prior.verify_response(r,x['input_tokens']);g();rows.append(row);q.checkpoint(state,{'stage':'inference','label':label,'rows':i,'pid':os.getpid()})
    idle=q.require_idle(b,checker=lambda:original.strict_conflicts(q));need(len(rows)==len(tasks),'incomplete');res={'n':len(rows),'raw_correct':sum(r['raw_correct'] for r in rows),'guarded_correct':sum(r['guarded_correct'] for r in rows),'format_or_length':sum(r['parsed'] is None for r in rows),'rejected_nonempty':sum(bool(r['parsed'] and r['parsed'].get('answers')) and not r['guarded']['answers'] for r in rows),'unknown_raw_abstain':sum(r['raw_correct'] and not t['query']['answers'] for r,t in zip(rows,tasks)),'unknown_guarded_abstain':sum(r['guarded_correct'] and not t['query']['answers'] for r,t in zip(rows,tasks)),'wall_s':sum(r['elapsed_s'] for r in rows),'median_s':statistics.median(r['elapsed_s'] for r in rows),'peak_mib':max(s['used_mib'] for s in run.samples),'peak_c':max(s['temp'] for s in run.samples),'final_idle':idle};write(p/'metrics.json',res);results[label]=res;print(label,res,flush=True)
   write(dest/'summary.json',{'fixture_sha256':fsha,'models':results,'limits':'20 held-out fictional questions, strict extracted fields and citations, no real archive/general RAG performance claims. Same preselected retrieval mode, guards may turn malformed/unsupported into abstention.'});q.checkpoint(state,{'stage':'complete','pid':os.getpid(),'labels':list(results)});return 0
  except (Exception,KeyboardInterrupt) as ex:q.checkpoint(state,{'stage':'stopped-no-replay','pid':os.getpid(),'error':type(ex).__name__+': '+str(ex)[:300]});print(type(ex).__name__,str(ex)[:300],flush=True);return 2
if __name__=='__main__':raise SystemExit(main())
