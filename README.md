![Korean RAG Verifier](docs/cover.svg)

# Korean RAG citation verifier (fictional corpus)

72 Korean synthetic reference passages / 24 invented objects, 120 questions (40 development, 80 held-out by distinct entity), exact answer values, stable source IDs, single- and multi-passage questions, spacing variants and missing fee questions. No actual private lectures or lab materials. Lexical BM25, character 2/3-gram BM25, reciprocal-rank hybrid; dev-only selection by all-gold Recall@5 followed by MRR. Deterministic structured answer extraction and explicit evidence membership/field/subject checks. Unknown/out-of-scope fields abstain. This is a narrow, authored structured-document benchmark, not a guarantee of arbitrary Korean document QA or hallucination detection.

Run `python -B -m unittest -v` (7 CPU tests), `python -B rag.py` (deterministic fixture and retriever evaluation), `python -B rag.py --query "은빛 달빛 상자의 반납 장소는 어디인가요?"`, and `python -B validate.py` after the actual live run. Any generated response remains text; no code is executed. Character BM25 chosen on dev, all-required Recall@5 100% on 64 answerable held-out queries; lexical 75%, hybrid 100%; deterministic guard 80/80 (16 unknown abstentions). Multi-passage queries need two passages so all-required R@1 cannot reach 100%.

Local live adapter `live_rag.py` uses previously verified HomeLab QuantLab T41 runtime, exact model and binary hashes, managed GPU lease, safety/idle and actual prompt/cache checks, and remains offline except temporary loopback. `python -B live_rag.py` CPU plan only; actual execution explicitly requires `--live --confirm-no-game --run-id <new unique ID>`, 5080 with installed models and previous QuantLab paths. Without that local runtime, portable retrieval/verifier still works; do not download or claim model live run. Two models, 20 held-out questions preselected by stable hash (4 each of 5 query types). Guard may convert malformed/unsupported outputs to abstention; exact answer/citation score separately counts that and wrong answers. Raw and guarded response metrics are stored independently.


Actual local 5080 inference: OmniCoder9B Q6 17/20 raw and guarded, rejected three unsupported nonempty answers; 6.217s total, peak7639MiB. Gemma E4B Q4 12/20 raw, 15/20 guarded; eight format/length failures, unknown abstention 1/4 raw ->4/4 guarded, 67.89s total and4568MiB. Guard increases abstention, not model knowledge; answerable errors remain. All40 actual token counts and cache0 checked. Fixed curated query subset; not general Korean language performance.


## Publication scope
Personal educational home-lab project, AI-assisted implementation and verification. Results are limited to the stated experiments, not production guarantees. Original implementation and approved synthetic fixtures/aggregate measurements are published; private data and third-party model weights, binaries and media are not. Dependencies and upstream sources retain their own licenses. No open-source license is granted for the original code by this portfolio publication.

**Verification:** [local checks and limits](VERIFICATION.md).
