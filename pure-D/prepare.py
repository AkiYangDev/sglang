from pathlib import Path
import os, json, random, hashlib

root = Path.cwd()
model = Path(os.environ['MODEL_PATH']).resolve(strict=True)
assert (model/'tokenizer.json').is_file()
ids = random.Random(100).choices(range(129280), k=131072)
data = json.dumps(ids, separators=(',', ':')).encode()
assert hashlib.sha256(data).hexdigest() == 'c1064f39716624d1dba3bf35313dab80f00562efb8ba521c87f16e2251261c71'
Path('prompt.ids.json').write_bytes(data)
with open('ais_samples.jsonl','w',encoding='utf8') as f:
    for i in range(3072):
        print(json.dumps(dict(question=str(i), answer='', max_out_len=1024)), file=f)
for section in ('models','datasets','summarizers'):
    Path('configs', section).mkdir(parents=True, exist_ok=True)
Path('configs/models/sglang_token_ids.py').write_text("""from ais_token_ids import SGLangTokenIDCompletion
models = [dict(type=SGLangTokenIDCompletion, abbr='dsv41-a5', attr='service',
    model='dsv4', stream=True, api_key='', url='', retry=1, use_timestamp=False,
    trust_remote_code=False, host_ip='127.0.0.1', host_port=30000,
    path='', request_rate=0, batch_size=1, max_out_len=1024, generation_kwargs={})]
""")
Path('configs/datasets/fixed_128k.py').write_text("""fixed_datasets = [dict(
    abbr='128k1k-fixed-ids', type='ais_bench.benchmark.datasets.CustomDataset',
    path=%r, reader_cfg=dict(input_columns=['question','max_out_len'],output_column='answer'),
    infer_cfg=dict(
        inferencer=dict(type='ais_bench.benchmark.openicl.icl_inferencer.GenInferencer'),
        prompt_template=dict(template='{question}',type='ais_bench.benchmark.openicl.icl_prompt_template.PromptTemplate'),
        retriever=dict(type='ais_bench.benchmark.openicl.icl_retriever.ZeroRetriever')))]
""" % str(root/'ais_samples.jsonl'))
Path('configs/summarizers/decode_perf.py').write_text("""summarizer=dict(
    attr='performance',type='ais_bench.benchmark.summarizers.DefaultPerfSummarizer',
    calculator=dict(type='ais_bench.benchmark.calculators.DefaultPerfMetricCalculator',
    stats_list=['Average','Min','Max','Median','P75','P90','P95','P99']))
""")
