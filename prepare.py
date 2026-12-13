import hashlib, json, os
from pathlib import Path
from transformers import AutoTokenizer

question=json.loads(Path('first.jsonl').read_text(encoding="utf-8"))['question']
tokenizer=AutoTokenizer.from_pretrained(os.environ['MODEL_PATH'],local_files_only=True)
tokens=tokenizer.encode(question,add_special_tokens=False)
raw=json.dumps((tokens*(1000000//len(tokens)+1))[:1000000],separators=(',',':')).encode()
digest=hashlib.sha256(raw).hexdigest()
print("Corpus SHA256", digest)
if digest!='cc3cfad71f615124718b9b0c1924ff7755f7b2a4cfddfba5fd410279a016f9d9':
    raise SystemExit("Check local tokenizer version and model")
Path("prompt.json").write_bytes(raw)
