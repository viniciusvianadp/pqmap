from transformers import AutoTokenizer, AutoModel

jina_base = "jinaai/jina-code-embeddings-0.5b"
#jina_base = "jinaai/jina-embeddings-v2-base-code"
out_dir = "./checkpoints/full_1e"

tok = AutoTokenizer.from_pretrained(jina_base, trust_remote_code=True)
tok.save_pretrained(out_dir)

model = AutoModel.from_pretrained(jina_base, trust_remote_code=True)
model.save_pretrained(out_dir)
