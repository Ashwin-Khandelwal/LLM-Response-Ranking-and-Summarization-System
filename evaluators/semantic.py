import numpy as np
import pandas as pd
import ollama

class SemanticEvaluator:
    def __init__(self, embedding_model):
        self.embedding_model = embedding_model

    def get_embedding(self, text):
        vec = ollama.embeddings(model=self.embedding_model, prompt=text)['embedding']
        return np.array(vec)

    def cosine_sim(self, a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def evaluate(self, query, responses, chunks):
        chunk_embs = [self.get_embedding(c) for c in chunks]
        query_emb = self.get_embedding(query)
        results = []
        
        sorted_models = sorted(responses.keys())
        
        for model in sorted_models:
            text = responses[model]
            resp_emb = self.get_embedding(text)
            q_align = self.cosine_sim(query_emb, resp_emb)
            doc_sims = sorted([self.cosine_sim(resp_emb, c) for c in chunk_embs], reverse=True)[:5]
            doc_grounding = np.mean(doc_sims) if doc_sims else 0
            composite = (0.4 * q_align) + (0.6 * doc_grounding)
            results.append({
                "Model": model,
                "Math Score": round(composite * 100, 2),
                "Query Alignment": round(q_align, 4),
                "Doc Grounding": round(doc_grounding, 4)
            })
        return pd.DataFrame(results)