import json
import ollama
import numpy as np
import streamlit as st
from config import JUDGE_CONTEXT_LIMITS

class LLMJudgeEvaluator:
    def __init__(self, judge_model="deepseek-r1:14b", embed_model="mxbai-embed-large:latest"):
        self.judge_model = judge_model
        self.embed_model = embed_model
        self.context_limit = JUDGE_CONTEXT_LIMITS.get(judge_model, JUDGE_CONTEXT_LIMITS['default'])

    def _get_relevant_context(self, response, chunks, top_n=5):
        try:
            response_emb = ollama.embeddings(model=self.embed_model, prompt=response)['embedding']
            response_vec = np.array(response_emb)
            
            similarities = []
            for chunk in chunks:
                chunk_emb = ollama.embeddings(model=self.embed_model, prompt=chunk)['embedding']
                chunk_vec = np.array(chunk_emb)
                sim = np.dot(response_vec, chunk_vec) / (np.linalg.norm(response_vec) * np.linalg.norm(chunk_vec))
                similarities.append((chunk, sim))
            
            top_chunks = sorted(similarities, key=lambda x: x[1], reverse=True)[:top_n]
            return "\n\n---\n\n".join([chunk for chunk, _ in top_chunks])
        except Exception:
            return "\n\n---\n\n".join(chunks[:top_n])

    def _clean_json(self, text):
        if "```json" in text:
            try: return text.split("```json")[1].split("```")[0].strip()
            except: pass
        if "```" in text:
            try: 
                content = text.split("```")[1].split("```")[0].strip()
                if content.startswith(('json', 'JSON')): content = content[4:]
                return content.strip()
            except: pass
        try:
            start = text.find('{')
            end = text.rfind('}') + 1
            if start != -1 and end > start: return text[start:end]
        except: pass
        return text.strip()

    def evaluate(self, query, context_chunks, response):
        relevant_context = self._get_relevant_context(response, context_chunks)
        
        if len(relevant_context) > self.context_limit:
            relevant_context = relevant_context[:self.context_limit] + "...[truncated]"
        
        prompt = f"""
You are an expert evaluator. Analyze the following response based on the context.

QUERY: {query}
CONTEXT: {relevant_context}
RESPONSE: {response}

Provide a JSON object with these keys:
- accuracy_score (0-100): How accurate is the response based on the context?
- hallucination_score (0-100): How much does the response contain information NOT in the context?
- coherence_score (0-100): How well-structured and logical is the response?
- explanation (string): Brief summary of your evaluation

Return ONLY valid JSON with no additional text.
"""
        max_retries = 2
        for attempt in range(max_retries):
            try:
                raw = ollama.generate(model=self.judge_model, prompt=prompt)['response']
                json_str = self._clean_json(raw)
                parsed = json.loads(json_str)
                if all(k in parsed for k in ['accuracy_score', 'hallucination_score', 'coherence_score', 'explanation']):
                    return parsed
            except Exception as e:
                if attempt == max_retries - 1:
                    return {
                        "accuracy_score": 50, "hallucination_score": 50, 
                        "coherence_score": 50, "explanation": f"Eval Error: {str(e)[:100]}"
                    }
        return {"accuracy_score": 0, "hallucination_score": 100, "coherence_score": 0, "explanation": "Failure"}