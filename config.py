import os
from uuid import uuid4

# Model size estimation constants (bytes per parameter)
QUANTIZATION_SIZES = {
    'q2': 0.25,   # 2-bit
    'q3': 0.375,  # 3-bit
    'q4': 0.5,    # 4-bit
    'q5': 0.625,  # 5-bit
    'q6': 0.75,   # 6-bit
    'q8': 1.0,    # 8-bit
    'fp16': 2.0,  # 16-bit float
    'fp32': 4.0,  # 32-bit float
}

# Maximum document size
MAX_FILE_SIZE_MB = 50
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

# Context limits for judge evaluation
JUDGE_CONTEXT_LIMITS = {
    'deepseek-r1:14b': 8000,
    'llama3:8b': 4000,
    'mistral:7b': 4000,
    'default': 6000
}

# Vector Database Options
VECTOR_DB_OPTIONS = {
    'Qdrant': {
        'host': 'localhost',
        'port': 6333,
        'requires_server': True
    },
    'Chroma': {
        'persist_directory': './chroma_db',
        'requires_server': False
    },
    'FAISS': {
        'index_path': './faiss_index',
        'requires_server': False
    }
}

def get_session_id():
    return str(uuid4())[:8]