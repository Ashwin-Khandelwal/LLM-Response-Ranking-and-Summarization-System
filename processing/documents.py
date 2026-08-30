import os
import shutil
import tempfile
from utils.validation import validate_file_size

def save_uploaded_files(uploaded_files):
    """Save uploaded files with size validation."""
    temp_dir = tempfile.mkdtemp()
    file_paths = []
    
    for uploaded_file in uploaded_files:
        is_valid, error_msg = validate_file_size(uploaded_file)
        if not is_valid:
            shutil.rmtree(temp_dir)
            raise ValueError(error_msg)
        
        path = os.path.join(temp_dir, uploaded_file.name)
        with open(path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        file_paths.append(path)
    
    return file_paths, temp_dir