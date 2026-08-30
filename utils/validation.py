from config import MAX_FILE_SIZE_BYTES, MAX_FILE_SIZE_MB

def validate_file_size(uploaded_file):
    """Validate file size to prevent memory issues."""
    file_size = uploaded_file.size
    if file_size > MAX_FILE_SIZE_BYTES:
        size_mb = file_size / (1024 * 1024)
        return False, f"File '{uploaded_file.name}' is {size_mb:.1f}MB (max: {MAX_FILE_SIZE_MB}MB)"
    return True, ""