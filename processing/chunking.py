from langchain_text_splitters import RecursiveCharacterTextSplitter
from unstructured.partition.auto import partition
import os

def process_files_to_chunks(file_paths, chunk_size, chunk_overlap):
    all_chunks = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    
    for file_path in file_paths:
        try:
            elements = partition(filename=file_path, strategy='fast')
            current_text_batch = []
            
            for element in elements:
                is_table = hasattr(element, "category") and element.category == "Table"
                
                if is_table:
                    if current_text_batch:
                        joined_text = "\n\n".join(current_text_batch)
                        chunks = text_splitter.split_text(joined_text)
                        all_chunks.extend(chunks)
                        current_text_batch = []
                    
                    table_content = None
                    if hasattr(element, "metadata"):
                        if isinstance(element.metadata, dict):
                            table_content = element.metadata.get("text_as_html")
                        elif hasattr(element.metadata, "text_as_html"):
                            table_content = element.metadata.text_as_html
                    
                    if not table_content:
                        table_content = str(element)
                    
                    # Sanitize HTML
                    table_content = table_content.replace('<script>', '').replace('</script>', '')
                    all_chunks.append(f"--- TABLE START ---\n{table_content}\n--- TABLE END ---")
                else:
                    current_text_batch.append(str(element))
            
            if current_text_batch:
                joined_text = "\n\n".join(current_text_batch)
                chunks = text_splitter.split_text(joined_text)
                all_chunks.extend(chunks)
                
        except Exception as e:
            print(f"Error processing {os.path.basename(file_path)}: {e}")
            
    return all_chunks