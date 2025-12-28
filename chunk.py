import os
import sys
import json
import hashlib
from google.cloud import storage
from google.cloud import documentai_v1 as documentai
import tiktoken

BUCKET = "rag-docs-bucket-rc"
CHUNK_MAX_TOKENS = 500
CHUNK_OVERLAP = 100


storage_client = storage.Client()
bucket = storage_client.bucket(BUCKET)
enc = tiktoken.get_encoding("cl100k_base")

def extract_page_text(document):
    """Extract text per page from a Document AI Document object."""
    pages = []
    full_text = document.text

    for page in document.pages:
        page_text = ""
        for paragraph in page.paragraphs:
            start = paragraph.layout.text_anchor.text_segments[0].start_index
            end = paragraph.layout.text_anchor.text_segments[0].end_index
            para_text = full_text[start:end]
            page_text += para_text + "\n"

        pages.append({
            "page_number": page.page_number,
            "text": page_text
        })

    return pages


def chunk_text(text, max_tokens=CHUNK_MAX_TOKENS, overlap=CHUNK_OVERLAP):
    """Split text into chunks of max_tokens with overlap."""
    sentences = text.split(". ")
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        sentence = sentence.strip() + ". "
        token_count = len(enc.encode(current_chunk + sentence))
        if token_count > max_tokens:
            chunks.append(current_chunk)
            # Keep last `overlap` tokens for context
            overlap_tokens = enc.encode(current_chunk)[-overlap:]
            current_chunk = enc.decode(overlap_tokens)
        current_chunk += sentence

    if current_chunk.strip():
        chunks.append(current_chunk)

    return chunks

def build_chunk_objects(pages, source_gcs, pdf_filename, blob_count):
    """Build chunk objects with metadata and stable chunk_id."""
    chunk_objects = []
    document_chunk_counter = 0
    for page in pages:
        page_number = page["page_number"]
        text = page["text"]
        chunks = chunk_text(text)
        char_pointer = 0

        for chunk in chunks:
            start = char_pointer
            end = char_pointer + len(chunk)
            char_pointer = end

            # unique ID
            unique_id_base = f"{pdf_filename}-{blob_count}-{page_number}-{document_chunk_counter}"
            print(unique_id_base)
            chunk_id = hashlib.sha256(unique_id_base.encode()).hexdigest()

            document_chunk_counter += 1

            chunk_objects.append({
                "id": chunk_id,
                "text": chunk,
                "metadata": {
                    "source_gcs": source_gcs,
                    "pdf_filename": pdf_filename,
                    "page_number": page_number,
                    "char_start": start,
                    "char_end": end,
                    "chunk_index_in_document": document_chunk_counter - 1
                }
            })

    return chunk_objects

all_chunks = []

blobs = bucket.list_blobs(prefix="docai_results/")
blob_count = 0

for blob in blobs:
    if not blob.name.endswith(".json"):
        continue

    if blob.size == 0:
        print(f"Skipping empty blob: {blob.name}")
        continue
    print(f"Processing JSON: {blob.name}")

    data = blob.download_as_bytes()
    document_json = json.loads(data)
    document = documentai.Document.from_json(json.dumps(document_json))

    pages = extract_page_text(document)

    pdf_filename = os.path.basename(blob.name).replace(".json", "")
    source_gcs = f"gs://{BUCKET}/{blob.name}"

    chunks = build_chunk_objects(pages, source_gcs, pdf_filename, blob_count)
    blob_count += 1

    all_chunks.extend(chunks)


print(f"Total chunks created: {len(all_chunks)}")
id_list = [chunk['id'] for chunk in all_chunks]
unique_id_set = set(id_list)

print(f"Total Unique IDs found in all_chunks: {len(unique_id_set)}")






GLOBAL_METADATA_STORE = {}

for chunk_data in all_chunks:
    vector_id = chunk_data.get('id')
    
    GLOBAL_METADATA_STORE[vector_id] = {
        'text': chunk_data.get('text', 'No text available'), 
        **chunk_data.get('metadata', {}) 
    }

print(len(GLOBAL_METADATA_STORE))



PROJECT_ID = "rag-poc-480814"
METADATA_GCS_PATH = "metadata/metadata_store.json"
METADATA_LOCAL_PATH = "temp_metadata_store.json"

try:
    with open(METADATA_LOCAL_PATH, 'w', encoding='utf-8') as f:
        json.dump(GLOBAL_METADATA_STORE, f, indent=4)

    storage_client = storage.Client(project=PROJECT_ID) 
    bucket = storage_client.bucket(BUCKET)
    blob = bucket.blob(METADATA_GCS_PATH)
    
    print(f"Uploading metadata store to gs://{BUCKET}/{METADATA_GCS_PATH}...")
    blob.upload_from_filename(METADATA_LOCAL_PATH)
    os.remove(METADATA_LOCAL_PATH)
    print("✅ Metadata store saved to GCS.")

except Exception as e:
    print(f"Error saving metadata store: {e}")







import vertexai
from vertexai.language_models import TextEmbeddingModel, TextEmbeddingInput
from typing import List, Dict, Any
import time

# --- 1. Configuration and Initialization ---
PROJECT_ID = "rag-poc-480814"
LOCATION = "us-central1"
BATCH_SIZE = 50  # Optimal number of chunks to send per API request
EMBEDDING_MODEL_NAME = "text-embedding-004"


# Initialize Vertex AI
vertexai.init(project=PROJECT_ID, location=LOCATION)

# Load the model using the correct class for batch processing
try:
    embed_model = TextEmbeddingModel.from_pretrained(EMBEDDING_MODEL_NAME)
    print(f"Initialized TextEmbeddingModel: {EMBEDDING_MODEL_NAME}")
except Exception as e:
    print(f"Error loading model. Check authentication and project configuration: {e}")
    exit()

# --- 2. Batch Embedding Function ---
def generate_embeddings_batched(
    chunks: List[Dict[str, Any]],
    model: TextEmbeddingModel,
    batch_size: int
) -> List[Dict[str, Any]]:
    """
    Generates embeddings for a list of text chunks in batches, optimizing for RAG.
    Returns a list of dictionaries ready for upsert (id, embedding, restricts).
    """
    
    # 1. Prepare all inputs
    chunk_inputs = [
        TextEmbeddingInput(
            # CRITICAL: Use RETRIEVAL_DOCUMENT for chunks being indexed
            task_type="RETRIEVAL_DOCUMENT", 
            text=chunk['text']
        ) for chunk in chunks
    ]
    
    vectors_to_upsert = []
    
    # 2. Process in Batches
    num_batches = len(chunks) // batch_size + (1 if len(chunks) % batch_size > 0 else 0)
    for i in range(0, len(chunk_inputs), batch_size):
        batch_inputs = chunk_inputs[i:i + batch_size]
        print(f"Processing batch {i//batch_size + 1}/{num_batches}...")

        try:
            embeddings = model.get_embeddings(batch_inputs)
            
            # 3. Combine vectors with original data
            for j, embedding in enumerate(embeddings):
                chunk_index = i + j
                original_chunk = chunks[chunk_index]
                
                # Create the final structured object
                vectors_to_upsert.append({
                    "id": original_chunk["id"],
                    "embedding": embedding.values,
                    # "restricts": original_chunk.get("metadata", {})
                })
        
        except Exception as e:
            print(f"Error processing batch starting at index {i}. Waiting 5s: {e}")
            time.sleep(5) # Delay to mitigate rate limiting
            
    return vectors_to_upsert

# --- 3. Execution ---
print(f"Starting embedding generation for {len(all_chunks)} chunks...")

valid_chunks = [
    chunk for chunk in all_chunks 
    if chunk.get('text') and chunk['text'].strip()
]

vectors_to_upsert = generate_embeddings_batched(
    chunks=valid_chunks,
    model=embed_model,
    batch_size=BATCH_SIZE
)

# --- 4. Verification ---
print(f"\nTotal embedded vectors created: {len(vectors_to_upsert)}")
if vectors_to_upsert:
    dimension = len(vectors_to_upsert[0]['embedding'])
    print(f"Vector dimension: {dimension}")
    print("Example Output Structure (first item):", {k: (f"Vector length {len(v)}" if k == 'embedding' else v) for k, v in vectors_to_upsert[0].items()})




import json
import os
from google.cloud import storage
from typing import List, Dict, Any


PROJECT_ID = "rag-poc-480814"
GCS_BUCKET_NAME = "rag-docs-bucket-rc"
GCS_OUTPUT_PATH = "vector_data/embedded_data/all_document_vectors.json" 
LOCAL_FILE_PATH = "temp_embedded_data.json" 

# Write Data to Local JSONL File
try:
    print(f"Writing {len(vectors_to_upsert)} vectors to local file: {LOCAL_FILE_PATH}")
    
    # JSONL format: each line is a self-contained JSON object
    with open(LOCAL_FILE_PATH, 'w', encoding='utf-8') as f:
        for vector_data in vectors_to_upsert:
            f.write(json.dumps(vector_data) + '\n')
            
    print("Local file (JSON Lines) writing complete.")
    
except Exception as e:
    print(f"Error writing to local file: {e}")
    exit()

# Upload JSONL File to GCS
try:
    # Initialize the GCS Client
    storage_client = storage.Client(project=PROJECT_ID)
    bucket = storage_client.bucket(GCS_BUCKET_NAME)
    
    blob = bucket.blob(GCS_OUTPUT_PATH)

    print(f"Uploading to gs://{GCS_BUCKET_NAME}/{GCS_OUTPUT_PATH}...")
    blob.upload_from_filename(LOCAL_FILE_PATH)

    GCS_URI = f"gs://{GCS_BUCKET_NAME}/{os.path.dirname(GCS_OUTPUT_PATH)}/"
    print(f"\n Data successfully uploaded to GCS folder: {GCS_URI}")
    
    os.remove(LOCAL_FILE_PATH)
    
except Exception as e:
    print(f"Error during GCS upload: {e}")
    exit()
