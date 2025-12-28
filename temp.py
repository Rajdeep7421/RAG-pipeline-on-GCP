import os
import json
import hashlib
from google.cloud import storage
from google.cloud import documentai_v1 as documentai
from langchain_text_splitters import TokenTextSplitter

# =====================
# CONFIG
# =====================
BUCKET = "rag-docs-bucket-rc"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

storage_client = storage.Client()
bucket = storage_client.bucket(BUCKET)

text_splitter = TokenTextSplitter(
    encoding_name="cl100k_base",
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
)

def extract_pages(document):
    """Return list of {page_number, text} from Document AI."""
    full_text = document.text
    pages = []

    for page in document.pages:
        text_parts = []
        for para in page.paragraphs:
            for seg in para.layout.text_anchor.text_segments:
                text_parts.append(full_text[seg.start_index:seg.end_index])

        pages.append({
            "page_number": page.page_number,
            "text": "".join(text_parts).strip()
        })

    return pages


def build_chunks(pages, source_gcs, pdf_name):
    """Return list of JSON chunk objects."""
    chunks = []
    chunk_counter = 0

    for page in pages:
        for chunk_text in text_splitter.split_text(page["text"]):

            uid_base = f"{pdf_name}-{page['page_number']}-{chunk_counter}"
            chunk_id = hashlib.sha256(uid_base.encode()).hexdigest()

            chunks.append({
                "id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    "source_gcs": source_gcs,
                    "pdf_filename": pdf_name,
                    "page_number": page["page_number"],
                    "chunk_index": chunk_counter
                }
            })
            print(chunks)

            chunk_counter += 1

    return chunks


all_chunks = []


for blob in bucket.list_blobs(prefix="docai_results/"):
    if not blob.name.endswith(".json") or blob.size == 0:
        continue

    print(f"Processing {blob.name}")

    document_json = json.loads(blob.download_as_bytes())
    document = documentai.Document.from_json(json.dumps(document_json))

    pages = extract_pages(document)

    pdf_name = os.path.basename(blob.name).replace(".json", "")
    source_gcs = f"gs://{BUCKET}/{blob.name}"

    all_chunks.extend(
        build_chunks(pages, source_gcs, pdf_name)
    )


print(f"✅ Total chunks created: {len(all_chunks)}")
