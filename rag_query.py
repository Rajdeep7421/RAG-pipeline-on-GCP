import google.cloud.aiplatform as aiplatform
from vertexai.language_models import TextEmbeddingModel, TextEmbeddingInput
from vertexai.generative_models import GenerativeModel
from google.cloud import storage
import json
import os
import time


PROJECT_ID = "rag-poc-480814"
LOCATION = "us-central1"
GCS_BUCKET_NAME = "rag-docs-bucket-rc"


INDEX_ENDPOINT_ID = "5370808637453238272"  
DEPLOYED_INDEX_ID = "vector_index_1_deploy_1_1765456018720" 
INDEX_ENDPOINT="projects/446580840322/locations/us-central1/indexEndpoints/5370808637453238272"
METADATA_GCS_PATH = "metadata/metadata_store.json" 
K_NEIGHBORS = 5 

# Initialize Vertex AI
aiplatform.init(project=PROJECT_ID, location=LOCATION)


try:
    embedding_model = TextEmbeddingModel.from_pretrained("text-embedding-004")
    gemini_model = GenerativeModel("gemini-2.5-flash")
    index_endpoint = aiplatform.MatchingEngineIndexEndpoint(INDEX_ENDPOINT_ID)
except Exception as e:
    print(f"Error initializing models/endpoint: {e}")
    exit()

# Initialize GCS client for lookup file
storage_client = storage.Client(project=PROJECT_ID)



def load_metadata_store(bucket_name: str, gcs_path: str) -> dict:
    """Downloads the metadata store JSON from GCS and loads it into a dictionary."""
    print(f"Downloading metadata store from gs://{bucket_name}/{gcs_path}...")
    try:
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(gcs_path)
        
        json_data = blob.download_as_text()
        
        metadata_store = json.loads(json_data)
        print(f"Metadata store loaded with {len(metadata_store)} entries.")
        return metadata_store
        
    except Exception as e:
        print(f"Error loading metadata store. Check GCS path and permissions: {e}")
        return {}

# Load the Global Metadata Store once
GLOBAL_METADATA_STORE = load_metadata_store(GCS_BUCKET_NAME, METADATA_GCS_PATH)
if not GLOBAL_METADATA_STORE:
    print("FATAL: Cannot proceed without metadata store.")
    exit()



def run_rag_query(user_query: str):
    print("\n--- Starting RAG Query ---")
    
    # Embed the user query
    query_input = [TextEmbeddingInput(text=user_query, task_type="RETRIEVAL_QUERY")]
    query_vector = embedding_model.get_embeddings(query_input)[0].values
    
    # Search the Vector Index (Retrieval)
    print("2. Searching Vector Index...")
    search_results = index_endpoint.find_neighbors(
        deployed_index_id=DEPLOYED_INDEX_ID,
        queries=[query_vector],
        num_neighbors=K_NEIGHBORS
    )
    
    # Assemble Context (Lookup)
    retrieved_context = []
    
    for neighbor in search_results[0]:
        vector_id = neighbor.id
        
        # Look up the text and metadata using the ID
        chunk_data = GLOBAL_METADATA_STORE.get(vector_id)
        
        if chunk_data and chunk_data.get('text'):
            citation = (
                f"(Source: {chunk_data['pdf_filename']}, "
                f"Page: {chunk_data['page_number']})"
            )
            
            retrieved_context.append(f"{chunk_data['text']} {citation}")
        # NOTE: If we used restricts, we would check neighbor.datapoint.restricts here
    
    if not retrieved_context:
        print("Warning: No relevant documents found in the index.")
        return "I could not find any relevant information in the knowledge base to answer your question."

    # Generate the Final Prompt
    context_text = "\n\n---\n\n".join(retrieved_context)
    
    prompt = f"""
    You are an expert Q&A assistant. Use ONLY the provided context to answer the user's question. 
    If the context does not contain the answer, politely state that you cannot answer based on the provided documents.
    Be concise and ensure your answer clearly incorporates or references the source citation (Document Name and Page Number) for each piece of information used.

    CONTEXT:
    {context_text}

    USER QUESTION: {user_query}
    """
    
    # Send to Gemini (Generation)
    print("3. Generating final answer with Gemini...")
    response = gemini_model.generate_content(prompt)
    
    print("\n\n--- RAG Answer ---")
    print(response.text)
    print("------------------\n")
    
    return response.text

# RAG Query
query = "Who is Rajdeep"
run_rag_query(query)