from google.cloud import documentai_v1 as documentai
from google.cloud import storage
import json

project_id = "rag-poc-480814"
location = "us"
processor_id = "e57d1129c332b795" 
gcs_input_uri = "gs://rag-docs-bucket-rc/pdfs/antibiotic guidelines_ Book-FInal2.pdf"
gcs_output_uri = "gs://rag-docs-bucket-rc/docai_results/"

client = documentai.DocumentProcessorServiceClient()

name = client.processor_path(project_id, location, processor_id)

request = {
    "name": name,
    "input_documents": {"gcs_prefix": {"gcs_uri_prefix": gcs_input_uri}},
    "document_output_config": {"gcs_output_config": {"gcs_uri": gcs_output_uri}}
}
op = client.batch_process_documents(request)
op.result(timeout=600) 
print("Document AI processing complete. Results in:", gcs_output_uri)