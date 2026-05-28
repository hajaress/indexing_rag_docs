import os
import re
import uuid
import hashlib
import tempfile
from datetime import datetime
import boto3
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_aws import BedrockEmbeddings


# ====================================================
# CONFIG
# ====================================================

AWS_REGION = "us-east-1"

DOCUMENT_BUCKET = "technician-documents"

DOCUMENT_PREFIX = "manuals/"

VECTOR_BUCKET_NAME = "technician-vector-bucket"

VECTOR_INDEX_NAME = "technician-index"

EMBEDDING_MODEL_NAME = "amazon.titan-embed-text-v1"

LLM_MODEL_NAME = "anthropic.claude-3-sonnet"


s3_client = boto3.client("s3",region_name=AWS_REGION)

s3vectors_client = boto3.client("s3vectors",region_name=AWS_REGION)

embedding_model = BedrockEmbeddings(
    region_name=AWS_REGION,
    model_id=EMBEDDING_MODEL_NAME
)


def extract_keywords(text, top_k=10):

    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())

    stop_words = {        "this", "that", "with", "from",
        "have", "will", "your", "there",
        "their", "manual", "system"
    }

    filtered = [
        w for w in words
        if w not in stop_words
    ]

    freq = {}

    for word in filtered:
        freq[word] = freq.get(word, 0) + 1

    sorted_words = sorted(freq.items(),key=lambda x: x[1],reverse=True
    )

    keywords = [w[0] for w in sorted_words[:top_k]]

    return keywords


def generate_content_hash(text):

    return hashlib.md5(
        text.encode("utf-8")
    ).hexdigest()


# ====================================================
# DETECT CHUNK TYPE
# ====================================================

def detect_chunk_type(text):

    if "|" in text and "---" in text:
        return "table"

    return "text"


# ====================================================
# LOAD DOCUMENTS FROM S3
# ====================================================

def load_documents_from_s3():

    documents = []

    response = s3_client.list_objects_v2(
        Bucket=DOCUMENT_BUCKET,
        Prefix=DOCUMENT_PREFIX
    )

    if "Contents" not in response:
        print("No PDF documents found")
        return []

    for obj in response["Contents"]:

        s3_key = obj["Key"]

        if not s3_key.endswith(".pdf"):
            continue

        print(f"\nDownloading: {s3_key}")

        filename = os.path.basename(s3_key)

        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False
        ) as tmp:

            temp_path = tmp.name

        s3_client.download_file(
            DOCUMENT_BUCKET,
            s3_key,
            temp_path
        )

        loader = PyPDFLoader(temp_path)

        pdf_docs = loader.load()

        for doc in pdf_docs:

            doc.metadata["document_name"] = filename
            doc.metadata["source_s3_path"] = s3_key
            doc.metadata["document_type"] = "technician_manual"
            doc.metadata["uploaded_at"] = datetime.utcnow().isoformat()

        documents.extend(pdf_docs)

        os.remove(temp_path)

    return documents


# ====================================================
# SPLIT DOCUMENTS
# ====================================================

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    print(f"\nTotal Chunks Created: {len(chunks)}")

    return chunks


# ====================================================
# CREATE VECTOR PAYLOAD
# ====================================================

def create_vector_payload(chunk, chunk_number):

    text = chunk.page_content

    metadata = chunk.metadata

    chunk_id = str(uuid.uuid4())

    content_hash = generate_content_hash(text)

    keywords = extract_keywords(text)

    chunk_type = detect_chunk_type(text)

    token_estimate = int(len(text.split()) * 1.3)

    embedding = embedding_model.embed_query(text)

    vector_payload = {
        "key": chunk_id,

        "data": {
            "float32": embedding
        },

        "metadata": {

            # ==========================
            # DOCUMENT DETAILS
            # ==========================

            "document_name":
                metadata.get("document_name"),

            "document_type":
                metadata.get("document_type"),

            "source_s3_path":
                metadata.get("source_s3_path"),

            # ==========================
            # PAGE DETAILS
            # ==========================

            "page_number":
                str(metadata.get("page", 0)),

            "chunk_number":
                str(chunk_number),

            "chunk_id":
                chunk_id,

            "chunk_type":
                chunk_type,

            # ==========================
            # CONTENT DETAILS
            # ==========================

            "text":
                text[:1000],

            "content_hash":
                content_hash,

            "keywords":
                ",".join(keywords),

            "language":
                "english",

            "token_estimate":
                str(token_estimate),

            # ==========================
            # MODEL DETAILS
            # ==========================

            "embedding_model":
                EMBEDDING_MODEL_NAME,

            "llm_model":
                LLM_MODEL_NAME,

            # ==========================
            # BUSINESS METADATA
            # ==========================

            "department":
                "maintenance",

            "equipment_type":
                "industrial_motor",

            "criticality":
                "high",

            # ==========================
            # AUDIT FIELDS
            # ==========================

            "indexed_at":
                datetime.utcnow().isoformat(),

            "pipeline_version":
                "v1.0"
        }
    }

    return vector_payload


# ====================================================
# STORE EMBEDDINGS
# ====================================================

def store_embeddings(chunks):

    batch = []

    for idx, chunk in enumerate(chunks):

        print(f"Processing Chunk: {idx}")

        vector_payload = create_vector_payload(
            chunk,
            idx
        )

        batch.append(vector_payload)

        # Batch Insert
        if len(batch) == 50:

            insert_batch(batch)

            batch = []

    if batch:
        insert_batch(batch)


# ====================================================
# INSERT BATCH
# ====================================================

def insert_batch(batch):

    response = s3vectors_client.put_vectors(
        vectorBucketName=VECTOR_BUCKET_NAME,
        indexName=VECTOR_INDEX_NAME,
        vectors=batch
    )

    print(f"Inserted {len(batch)} vectors")


# ====================================================
# MAIN
# ====================================================

def main():

    print("\nLoading documents from S3")

    documents = load_documents_from_s3()

    print(f"\nDocuments Loaded: {len(documents)}")

    if not documents:
        return

    chunks = split_documents(documents)

    store_embeddings(chunks)

    print("\nIndexing Completed Successfully")

if __name__ == "__main__":
    main()