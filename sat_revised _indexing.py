import os
import re
import uuid
import hashlib
import tempfile
from datetime import datetime
import fitz
import boto3
import pdfplumber
import pytesseract
from PIL import Image
from langchain_aws import BedrockEmbeddings

AWS_REGION = "us-east-1"

DOCUMENT_BUCKET = "technician-documents"

DOCUMENT_PREFIX = "manuals/"

VECTOR_BUCKET_NAME = "technician-vector-bucket"

VECTOR_INDEX_NAME = "technician-index"

EMBEDDING_MODEL_NAME = "amazon.titan-embed-text-v1"


s3_client = boto3.client(
    "s3",
    region_name=AWS_REGION
)

s3vectors_client = boto3.client(
    "s3vectors",
    region_name=AWS_REGION
)

embedding_model = BedrockEmbeddings(
    region_name=AWS_REGION,
    model_id=EMBEDDING_MODEL_NAME
)
'''Helper functions for keyword extraction, hashing, OCR, table extraction, and vector insertion'''
def generate_hash(text):

    return hashlib.md5(
        text.encode("utf-8")
    ).hexdigest()

def extract_keywords(text):

    words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())

    stopwords = {
        "this", "that", "with", "from",
        "have", "there", "their"
    }

    filtered = [
        w for w in words
        if w not in stopwords
    ]

    return list(set(filtered[:10]))

'''ocr function that converts a PDF page to an image and extracts text using pytesseract'''

def perform_ocr_on_page(page):

    pix = page.get_pixmap()

    image = Image.frombytes(
        "RGB",
        [pix.width, pix.height],
        pix.samples
    )

    ocr_text = pytesseract.image_to_string(image)

    return ocr_text

'''table detection based on presence of "|" and "---" in the text chunk'''

def extract_tables(pdf_path, page_number):

    tables_data = []

    with pdfplumber.open(pdf_path) as pdf:

        page = pdf.pages[page_number]

        tables = page.extract_tables()

        for idx, table in enumerate(tables):
            rows = []
            for row in table:
                cleaned = [
                    str(cell) if cell else ""
                    for cell in row                ]
                rows.append(" | ".join(cleaned))
            table_text = "\n".join(rows)
            table_caption = f"Table {idx+1}"
            tables_data.append({
                "caption": table_caption,
                "content": table_text
            })
    return tables_data

'''image extraction that retrieves images from a PDF page and creates captions for them based on their order in the page'''

def extract_images(page):
    images = []
    image_list = page.get_images(full=True)
    for idx, img in enumerate(image_list):

        images.append({
            "image_number": idx + 1,
            "image_caption": f"Image {idx+1}"
        })
    return images

def insert_vector(payload):

    s3vectors_client.put_vectors(
        vectorBucketName=VECTOR_BUCKET_NAME,
        indexName=VECTOR_INDEX_NAME,
        vectors=[payload]
    )

def create_vector_payload(
    text,
    metadata
):

    embedding = embedding_model.embed_query(text)

    payload = {
        "key": str(uuid.uuid4()),

        "data": {
            "float32": embedding
        },
        "metadata": metadata
    }

    return payload

def process_pdf(pdf_path, document_name):

    doc = fitz.open(pdf_path)

    for page_number in range(len(doc)):

        page = doc[page_number]

        print(f"\nProcessing Page: {page_number}")

        page_text = page.get_text()

        
        if len(page_text.strip()) < 50:
            print("Page has very little text -> likely scanned page")
            print(f'# OCR fallback triggered for page {page_number} of document {document_name}')

            print("Scanned page detected -> OCR")

            page_text = perform_ocr_on_page(page)


        keywords = extract_keywords(page_text)

        page_metadata = {

            "document_name":
                document_name,

            "page_number":
                str(page_number),

            "chunk_type":
                "page_text",

            "keywords":
                ",".join(keywords),

            "embedding_model":
                EMBEDDING_MODEL_NAME,

            "indexed_at":
                datetime.utcnow().isoformat(),

            "content_hash":
                generate_hash(page_text),

            "token_estimate":
                str(len(page_text.split())),

            "source_type":
                "pdf",

            "parser":
                "pymupdf",

            "ocr_used":
                "true" if len(page_text.strip()) < 50 else "false"
        }

        page_payload = create_vector_payload(
            page_text,
            page_metadata
        )

        insert_vector(page_payload)
        tables = extract_tables(
            pdf_path,
            page_number
        )

        for table_idx, table in enumerate(tables):

            table_text = table["content"]

            table_metadata = {"document_name":document_name,

                "page_number":                    str(page_number),

                "chunk_type":"table","table_caption":table["caption"],

                "keywords":",".join(extract_keywords(table_text)                    ),

                "indexed_at": datetime.utcnow().isoformat(),
                "content_hash":generate_hash(table_text),

                "table_number":str(table_idx + 1)}

            table_payload = create_vector_payload(
                table_text,
                table_metadata
            )

            insert_vector(table_payload)

        images = extract_images(page)

        for image in images:

            image_metadata = {

                "document_name":
                    document_name,

                "page_number":
                    str(page_number),

                "chunk_type":
                    "image",

                "image_caption":
                    image["image_caption"],

                "indexed_at":
                    datetime.utcnow().isoformat(),

                "image_number":
                    str(image["image_number"])
            }

            image_payload = create_vector_payload(
                image["image_caption"],
                image_metadata
            )

            insert_vector(image_payload)

    doc.close()

def load_and_process_documents():

    response = s3_client.list_objects_v2(
        Bucket=DOCUMENT_BUCKET,
        Prefix=DOCUMENT_PREFIX
    )

    if "Contents" not in response:
        return

    for obj in response["Contents"]:

        key = obj["Key"]

        if not key.endswith(".pdf"):
            continue

        print(f"\nDownloading: {key}")

        filename = os.path.basename(key)

        with tempfile.NamedTemporaryFile(
            suffix=".pdf",
            delete=False
        ) as tmp:

            temp_path = tmp.name

        s3_client.download_file(
            DOCUMENT_BUCKET,
            key,
            temp_path
        )

        process_pdf(
            temp_path,
            filename
        )

        os.remove(temp_path)


if __name__ == "__main__":

    load_and_process_documents()

    print("\nDocument Indexing Completed")