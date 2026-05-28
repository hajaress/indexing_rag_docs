import os
import json
from datetime import datetime
import boto3
from openai import OpenAI
from langchain_aws import ChatBedrock
from langchain_aws import BedrockEmbeddings

AWS_REGION = "us-east-1"

VECTOR_BUCKET_NAME = "technician-vector-bucket"

VECTOR_INDEX_NAME = "technician-index"

EMBEDDING_MODEL_NAME = "amazon.titan-embed-text-v1"

BEDROCK_MODEL_ID = "anthropic.claude-3-sonnet-20240229-v1:0"

OPENAI_MODEL = "gpt-4o-mini"

CONVERSATION_DIR = "conversations"

os.makedirs(CONVERSATION_DIR, exist_ok=True)



s3vectors_client = boto3.client(
    "s3vectors",
    region_name=AWS_REGION
)

bedrock_runtime = boto3.client(
    service_name="bedrock-runtime",
    region_name=AWS_REGION
)



embedding_model = BedrockEmbeddings(
    region_name=AWS_REGION,
    model_id=EMBEDDING_MODEL_NAME
)



claude_llm = ChatBedrock(
    client=bedrock_runtime,
    model_id=BEDROCK_MODEL_ID,
    model_kwargs={
        "temperature": 0.2,
        "max_tokens": 1500
    }
)


openai_client = OpenAI(
    api_key=os.getenv("OPENAI_API_KEY")
)


def retrieve_context(query, top_k=5):

    query_embedding = embedding_model.embed_query(query)

    response = s3vectors_client.query_vectors(
        vectorBucketName=VECTOR_BUCKET_NAME,
        indexName=VECTOR_INDEX_NAME,
        queryVector={
            "float32": query_embedding
        },
        topK=top_k,
        returnMetadata=True
    )

    matches = response["vectors"]

    context_blocks = []

    citations = []

    for match in matches:

        metadata = match.get("metadata", {})

        text = metadata.get("text", "")

        document_name = metadata.get(
            "document_name",
            "unknown"
        )

        page_number = metadata.get(
            "page_number",
            "0"
        )

        chunk_type = metadata.get(
            "chunk_type",
            "text"
        )

        score = match.get("score", 0)

        context_blocks.append(

            f"""Document: {document_name}  Page: {page_number}
            Chunk Type: {chunk_type}Similarity Score: {score}
            Content:
            {text}
            """
        )

        citations.append({
            "document_name": document_name,
            "page_number": page_number,
            "chunk_type": chunk_type,
            "score": score
        })

    final_context = "\n\n".join(context_blocks)

    return final_context, citations


def build_prompt(query, context):

    prompt = f"""

You are "Expert Tech" AI Assistant.You are an expert industrial technician assistant.Answer ONLY from provided context.If answer not found:say "I could not find relevant information."
Provide:
1. Root cause
2. Troubleshooting steps
3. Safety warnings
4. Technician recommendations

CONTEXT:
{context}

USER QUESTION:
{query}

ANSWER:

"""

    return prompt


def route_model(query):

    complex_keywords = [
        "failure",
        "critical",
        "diagnostics",
        "analyze",
        "root cause",
        "overheating"
    ]
    score = 0
    for word in complex_keywords:

        if word in query.lower():
            score += 1
    if score >= 2:
        return "bedrock"
    return "openai"


def generate_bedrock_response(prompt):

    response = claude_llm.invoke(prompt)

    return response.content


def generate_openai_response(prompt):

    response = openai_client.chat.completions.create(

        model=OPENAI_MODEL,

        messages=[
            {
                "role": "system",
                "content": "You are Expert Tech AI."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.2
    )

    return response.choices[0].message.content

'''addded saving conversation history and citations to a local JSON file for each session.'''
def save_conversation(
    session_id,
    query,
    response,
    citations,
    model_used
):

    session_file = os.path.join(
        CONVERSATION_DIR,
        f"{session_id}.json"
    )

    record = {

        "timestamp":
            datetime.utcnow().isoformat(),

        "query":
            query,

        "response":
            response,

        "model_used":
            model_used,

        "citations":
            citations
    }

    # Existing history
    history = []

    if os.path.exists(session_file):

        with open(session_file, "r") as f:
            history = json.load(f)

    history.append(record)

    with open(session_file, "w") as f:

        json.dump(
            history,
            f,
            indent=4
        )

def ask_expert_tech(
    query,
    session_id="session_001"
):

    print("\nRetrieving context...")

    context, citations = retrieve_context(query)

    prompt = build_prompt(
        query,
        context
    )

    selected_model = route_model(query)

    print(f"\nUsing Model: {selected_model}")

    if selected_model == "bedrock":

        answer = generate_bedrock_response(
            prompt
        )

    else:

        answer = generate_openai_response(
            prompt
        )

    save_conversation(
        session_id,
        query,
        answer,
        citations,
        selected_model
    )

    return {

        "query": query,

        "answer": answer,

        "model_used": selected_model,

        "citations": citations
    }


if __name__ == "__main__":

    query = """
    Motor overheating after 20 minutes.
    What could be root cause?
    """

    response = ask_expert_tech(query)

    print("\n============================")
    print("Expert Tech Response")
    print("============================\n")

    print(response["answer"])

    print("\nCitations:\n")

    for citation in response["citations"]:

        print(citation)