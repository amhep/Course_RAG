from openai import OpenAI

client = OpenAI(api_key="KEY HERE")

def embed(text):
    response = client.embeddings.create(
        input=text,
        model="text-embedding-3-small"
    )
    return response.data[0].embedding