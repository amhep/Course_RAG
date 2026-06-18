from pinecone import Pinecone
from project3_embed import embed, client
import json

model = "gpt-5.4-nano"
pc = Pinecone(api_key="KEY HERE")
index = pc.Index("cse108")

def query_and_evaluate(query):
    # Query
    query_embedding = embed(query)

    results = index.query(
        vector=query_embedding,
        top_k=10,
        include_metadata=True
    )

    contexts = [match.metadata["text"] for match in results.matches]
    context = "\n\n".join(contexts)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role":"system", "content":"You are a chatbot for CSE108: Full Stack Web Development Course at UC Merced. Answer the questions based on the context provided. If there is not enough information, tell the user you don't know."},
            {"role":"user", "content": f"context: {context} \n\n question: {query}"}
        ]
    )
    answer = response.choices[0].message.content

    # Evaluate
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system",
             "content": "You are an LLM evaluator. Give me three scores from 0 to 1 in JSON format for answer relevance, context relevance, and groundedness, given the question, answer, and context provided by the user. Respond in only JSON."},
            {"role": "user", "content": f"Question: {query}\n\nAnswer:{answer} \n\nContext: {context}"}
        ]
    )
    scores = response.choices[0].message.content
    return answer, json.loads(scores)

ave_scores = {
    "answer_relevance": 0.0,
    "context_relevance": 0.0,
    "groundedness": 0.0
}
queries = [
    "In Lab 2 do I need to make a multiplication button?",
    "When is the midterm exam?",
    "What is a REST API?",
    "What is the web framework used in this class?",
    "What is salting?",
    "What are the security fundamentals covered?",
    "What are the benefits of horizontal scaling?",
    "What is the instructor's phone number?",
    "What ORM is used in this class?",
    "What are the critical HTTP methods to know?"
]

all_scores = []
all_answers = []
for query in queries:
    answer, scores = query_and_evaluate(query)
    all_answers.append(answer[:100] + "...")
    all_scores.append(scores)
    ave_scores = {key: ave_scores[key] + scores[key] for key in ave_scores}

ave_scores = {key: round(ave_scores[key]/len(queries), 3) for key in ave_scores}
print(all_answers)
print(all_scores)
print(ave_scores)