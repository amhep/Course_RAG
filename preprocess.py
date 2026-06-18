from docx import Document
from pptx import Presentation
from pathlib import Path
from pinecone import Pinecone, ServerlessSpec
from project3_embed import embed

content = []
directory = Path("Course_Content")

for file in directory.rglob("*"):
    if file.suffix == ".docx":
        doc = Document(file)
        paragraphs = [p.text for p in doc.paragraphs]
        metadata = {
            "text": "\n".join(paragraphs),
            "source": file.name,
        }
        content.append(metadata)

    if file.suffix == ".pptx":
        ppt = Presentation(file)
        for slide in ppt.slides:
            text_sections = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    paragraphs = [p.text for p in shape.text_frame.paragraphs]
                    text_sections.append("\n".join(paragraphs))
            slide_content = "\n".join(text_sections)
            if len(slide_content) > 80: # filter out slides with less than 80 chars (noise)
                metadata = {
                    "text": slide_content,
                    "source": file.name,
                }
                content.append(metadata)

print("number of chunks:", len(content))

pc = Pinecone(api_key="KEY HERE")

if "cse108" not in [index.name for index in pc.list_indexes()]:
    print("Creating index")
    pc.create_index(
        name="cse108",
        dimension=1536,  # text-embedding-3-small outputs 1536 dimensions
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

index = pc.Index("cse108")

upsert_data = []
for i, chunk in enumerate(content):
    embedding = embed(chunk["text"])
    upsert_data.append({
        "id": str(i),
        "values": embedding,
        "metadata": {
            "text": chunk["text"],
            "source": chunk["source"]
        }
    })

for i in range(0, len(upsert_data), 100):
    batch = upsert_data[i:i+100]
    index.upsert(vectors=batch)