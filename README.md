<h1 align="center">RAGify</h1>

[![License:MIT](https://img.shields.io/badge/license-MIT-green.svg?style=flat-default)](LICENSE)
![Release Status](https://img.shields.io/badge/Release_Status-3--alpha-orange?style=flat-default)
![LLM](https://img.shields.io/badge/LLM-Gemini-8E75B2?style=flat-defaultc&logo=google&logoColor=white)
![VectorDB](https://img.shields.io/badge/VectorDB-Qdrant-4515B3?style=flat-default&logo=qdrant&logoColor=white)

A lightweight Retrieval-Augmented-Generation (RAG) SDK for python.
Quickly build document-powered chatbots and Q&A apps. Designed for local knowledge bases.

<h2>Features</h2>

* Basic text retrieval + LLM generation.
* works with **Qdrant** for vector storage.
* Flexible **metadata** support via kwargs(optional).
* Semantic and recursive chunking and hybrid retrieval
* Easy-to-use API for *upserting documents* and *querying*.
* Designed to **expand to multimodal and agentic workflows** in future versions

## **Project Status**
````
This SDK is currently in early development (naive version).

core modules are functional, but the API design and architecture are evolving.
   
Feedback is welcome
````
## **Quick Start**
### 1. Loading documents

````python
from ragify.loaders import DocumentLoader

doc = DocumentLoader(filepath_or_buffer='/tests/fixtures/sample.docx')
texts = doc.extract_text_from_document()
````
### 2. Generate chunks from text
````python
from ragify.splitter import GenerateChunks
      
chunk = GenerateChunks(model='gemini-2.5-flash', text=texts)
chunks = chunk.get_chunks(chunk_size=200, chunk_overlap=20)
````
### 3. Embedding chunks
````python
from ragify.embedings import GeminiEmbedder

embedder = GeminiEmbedder(embedding_model='gemini-embedding-001', vector_size=768,
                                   gemini_api_key=GEMINI_API_KEY)
embeds = embedder.get_embeddings(chunks=chunks,batch_size=5)
````
### 4. Store embeddings
````python
from ragify.store import Retriever

store = Retriever(url=QDRANT_URL,api_key=QDRANT_API_KEY,collection_name='test_collection')
store.upsert_vectors(vectors=embeds,chunks=chunks, batch_size=5)
````
### 5. Query documents
````python
from ragify import RAGify

rag = RAGify()
rag.load_document('/tests/fixtures/sample.docx')
response = rag.ask(question="What happens to light in water?")
print(response)


# OR YOU CAN USE
from ragify.chat import AskGemini

chat = AskGemini(model='gemini-2.5-flash')
question = 'what happens to light in water'
points = embedder.get_query_vector(question=question)
result = store.search(query_vector=points,limit=20)
context = '\n'.join(hit.payload['text'] for hit in result)
answer = chat.generate_answer(context=context,question=user_input)
````

### **Metadata (Optional)**

You can pass arbitrary kwargs for metadata during upsert/search:
````python
store.upsert_vectors(vectors=embeds, chunks=chunks, batch_size=5, source="Refraction.pdf",subject="physics")
result = store.search(query_vectors=points, limit=20, subject="physics")
````
* Useful for filtering vectors from vector database.

## **Planed Features**

* Re-ranking.
* Knowledge Graph
* Caching layer
* Multimodal support (images,audio, video).
* Agentic pipelines
* Open source community contributions.

## **Contributing**

   This project is currently closed to external contributions.

   Feel free to open an issue for bug reports or feature requests.

