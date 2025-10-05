from dotenv import load_dotenv
import os
from ragify.loaders.docload import DocumentLoader
from ragify.splitter.chunker import GenerateChunks
from ragify.embedings.embedding import GeminiEmbedder
from ragify.store.retriever import Retriever
from ragify.chat.prompt import AskGemini

load_dotenv()

GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
QDRANT_URL = os.getenv('QDRANT_URL')
QDRANT_API_KEY = os.getenv('QDRANT_API_KEY')

if __name__ ==  '__main__':
    print("YOU ARE WELCOME", "Ask anything", sep="\n")

    #doc = DocumentLoader(filepath_or_buffer='C:/bot/Framework/tests/fixtures/sample.docx')


    #texts = doc.extract_text_from_document()

    #instance = GenerateChunks(model='gemini-2.5-flash', text=texts)

    #splits = instance.get_chunks(chunk_size=200, chunk_overlap=20)

    embed = GeminiEmbedder(embedding_model='gemini-embedding-001', vector_size=768,
                             gemini_api_key=GEMINI_API_KEY)

    #embedding = embed.get_embeddings(chunks=splits,batch_size=5)

    store = Retriever(url=QDRANT_URL,api_key=QDRANT_API_KEY,collection_name='test_collection')
    #store.upsert_vectors(vectors=embedding,chunks=splits, batch_size=5)

    chat = AskGemini(model='gemini-2.5-flash')
    #print('querying db...')
    #result = store.search(query_vector=embedding[0],limit=5)

    #context = '\n'.join(hit.payload['text'] for hit in result)
    while True:
        user_input = input("You:\t")
        print('\n')
        if user_input.lower() in ["bye","goodbye"]:
            print('Have A nice day!!!!')
            break
        points = embed.get_query_vector(question=user_input)

        result = store.search(query_vector=points,limit=20)

        context = '\n'.join(hit.payload['text'] for hit in result)

        answer = chat.generate_answer(context=context,question=user_input)
        print(f"{'='*50}\tBot\t{'='*50}",answer,sep='\n')
