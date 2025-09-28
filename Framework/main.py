from dotenv import load_dotenv
import os
from Framework.loaders.docload import DocumentLoader
from Framework.splitter.chunker import GenerateChunks
from Framework.embedings.embedding import GeminiEmbedder
from Framework.store.retriever import Retriever
from Framework.chat.prompt import AskGemini

load_dotenv()

GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')


if __name__ ==  '__main__':
    print("YOU ARE WELCOME", "Ask anything", sep="\n")

    doc = DocumentLoader(filepath_or_buffer='C:/bot/nba.csv')
    print('Document loaded')
    texts = doc.extract_text_from_document()
    print('text extracted from document')
    instance = GenerateChunks(model='models/gemini-2.5-flash', text=texts)
    print('chunking...')
    splits = instance.get_chunks(chunk_size=200, chunk_overlap=20)
    print('chunks created')
    print('embedding...')
    embed = GeminiEmbedder(embedding_model='models/gemini-embedding-001', vector_size=768,
                             gemini_api_key=GEMINI_API_KEY)

    embedding = embed.get_embeddings(chunks=splits)
    print('embeddings generated')
    print('storing vectors...')
    store = Retriever()
    store.upsert_vectors(vectors=embedding,chunks=splits)
    print('vectors uploaded')
    chat = AskGemini(model='models/gemini-2.5-flash')
    #print('querying db...')
    #result = store.search(query_vector=embedding[0],limit=5)
    #print(result)

    #context = '\n'.join(hit.payload['text'] for hit in result)
    while True:
        user_input = input("You:\t")
        print('\n')
        if user_input.lower() in ["bye","goodbye"]:
            print('Have A nice day!!!!')
            break
        points = embed.get_query_vector(question=user_input)

        result = store.search(query_vector=points)

        context = '\n'.join(hit.payload['text'] for hit in result)

        answer = chat.generate_answer(context=context,question=user_input)
        print(f"{'='*50}\tBot\t{'='*50}",answer,sep='\n')
