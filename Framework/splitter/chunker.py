from dotenv import load_dotenv
import os


"""load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")"""
class GenerateChunks:
    MAX_TOKENS = 9
    def __init__(self, model:str,text:dict):
        self.model = model
        self.text = text
    def get_chunks(self,chunk_size:int,chunk_overlap=0)->list:
        """
        :param chunk_size:
        :param chunk_overlap:
        :return: list of string chunks
        """
        chunks = []
        if self.model.startswith('gemini'):
            if self.text['text']:
                words = self.text['text'].split()

                start_index = 0
                if chunk_size <= chunk_overlap:
                    raise ValueError("Chunk_size must be greater than chunk_overlap")
                while start_index < len(words):
                    end_index = start_index + chunk_size
                    chunk = {'chunk':' '.join(words[start_index:end_index]),'metadata':self.text['metadata']}
                    chunks.append(chunk)
                    start_index += (chunk_size - chunk_overlap)

            elif self.text['columns']:
                data =  self.text['text'].split(' | ')
                start_index = 0
                while start_index < len(data):
                    end_index = start_index + chunk_size
                    chunk = {'columns':self.text['columns'],'chunk':' | '.join(data[start_index:end_index]),'metadata':self.text['metadata']}
                    chunks.append(chunk)
                    start_index += chunk_size - chunk_overlap

        else:
            return []
        return chunks



"""if __name__ == '__main__':
    Doc = DocumentLoader(filepath_or_buffer='C:/bot/nba.csv')
    texts =  Doc.extract_text_from_document()
    instance = GenerateChunks(model='gemini-2.5-flash',text=texts)
    splits=instance.get_chunks(chunk_size=200, chunk_overlap=20)
    embed = GeminiEmbedder(embedding_model='gemini-embedding-001',chunks=splits,vector_size=768)

    print(embed.get_embeddings())"""
