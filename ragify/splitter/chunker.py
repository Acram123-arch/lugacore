from ragify.logger import logger
import re
class GenerateChunks:
    MAX_TOKENS = 9
    def __init__(self,text:dict):
        self.text = text
        logger.info("Chunker initialised")
    def get_chunks(self,chunk_size:int,chunk_overlap=0)->list:
        """
        Generate chunks from input text.
        Args:
            chunk_size: Number of tokens each chunk should contain.
            chunk_overlap: Estimate number of tokens that are cut from the sentence.
        Returns:
            List of chunks
        """
        chunks = []
        if self.text.get('text'):
            words = self.text['text'].split()

            start_index = 0
            if chunk_size <= chunk_overlap:
                raise ValueError("Chunk_size must be greater than chunk_overlap")
            while start_index < len(words):
                end_index = start_index + chunk_size
                chunk = {'chunk':' '.join(words[start_index:end_index]),'metadata':self.text['metadata']}
                chunks.append(chunk)
                start_index += (chunk_size - chunk_overlap)
        else:

            return []
        logger.info(f'Generated {len(chunks)} chunks from text')
        return chunks

    def recursive_splitter(self, max_tokens: int = 1000, level=0,chunk:str='')->list:
        """
        Recursively split chunks based on maximum token size.
        Args:
            max_tokens: Maximum tokens for each chunk. Defaults to 1000.
            level: level of recursion. Defaults to 0.
            chunk: text from the input data
        Returns:
            List of chunks.
        """
        splits = []
        texts = self.text.get('text') if not chunk else chunk
        separators = [r'(?<=[.!?])+', r'\s+']

        if len(texts) // 4 <= max_tokens:
            splits.append(texts)
            return splits
        separator = separators[min(level, len(separators) - 1)]
        chunks = re.split(separator, texts)


        if any(len(chunk) // 4 >= max_tokens for chunk in chunks):
            new_chunks = []
            for chunk in chunks:
                if len(chunk) // 4 > max_tokens:
                    new_chunks.extend(self.recursive_splitter(max_tokens=max_tokens, level=level + 1,chunk=chunk))
                else:
                    new_chunks.append(chunk)
            return new_chunks
        else:
            return chunks


