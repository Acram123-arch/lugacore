import pytest
from pytest_mock import MockFixture
from lugacore.embedings.embedding import GeminiEmbedder
from lugacore.loaders.docload import DocumentLoader
from lugacore.splitter.chunker import GenerateChunks
from lugacore.store.retriever import Retriever
from lugacore.chat.prompt import AskGemini
@pytest.fixture
def sample_doc_path():
    return 'C:/bot/Framework/tests/fixtures/sample.docx'


"""@pytest.fixture
def mock_embedder(mocker: MockFixture):
    embedder = GeminiEmbedder(embedding_model='fake_model', gemini_api_key='fake_api_key')
    mocker.patch.object(
        target=embedder,
        attribute='get_embeddings',
        return_value = [[0.0396], [0.0515], [0.0205], [0.0845], [0.0562], [0.0842], 
                        [0.0115], [0.0141], [0.0165], [0.0325], [0.0825], [0.022], 
                        [0.0505], [0.082], [0.0425], [0.0275], [0.0103], [0.0793], 
                        [0.0719], [0.01], [0.0357], [0.0715], [0.0128], [0.08], 
                        [0.028], [0.014], [0.086], [0.044], [0.037], [0.0765], 
                        [0.091], [0.0265], [0.048], [0.057], [0.023]]
)
    return embedder


@pytest.fixture
def mock_retriever(mocker:MockFixture):
    retriever = Retriever(
        url='fake_url',api_key='fake_api_key',collection_name='test'
    )
    mocker.patch.object(retriever,'search', return_value=['first chunk',
                                                          'second chunk',
                                                          'third chunk',
                                                          'forth chunk',
                                                          'fifth chunk'])
    return retriever


@pytest.fixture
def mock_chat(mocker:MockFixture):
    chat = AskGemini()
    mocker.patch.object(chat, 'generate_answer',return_value='This is a mock response')
    return chat

"""
def test_rag_pipeline(sample_doc_path):
    #load document
    loader = DocumentLoader(filepath_or_buffer=sample_doc_path)
    docs = loader.extract_text_from_document()
    assert isinstance(docs, dict)
    assert len(docs) > 0

    # chunk document
    chunker = GenerateChunks(
        model='gemini-2.5-flash',
        text=docs
    )
    chunks = chunker.get_chunks(chunk_size=50)
    assert isinstance(chunks,list)
    assert all(isinstance(chunk, dict) for chunk in chunks)
    assert len(chunks) >= 1
"""
    # embed chunks
    vectors =mock_embedder.get_embeddings(chunks)
    assert isinstance(vectors,list)
    assert all(isinstance(v,list) for v in vectors)
    assert all(all(isinstance(i,float) for i in v) for v in vectors)
    
    # store and retrieve mocked
    #retrieved = mock_retriever.search(vectors)"""

