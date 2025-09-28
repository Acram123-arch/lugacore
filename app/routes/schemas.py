"""from pydantic import BaseModel


class Prompt(BaseModel):
    question:str

class Answer(BaseModel):
    answer:str


class SearchResult(BaseModel):
    id:str
    version:int
    score:float
    payload:dict

class SearchResults(BaseModel):
    results:list[SearchResult]"""