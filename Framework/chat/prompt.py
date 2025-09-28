from google import genai
from dotenv import load_dotenv

import os


load_dotenv()
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')

class AskGemini:
    def __init__(self, model:str = 'gemini-2.5-flash'):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.chat = self.client.chats.create(model=model)

    def generate_answer(self,context:str,question:str):
        prompt =  (f"Generate answers using. "
                   f"The following context to answer:\n\n {context} \n\nQuestion:{question}")
        response = self.chat.send_message(message=prompt)
        return response.text.strip()
