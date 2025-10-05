from google import genai
from dotenv import load_dotenv
from ragify.logger import logger
import os

load_dotenv()
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')


class AskGemini:
    def __init__(self, model: str = 'gemini-2.5-flash'):
        try:
            self.client = genai.Client(api_key=GEMINI_API_KEY)
            self.chat = self.client.chats.create(model=model)
            logger.info('AskGemini initialized')
        except Exception as error:
            logger.error(f'{str(error)} - Connection failed',exc_info=True)

    def generate_answer(self, context: str, question: str) -> str:
        answer = ''
        prompt = (f"Generate answers using. "
                  f"The following context to answer:\n\n {context} \n\nQuestion:{question}")
        logger.info(f'Generating response for query - {question}')
        try:
            response = self.chat.send_message(message=prompt)
            answer += response.text.strip()
        except Exception as error:
            logger.error(f'{str(error)} - Message sending failed')
        return answer


