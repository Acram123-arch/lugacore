"""import os
from dotenv import load_dotenv
from twilio.rest import Client


load_dotenv()

account_sid = os.getenv("TWILIO_ACCOUNT_SID")
auth_token = os.getenv("TWILIO_AUTH_TOKEN")
twilio_number = os.getenv("TWILIO_NUMBER")

client = Client(account_sid,auth_token)

def send_whatsapp_message(to: str, message: str):
    return client.messages.create(
        from_="whatsapp:+14155238886",
        body=message,
        to=f"whatsapp:{to}"
    )

"""