"""from fastapi import APIRouter, HTTPException,status, Request, UploadFile,Form
from fastapi.responses import Response
from ..services.gemini_service import ask_gemini, GeminiService
from . import schemas
from ..services.twilio_service import send_whatsapp_message
from ..services.docx_service import extract_text_from_document, chunk_text
from  ..services.qdrant_service import QdrantService
from typing import Optional



router = APIRouter()

gemini = GeminiService()
qdrant = QdrantService()

@router.post("/ask", response_model=schemas.Answer)
async def ask_tutor(prompt:schemas.Prompt):
    try:
        answer = await ask_gemini(prompt=prompt)
        return schemas.Answer(answer=answer)
    except Exception as e:
        raise HTTPException(status_code= status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))

async def process_and_send(user_number,user_message):
    try:
        response_text = await ask_gemini(user_message)
        await send_whatsapp_message(to=user_number,message=response_text)
    except Exception as e:
        print(f"Error: sending gemini answer: {e}")

@router.post("/webhook")
async def whatsapp_webhook(request: Request):
    try:
        form = await request.form()
        user_msg =  schemas.Prompt(question=form.get("Body"))
        user_number = form.get("From").replace("whatsapp:","")
        response_text = await ask_gemini(user_msg)
        send_whatsapp_message(to=user_number, message=response_text)
        #asyncio.create_task(process_and_send(user_number,user_msg))
        return None
    except Exception as e:
        print(e)

@router.post('/upload')
async def upload_document(
        file:UploadFile,
        topic:str  =  Form(...),
        subject:str = Form(...),
        class_name:str = Form(...)
):
    try:
        text = extract_text_from_document(file=file.file)
        chunks = chunk_text(text)
        vectors = gemini.embed_chunks(chunks=chunks)
        qdrant.upsert_vectors(vectors=vectors,chunks=chunks,topic=topic,subject=subject,class_name=class_name)
        return {"status":"uploaded","chunks":len(chunks)}
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))


@router.post("/query")
async def query_document(
        question:str=Form(...),
        topic:Optional[str] = Form(None),
        subject:Optional[str] = Form(None),
        class_name:Optional[str] =  Form(None)
):
    try:
        q_emb = gemini.embed_chunks([question])[0]
        results = qdrant.search(q_emb, topic=topic,subject=subject,class_name=class_name)
        context = "\n".join(hit.payload['text'] for hit in results)
        answer = gemini.generate_answer(context=context, question=question)
        return schemas.Answer(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(e))"""