"""from fastapi import FastAPI
from app.routes import tutor


app = FastAPI(title="CBC AI Tutor")

app.include_router(tutor.router, prefix="/api/tutor", tags=["Tutor"])

"""