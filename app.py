
from fastapi import FastAPI
import uvicorn

from backend.api import router
from backend.middleware import setup_middleware

# Create FastAPI app
app = FastAPI(title="PDF Upload", 
              description="API for uploading PDf's")

# Setup middleware
setup_middleware(app)

# Include API routes
app.include_router(router)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
