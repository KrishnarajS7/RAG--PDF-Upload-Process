import os
import base64
import tempfile
from typing import List
from fastapi import APIRouter, File, UploadFile, HTTPException, Body
from fastapi.responses import JSONResponse
import PyPDF2

from pdf_processor import PDFProcessor  # For counting pages


# Initialize the PDF processor with your credentials
pdf_processor = PDFProcessor()

router = APIRouter()


@router.post("/upload-pdf/")
async def upload_pdf(file: UploadFile = File(...)):
    try:
        # Save the uploaded file temporarily
        file_path = f"/tmp/{file.filename}"
        # check page count
        # Save the uploaded file to disk first
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())

        # Check page count
        with open(file_path, "rb") as f:
            pdf_reader = PyPDF2.PdfReader(f)
            page_count = len(pdf_reader.pages)

        if page_count > 100:
            os.remove(file_path)
            return JSONResponse(
            status_code=400,
            content={
            "message": "Please upload a PDF with 100 pages or less",
            "stats": {
                "text_chunks": 0,
                "tables": 0,
                "images":0,
            }
            }
        )
        
       
        # Process the PDF
        pdf_processor.process_and_index_pdf(file_path)
        
        # Clean up the temporary file
        os.remove(file_path)
        
        return JSONResponse(
            status_code=200,
            content={
            "message": "PDF processed successfully",
            "stats": {
                "text_chunks": len(pdf_processor.texts),
                "tables": len(pdf_processor.tables),
                "images": len(pdf_processor.images)
            }
            }
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))