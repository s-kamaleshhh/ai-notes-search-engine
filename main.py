
from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel

from src.pdf_loader import load_pdf
from src.text_splitter import split_text
from src.vector_store import create_vector_store, search_similar_chunks
from src.llm import generate_answer


app = FastAPI(
    title="AI Notes Search Engine",
    description="RAG-based PDF Question Answering API",
    version="1.0.0"
)

DOCUMENTS_DIR = Path("documents")
DOCUMENTS_DIR.mkdir(exist_ok=True)

vector_index = None


class QuestionRequest(BaseModel):
    question: str


@app.get("/")
def home():
    return {
        "message": "AI Notes Search Engine API is running"
    }


@app.post("/upload")
async def upload_pdfs(files: list[UploadFile] = File(...)):

    global vector_index

    if not files:
        raise HTTPException(
            status_code=400,
            detail="Please upload at least one PDF"
        )

    uploaded_documents = []
    total_pages = 0
    total_chunks = 0

    for file in files:

        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=400,
                detail="Only PDF files are allowed"
            )

        original_filename = Path(file.filename).name

        unique_filename = f"{uuid4().hex}_{original_filename}"
        file_path = DOCUMENTS_DIR / unique_filename

        content = await file.read()

        if not content:
            raise HTTPException(
                status_code=400,
                detail=f"{original_filename} is empty"
            )

        file_path.write_bytes(content)

        try:
            pages = load_pdf(str(file_path))

            if not pages:
                raise HTTPException(
                    status_code=400,
                    detail=f"No readable text found in {original_filename}"
                )

            chunks = split_text(pages)

            if not chunks:
                raise HTTPException(
                    status_code=400,
                    detail=f"No text chunks created for {original_filename}"
                )

            vector_index = create_vector_store(
                chunks,
                original_filename
            )

            uploaded_documents.append({
                "filename": original_filename,
                "pages": len(pages),
                "chunks": len(chunks)
            })

            total_pages += len(pages)
            total_chunks += len(chunks)

        except HTTPException:
            raise

        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to process {original_filename}: {str(e)}"
            )

    return {
        "message": "PDFs uploaded and processed successfully",
        "documents": uploaded_documents,
        "total_files": len(uploaded_documents),
        "total_pages": total_pages,
        "total_chunks": total_chunks
    }


@app.post("/ask")
def ask_question(request: QuestionRequest):

    if vector_index is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload PDF files first"
        )

    if not request.question.strip():
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        relevant_chunks = search_similar_chunks(
            request.question,
            vector_index
        )

        if not relevant_chunks:
            raise HTTPException(
                status_code=404,
                detail="No relevant information found"
            )

        context = "\n\n".join(
            chunk["text"] for chunk in relevant_chunks
        )

        answer = generate_answer(
            request.question,
            context
        )

        sources = [
            {
                "filename": chunk.get(
                    "source_file",
                    "Previously uploaded PDF"
                ),
                "page": chunk["page"]
            }
            for chunk in relevant_chunks
        ]

        return {
            "question": request.question,
            "answer": answer,
            "sources": sources
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

