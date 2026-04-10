from fastapi import APIRouter
from src.api.v1.schemas.query_schema import QueryRequest,QueryResponse
from src.api.v1.services.query_service import query_documents 

router = APIRouter()

@router.post("/query")
def query_endpoint(request: QueryRequest):
    docs = query_documents(request.query)

    return docs
