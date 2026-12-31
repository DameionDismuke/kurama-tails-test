from fastapi import APIRouter


router = APIRouter(
    tags=["System"]
)


@router.get("/health")
def health_check() -> dict:

    return {
        "service": "KURAMA",
        "status": "healthy"
    }
