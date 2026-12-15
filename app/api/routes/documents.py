"""
POST /documents        upload files; ingestion runs in the background → 202 + a job
GET  /jobs/{job_id}    poll the job: queued → running → done (or failed)
GET  /documents        what's in the knowledge base
DELETE /documents      empty the knowledge base (Section 7: the UI's "Clear" button)
GET  /images/{name}    a picture taken from a document (Section 10), shown next to its answer

Ingesting can take minutes (many pages, CONTEXTUAL_CHUNKS=llm). A request that long
hits client and proxy timeouts, so the upload answers at once with 202 Accepted and a
job id, and the client polls. Chat streams (seconds, one answer); upload polls
(minutes, a status). Pick the pattern from how long the work takes.
"""

from typing import Annotated

from fastapi import APIRouter, BackgroundTasks, File, Response, UploadFile
from fastapi.responses import FileResponse

from app.api.deps import DocumentServiceDep
from app.api.schemas import DocumentList, ErrorResponse, Job

router = APIRouter(tags=["documents"])


@router.post("/documents", response_model=Job, status_code=202,
             responses={413: {"model": ErrorResponse}, 415: {"model": ErrorResponse}})
def upload_documents(
    files: Annotated[list[UploadFile], File(description="One or more documents")],
    background: BackgroundTasks,
    service: DocumentServiceDep,
) -> Job:
    """Store the files, then ingest them after answering. Poll GET /jobs/{id} for progress."""
    # Check EVERY file before saving any: one bad file rejects the whole upload,
    # so the client never has to guess which files were taken.
    uploads = []
    for file in files:
        content = file.file.read(service.max_bytes + 1)  # never read more than the limit
        uploads.append((service.check(file.filename, len(content)), content))
    paths = [service.save(name, content) for name, content in uploads]
    job = service.create_job([name for name, _ in uploads])
    background.add_task(service.run_job, job.id, paths)  # runs after the response is sent
    return job


@router.get("/jobs/{job_id}", response_model=Job, responses={404: {"model": ErrorResponse}})
def get_job(job_id: str, service: DocumentServiceDep) -> Job:
    """The status of an ingestion job, and the chunks stored per file."""
    return service.get_job(job_id)


@router.get("/documents", response_model=DocumentList)
def list_documents(service: DocumentServiceDep) -> DocumentList:
    """Every file in the vector store, with its number of chunks."""
    return service.list_documents()


@router.delete("/documents", status_code=204)
def clear_documents(service: DocumentServiceDep) -> Response:
    """Delete every chunk from the vector store. 204: done, nothing to send back."""
    service.clear()
    return Response(status_code=204)


@router.get("/images/{name}", response_class=FileResponse,
            responses={404: {"model": ErrorResponse}})
def get_image(name: str, service: DocumentServiceDep) -> FileResponse:
    """Section 10: an image a source points to (SourceOut.image), as a PNG."""
    return FileResponse(service.image_path(name), media_type="image/png")
