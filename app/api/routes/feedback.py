"""
POST /feedback   Section 16: a 👍 or 👎 on one of YOUR answers (its request_id).

    {"request_id": "a1b2c3d4e5f6", "score": "down", "comment": "that's the 2023 policy"}

Only the user who got the answer may grade it (AUTH=on); anyone else gets the same 404
as for an id that doesn't exist: no hints about other people's answers. Grading again
replaces the first grade.
"""

from fastapi import APIRouter

from app.api.deps import ServicesDep, UserDep
from app.api.errors import ApiError
from app.api.schemas import FeedbackIn, FeedbackOut
from app.api.services import owner_id

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=FeedbackOut)
def feedback(body: FeedbackIn, services: ServicesDep, user: UserDep) -> FeedbackOut:
    """Grade an answer. It is kept for the evals, and sent to LangSmith if tracing there."""
    observer = services.observer
    if observer is None or observer.feedback is None:
        raise ApiError(404, "feedback_off", "This server keeps no feedback.")
    answer = observer.feedback.answer(body.request_id)
    mine = answer is not None and answer.user_id == owner_id(user) and (
        user is None or answer.tenant == user.tenant)
    if not mine:
        raise ApiError(404, "answer_not_found", "No answer of yours has this request_id.")
    sent = observer.graded(answer, 1 if body.score == "up" else 0, body.comment)
    return FeedbackOut(request_id=answer.request_id, score=body.score, langsmith=sent)
