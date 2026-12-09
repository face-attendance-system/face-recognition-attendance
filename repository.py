from typing import Optional, Sequence

from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from models import Student, StudentEmbedding


async def _insert_embeddings(
    db: AsyncSession,
    student_id: int,
    embeddings: Sequence[Sequence[float]],
    augmented: Optional[Sequence[bool]],
) -> None:
    if augmented is None:
        augmented = [False] * len(embeddings)
    await db.execute(
        insert(StudentEmbedding),
        [
            {"student_id": student_id, "embedding": embedding, "is_augmented": is_augmented}
            for embedding, is_augmented in zip(embeddings, augmented, strict=True)
        ],
    )


class StudentRepository:
    @staticmethod
    async def create_student(
        db: AsyncSession,
        name: str,
        enrollment_number: str,
        embeddings: Sequence[Sequence[float]],
        augmented: Optional[Sequence[bool]] = None,
    ) -> Student:
        """Insert a student and all of their embeddings in one transaction."""
        student = Student(name=name, enrollment_number=enrollment_number)
        db.add(student)
        await db.flush()  # assigns student.id; raises IntegrityError for a duplicate enrollment
        await _insert_embeddings(db, student.id, embeddings, augmented)
        await db.commit()
        return student

    @staticmethod
    async def replace_embeddings(
        db: AsyncSession,
        enrollment_number: str,
        embeddings: Sequence[Sequence[float]],
        augmented: Optional[Sequence[bool]] = None,
    ) -> Optional[tuple[Student, int]]:
        """Swap a student's embeddings for new ones in one transaction.

        The student row and attendance records are untouched. Returns the student and the
        number of embeddings removed, or None if no student has this enrollment number.
        """
        # Lock the student row so concurrent re-enrolments (or a delete) cannot interleave.
        student = (await db.execute(
            select(Student).where(Student.enrollment_number == enrollment_number).with_for_update()
        )).scalar_one_or_none()
        if student is None:
            await db.rollback()
            return None
        removed = (await db.execute(
            delete(StudentEmbedding).where(StudentEmbedding.student_id == student.id)
        )).rowcount
        await _insert_embeddings(db, student.id, embeddings, augmented)
        await db.commit()
        return student, removed
