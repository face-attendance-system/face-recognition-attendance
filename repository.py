from sqlalchemy.ext.asyncio import AsyncSession
from models import Student, StudentEmbedding

class StudentRepository:
    @staticmethod
    async def create_student(
        db: AsyncSession,
        name: str,
        enrollment_number: str,
        embeddings: list[list[float]],
    ) -> Student:
        student = Student(name=name, enrollment_number=enrollment_number)
        db.add(student)
        await db.flush()
        db.add_all([
            StudentEmbedding(student_id=student.id, embedding=embedding)
            for embedding in embeddings
        ])
        await db.commit()
        await db.refresh(student)
        return student