import os
from pathlib import Path
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.orm import declarative_base
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().with_name(".env"))
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL must be set before starting the application.")
if not DATABASE_URL.startswith("postgresql+asyncpg://"):
    raise RuntimeError("DATABASE_URL must use the postgresql+asyncpg:// scheme.")

engine = create_async_engine(
    DATABASE_URL,
    echo=os.getenv("SQL_ECHO", "false").lower() == "true",
    pool_pre_ping=True,  # replace connections dropped by a database restart instead of failing a request
)

# Vectors travel as pgvector text ("[0.1,0.2,...]"), converted by the pgvector SQLAlchemy type.
# Do not also register pgvector's binary asyncpg codec: that codec cannot encode the text the
# SQLAlchemy type produces, so every query with a vector parameter would fail.

SessionLocal = async_sessionmaker(bind=engine, expire_on_commit=False)

Base = declarative_base()

async def get_db():
    async with SessionLocal() as db:
        yield db