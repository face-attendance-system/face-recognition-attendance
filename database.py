import os
from pathlib import Path
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy import event
from sqlalchemy.orm import declarative_base
from dotenv import load_dotenv
from pgvector.asyncpg import register_vector

load_dotenv(Path(__file__).resolve().with_name(".env"))
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL must be set before starting the application.")
if not DATABASE_URL.startswith("postgresql+asyncpg://"):
    raise RuntimeError("DATABASE_URL must use the postgresql+asyncpg:// scheme.")

# Create the asynchronous engine
engine = create_async_engine(
    DATABASE_URL,
    echo=os.getenv("SQL_ECHO", "false").lower() == "true",
)

@event.listens_for(engine.sync_engine, "connect")
def register_pgvector(dbapi_connection, _connection_record):
    dbapi_connection.run_async(register_vector)

# Create the asynchronous session factory
SessionLocal = async_sessionmaker(
    bind=engine,
    expire_on_commit=False
)

Base = declarative_base()

# Asynchronous dependency for FastAPI
async def get_db():
    async with SessionLocal() as db:
        yield db