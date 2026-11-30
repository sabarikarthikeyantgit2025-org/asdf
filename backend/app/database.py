from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import Boolean, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


BACKEND_DIR = Path(__file__).resolve().parents[2]
DATABASE_DIR = BACKEND_DIR / "data"
DATABASE_DIR.mkdir(parents=True, exist_ok=True)

DATABASE_PATH = DATABASE_DIR / "neuroshield.db"
DATABASE_URL = f"sqlite:///{DATABASE_PATH.as_posix()}"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
)


class Base(DeclarativeBase):
    pass


class PredictionRecord(Base):
    __tablename__ = "prediction_history"

    id: Mapped[int] = mapped_column(
        Integer,
        primary_key=True,
        index=True,
    )

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )

    predicted_class_index: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
    )

    predicted_class: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    confidence: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    anomaly_score: Mapped[float] = mapped_column(
        Float,
        nullable=False,
    )

    risk_level: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    anomaly_level: Mapped[str] = mapped_column(
        String(20),
        nullable=False,
    )

    classification_malicious: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
    )

    risk_reason: Mapped[str] = mapped_column(
        String(500),
        nullable=False,
    )


def initialize_database() -> None:
    Base.metadata.create_all(bind=engine)


if __name__ == "__main__":
    initialize_database()

    print("=" * 70)
    print("NEUROSHIELD DATABASE INITIALIZATION")
    print("=" * 70)
    print("Database:", DATABASE_PATH)
    print("Table: prediction_history")
    print("Database initialized: PASS")
    print("=" * 70)
    print("NO TRAINING PERFORMED")
    print("NO CHECKPOINT MODIFIED")
    print("NO MODEL DATA MODIFIED")
    print("=" * 70)
