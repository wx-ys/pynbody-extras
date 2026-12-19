"""Keep scientific dimensions at 64 bits and retain the SQLite table declarations."""

from sqlalchemy import BigInteger, Integer, String, Text

# SQLite INTEGER already holds signed 64-bit values. PostgreSQL INTEGER does not.
INT64 = BigInteger().with_variant(Integer(), "sqlite")
# Textual keys include full typed identities and may exceed 1024 characters.
IDENTITY_TEXT = String(1024).with_variant(Text(), "postgresql")
