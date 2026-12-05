"""split documents and ingested_documents

Revision ID: adaaf8490deb
Revises: 4a4accffca99
Create Date: 2026-12-05 12:47:30.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'adaaf8490deb'
down_revision: Union[str, Sequence[str], None] = '4a4accffca99'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

pdf_triage_enum = postgresql.ENUM(
    'fast_chunking',
    'pdf_table_only',
    'pdf_image_only',
    'pdf_image_table',
    name='pdf_triage_enum',
    schema='ingestion',
    create_type=False,
)


def upgrade() -> None:
    """Create ingestion.ingested_documents and trim ingestion.documents to user-facing fields."""
    op.create_table(
        'ingested_documents',
        sa.Column('id', sa.UUID(), nullable=False),
        sa.Column('document_id', sa.UUID(), nullable=False),
        sa.Column('collection_name', sa.String(length=255), nullable=False),
        sa.Column('content_hash', sa.String(length=64), nullable=False),
        sa.Column('chunking_strategy', sa.String(length=64), nullable=True),
        sa.Column('pdf_triage', pdf_triage_enum, nullable=True),
        sa.Column('embedding_model', sa.String(length=128), nullable=True),
        sa.Column('chunk_count', sa.Integer(), nullable=True),
        sa.Column('error_message', sa.Text(), nullable=True),
        sa.Column('ingested_at', sa.DateTime(timezone=True), nullable=True),
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
        sa.ForeignKeyConstraint(
            ['document_id'],
            ['ingestion.documents.id'],
            name=op.f('fk_ingested_documents_document_id_documents'),
            ondelete='CASCADE',
        ),
        sa.PrimaryKeyConstraint('id', name=op.f('pk_ingested_documents')),
        schema='ingestion',
    )
    op.create_index(
        op.f('ix_ingestion_ingested_documents_chunking_strategy'),
        'ingested_documents',
        ['chunking_strategy'],
        unique=False,
        schema='ingestion',
    )
    op.create_index(
        op.f('ix_ingestion_ingested_documents_content_hash'),
        'ingested_documents',
        ['content_hash'],
        unique=False,
        schema='ingestion',
    )
    op.create_index(
        op.f('ix_ingestion_ingested_documents_document_id'),
        'ingested_documents',
        ['document_id'],
        unique=False,
        schema='ingestion',
    )

    op.drop_constraint(
        op.f('fk_documents_duplicate_of_id_documents'),
        'documents',
        schema='ingestion',
        type_='foreignkey',
    )
    op.drop_index(
        'ix_documents_active_content_hash',
        table_name='documents',
        schema='ingestion',
        postgresql_where=sa.text('is_active = true'),
    )
    op.drop_index('ix_documents_collection_status', table_name='documents', schema='ingestion')
    op.drop_index(op.f('ix_ingestion_documents_chunking_strategy'), table_name='documents', schema='ingestion')
    op.drop_index(op.f('ix_ingestion_documents_content_hash'), table_name='documents', schema='ingestion')
    op.drop_index(op.f('ix_ingestion_documents_duplicate_of_id'), table_name='documents', schema='ingestion')

    op.drop_column('documents', 'ingested_at', schema='ingestion')
    op.drop_column('documents', 'duplicate_of_id', schema='ingestion')
    op.drop_column('documents', 'is_active', schema='ingestion')
    op.drop_column('documents', 'version', schema='ingestion')
    op.drop_column('documents', 'error_message', schema='ingestion')
    op.drop_column('documents', 'chunk_count', schema='ingestion')
    op.drop_column('documents', 'embedding_model', schema='ingestion')
    op.drop_column('documents', 'pdf_triage', schema='ingestion')
    op.drop_column('documents', 'chunking_strategy', schema='ingestion')
    op.drop_column('documents', 'content_hash', schema='ingestion')
    op.drop_column('documents', 'collection_name', schema='ingestion')


def downgrade() -> None:
    """Restore original single-table ingestion.documents layout."""
    op.add_column('documents', sa.Column('collection_name', sa.String(length=255), nullable=False), schema='ingestion')
    op.add_column('documents', sa.Column('content_hash', sa.String(length=64), nullable=False), schema='ingestion')
    op.add_column('documents', sa.Column('chunking_strategy', sa.String(length=64), nullable=True), schema='ingestion')
    op.add_column('documents', sa.Column('pdf_triage', pdf_triage_enum, nullable=True), schema='ingestion')
    op.add_column('documents', sa.Column('embedding_model', sa.String(length=128), nullable=True), schema='ingestion')
    op.add_column(
        'documents',
        sa.Column('chunk_count', sa.Integer(), server_default=sa.text('0'), nullable=False),
        schema='ingestion',
    )
    op.add_column('documents', sa.Column('error_message', sa.Text(), nullable=True), schema='ingestion')
    op.add_column(
        'documents',
        sa.Column('version', sa.Integer(), server_default=sa.text('1'), nullable=False),
        schema='ingestion',
    )
    op.add_column(
        'documents',
        sa.Column('is_active', sa.Boolean(), server_default=sa.text('true'), nullable=False),
        schema='ingestion',
    )
    op.add_column('documents', sa.Column('duplicate_of_id', sa.UUID(), nullable=True), schema='ingestion')
    op.add_column('documents', sa.Column('ingested_at', sa.DateTime(timezone=True), nullable=True), schema='ingestion')

    op.create_foreign_key(
        op.f('fk_documents_duplicate_of_id_documents'),
        'documents',
        'documents',
        ['duplicate_of_id'],
        ['id'],
        source_schema='ingestion',
        referent_schema='ingestion',
        ondelete='SET NULL',
    )
    op.create_index(op.f('ix_ingestion_documents_duplicate_of_id'), 'documents', ['duplicate_of_id'], unique=False, schema='ingestion')
    op.create_index(op.f('ix_ingestion_documents_content_hash'), 'documents', ['content_hash'], unique=False, schema='ingestion')
    op.create_index(op.f('ix_ingestion_documents_chunking_strategy'), 'documents', ['chunking_strategy'], unique=False, schema='ingestion')
    op.create_index('ix_documents_collection_status', 'documents', ['collection_name', 'status'], unique=False, schema='ingestion')
    op.create_index(
        'ix_documents_active_content_hash',
        'documents',
        ['content_hash'],
        unique=False,
        schema='ingestion',
        postgresql_where=sa.text('is_active = true'),
    )

    op.drop_index(op.f('ix_ingestion_ingested_documents_document_id'), table_name='ingested_documents', schema='ingestion')
    op.drop_index(op.f('ix_ingestion_ingested_documents_content_hash'), table_name='ingested_documents', schema='ingestion')
    op.drop_index(op.f('ix_ingestion_ingested_documents_chunking_strategy'), table_name='ingested_documents', schema='ingestion')
    op.drop_table('ingested_documents', schema='ingestion')
