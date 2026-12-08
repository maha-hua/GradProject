"""
Search inside ONE document: which sentences does the model get to read?

  chunks.py      how a document is cut, how text is shown to the model as "[S12] sentence"
  keyword.py     keyword search (BM25)
  fusion.py      merging two rankings into one (reciprocal rank fusion)
  models.py      loads the search models once and keeps the embeddings
  retriever.py   the pipeline: candidates -> re-ranking -> neighbours -> passages
  legacy_v10.py  frozen copy of the v1.0 retriever (only used to prove that the default settings
                 give exactly the v1.0 passages)

Every setting lives in configs/base.yaml under `retrieval:`. To try a new search method,
add it to retriever.py behind one setting; nothing else changes.
"""
from .chunks import (chunk_uids, is_heading, make_chunks, merge_chunks, new_chunks_only, passages_from_uids,
                     render_chunks, render_document, render_units)
from .retriever import Retriever

__all__ = ["Retriever", "make_chunks", "render_chunks", "render_units", "render_document", "chunk_uids",
           "merge_chunks", "new_chunks_only", "passages_from_uids", "is_heading"]
