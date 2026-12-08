"""
One interface for every dataset. Experiments only use these methods, so the
same experiment code runs on the medical and the legal data unchanged.
"""
import os


class DatasetLoader:
    name = "base"

    def tasks(self, split, limit_docs=None, item_ids=None):
        """All (document x item) tasks of a split, in a fixed order."""
        raise NotImplementedError

    def gold_answer(self, task):
        """Expert answer: int (choice) or sorted list[int] (multilabel). Used by evaluate.py only."""
        raise NotImplementedError

    def documents(self, split):
        """All documents of a split (used by the retrieval check)."""
        raise NotImplementedError

    def cluster_of(self, doc_id):
        """The independent unit this document belongs to — what a confidence interval may resample.

        A dataset whose documents are independent of one another returns the document itself, which is
        the default. A dataset that ships several documents of the same underlying subject overrides this
        and returns that subject, so the interval does not treat one subject as several (see
        evaluation/paired.draws)."""
        return doc_id


def load_dataset(cfg, shared_root):
    """cfg = merged config (base + dataset yaml). shared_root = GradProject-shared folder."""
    data_dir = os.path.join(shared_root, cfg["data_dir"])
    if cfg["dataset"] == "medical":
        from .elm import ELMLoader
        return ELMLoader(data_dir, cfg["files"])
    if cfg["dataset"] == "legal":
        from .contractnli import ContractNLILoader
        return ContractNLILoader(data_dir, cfg["files"])
    raise ValueError(cfg["dataset"])
