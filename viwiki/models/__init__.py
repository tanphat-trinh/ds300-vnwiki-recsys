"""Map model names in experiment plans to their classes."""

from ..api import Recommender
from .bpr_mf import BPRMF
from .contentknn import ContentKNN
from .itemknn import ItemKNN
from .lightgcn import LightGCN
from .linear_svm import LinearSVM

MODELS: dict[str, type[Recommender]] = {
    "ItemKNN": ItemKNN,
    "ContentKNN": ContentKNN,
    "BPR-MF": BPRMF,
    "LinearSVM": LinearSVM,
    "LightGCN": LightGCN,
}
