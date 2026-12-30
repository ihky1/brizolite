"""Single-path Qwen3 inference, no teacher or routing."""
from experiments.ray14_predict import Decision as Base
from experiments.ray143_data import OUT


class Decision(Base):
    def __init__(self,path=OUT/'preserved.safetensors',device='cpu'):
        super().__init__(path,device)
