"""Research inference with full candidate visibility."""
from experiments.ray14_predict import Decision as Base
from experiments.ray141_data import OUT, with_choices


class Decision(Base):
    def __init__(self,path=OUT/'combined.safetensors',device='cpu'):
        super().__init__(path,device)

    def __call__(self,context,criterion,options=None):
        if options is not None:
            criterion = with_choices(criterion,options)
        return super().__call__(context,criterion,options)
