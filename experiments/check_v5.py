"""Small numerical checks of v5's training-only terms and matched sampler."""
import torch

from experiments.v5 import batches, contrast


def main():
    fake = list(range(12800))
    for seed in (17,29,43):
        for step in (1,2):
            data = list(batches(fake,seed,step))
            assert len(data) == 200 and data == list(batches(fake,seed,step))
            assert sorted(i for group in data for i in group) == fake
            for batch in data:
                assert all(i>=6400 for i in batch[32:])
                for i in range(0,32,4):
                    assert batch[i]%4 == 0
                    assert batch[i:i+4] == list(range(batch[i],batch[i]+4))
    x = torch.tensor([[0.,0.],[1.,0.],[0.,0.],[-1.,0.]], requires_grad=True)
    change, stable = contrast(x)
    dc, = torch.autograd.grad(change,x,retain_graph=True)
    ds, = torch.autograd.grad(stable,x)
    assert dc[0,0]<0 and dc[2,0]>0
    assert ds[1,0]>0 and ds[3,0]<0
    assert not dc[1::2].any() and not ds[::2].any()
    better = torch.tensor([[2.,0.],[1.,0.],[-2.,0.],[1.,0.]])
    assert contrast(better)[0]<change and contrast(better)[1]==0
    for a,b in zip(contrast(x), contrast(x + torch.arange(4.)[:,None])):
        torch.testing.assert_close(a,b)
    print("Paired sampler, loss gradients, invariance and one-pass coverage OK")


if __name__ == "__main__":
    main()
