from pathlib import Path
import torch, sys, json

root = Path(sys.argv[1])
torch.set_num_threads(1)
reports = []
for i in range(2):

    def load(id):
        return torch.load(
            next(root.glob(f"runs/*/{id}/data/s38-r{i}.pt")),
            map_location="cpu",
            weights_only=False,
        )["taps"]

    def measure(x, ref):
        return dict(
            neq=int((x.double() != ref).sum()),
            max_abs=float((x.double() - ref).abs().max()),
            rmse=float((x.double() - ref).square().mean().sqrt()),
        )

    w = torch.load(
        next(root.glob(f"runs/*/{sys.argv[2]}/data/controller-{i}.pt")),
        map_location="cpu",
        weights_only=False,
    )["down"][3]
    b, c = map(load, sys.argv[2:4])
    a = b["6/mlpblend.pair0"][:6]
    assert torch.equal(a, c["6/mlpblend.pair0"][:6])
    ref = a.double() @ w.double().T
    reports.append(
        dict(
            rank=i,
            weight_shape=list(w.shape),
            input_shape=list(a.shape),
            vs_fp64=[measure(x["6/mlpblend.down0"][:6], ref) for x in (b, c)],
            vs_rounded=[
                measure(x["6/mlpblend.down0"][:6], ref.bfloat16().double())
                for x in (b, c)
            ],
        )
    )
(root / "export/tp2-sync-100/controller-fp64.json").write_text(
    json.dumps(reports, indent=2)
)
print(reports[0])
