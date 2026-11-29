import torch

from megabake import make_backend
from megabake.fx_handler.export import capture_exported_program


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 3)
        self.register_buffer("scale", torch.tensor([2.0]))

    def forward(self, value):
        return self.linear(value) * self.scale


def test_exported_fx_rebinds_inputs_parameters_and_uses_post_grad_cache():
    torch.manual_seed(11)
    model = Model().eval()
    first = torch.randn(3, 4)
    second = torch.randn(2, 4)
    exported = torch.export.export(model, (first,))
    backend = make_backend()
    capture = capture_exported_program(exported, args=(first,), model=model, backend=backend)
    assert capture.context.phase == "post_grad"
    assert capture.context.cache_state == "miss"
    assert capture.context.parameter_names == {"linear.weight", "linear.bias"}
    assert isinstance(capture.graph, torch.fx.GraphModule)
    assert capture.graph is capture.context.graph

    with torch.no_grad():
        assert torch.allclose(capture.run(first), model(first))
        assert torch.allclose(capture.run(second), model(second))
        model.linear.weight.add_(0.5)
        assert torch.allclose(capture.run(second), model(second))

    repeat = capture_exported_program(exported, args=(first,), model=model, backend=backend)
    assert repeat.context.phase == "post_grad"
    assert repeat.context.cache_state == "hit"
    assert backend.megabake_cache.hits == 1
    assert backend.megabake_cache.misses == 1
    with torch.no_grad():
        assert torch.allclose(repeat.run(first), model(first))
