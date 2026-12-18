import io
import warnings
import torch
import torch.nn as nn


def export_model(model, example_input):
    """Trace the model in eval mode and return the saved TorchScript bytes."""
    model.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        traced = torch.jit.trace(model, example_input)

    buffer = io.BytesIO()
    torch.jit.save(traced, buffer)
    return buffer.getvalue()


def parity_report(artifact, inputs, expected, rtol=1e-4, atol=1e-5):
    """Load the artifact and compare its outputs with the golden outputs."""
    buffer = io.BytesIO(artifact)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = torch.jit.load(buffer)

    loaded.eval()
    mismatched = []

    with torch.no_grad():
        for i, (inp, exp) in enumerate(zip(inputs, expected)):
            out = loaded(inp)
            if not isinstance(out, torch.Tensor):
                out = torch.as_tensor(out)
            if not isinstance(exp, torch.Tensor):
                exp = torch.as_tensor(exp)

            if out.shape != exp.shape or not torch.allclose(out, exp, rtol=rtol, atol=atol):
                mismatched.append(i)

    return {
        "passed": len(mismatched) == 0,
        "mismatched": mismatched,
    }