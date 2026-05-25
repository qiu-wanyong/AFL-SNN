import torch
from src.models.snn import AFL_SNN


def test_model_forward():
    model = AFL_SNN(
        input_channels=1,
        time_steps=32,
        features=40,
        hidden_channels=16,
        num_classes=2,
        threshold=1.0,
        decay=0.25,
        adaptive_threshold=True,
    )
    x = torch.randn(4, 32, 40)
    out = model(x)
    assert out.shape == (4, 2)


if __name__ == '__main__':
    test_model_forward()
    print('Model forward pass works.')
