<div align="center">

<h1>Effyic-Bora 1.0</h1>

<p><b>Frontier forecasting, from 18M to 316M.</b></p>
<p>Pretrained foundation models for probabilistic, multivariate time-series forecasting.</p>

<p>
<a href="https://huggingface.co/spaces/Salesforce/GIFT-Eval"><img alt="GIFT-Eval" src="https://img.shields.io/badge/GIFT--Eval-rank%204%20(submission%20pending)-257de0?style=flat-square"></a>
<a href="https://huggingface.co/chenguanqiao55/Effyic-Bora-1.0"><img alt="Hugging Face" src="https://img.shields.io/badge/Hugging%20Face-weights-191919?style=flat-square&logo=huggingface&logoColor=white"></a>
<a href="https://github.com/GuanqiaoChen/Effyic-Bora/releases/tag/v1.0"><img alt="GitHub Releases" src="https://img.shields.io/badge/Releases-v1.0-191919?style=flat-square&logo=github&logoColor=white"></a>
<img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-2.11-191919?style=flat-square&logo=pytorch&logoColor=white">
<img alt="Safetensors" src="https://img.shields.io/badge/Safetensors-SHA--256-191919?style=flat-square">
<a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/License-Apache--2.0-191919?style=flat-square"></a>
</p>

<a href="#models">Models</a> · <a href="#quickstart">Quickstart</a> · <a href="#reproduce-the-benchmark">Reproduce</a> · <a href="#how-it-works">How it works</a> · <a href="#citation">Citation</a>

<br><br>

<img src="assets/scaling_frontier.svg" width="100%" alt="MASE on GIFT-Eval against the number of parameters. Effyic-Bora 316M: 0.6489, Effyic-Bora 135M: 0.6565, Effyic-Bora 50M: 0.6597, Effyic-Bora 18M: 0.6666.">

</div>

<sub>Grey: single models in the default view of the GIFT-Eval leaderboard with a published parameter count, as of 28 December 2026. 17 of them have a MASE above 0.712 and lie outside the chart. Models without a published count are not shown.</sub>

## Models

| Model | Parameters | MASE ↓ | CRPS ↓ | Mean rank ↓ | Weights |
|:--|--:|--:|--:|--:|:--|
| **Effyic-Bora-1.0-316M** | 315,711,374 | 0.6489 | 0.4415 | 46.96 | [Hugging Face](https://huggingface.co/chenguanqiao55/Effyic-Bora-1.0/tree/main/316m) · [Release](https://github.com/GuanqiaoChen/Effyic-Bora/releases/tag/v1.0) |
| **Effyic-Bora-1.0-135M** | 135,101,521 | 0.6565 | 0.4472 | 53.34 | [Hugging Face](https://huggingface.co/chenguanqiao55/Effyic-Bora-1.0/tree/main/135m) · [Release](https://github.com/GuanqiaoChen/Effyic-Bora/releases/tag/v1.0) |
| **Effyic-Bora-1.0-50M** | 52,750,961 | 0.6597 | 0.4492 | 55.09 | [Hugging Face](https://huggingface.co/chenguanqiao55/Effyic-Bora-1.0/tree/main/50m) · [Release](https://github.com/GuanqiaoChen/Effyic-Bora/releases/tag/v1.0) |
| **Effyic-Bora-1.0-18M** | 18,862,609 | 0.6666 | 0.4526 | 63.60 | [Hugging Face](https://huggingface.co/chenguanqiao55/Effyic-Bora-1.0/tree/main/18m) · [Release](https://github.com/GuanqiaoChen/Effyic-Bora/releases/tag/v1.0) |

<sub>GIFT-Eval, all 97 configurations. MASE and CRPS are geometric means relative to Seasonal Naive. Mean rank is the average MASE rank, computed with the code of the leaderboard on 28 December 2026 with each size entered alone. The entries are not on the leaderboard yet. Metrics per configuration: <a href="https://github.com/GuanqiaoChen/Effyic-Bora/tree/main/reference">reference/</a>.</sub>

## Quickstart

```bash
git clone https://github.com/GuanqiaoChen/Effyic-Bora.git && cd Effyic-Bora
pip install -r requirements.txt
```

```python
import numpy as np
from bora import load, forecast

model, _ = load("135m", device="cuda")
history = np.sin(np.arange(720) / 24 * 2 * np.pi)[None]        # [variates, time], NaN = missing
q = forecast(model, [history], horizon=48, freq="h")           # deciles [series, 9, horizon, variates]
```

The weights are downloaded on first use from Hugging Face or, if that fails, from GitHub Releases. Every shard is checked against the SHA-256 in `weights/<size>/index.json`, and a file that differs is not used. All series in one call are read together, so they should end at the same time.

## Reproduce the benchmark

```bash
python evaluate.py --model 316m --data ./datasets/GiftEval --download
```

The command runs all 97 configurations and writes `metrics.csv` with the 11 GIFT-Eval metrics. An interrupted run continues where it stopped. Use a data-centre GPU: up to 128 series with long histories are read together. For a quick check, `--verify` tests all checksums, forecasts two configurations and compares them with the published results. It also works with `--device cpu`.

## How it works

* **One model per size.** Each result comes from one pretrained network. There is no ensemble and no tuning per dataset.
* **Several resolutions.** The network reads each history in patches of 8, 16 and 32 steps, up to 16,384 steps back, and combines the three forecasts. A resolution that is less certain counts less.
* **Memory of the series.** Next to its own prediction, the network can copy from the history: the last cycle, averages over several cycles (in the 18M, 50M and 135M models) and the same calendar position in earlier weeks and years. It learns how much to trust each source.
* **Related series together.** Series in one group are forecast jointly and inform each other.
* **Quantiles that never cross.** The output holds the deciles 0.1 to 0.9. Missing values need no imputation.
* **The same rules everywhere.** Trending, sub-hourly, non-negative and whole-number series are recognised from the values and the sampling rate, never from the name of a dataset.

**Evaluation protocol.** Leaderboard category `pretrained`. The test windows of GIFT-Eval were excluded from training. All sizes and all configurations use the same inference code and settings.

## Citation

```bibtex
@software{effyic_bora_2026,
  author = {Chen, Guanqiao},
  title  = {Effyic-Bora 1.0: Pretrained Foundation Models for Time-Series Forecasting},
  year   = {2026},
  url    = {https://github.com/GuanqiaoChen/Effyic-Bora}
}
```

## License and acknowledgements

The code and the weights are released under the [Apache License 2.0](LICENSE).

The dataset loader and the result checks in `gift/` come from [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval). The trend rule in `bora.py` is adapted from [chronos-forecasting](https://github.com/amazon-science/chronos-forecasting). Both are used under the [Apache License 2.0](gift/LICENSE.txt).
