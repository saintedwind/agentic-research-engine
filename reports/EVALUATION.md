# Local evaluation · 14 November 2026

The model received saved excerpts from nine official Python Enhancement Proposals. All nine excerpts were checked against the public PEP pages on the day of evaluation. Sixteen cases were answerable from the excerpts, covering eight topics in English and Persian. Four cases asked for information absent from their supplied excerpts.

The run used Qwen3-1.7B Q8_0 and llama.cpp b11476 on Windows. Temperature was 0, the output cap was 400 tokens per call, and at most one writer revision was allowed. Each comparison uses the same question and evidence. The first draft is recorded before model review, and the final draft includes any changes requested by citation checks and the reviewer.

| Measure | First draft | Final draft |
| --- | ---: | ---: |
| Answerable cases citing the expected source with no structural citation errors | 7/16 | 5/16 |
| Explicit abstention when the supplied evidence was insufficient | 4/4 | 4/4 |
| Cases with a structural citation error | 2/20 | 3/20 |

Five English reports passed review. Eight answerable questions ended with an insufficient-evidence result, and three Persian cases ended with the writer restating the question as a finding. Those findings were withheld from rendered reports. The reviewer requested changes in two initially traceable Persian drafts. One revision restated the question and the other returned no findings. This run provides no evidence that adding the reviewer improved answer coverage. The first-draft expected-source count includes one Persian answer written in English.

Median end-to-end time was **4.27 seconds**. The local model reported **9,893 input tokens** and **1,753 output tokens**. Calls stayed on the same machine. The run incurred no hosted API charges.

The expected-source metric checks citations and excerpt text. It does not measure general factual accuracy or English/Persian language quality. The suite is small and uses hand-selected evidence with matched question pairs. This evaluation does not test live retrieval quality, and the hosted OpenAI and Tavily paths need their own credentialed integration test. [Per-case output](qwen3-local-evaluation.json)

## Reproduce

Serve [Qwen3-1.7B Q8_0](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/tree/90862c4b9d2787eaed51d12237eafdfe7c5f6077) with llama.cpp on loopback.

```shell
llama-server -m Qwen3-1.7B-Q8_0.gguf --host 127.0.0.1 --port 8080 --ctx-size 4096 --parallel 1 --threads 6 --alias qwen3-local --reasoning-format none
python -m scripts.evaluate --model qwen3-local --output reports/local-results.json
```

GGUF SHA-256 recorded for the local asset: `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a`.

## Paired review analysis

Run `python -m scripts.compare_review reports/qwen3-local-evaluation.json --output reports/paired-review.json` to compare each saved first/final draft without inference. The output records the source file SHA-256, denominators, and IDs for improvements, regressions and unchanged outcomes. Missing comparison groups have a null rate delta, not NaN. Duplicate IDs and invalid score types are rejected; the command refuses to overwrite its input.

For this saved run, expected-source coverage regresses on `fa-05` and `fa-06`, with no improvements (7/16 to 5/16; -12.5 percentage points). Citation structure regresses on `fa-05`; all four insufficient-evidence cases preserve explicit abstention. These are structural, descriptive comparisons, not semantic factuality judgments or statistical significance. No model was rerun for this analysis. [Machine-readable comparison](paired-review.json)
