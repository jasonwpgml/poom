# Contributing to Poom

Thanks for helping. Issues and pull requests are welcome, in English or Korean.

## Setup

```bash
ollama pull qwen2.5-coder:14b
python -m pip install -e .
python -m unittest discover -s tests     # no model calls
poom test                                # golden sets, needs Ollama
```

## Ground rules

- **Input text never reaches stdout.** Any change that prints, logs or returns source text, a full prompt or a raw model response will be declined.
- **Every worker result passes a code check.** New workers need a validator in `validators.py` and 20 golden cases in `poom/golden/<worker>/cases.json`.
- **Golden cases are synthetic.** Do not add real documents, personal data or third-party text.
- **Prompts live in `poom/prompts/`,** not in code.
- A change that lowers any worker below 90% on `poom test` is a regression. Include the `poom test` output in your PR when you touch prompts, the runner or validators.

## License of contributions

By contributing you agree that your code is licensed under Apache-2.0 and any data under CC BY 4.0, the same as the rest of the project.
