# Face Emotion

Aggregate and report affective analytics with explicit uncertainty and no individual profiling.

Part of the **Vision Labs** collection: small, auditable, local-first computer-vision tools.

## Consent, privacy and scope

This project is **local-first** and designed for images you are allowed to process.
It does not scrape the web, identify strangers, or upload data anywhere.

- Use only with informed, revocable consent from every subject.
- Keep embeddings and metadata on hardware you control.
- Run `face-bias-audit` before using any threshold on real people.
- Do not use this project for covert surveillance, law-enforcement targeting,
  or decisions that affect a person's rights, safety, or access to services.

## Install

```bash
pip install -e ".[test]"
```

## Quick start

```python
from face_emotion.emotion import aggregate, softmax

frames = [softmax(model_logits_for(frame)) for frame in consented_frames]
print(aggregate(frames))
```

Emotion inference from faces is scientifically contested and culturally biased.
This package only aggregates probabilities you supply, exposes confidence, and
refuses to persist images or identities. Never use its output to make decisions
about an individual.

## Test

```bash
pytest -q
```

## License

MIT — see [LICENSE](LICENSE).
