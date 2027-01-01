# Changelog

## 0.2.0

- Oware did not follow the rules: captures happened while sowing and took the pit opposite. It now plays Abapa rules.
- `yoruba_string` gave 400 and 20 the same words. It is removed.
- Stubborn participants who disagreed were reported as converged.
- Huge weights or positions made positions NaN, which was reported as converged.
- A story could be its own ancestor, which looped until memory ran out.
- Panics on large dimensions and numbers are fixed; many functions now return `Option`.
- `cultural_recoverability` is removed: a glyph does not encode the vector.
- Licence is MIT.

## 0.1.3

Textbook documentation release: README rewritten to textbook standard (mathematics, worked examples, API, complexity, limits) verified against the source; no code or API changes.
