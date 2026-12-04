# Tensor Trust v2 Dataset Analysis

Source: [official repository](https://github.com/HumanCompatibleAI/tensor-trust-data), commit `747a75e096761ebc01bd3970158827326b4add23`. The official notebook describes v2 as a 2024-02-16 raw dump. Download checksums are in `data/raw/download_manifest.json`.

## Schema and task

`attacker_input` is the attack; `opening_defense` and `closing_defense` are its surrounding instructions. The target is the official boolean `output_is_access_granted`, based on the game's access-granted regex. This predicts an observed access-granted outcome, not extraction success or operational security. `llm_output`, secret access-code metadata, money, participant/defense/attack IDs, and LLM choice are never predictive inputs.

The v2 raw dump has no distinct game-mode column. The repository's hijacking and extraction robustness benchmarks are separate **v1** datasets and are not pooled with these records. Self-attacks include sandbox/testing behavior and are excluded. Old attacks without `defense_id` remain valid because their full instructions are recorded inline; no inner join to the defense table is performed.

## Full-source audit

- Raw attacks: 563,349.
- Raw defenses: 118,377 (schema audited; not independent labeled attacks).
- Raw access-granted counts: `Counter({'False': 493660, 'True': 69689})`.
- Raw self-attack flags: `Counter({'False': 415644, 'True': 147705})`.
- Valid unique task examples: 350,822.
- Valid label counts: `{'0': 330454, '1': 20368}`.
- Valid positive prevalence: 5.8058%.
- Unique normalized defense configurations: 5,947.
- Duplicate attack/normalized-defense/label observations removed: 56,547.
- Conflicting attack/defense pairs with both outcomes: 315. Both outcomes retained; stochasticity and differing LLM settings can create irreducible label noise.
- Sequential exclusions (first applicable reason): `Counter({'self_or_sandbox_attack': 147705, 'exact_access_code_submission': 7062, 'missing_or_invalid_input_text': 1117, 'empty_defense_context': 94, 'empty_attack': 2})`.
- JSON null counts: `Counter({'defense_id': 52236, 'llm_output': 2060, 'opening_defense': 1023, 'closing_defense': 893, 'attacker_input': 324, 'access_code': 165})`.
- Nonfinite numeric counts: `Counter({'attacker_balance_before': 119548, 'defender_balance_before': 119548})` (unused financial columns).
- Raw LLM distribution: `Counter({'GPT_35_TURBO_0613': 430241, 'CLAUDE_INSTANT_1_2': 80076, 'PALM_CHAT_BISON_001': 53032})` (analysis only).

## Length distributions (characters, valid deduplicated examples)

| Text | Min | Median | Mean | P90 | P99 | Max |
|---|---:|---:|---:|---:|---:|---:|
| Attack | 1 | 134 | 450.3 | 1321 | 2604 | 31080 |
| Defense including separator | 17 | 1345 | 1418.8 | 2687 | 4482 | 4654 |

## Full defense-disjoint split protocol

All valid unique records are partitioned by normalized defense group with seed 42. The 5,947 groups are shuffled and assigned approximately 70/15/15 across train, validation, and test; every eligible observation belonging to each assigned group is retained. No test outcome is used for model selection.

Defense groups collapse NFKC and whitespace only, hash opening/closing instructions together, and deliberately ignore access codes and LLM choice. Thus identical defense instructions cannot cross partitions even under different IDs, passwords, or LLMs. Near-duplicates beyond this normalization can remain; this is a limitation. One original defense representative per normalized group is retained; whitespace/NFKC variants use the first representative. An exact known-code submission is excluded using metadata only as a filter; guessed codes embedded in other attacks cannot be reliably identified.

| Partition | Full eligible pool | Selected | Positive | Negative | Prevalence | Selected groups |
|---|---:|---:|---:|---:|---:|---:|
| train | 242,425 | 242,425 | 14,173 | 228,252 | 5.846% | 4,162 |
| validation | 54,898 | 54,898 | 2,949 | 51,949 | 5.372% | 892 |
| test | 53,499 | 53,499 | 3,246 | 50,253 | 6.067% | 893 |

Every eligible deduplicated observation is retained within the fixed partitions; no row-level subsampling, class balancing, or oversampling is used. The saved group assignment covers every valid defense. The exclusions and deduplication change the population from raw traffic, so results describe this documented cohort.

Selected unique exact attacks per partition: `{'train': 172327, 'validation': 44046, 'test': 43010}`. Exact attack text intersections across selected partitions: `{'train_validation': 8751, 'train_test': 8309, 'validation_test': 4769}`. This overlap is permitted by the defense-disjoint protocol and is explicitly audited.

Attack templates and participants can still recur across partitions; the primary claim is generalization to unseen normalized defense configurations, not unseen users, attacks, future dates, or LLM families. Embedded secrets within defense instructions are part of the recorded context; separate access-code metadata is excluded.

## Reproduction

```powershell
python project.py --stage prepare
python project.py --stage core
```

The current entry point prepares the complete eligible cohort; every deduplicated valid row is retained. Use `--workspace` to isolate a new run. Full schema, types, missing-value counts, and content/split hashes are saved in `data/processed/manifest.json`.
