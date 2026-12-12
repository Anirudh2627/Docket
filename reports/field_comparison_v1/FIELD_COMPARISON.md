# Field-level paired comparison

- runs: `rule_based` vs `candidate`
- split: `validation` (62 documents, identical id set)
- manifest assignment hash: `613599c19523ba64e4a8cfd60079cb85190ac8cbcbf53705a2f63520abcfadc2`
- unit of resampling: document; resamples: 2000, seed: 20261212
- code commit: `ecdd3cde72423c42d2aa4f96d164b9ff51100be5` (dirty: False)

Differences are `a - b`. 95% intervals are percentile bootstraps over whole
documents. The exact McNemar test applies to field-level accuracy only;
for precision, recall, F1 and coverage the bootstrap p-value is the only
available test because those metrics are not per-document binary outcomes.

## supplier_name

| metric | rule_based | candidate | diff | 95% CI | p | n resamples |
|---|---|---|---|---|---|---|
| accuracy | 0.3065 | 0.3387 | -0.0323 | [-0.0806, 0.0000] | 0.2779 | 2000 |
| precision | 0.3167 | 0.3500 | -0.0333 | [-0.0833, 0.0000] | 0.2779 | 2000 |
| recall | 0.3065 | 0.3387 | -0.0323 | [-0.0806, 0.0000] | 0.2779 | 2000 |
| f1 | 0.3115 | 0.3443 | -0.0328 | [-0.0820, 0.0000] | 0.2779 | 2000 |
| coverage | 0.9677 | 0.9677 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 2000 |

McNemar (accuracy): b=0, c=2, p=0.5000 — underpowered: fewer than 10 discordant documents

## supplier_address

| metric | rule_based | candidate | diff | 95% CI | p | n resamples |
|---|---|---|---|---|---|---|
| accuracy | 0.1935 | 0.1774 | 0.0161 | [0.0000, 0.0484] | 0.7346 | 2000 |
| precision | 0.2400 | 0.2292 | 0.0108 | [-0.0125, 0.0471] | 0.7706 | 2000 |
| recall | 0.1935 | 0.1774 | 0.0161 | [0.0000, 0.0484] | 0.7346 | 2000 |
| f1 | 0.2143 | 0.2000 | 0.0143 | [-0.0048, 0.0495] | 0.7346 | 2000 |
| coverage | 0.8065 | 0.7742 | 0.0323 | [0.0000, 0.0806] | 0.2619 | 2000 |

McNemar (accuracy): b=1, c=0, p=1.0000 — underpowered: fewer than 10 discordant documents

## document_date

| metric | rule_based | candidate | diff | 95% CI | p | n resamples |
|---|---|---|---|---|---|---|
| accuracy | 0.6613 | 0.6613 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 2000 |
| precision | 0.8542 | 0.8542 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 2000 |
| recall | 0.6613 | 0.6613 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 2000 |
| f1 | 0.7455 | 0.7455 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 2000 |
| coverage | 0.7742 | 0.7742 | 0.0000 | [0.0000, 0.0000] | 1.0000 | 2000 |

McNemar (accuracy): b=0, c=0, p=n/a — undefined: no discordant documents, so the test has no information

## total

| metric | rule_based | candidate | diff | 95% CI | p | n resamples |
|---|---|---|---|---|---|---|
| accuracy | 0.4194 | 0.4677 | -0.0484 | [-0.1452, 0.0323] | 0.3318 | 2000 |
| precision | 0.4815 | 0.4754 | 0.0061 | [-0.0893, 0.1000] | 0.9335 | 2000 |
| recall | 0.4194 | 0.4677 | -0.0484 | [-0.1452, 0.0323] | 0.3318 | 2000 |
| f1 | 0.4483 | 0.4715 | -0.0233 | [-0.1135, 0.0581] | 0.5897 | 2000 |
| coverage | 0.8710 | 0.9839 | -0.1129 | [-0.1935, -0.0484] | 0.0020 | 2000 |

McNemar (accuracy): b=2, c=5, p=0.4531 — underpowered: fewer than 10 discordant documents
