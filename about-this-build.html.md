# About this build

This documentation was built on **2026-12-23 19:25 UTC** from commit 94dd090 on branch master, for **equate 0.1.7** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (0.1.7) is behind the latest release on PyPI (0.1.8): `pip install equate` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | 94dd090f99ed399a0164ded24c03e4fda01c0c5e |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/equate     |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/equate                                                             |
| Run          | 51417997306                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | 94dd090f99ed399a0164ded24c03e4fda01c0c5e (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.32  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #56489b                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 0.1.8, newer than the documented version (0.1.7).

## Reproduce

```bash
git clone https://github.com/thorwhalen/equate && cd equate
git checkout 94dd090f99ed399a0164ded24c03e4fda01c0c5e
pip install "epythet==0.2.32"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).
