# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Package the query sections of the published relational skill."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / 'skills/sdm-relational'
ASSET = (
    ROOT
    / 'packages/structured-data-models-client/src/sdm_client/assets/sdm-relational.md'
)


def section(file, heading):
    text = (SKILL / file).read_text(encoding='utf-8')
    start = text.index(f'\n## {heading}\n') + 1
    return text[start:].split('\n## ', 1)[0].rstrip()


def render():
    return (
        '\n\n'.join(
            [
                '<!-- Generated from skills/sdm-relational by scripts/sync_text2pql_skill.py -->',
                section('SKILL.md', 'Translating a question'),
                section('pql.md', 'Planning a relational query'),
                section('pql.md', 'Aggregations'),
            ]
        )
        + '\n'
    )


if __name__ == '__main__':
    ASSET.write_text(render(), encoding='utf-8')
