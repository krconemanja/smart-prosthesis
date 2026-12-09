# ADR-002: Use old electronics I already have instead of buying the full setup

Status: accepted · Date: 2026-12 (week 9)

## Context

My original hardware plan was an nRF52840 Sense board, snap electrode cables, SEN0240 EMG boards, a vision AI board and a Pi camera. Together that was more than what I would wish to spend on the project.

## Options considered

1. **Buy the full setup.** Wireless, has a dedicated board for running the classifier and would be much more compact. But it's about twice what I can spend.
2. **Reuse what I have and buy only the essentials.** Two SEN0240 EMG boards, with an old ESP or Arduino, a Pi camera and the rest coming from old electronics lying around. Roughly half the cost, but more limited.

## Decision

Option 2. Exact parts still depend on what I find, so this ADR is about the approach, not a final parts list.

## Consequences

- Only two EMG channels. That's enough for "when" and "how hard" in paradigm B, but in paradigm A I can only pick from as many grasps as I can reliably tell apart with two channels.
- Revisit if two channels turn out to be too few for paradigm A, or if the budget allows better parts later.
