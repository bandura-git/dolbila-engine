# The phone-menu and hold benchmark

20 scripted lines in `dolbila/bench/scenarios/`: 12 phone trees, 8 holds. Each is a small state machine
written as JSON. Nothing is dialed and no audio is involved.

## How a line is played

The player gets the brief once, then what is heard, one beat at a time, as text. It answers each beat with
one action: `press_keys`, `say`, `wait` or `hang_up`. The line moves to its next state. The call ends when
the goal is reached, the line gives up, or after 40 actions.

## Scoring

- Goal missed: 0.
- Goal reached: 100, minus 15 for each mistake, minus 3 for each action beyond the scripted solution, never
  below 40.

Mistakes are things a person on the other end would notice: pressing a key that was not offered, talking to
a recording, leaving a person in silence, taking a wrong turn the brief ruled out.

Two baselines frame the numbers. The scripted solution is the ceiling. The naive dialer presses 0 at
anything that mentions pressing and says hello to anything that sounds like a person.

## What the lines cover

Trees: a plain menu, an option that is not listed, nested menus, a language prompt first, entering an
account number, being asked for an ID you do not have, a menu that listens for speech, a menu where 0 is a
trap, a closed office with voicemail, dialing an extension, a department under another name, joining
mid-menu.

Holds: a long hold, a callback offer to refuse, a callback offer to take, recordings that sound like a
person, an "are you still there" check, a person who asks you to hold, silence then "hello", and a voicemail
the brief says not to use.

## What it does not measure

Audio of any kind, timing, what is said to a person after they pick up, or the variety of real phone
systems. Current large models solve all 20 lines, so it has little headroom at the top. It is version 0.1.

## Adding a line

Add an object to `trees.json` or `holds.json` with `id`, `kind`, `goal`, `start`, `nodes` and `solution`.
The node fields are described at the top of `dolbila/bench/line.py`. `dolbila bench` refuses to load a line
its own solution does not solve with zero mistakes. Use invented businesses and people.

## Reporting results

Say the benchmark version, the model ID, the effort or reasoning setting, the number of runs and the date.
`--json` writes every call, beat by beat, so others can check.
