# Organon handoff · 2026-11-30

The experiment starts from upstream Organon commit `fcd1e501ee589d363766136aceb60527a0f06b12`. The scoped implementation is the patch shipped in this branch. [Setup, experimental controls and profile selection](../README.md).

V1 lets the modifier write and activate native loop, select and survive plugins. V2 additionally permits candidate-proposal guidance. The worker, evaluation, tools and material construction stay fixed. Use one process and a fresh workspace per variant.

## Code and verification

Run the following in Bash from the repository root with Git, npm, pnpm, Python and Node 22.19+ (22.x) or 24+. The bootstrap destination must be fresh.

```bash
repo="$PWD"
bash organon/bootstrap.sh "$repo/organon_upstream"
cd "$repo/organon_upstream/plugins/dsh-evolve-loop"
pnpm install --frozen-lockfile --ignore-scripts
pnpm exec vitest run
comparison=.test-runs/native-equivalence
mkdir -p "$comparison"
git -C "$repo/organon_upstream" archive HEAD plugins/dsh-evolve-loop/src | tar -xf - -C "$comparison"
cp "$repo/organon/handoff/compare.mjs" "$comparison/"
node "$comparison/compare.mjs"
```

The [test output](vitest.txt) records 65 passing tests across eight files. The [paired run](parity.txt) compares upstream with V1 and V2 using the same custom plugin, deterministic worker and Python fixture evaluator. Across three chunks of two candidates each, all three runs produced the same worker requests, population records, scores (14, 18, 22) and plugin counter (1, 2, 3). V2 guidance was unused in this parity comparison. These results cover implementation behavior. Real-model benchmark performance remains to be measured.

## Original chat files

`session.tar.gz.gpg` is an encrypted snapshot of both original JSONL files associated with this chat. Decryption was checked against the archive bytes before publication. Transfer the passphrase file separately to the receiving machine. From this directory, restore into a private directory outside the checkout:

```bash
mkdir -m 700 ~/organon-chat
set -o pipefail
gpg --batch --pinentry-mode loopback --passphrase-file /path/to/organon-handoff-20261130.passphrase --decrypt session.tar.gz.gpg | tar -xzf - -C ~/organon-chat
```
