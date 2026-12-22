---
name: review-pr
description: Independent review of one pull request in a workspace repo — runs the built-in /code-review for bugs and the convention-review charter for comments, docstrings, dead code and naming, then posts one PR review with every finding. Use when asked to review a PR you did not write.
---

# Review a PR

For a session that did not write the change (`CLAUDE.md`, "Reviewing and merging PRs"). Invoke as
`/review-pr <PR URL> [<head sha>]`. It reports only: never push to the branch, approve or merge.

Judge the PR from its body, its diff and the code. Don't read the author's session, notes or project memory about it.

1. **Read** the PR body, the diff against its base and the code around it. If the head is no longer the given sha,
   review the current head and say so. Check that the change does what the body says, and that the body says honestly
   what was not checked.
2. **Bugs:** run the built-in `/code-review` on the PR.
3. **Conventions:** apply the `convention-review` skill to this PR alone, through its "Check before reporting" step.
   `/code-review` leaves out nits, so read every comment and docstring the diff adds or changes against the charter
   yourself, and report each one that breaks it, however small. Lines the PR doesn't touch are out of scope.
4. **Post one PR review** (event `COMMENT`) that names the head commit, with two lists:
   - **Findings:** file, line, how it fails and a suggested fix.
   - **Conventions:** file, line, the rule it breaks and the replacement text (or "delete").

   Say "none" for an empty list, and say what you could not check.

Asked to check fixes, read only the new commits and the replies on the PR, and post the result the same way. Fixes to
conventions alone don't need a second look.
