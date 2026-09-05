# Git auto-sync

This repository is configured locally to keep committed Git branches synchronized with `origin`.

- `git-sync.ps1 -Mode Full` fetches and prunes remote refs, safely fast-forwards local branches, and pushes every local branch and tag.
- Checked-out branches are fast-forwarded only when their worktree is clean.
- Diverged or dirty branches are logged and left untouched for manual resolution.
- The post-commit, post-merge, and post-rewrite hooks publish committed changes automatically.
- A Windows scheduled task runs a full sync every five minutes while this machine is available.
- Uncommitted and untracked files are never committed or uploaded automatically.

The runtime copy and log live in the repository's common Git directory:

```text
.git/git-sync.ps1
.git/auto-sync.log
```
