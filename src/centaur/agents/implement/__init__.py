"""The ``centaur_implement`` agents: discover the repo, write tests, implement, and review.

Each runs *inside* the nono sandbox as a child entrypoint
(``python -m centaur.agents.implement.*``).
The implement/discover turns get a WRITABLE worktree and command/test execution (via the harness
``Coder``'s bundled shell) under the ``[sandbox.implement]`` policy; a build's registry hosts go in
its ``egress_allow``. The planner runs under the tighter, read-only ``[sandbox.plan]`` profile.
Git credentials never enter the sandbox: the parent owns commit/push.
"""
