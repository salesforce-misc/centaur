window.centaurTools = [
  {
    id: "preflight",
    title: "Check your setup",
    summary: "Find missing tools, keys and permissions before starting a task. The default check makes no model calls.",
    prompt: "Run centaur preflight. Is my OpenRouter setup ready for CLI-42?",
    stages: [
      { label: "Load settings", detail: "Read config.toml and check the model IDs for each agent.", icon: "document" },
      { label: "Check the host", detail: "Check Git, the GitHub CLI, sandbox support and registry access rules.", icon: "terminal" },
      { label: "Report readiness", detail: "Check that keys resolve and report any failures without printing secrets.", icon: "check" },
    ],
  },
  {
    id: "manifest_create",
    title: "Define the change",
    summary: "A manifest ties one task to one repository. Give it a task ID, a base branch and a clear definition of done.",
    prompt: "Create a centaur manifest for CLI-42 on main in git@github.com:acme/weather-cli.git. Add --json to the CLI. Save two acceptance criteria in order. First, print the forecast as JSON when requested and keep plain text as the default. Second, with --json, even a timeout must produce valid JSON.",
    stages: [
      { label: "Validate inputs", detail: "Check the task ID, repository URL and base branch.", icon: "check" },
      { label: "Bind the task", detail: "Save the repository and branch locally. The task ID names the work branch.", icon: "branch" },
      { label: "Name the criteria", detail: "Store each acceptance criterion with a stable ID such as AC-1.", icon: "database" },
    ],
  },
  {
    id: "plan",
    title: "Design the change",
    summary: "Draft a plan against the code, revise it with feedback or approve it. Implementation starts only when you call it.",
    prompt: "Plan CLI-42. Show how you’ll test the forecast in both modes for AC-1 and simulate a timeout for AC-2.",
    stages: [
      { label: "Read the repo", detail: "Give the planner the task criteria and a read-only checkout.", icon: "repo" },
      { label: "Draft and review", detail: "A reviewer can approve the draft or send findings back to the planner.", icon: "model" },
      { label: "Save the plan", detail: "Store the plan locally and return its approval status and open findings.", icon: "document" },
    ],
  },
  {
    id: "implement",
    title: "Build the approved plan",
    summary: "Work on an isolated local branch. Call the tool again with review feedback to continue on the same task.",
    prompt: "Implement the approved plan for CLI-42. Use pytest to cover AC-1 and AC-2. Keep the commit local.",
    stages: [
      { label: "Prepare the checkout", detail: "Discover how the repo builds and runs tests, or reuse its saved guide.", icon: "repo" },
      { label: "Code and review", detail: "Write tests when required, implement the change and review the diff.", icon: "code" },
      { label: "Commit locally", detail: "centaur commits the changes on the task branch and reports open findings.", icon: "branch" },
    ],
  },
  {
    id: "verify",
    title: "Check the results",
    summary: "Run the project’s checks and see evidence for each acceptance criterion. You decide whether the results are good enough to land.",
    prompt: "Verify CLI-42. Show the verdict and evidence for each criterion. For AC-2, pipe the timeout output into a JSON parser.",
    stages: [
      { label: "Load the change", detail: "Open the task checkout or reconstruct it from a pull request.", icon: "branch" },
      { label: "Run checks", detail: "Run the repository’s own checks in an isolated environment.", icon: "terminal" },
      { label: "Record evidence", detail: "Compare results with the saved criteria and log the verdict and findings.", icon: "check" },
    ],
  },
  {
    id: "land",
    title: "Open a pull request",
    summary: "Land is the only tool that pushes. It opens or updates a pull request and leaves merging to your team.",
    prompt: "Land CLI-42 and send me the pull request URL and commit SHA.",
    stages: [
      { label: "Check the branch", detail: "Confirm the task branch and commit any pending changes.", icon: "branch" },
      { label: "Push the commit", detail: "Check the exact commit in the local mirror and push it to the remote.", icon: "rocket" },
      { label: "Return the PR", detail: "Open or update the pull request and record the URL and pushed commit.", icon: "repo" },
    ],
  },
  {
    id: "reflect",
    title: "Learn from a run",
    summary: "Trace effort from the first tool call to the pull request. Use fast mode for a report without additional model calls.",
    prompt: "Reflect on CLI-42 in git@github.com:acme/weather-cli.git. Where did we spend the most tokens, and what should we change next time?",
    stages: [
      { label: "Read the logs", detail: "Match the task’s tool calls to the individual agent turns.", icon: "database" },
      { label: "Trace the work", detail: "Total token use, identify retries and check the pull request outcome.", icon: "graph" },
      { label: "Review turns", detail: "In full mode, a model examines retained transcripts for wasted effort.", icon: "model" },
    ],
  },
  {
    id: "manifest_update",
    title: "Revise the requirements",
    summary: "Change the description or acceptance criteria while keeping the same repository and branch. Revise the plan separately.",
    prompt: "Update CLI-42. Keep AC-1 and AC-2 and add a criterion requiring a nonzero exit code on timeout.",
    stages: [
      { label: "Load the task", detail: "Find the active manifest and its current requirements.", icon: "search" },
      { label: "Match criteria", detail: "Keep the IDs of unchanged criteria and give new ones fresh IDs.", icon: "document" },
      { label: "Save revisions", detail: "Apply removals by ID and save the result if at least one criterion remains.", icon: "database" },
    ],
  },
  {
    id: "manifest_get",
    title: "Pick up a task",
    summary: "Recover the requirements, plan and latest results in a new conversation using just the task ID.",
    prompt: "Where did we leave CLI-42? Show me the plan, its approval status and the latest verification result.",
    stages: [
      { label: "Find the manifest", detail: "Look up the task and its repository in the local database.", icon: "database" },
      { label: "Read the history", detail: "Combine recorded tool calls with plan approval and abandonment status.", icon: "graph" },
      { label: "Render the plan", detail: "Return the task state, requirements and any saved plan as Markdown.", icon: "document" },
    ],
  },
  {
    id: "manifest_list",
    title: "Find work in progress",
    summary: "Browse tasks across repositories or narrow the list by repository and state.",
    prompt: "List the centaur tasks for acme/weather-cli. Which have an approved plan but no implementation yet?",
    stages: [
      { label: "Read manifests", detail: "Load local task records and apply the optional repository filter.", icon: "database" },
      { label: "Calculate state", detail: "Use the event log and saved approvals to work out where each task stands.", icon: "graph" },
      { label: "Filter results", detail: "Return matching tasks, their current states and a total count.", icon: "search" },
    ],
  },
  {
    id: "manifest_abandon",
    title: "Retire a task (optional)",
    summary: "Permanently retire the task ID and remove its local checkout, including unpushed work. The remote branch and PR stay intact.",
    prompt: "I’m considering abandoning CLI-42. Explain what I’d lose and wait for my confirmation before calling centaur_manifest_abandon.",
    stages: [
      { label: "Lock the session", detail: "Check that the task is idle and its local paths are safe to remove.", icon: "lock" },
      { label: "Retire the ID", detail: "Record when the task ended. Its history remains available to read.", icon: "database" },
      { label: "Clean up locally", detail: "Remove the task checkout and its private Git directory.", icon: "trash" },
    ],
  },
];
