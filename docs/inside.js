// An illustrated run of centaur_implement. The review finding sends the task
// through a second test, implementation and review pass before the local commit.
(() => {
  "use strict"
  const demo = document.getElementById("inside-demo")
  const roles = [
    { name: "Discoverer", icon: "repo", access: "Read & write" },
    { name: "Test author", icon: "terminal", access: "Read & write" },
    { name: "Implementer", icon: "code", access: "Read & write" },
    { name: "Reviewer", icon: "search", access: "Read only" }
  ]
  const turns = [
    {
      role: 0, checkout: "Baseline passes",
      question: "How does this project run?",
      text: "The discoverer reads the README and CI config, installs dependencies and runs pytest. It records the commands and project conventions in the repo guide."
    },
    {
      role: 1, ticket: "AC-1", checkout: "First test fails",
      question: "What should fail before we start?",
      text: "The test author uses the guide to run a new test for AC-1. It tries to parse the forecast as JSON. The CLI doesn’t recognize --json yet."
    },
    {
      role: 2, ticket: "AC-1", checkout: "Tests pass",
      question: "Can I keep plain text as the default?",
      text: "The implementer gets the test files and command. It adds JSON output behind the flag. Both output modes pass the tests for AC-1."
    },
    {
      role: 3, ticket: "AC-2", checkout: "Fix requested", next: "Send back",
      question: "What if the weather API times out?",
      text: "The reviewer compares the diff with AC-2. A timeout still prints plain text with --json. The reviewer sends the finding back."
    },
    {
      role: 1, ticket: "AC-2", checkout: "New test fails",
      question: "Can I reproduce the timeout?",
      text: "A fresh turn starts with the finding. The test author writes a regression test for AC-2. It simulates a timeout and the JSON parser rejects the error message."
    },
    {
      role: 2, ticket: "AC-2", checkout: "Tests pass",
      question: "Can I fix the error without changing the test?",
      text: "The implementer fixes the handler for AC-2. With --json it returns a JSON error. Plain text still works without the flag."
    },
    {
      role: 3, ticket: "AC-2", checkout: "Local commit", next: "Next task",
      question: "Does the fix hold up?",
      text: "The reviewer checks the revised diff against AC-1 and AC-2 and approves it. centaur commits locally. The caller decides when to verify."
    },
    {
      role: 0, checkout: "Fresh checkout", next: "Start over",
      question: "What carries over to CLI-43?",
      text: "Same repo, new task. The discoverer uses the saved guide to install dependencies and check that pytest starts. It can skip exploring the repo again."
    }
  ]

  demo.innerHTML = `
    <div class="inside-bar">
      <code></code>
      <button class="inside-play" type="button"></button>
    </div>
    <div class="inside-stations" role="group" aria-label="Explore agent roles">
      ${roles.map((role, i) => `
        <button class="inside-station" type="button">
          ${window.centaurMachine(role.icon, "inside-" + i)}
          <strong>${role.name}</strong>
          <span>${role.access}</span>
        </button>`).join("")}
    </div>
    <div class="inside-track" aria-hidden="true"><i></i></div>
    <div class="inside-records">
      <div><span>Task checkout</span><strong></strong></div>
      <div><span>Repo guide</span><strong></strong></div>
    </div>
    <div class="inside-panel">
      <div aria-live="polite" aria-atomic="true"></div>
      <button class="inside-next" type="button"></button>
    </div>`

  const stations = demo.querySelectorAll(".inside-station")
  const [checkout, guide] = demo.querySelectorAll(".inside-records strong")
  const panel = demo.querySelector(".inside-panel > div")
  const play = demo.querySelector(".inside-play")
  const next = demo.querySelector(".inside-next")
  const last = turns.length - 1
  let step = 0
  let timer

  function updatePlay() {
    const label = timer ? "Pause" : step === last ? "Replay" : "Play"
    const path = timer ? "M8 5v14m8-14v14" : "M6 4l13 8-13 8Z"
    play.innerHTML = `<svg class="icon" aria-hidden="true" viewBox="0 0 24 24"><path d="${path}"/></svg><span>${label}</span>`
    play.setAttribute("aria-label", label + " walkthrough")
  }

  function pause() {
    clearInterval(timer)
    timer = undefined
    updatePlay()
  }

  function show(index) {
    step = index
    const turn = turns[step]
    const reuse = step === last
    const count = reuse ? "Next task" : `Turn ${step + 1} of ${last}`
    demo.dataset.step = step
    demo.querySelector(".inside-track i").textContent = turn.ticket || "Guide"
    demo.style.setProperty("--station", turn.role)
    demo.querySelector(".inside-bar code").textContent = `centaur_implement("${reuse ? "CLI-43" : "CLI-42"}")`
    stations.forEach((button, i) => button.setAttribute("aria-pressed", String(i === turn.role)))
    checkout.textContent = turn.checkout
    guide.textContent = reuse ? "Reused" : "Saved locally"
    panel.innerHTML = `
      <small>${count} · ${roles[turn.role].name}</small>
      <h3>${turn.question}</h3>
      <p>${turn.text.replace(/AC-\d+|--json/g, "<code>$&</code>")}</p>`
    next.innerHTML = `<span>${turn.next || "Next turn"}</span><svg class="icon" aria-hidden="true"><use href="#arrow"/></svg>`
    if (reuse) pause()
    else updatePlay()
  }

  stations.forEach((button, i) => {
    button.onclick = () => {
      pause()
      // Selecting a role during the fix returns to its turn on that pass.
      const secondPass = step >= roles.length && step < last
      show(secondPass && i > 0 ? i + roles.length - 1 : i)
    }
  })
  next.onclick = () => {
    pause()
    show((step + 1) % turns.length)
  }
  play.onclick = () => {
    if (timer) return pause()
    if (step === last) show(0)
    timer = setInterval(() => show(step + 1), 7000)
    updatePlay()
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && timer) pause()
  })
  show(0)
})()
