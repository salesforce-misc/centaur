// Each scenario is an independent example of the caller steering CLI-42.
(() => {
  "use strict"
  const scenarios = [
    {
      steps: [
        {
          station: "plan", title: "Read the first draft",
          body: "The plan covers forecast output but leaves the timeout test vague."
        },
        {
          station: "harness", title: "Specify the missing check",
          body: "You ask your harness to make the test for AC-2 reproducible.",
          label: "Your instructions", action: "Simulate a timeout and parse the CLI output as JSON."
        },
        {
          station: "plan", title: "Revise the saved plan",
          body: "The planner uses your feedback to add a concrete test to the existing plan.",
          context: "For AC-2, mock a timeout and parse the --json output."
        },
        {
          station: "plan", title: "Approve the revision",
          body: "After checking the new test plan, you ask your harness to approve it.",
          approve: true
        }
      ]
    },
    {
      steps: [
        {
          station: "verify", title: "AC-2 fails verification",
          body: "The verifier simulates a timeout and finds plain text in the --json output."
        },
        {
          station: "harness", title: "Decide what happens next",
          body: "In this workflow, your harness holds the push and sends the failed check back to the implementer.",
          label: "Harness decision", action: "Keep CLI-42 local. Fix AC-2 and verify again."
        },
        {
          station: "implement", title: "Send the finding back",
          body: "The implementer uses the failed check to fix the timeout handler on the same branch.",
          context: "AC-2 failed. Replace the plain text timeout with a JSON error for --json."
        },
        {
          station: "verify", title: "Check the fix",
          body: "This time the parser accepts the timeout response, and your harness gets a passing verdict.",
          context: "Repeat the timeout check for AC-2."
        }
      ]
    },
    {
      steps: [
        {
          station: "harness", title: "Read the review comment",
          body: "Here, your harness uses another MCP server to fetch a review comment. AC-2 still requires valid JSON.",
          label: "PR comment", action: "Reuse format_error() instead of duplicating the formatter in the timeout handler."
        },
        {
          station: "implement", title: "Resume the same task",
          body: "centaur reconstructs the checkout from the pushed branch and applies the feedback.",
          context: "Reuse format_error() on timeout. Keep --json valid."
        },
        {
          station: "verify", title: "Check both output modes",
          body: "The verifier confirms plain text still works and the timeout response passes AC-2."
        },
        {
          station: "land", title: "Update the open PR",
          body: "After verification passes, your harness calls centaur to push the fix to the same PR branch."
        },
        {
          station: "harness", title: "Reply to the reviewer",
          body: "With permission to post, your harness replies in the review thread using the commit SHA returned by centaur_land.",
          label: "Harness reply", action: "Reused format_error() in <pushed_sha>. The JSON timeout check passes."
        }
      ]
    }
  ]

  const demo = document.getElementById("steering-demo")
  const buttons = demo.querySelectorAll(".steer-scenario")
  const play = demo.querySelector(".steer-play")
  const next = demo.querySelector(".steer-next")
  const back = demo.querySelector(".steer-back")
  let scenario = scenarios[2]
  let index = 0
  let timer

  function example(step) {
    if (step.action) return step.action
    const call = `centaur_${step.station}("CLI-42"`
    if (step.context) return `${call},\n  context="${step.context}"\n)`
    return call + (step.approve ? ", approve=true)" : ")")
  }

  function updatePlay() {
    const label = timer ? "Pause" : index === scenario.steps.length - 1 ? "Replay" : "Play"
    const path = timer ? "M8 5v14m8-14v14" : "M6 4l13 8-13 8Z"
    play.querySelector("span").textContent = label
    const icon = play.querySelector("svg")
    icon.setAttribute("viewBox", "0 0 24 24")
    icon.innerHTML = `<path d="${path}"/>`
    play.setAttribute("aria-label", label + " scenario")
  }

  function pause() {
    clearInterval(timer)
    timer = undefined
    updatePlay()
  }

  function show(position) {
    index = position
    const step = scenario.steps[index]
    const last = index === scenario.steps.length - 1
    demo.dataset.station = step.station
    demo.dataset.context = String(Boolean(step.context))
    demo.querySelectorAll(".steer-port").forEach(port => {
      port.classList.toggle("current", port.dataset.tool === step.station)
    })
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(scenarios[i] === scenario)))
    demo.querySelector(".steer-title").textContent = step.title
    demo.querySelector(".steer-body").textContent = step.body
    demo.querySelector(".steer-label").textContent = step.label || "MCP tool call"
    demo.querySelector(".steer-code").textContent = example(step)
    const actor = step.station === "harness" ? "Your harness" : "centaur"
    demo.querySelector(".steer-count").textContent = `Step ${index + 1} of ${scenario.steps.length} · ${actor}`
    back.disabled = index === 0
    next.querySelector("span").textContent = last ? "Start over" : "Next step"
    if (last) pause()
    else updatePlay()
  }

  buttons.forEach((button, i) => {
    button.onclick = () => {
      pause()
      scenario = scenarios[i]
      show(0)
    }
  })
  back.onclick = () => {
    pause()
    show(index - 1)
  }
  next.onclick = () => {
    pause()
    show((index + 1) % scenario.steps.length)
  }
  play.onclick = () => {
    if (timer) return pause()
    if (index === scenario.steps.length - 1) show(0)
    timer = setInterval(() => show(index + 1), 7000)
    updatePlay()
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && timer) pause()
  })
  show(0)
  demo.hidden = false
})()
