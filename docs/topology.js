// Both examples use the same approved plan and require tests for CLI-42.
(() => {
  "use strict"
  const demo = document.getElementById("control-loop")
  const graph = document.getElementById("topology-art")
  const nodes = new Map([...graph.querySelectorAll("[data-node]")].map(el => [el.dataset.node, el]))
  const edges = new Map([...graph.querySelectorAll("[data-edge]")].map(el => [el.dataset.edge, el]))
  const choices = demo.querySelectorAll(".steer-scenario")
  const play = demo.querySelector(".steer-play")
  const next = demo.querySelector(".steer-next")
  const back = demo.querySelector(".steer-back")
  const start = [
    ["prepare", "centaur prepares the checkout for CLI-42 using the repository guide."],
    ["tests", "The approved plan calls for tests, so centaur starts the test author."],
    ["author", "The test author writes a failing test for the new --json flag."]
  ]
  const revision = [
    ["implement", "The implementer adds JSON output for successful forecasts. The test passes."],
    ["review", "The reviewer requests changes. Timeouts still print plain text, violating AC-2."],
    ["retry", "Another pass is available. centaur routes the findings back to the test decision."],
    ["tests", "The plan still requires tests. The test author gets the review findings."],
    ["author", "The test author adds a failing test for JSON output on timeout."],
    ["implement", "The implementer fixes the timeout path and runs the tests again."]
  ]
  const finish = [
    ["review", "The reviewer checks the diff against AC-1 and AC-2 and approves the change."],
    ["retry", "The reviewer approved the change, so centaur ends the review loop."],
    ["commit", "centaur commits locally. The caller decides when to verify the change."]
  ]
  const runs = [
    {
      summary: "The first implementation covers both criteria. The reviewer approves it in one pass.",
      steps: [...start, ["implement", "The implementer handles both forecasts and timeouts in JSON."], ...finish]
    },
    {
      summary: "The reviewer catches a missed timeout case. Follow the loop back through tests, code and review.",
      steps: [...start, ...revision, ...finish]
    }
  ]
  let run = runs[1]
  let index = -1
  let timer

  function updatePlay() {
    const label = timer ? "Pause" : index === run.steps.length - 1 ? "Replay" : "Play"
    play.querySelector("span").textContent = label
    play.querySelector("path").setAttribute("d", timer ? "M8 5v14m8-14v14" : "M6 4l13 8-13 8Z")
    play.setAttribute("aria-label", label + " example run")
  }

  function pause() {
    clearInterval(timer)
    timer = undefined
    updatePlay()
  }

  function show(position) {
    index = position
    const overview = index === -1
    const last = index === run.steps.length - 1
    const [current, text] = run.steps[index] || []
    // The overview traces the entire route. In playback, retain only the path so far.
    nodes.forEach(node => node.classList.remove("visited", "current"))
    edges.forEach(edge => edge.classList.remove("visited"))
    const trace = overview ? run.steps : run.steps.slice(0, index + 1)
    trace.forEach(([key], i) => {
      nodes.get(key).classList.add("visited")
      if (i) edges.get(trace[i - 1][0] + "-" + key).classList.add("visited")
    })
    if (current) nodes.get(current).classList.add("current")
    demo.querySelector(".steer-count").textContent = overview
      ? "CLI-42 · " + (run === runs[0] ? "One review" : "Two reviews")
      : (index + 1) + " of " + run.steps.length + " · " + nodes.get(current).querySelector(".caption").textContent
    demo.querySelector(".loop-step p").textContent = text || run.summary
    back.disabled = overview
    next.querySelector("span").textContent = last ? "Overview" : overview ? "First step" : "Next step"
    if (last) pause()
    else updatePlay()
  }

  choices.forEach((button, i) => {
    button.onclick = () => {
      pause()
      run = runs[i]
      choices.forEach(choice => choice.setAttribute("aria-pressed", String(choice === button)))
      show(-1)
    }
  })
  back.onclick = () => { pause(); show(index - 1) }
  next.onclick = () => { pause(); show(index === run.steps.length - 1 ? -1 : index + 1) }
  play.onclick = () => {
    if (timer) return pause()
    if (index === -1 || index === run.steps.length - 1) show(0)
    timer = setInterval(() => show(index + 1), 4000)
    updatePlay()
  }
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) pause()
  })

  // Model letters replace the role icons without changing any node or edge.
  demo.querySelectorAll("select[data-role]").forEach(select => {
    for (const letter of ["A", "B", "C"]) select.add(new Option("Model " + letter, letter))
    select.value = select.dataset.role === "review" ? "B" : "A"
    const node = nodes.get(select.dataset.role)
    node.classList.add("assigned")
    const badge = node.querySelector(".role-model")
    select.onchange = () => { badge.textContent = select.value }
    select.onchange()
  })
  show(-1)
  demo.querySelector(".steer-scenarios").hidden = false
  demo.querySelector(".loop-player").hidden = false
})()
