(() => {
  "use strict"

  const $ = id => document.getElementById(id)
  const icon = name => `<svg class="icon" aria-hidden="true"><use href="#${name}"/></svg>`
  const html = value => value.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;")
  const num = n => String(n).padStart(2, "0")
  const repo = "https://github.com/salesforce-misc/centaur"
  const menu = document.querySelector(".menu")

  const root = document.documentElement
  const themeToggle = $("theme-toggle")
  const systemTheme = matchMedia("(prefers-color-scheme: dark)")
  function applyTheme(theme) {
    root.dataset.theme = theme
    document.querySelector('meta[name="theme-color"]').content = theme === "dark" ? "#1b1b19" : "#faf9f4"
    const label = theme === "dark" ? "Switch to light mode" : "Switch to dark mode"
    themeToggle.setAttribute("aria-label", label)
    themeToggle.title = label
    themeToggle.innerHTML = icon(theme === "dark" ? "sun" : "moon")
  }
  applyTheme(root.dataset.theme)
  themeToggle.hidden = false
  systemTheme.addEventListener("change", event => {
    if (root.hasAttribute("data-auto-theme")) applyTheme(event.matches ? "dark" : "light")
  })
  themeToggle.onclick = () => {
    delete root.dataset.autoTheme
    applyTheme(root.dataset.theme === "dark" ? "light" : "dark")
    try { localStorage.setItem("centaur-theme", root.dataset.theme) } catch {}
  }

  function expand(open) {
    menu.setAttribute("aria-expanded", String(open))
    menu.setAttribute("aria-label", open ? "Close navigation" : "Open navigation")
    menu.innerHTML = icon(open ? "close" : "menu")
    $("navigation").classList.toggle("open", open)
  }
  menu.onclick = () => {
    const open = menu.getAttribute("aria-expanded") !== "true"
    expand(open)
    if (open) navLinks[0].focus({preventScroll: true})
  }
  document.addEventListener("click", e => {
    if (!e.composedPath().includes(menu) && menu.getAttribute("aria-expanded") === "true") expand(false)
  })
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && menu.getAttribute("aria-expanded") === "true") {
      expand(false)
      menu.focus()
    }
  })
  const navLinks = [...$("navigation").querySelectorAll("a")]
  function highlightSection() {
    const atEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 1
    const active = atEnd ? navLinks.at(-1) : navLinks.filter(a => $(a.hash.slice(1)).getBoundingClientRect().top <= 150).pop()
    for (const link of navLinks) {
      if (link === active) link.setAttribute("aria-current", "location")
      else link.removeAttribute("aria-current")
    }
  }
  window.addEventListener("scroll", highlightSection, { passive: true })
  highlightSection()

  function copyButton(name) {
    return `<button class="copy" type="button" aria-label="Copy ${name}">${icon("copy")}<span>Copy</span></button>`
  }

  document.addEventListener("click", async event => {
    const button = event.target.closest("button.copy")
    if (!button) return
    const source = button.closest("[data-copy]").querySelector(".copy-text")
    try {
      await navigator.clipboard.writeText(source.textContent)
    } catch {
      const selection = window.getSelection()
      selection.selectAllChildren(source)
      if (!document.execCommand("copy")) {
        $("status").textContent = "Text selected. Use your device’s copy command."
        button.innerHTML = icon("copy") + "<span>Selected</span>"
        return
      }
      selection.removeAllRanges()
    }
    $("status").textContent = "Copied to clipboard"
    button.innerHTML = icon("check") + "<span>Copied</span>"
    clearTimeout(button.reset)
    button.reset = setTimeout(() => {
      button.innerHTML = icon("copy") + "<span>Copy</span>"
      $("status").textContent = ""
    }, 1700)
  })

  function codeBlock(language, source) {
    const markup = html(source)
      .replace(/(^|\s)(uv|export|centaur|claude|read|sqlite3|docker compose|SELECT|FROM|ORDER BY|LIMIT)(?=\s|$)/gm, '$1<span class="cmd">$2</span>')
      .replace(/^(\[[a-z.]+\])$/gm, '<span class="toml">$1</span>')
    return `<div class="snippet" data-copy>
      <div class="snippet-top"><span>${icon("terminal")}${language}</span>${copyButton(language)}</div>
      <pre><code class="copy-text">${markup}</code></pre>
    </div>`
  }

  const referenceConfig = $("reference-config")
  referenceConfig.innerHTML = codeBlock("config.toml", referenceConfig.textContent)

  const setup = [
    {
      title: "Install centaur",
      intro: `Start in your Python project. Install <a href="https://docs.astral.sh/uv/getting-started/installation/">uv</a>, Git and the <a href="https://cli.github.com/">GitHub CLI</a> first. Sign in with <code>gh auth login</code>.`,
      language: "Terminal",
      code: "uv tool install centaur-factory --python 3.12\nuv tool update-shell",
      note: `This installs the <code>centaur-factory</code> package from <a href="https://pypi.org/project/centaur-factory/">PyPI</a> in its own environment. Open a new terminal after <code>update-shell</code>. Your project still needs its own Python interpreter. <code>uv tool upgrade centaur-factory</code> updates it.`
    },
    {
      title: "Configure OpenRouter",
      intro: `Create an <a href="https://openrouter.ai/settings/keys">OpenRouter key</a> and save it in 1Password. Install and sign in to the <a href="https://developer.1password.com/docs/cli/">1Password CLI</a> (<code>op</code>).`,
      language: "Terminal",
      code: 'centaur configure openrouter \\\n  --api-key-command "op read op://Private/openrouter/credential"',
      note: "centaur runs that command itself when it needs the key, so the key never sits in the shell, the config file or chat. Point the reference at your own item. centaur prints the config path and leaves an existing file untouched. <code>centaur configure anthropic</code> or <code>centaur configure openai</code> use those APIs natively the same way."
    },
    {
      title: "Allow Python downloads",
      intro: "Add this section to the printed config file, usually <code>~/.config/centaur/config.toml</code>. If it exists, extend the list.",
      language: "config.toml",
      code: '[sandbox.implement]\negress_allow = ["pypi.org", "files.pythonhosted.org"]',
      note: "<strong>PyPI</strong> lists packages and <strong>files.pythonhosted.org</strong> serves them. This allow-list covers implementation and verification across projects using this config. OpenRouter is allowed automatically."
    },
    {
      title: "Connect your harness",
      intro: "Configure your MCP client to run <code>centaur mcp</code> over stdio.",
      language: "Claude Code example",
      code: "claude mcp add centaur -- centaur mcp\nclaude",
      note: "The server runs the <code>op</code> command, so 1Password may ask you to approve access the first time a tool needs the key."
    },
    {
      title: "Check your setup",
      intro: "Send this prompt to your coding harness before starting a task.",
      language: "Prompt",
      code: "Run centaur_preflight. Report failed checks and confirm the build allow-list includes pypi.org and files.pythonhosted.org. Stop there.",
      note: "Look for <code>ready: true</code>. Preflight checks the local configuration and allow-list. It doesn’t spend model credits or download packages."
    }
  ]

  // A roving tab stop keeps each tab list to one stop in the keyboard order.
  function tabs(list, panel, labels, render) {
    const buttons = labels.map((label, i) => {
      const button = document.createElement("button")
      button.type = "button"
      button.id = list.id + "-" + i
      button.setAttribute("role", "tab")
      button.setAttribute("aria-controls", panel.id)
      button.innerHTML = label
      button.onclick = () => activate(i)
      button.onkeydown = event => {
        const next = { ArrowUp: i-1, ArrowLeft: i-1, ArrowRight: i+1, ArrowDown: i+1, Home: 0, End: labels.length-1 }[event.key]
        if (next === undefined) return
        event.preventDefault()
        activate((next + labels.length) % labels.length, true)
      }
      list.appendChild(button)
      return button
    })
    function activate(index, focus = false) {
      buttons.forEach((tab, i) => {
        tab.tabIndex = index === i ? 0 : -1
        tab.setAttribute("aria-selected", String(index === i))
      })
      panel.setAttribute("aria-labelledby", buttons[index].id)
      render(index)
      if (focus) buttons[index].focus()
    }
    activate(0)
    return activate
  }

  const openStep = tabs($("steps"), $("step-panel"),
    setup.map(({title}, i) => `<span>${num(i+1)}</span>${title}${icon("arrow")}`),
    i => {
      const { title, intro, language, code, note } = setup[i]
      const end = i === setup.length-1
      $("step-panel").innerHTML = `
        <div class="step-heading"><h3>${title}</h3><span>${num(i+1)} / ${num(setup.length)}</span></div>
        <p>${intro}</p>${codeBlock(language, code)}<p class="note">${note}</p>
        <div class="step-foot">
          <button class="prev" ${i === 0 ? "hidden" : ""}>${icon("arrow")} Back</button>
          ${end ? `<a class="next" href="#tools">Explore tools ${icon("arrow")}</a>` :
            `<button class="next">Next step ${icon("arrow")}</button>`}
        </div>`
      const jump = index => {
        openStep(index)
        $("step-panel").focus({ preventScroll: true })
        if (matchMedia("(max-width: 780px)").matches) $("step-panel").scrollIntoView({ block: "start" })
      }
      $("step-panel").querySelector(".prev").onclick = () => jump(i-1)
      if (!end) $("step-panel").querySelector(".next").onclick = () => jump(i+1)
    }
  )

  const compact = matchMedia("(max-width: 780px)")
  function orientSteps() {
    $("steps").setAttribute("aria-orientation", compact.matches ? "horizontal" : "vertical")
  }
  orientSteps()
  compact.addEventListener("change", orientSteps)

  const tools = window.centaurTools
  const toolSelect = document.querySelector(".tool-picker select")
  const labels = tools.map(tool => {
    const name = "centaur_" + tool.id
    toolSelect.add(new Option(name, tool.id))
    return `<span>${name}</span>${icon("arrow")}`
  })
  const openTool = tabs($("tool-tabs"), $("tool-panel"), labels, index => {
    const {id, title, summary, prompt, stages} = tools[index]
    const file = id.startsWith("manifest_") ? "manifest" : id
    toolSelect.value = id
    $("tool-panel").innerHTML = `
      <div class="tool-heading">
        <h3>${title}</h3>
        <a class="source" href="${repo}/blob/main/src/centaur/tools/${file}.py">Source ${icon("external")}</a>
      </div>
      <p>${summary}</p>
      <div class="prompt" data-copy>
        <div><span>Example prompt</span>${copyButton("example prompt")}</div>
        <p class="copy-text">${html(prompt)}</p>
      </div>
      <ol class="stations" aria-label="How centaur_${id} works">${stages.map((stage, n) => `
        <li><div class="station-art">${window.centaurMachine(stage.icon, id + "-" + n)}</div>
          <b>${stage.label}</b><p>${stage.detail}</p></li>`).join("")}
      </ol>`
  })
  toolSelect.onchange = () => openTool(toolSelect.selectedIndex)

  // This is an illustrated example. Each tool link opens its entry on this page.
  const stages = [
    {
      name: "Plan", output: "Criteria", tool: "plan",
      title: "Give each requirement an ID",
      text: "Your harness turns an issue, a TODO or a conversation into the CLI-42 manifest. centaur gives each acceptance criterion a stable ID that the planner and reviewer share.",
      firstCriterion: "Print the forecast as JSON on request. Keep plain text as the default.",
      criterion: "With --json, even a timeout must produce valid JSON."
    },
    {
      name: "Build", output: "Code & tests", tool: "implement",
      title: "Implement the approved plan",
      text: "Ask your harness to implement CLI-42. The test author, implementer and reviewer get the same saved criteria that the planner used.",
      criterion: "A reviewer catches a plain text timeout. The next pass adds a regression test and fixes the handler."
    },
    {
      name: "Verify", output: "Evidence", tool: "verify",
      title: "Check every ID against the evidence",
      text: "Ask for verification. centaur matches verdicts to the saved criteria by ID. See what happens if the verifier reports a pass but skips one criterion.",
      firstCriterion: "Met. The forecast parses as JSON with the flag. Default output is unchanged.",
      criterion: "Met. A JSON parser accepts the error output from a simulated timeout."
    },
    {
      name: "Land", output: "Pull request", tool: "land",
      title: "Review the result and open a PR",
      text: "Review the diff and the verification results for CLI-42. When you’re ready, ask your harness to land the change. centaur pushes the branch and opens a pull request.",
      criterion: "After a passing run, the PR checklist shows the timeout requirement checked off under its original ID."
    }
  ]
  const handoffPanel = $("handoff-panel")
  const showStage = tabs($("handoff-tabs"), handoffPanel,
    stages.map(s => `<strong>${s.name}</strong><span>${s.output}</span>`),
    i => {
      const stage = stages[i]
      const last = i === stages.length - 1
      $("handoff-art").dataset.stage = i
      handoffPanel.innerHTML = `
        <div>
          <h3>${stage.title}</h3>
          <p>${stage.text}</p>
          ${stage.firstCriterion ? `<p class="criterion"><code>AC-1</code> ${stage.firstCriterion}</p>` : ""}
          <p class="criterion"><code>AC-2</code> <span>${stage.criterion}</span></p>
          ${stage.tool === "verify" ? `<div class="verify-example">
            <strong role="status">Verification passes</strong>
            <button type="button">Omit AC-2 verdict</button>
          </div>` : ""}
          <a class="source" href="#tools"><code>centaur_${stage.tool}</code> ${icon("arrow")}</a>
          ${stage.tool === "implement" ? `<a class="source" href="#agents">See inside the build ${icon("arrow")}</a>` : ""}
        </div>
        <button type="button" class="next">${last ? "Start over" : "Next step"} ${icon("arrow")}</button>`
      handoffPanel.querySelector("a").onclick = () => {
        openTool(tools.findIndex(tool => tool.id === stage.tool))
      }
      handoffPanel.querySelector(".next").onclick = () => showStage(last ? 0 : i + 1, true)
      const example = handoffPanel.querySelector(".verify-example")
      if (example) {
        const toggle = example.querySelector("button")
        let missing = false
        toggle.onclick = () => {
          missing = !missing
          handoffPanel.querySelector(".criterion span").textContent = missing
            ? "Unmet. centaur found no verdict for this ID in the verifier’s response."
            : stage.criterion
          example.querySelector("strong").textContent = missing ? "Verification fails" : "Verification passes"
          toggle.textContent = missing ? "Restore AC-2 verdict" : "Omit AC-2 verdict"
        }
      }
    }
  )
  document.querySelector(".handoff").hidden = false

  $("sqlite").innerHTML = codeBlock("Terminal", 'sqlite3 -readonly -header -column \\\n  "${XDG_STATE_HOME:-$HOME/.local/state}/centaur/toollog.db" \\\n  \'SELECT tool, manifest_id AS task, status, duration_ms\n   FROM toollog ORDER BY id DESC LIMIT 10;\'')
  $("turn-query").innerHTML = codeBlock("Terminal", `sqlite3 -readonly -line \\
  "\${XDG_STATE_HOME:-$HOME/.local/state}/centaur/toollog.db" <<'SQL'
SELECT t.tool, t.tool_uuid, r.turn_uuid,
       coalesce(json_extract(r.attributes, '$.stage'),
                json_extract(r.attributes, '$.agent')) AS role,
       r.model, r.total_tokens, r.duration_ms,
       r.sandbox,
       json_extract(r.attributes, '$.diagnostics') AS diagnostics,
       (SELECT count(*) FROM messagelog m
        WHERE m.turn_uuid = r.turn_uuid) AS messages
FROM toollog t JOIN turnlog r USING (tool_uuid)
WHERE t.manifest_id = 'CLI-42'
ORDER BY r.id;
SQL`)
  $("retention").innerHTML = codeBlock("config.toml", "[toollog]\nmessage_retention_days = 7")
  const compose = `services:
  phoenix:
    image: arizephoenix/phoenix:latest
    ports:
      - "127.0.0.1:6006:6006"
    environment:
      PHOENIX_ENABLE_AUTH: "false"
      PHOENIX_ALLOW_EXTERNAL_RESOURCES: "false"
      PHOENIX_WORKING_DIR: /mnt/data
    volumes:
      - phoenix_data:/mnt/data
volumes:
  phoenix_data: {}`
  $("compose-download").href = "data:application/yaml;charset=utf-8," + encodeURIComponent(compose + "\n")
  $("compose").innerHTML = codeBlock("compose.yaml", compose)
  $("phoenix").innerHTML = codeBlock("Terminal", "docker compose up -d")
  $("tracing").innerHTML = codeBlock("config.toml", "[observability]\nenabled = true")
})()
